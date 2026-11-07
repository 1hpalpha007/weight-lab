"""Replay the authors' exact p50c edit on the pinned Qwen3.5-0.8B base.

Exact tensor reconstruction is verified. Local generation is an MLX port, not
the authors' CUDA/vLLM runtime or a fresh discovery of the published edit.
"""
import argparse
import ast
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parent.parent
SOURCE=ROOT/'work/original-replication'
REVISION='2fc06364715b967f1860aea9cf38778875588b17'
LOG_REVISION='4d09ba6d6a7e891dd8063974dfe81b3d78e3494f'


def original_grader():
    path=SOURCE/'exp8_math/code/mathqa.py'
    tree=ast.parse(path.read_text())
    # The released mcqa loop-statistics module is absent. It is not used by
    # extract/is_correct. Keep all grading function bodies and globals unchanged.
    removed=[];body=[]
    for node in tree.body:
        if isinstance(node,ast.Try) and any(isinstance(n,ast.ImportFrom) and n.module in
                ('weightenv.lmo.tasks.mcqa','mcqa') for n in ast.walk(node)):
            removed.append(node.lineno)
        else:body.append(node)
    if len(removed)!=1:raise ValueError('Unexpected original grader layout')
    tree.body=body
    namespace={'__file__':str(path),'__name__':'original_grader_adapter'}
    exec(compile(tree,str(path),'exec'),namespace)
    return namespace


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--max-tokens',type=int,default=32768)
    p.add_argument('--dataset',choices=['gsm8k','math'],default='gsm8k')
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int,default=1)
    p.add_argument('--samples',type=int,default=1)
    p.add_argument('--arms',choices=['both','base','edited'],default='both')
    p.add_argument('--out',type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--wall-minutes',type=float,default=360,help='Save partial output and stop at this runtime budget')
    args=p.parse_args()
    import mlx.core as mx
    from mlx_lm import load,stream_generate
    from mlx_lm.sample_utils import apply_top_k,apply_top_p,make_presence_penalty
    sys.path.insert(0,str(SOURCE/'exp8_math/code'))
    import st_numpy as S
    from apply_edit import rebuild
    checkpoint=ROOT/'work/replication-hf/hub/models--Qwen--Qwen3.5-0.8B/snapshots'/REVISION
    started_run=time.monotonic()
    out=args.out or ROOT/'outputs'/('original-replication-'+time.strftime('%Y%m%d-%H%M%S'))
    out.mkdir(parents=True,exist_ok=args.resume)
    manifest=json.loads((SOURCE/'exp8_math/runs/p50c/edit/manifest.json').read_text())
    edits=np.load(SOURCE/'exp8_math/runs/p50c/edit/edit.npz')
    model,tokenizer=load(str(checkpoint))
    original={};edited={};verification=[]
    for i,t in enumerate(manifest['tensors']):
        layer=int(t['name'].split('.layers.')[1].split('.')[0])
        weight=model.model.layers[layer].mlp.down_proj.weight
        original[layer]=weight
        base_bits=S.bf16_bits(np.array(weight.astype(mx.float32)))
        base_hash=hashlib.sha256(base_bits.tobytes()).hexdigest()
        if base_hash!=t['base_sha256']:raise ValueError(f'Base tensor mismatch: {layer}')
        result=rebuild(base_bits,t,edits,i)
        rebuilt=mx.array(S.bf16_to_f32(result)).astype(weight.dtype)
        actual_bits=S.bf16_bits(np.array(rebuilt.astype(mx.float32)))
        edited_hash=hashlib.sha256(actual_bits.tobytes()).hexdigest()
        if edited_hash!=t['edited_sha256']:raise ValueError(f'Edited tensor mismatch: {layer}')
        edited[layer]=rebuilt
        verification.append(dict(tensor=t['name'],base_sha256=base_hash,edited_sha256=edited_hash,
            actual_changed_entries=int(np.count_nonzero(actual_bits!=base_bits))))
    (out/'weight-verification.json').write_text(json.dumps(verification,indent=2))
    print('Both published edited tensors verified bit for bit in the loaded runtime',flush=True)
    metadata=dict(base='Qwen/Qwen3.5-0.8B',base_revision=REVISION,authors_logs_revision=LOG_REVISION,
        settings=vars(args),thinking=True,temperature=0.6,top_p=0.95,top_k=20,presence_penalty=1.5,
        seed=0,grading='Original mathqa.extract and is_correct, math-verify 0.9.0',
        runtime={k:importlib.metadata.version(k) for k in ['mlx','mlx-lm','transformers','math-verify']},
        caveats=['Published patch replay, not a new LLM discovery.',
            'MLX port on Mac; original evaluation used vLLM/CUDA. Numerical arithmetic and RNG differ.',
            'Practice smoke sample, not MATH-500/GSM8K benchmark accuracy.',
            'Original mcqa loop-statistics import omitted; grading function bodies retained.',
            'One sample per item by default; original GSM8K evaluation used two and MATH-500 four.'])
    if args.resume and (out/'metadata.json').exists():
        old=json.loads((out/'metadata.json').read_text())
        for key in ('max-tokens','dataset','offset','limit','samples','arms'):
            field=key.replace('-','_')
            if old['settings'].get(field, 'gsm8k' if field=='dataset' else 0 if field=='offset' else None)!=vars(args)[field]:
                raise ValueError(f'Resume setting differs: {field}')
    else:(out/'metadata.json').write_text(json.dumps(metadata,indent=2,default=str))
    grader=original_grader()
    assert grader['is_correct'](grader['extract']('\\boxed{4}')[0],'4')
    assert not grader['is_correct'](grader['extract']('\\boxed{5}')[0],'4')
    with (SOURCE/f'exp8_math/practice/{args.dataset}_train.jsonl').open() as f:
        import itertools
        items=[json.loads(s) for s in itertools.islice(f,args.offset,args.offset+args.limit)]
    all_rows=[json.loads(s) for s in (out/'traces.jsonl').open()] if args.resume and (out/'traces.jsonl').exists() else []
    completed={(r['arm'],r['id'],r['sample']) for r in all_rows}
    for item in items:
        for arm in (['edited','base'] if args.arms=='both' else [args.arms]):
            for layer,weight in (edited if arm=='edited' else original).items():
                model.model.layers[layer].mlp.down_proj.weight=weight
            mx.eval(model.parameters());mx.clear_cache()
            prompt=tokenizer.apply_chat_template([dict(role='user',content=grader['build_prompt'](item['problem']))],
                tokenize=False,add_generation_prompt=True,enable_thinking=True)
            prompt_ids=tokenizer.encode(prompt,add_special_tokens=False)
            for sample in range(args.samples):
                if (arm,item['id'],sample) in completed:continue
                mx.random.seed(sample)
                penalty=make_presence_penalty(1.5,context_size=32768)
                def output_presence(tokens,logits):
                    return penalty(tokens[len(prompt_ids):],logits)
                def sampler(logprobs):
                    # Match temperature -> top-k -> top-p ordering; RNG remains MLX.
                    scaled=logprobs.astype(mx.float32)/0.6
                    scaled=scaled-mx.logsumexp(scaled,axis=-1,keepdims=True)
                    return mx.random.categorical(apply_top_p(apply_top_k(scaled,20),0.95))
                chunks=[];started=time.perf_counter()
                for response in stream_generate(model,tokenizer,prompt_ids,max_tokens=args.max_tokens,
                        sampler=sampler,logits_processors=[output_presence]):
                    chunks.append(response.text)
                    if response.generation_tokens%256==0:
                        print(f'{arm} {item["id"]}: {response.generation_tokens} tokens, {response.generation_tps:.1f} tokens/s',flush=True)
                        (out/'partial.json').write_text(json.dumps(dict(arm=arm,id=item['id'],sample=sample,
                            output_tokens=response.generation_tokens,response=''.join(chunks),status='in_progress')))
                        if time.monotonic()-started_run>=args.wall_minutes*60:
                            print('Wall-time budget reached; partial output saved without scoring it as a completed answer.',flush=True)
                            return
                text=''.join(chunks)
                pred,_=grader['extract'](text)
                row=dict(arm=arm,id=item['id'],sample=sample,problem=item['problem'],gold=item['answer'],
                    predicted=pred,correct=grader['is_correct'](pred,item['answer']),response=text,
                    output_tokens=response.generation_tokens,finish_reason=response.finish_reason,
                    seconds=time.perf_counter()-started)
                all_rows.append(row)
                (out/'partial.json').unlink(missing_ok=True)
                with (out/'traces.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                summary=[]
                for name in ['base','edited']:
                    rows=[r for r in all_rows if r['arm']==name]
                    if rows:summary.append(dict(arm=name,n=len(rows),correct=sum(r['correct'] for r in rows),
                        cap_hits=sum(r['finish_reason']=='length' for r in rows),
                        mean_tokens=sum(r['output_tokens'] for r in rows)/len(rows)))
                (out/'summary.json').write_text(json.dumps(summary,indent=2))
                print(f'{arm} {item["id"]}: correct={row["correct"]}, tokens={row["output_tokens"]}, finish={row["finish_reason"]}',flush=True)
    print(f'Results: {out}',flush=True)


if __name__=='__main__':main()
