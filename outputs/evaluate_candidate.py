"""Independent evaluator for an LLM-authored weight-only Python proposal."""
import argparse
from collections import OrderedDict
from collections.abc import Mapping
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from phase1 import ROOT, repeated, score

REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'


def summarize(rows,total,must_beat=None):
    correct=sum(row['correct'] for row in rows)
    maximum=correct+total-len(rows)
    return dict(completed=len(rows),requested=total,correct=correct,
        accuracy=correct/len(rows) if rows else None,
        mean_tokens=sum(row['output_tokens'] for row in rows)/len(rows) if rows else None,
        cap_hits=sum(row['hit_token_limit'] for row in rows),max_possible_correct=maximum,
        compared_correct_threshold=must_beat,
        early_rejected=must_beat is not None and len(rows)<total and maximum<=must_beat)


class WeightView(Mapping):
    """Materialize only requested tensors instead of duplicating all model weights."""
    def __init__(self,parameters):
        self.parameters={name:value for name,value in parameters.items() if name.startswith('model.layers.')}
        self.cache=OrderedDict()
    def __iter__(self):return iter(self.parameters)
    def __len__(self):return len(self.parameters)
    def __getitem__(self,name):
        import mlx.core as mx
        if name not in self.cache:
            value=np.array(self.parameters[name].astype(mx.float32))
            value.flags.writeable=False
            self.cache[name]=value
            while len(self.cache)>4:self.cache.popitem(last=False)
            mx.clear_cache()
        return self.cache[name]


def patch_model(model, code_path, max_changed=596049):
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten
    parameters = dict(tree_flatten(model.parameters()))
    # Exclude the embedding/readout: the first experiments concern internal layers.
    weights = WeightView(parameters)
    namespace = {'np':np}
    code = Path(code_path).read_text()
    exec(compile(code,str(code_path),'exec'),namespace)
    proposed = namespace['propose'](weights)
    if not isinstance(proposed,dict) or not proposed:
        raise ValueError('propose must return a nonempty dict of replacement tensors')
    replacements, evidence = [], []
    total = 0
    for name,new in proposed.items():
        if name not in weights:
            raise ValueError(f'Not an editable internal parameter: {name}')
        new = np.asarray(new,dtype=np.float32)
        before = weights[name]
        if new.shape != before.shape or not np.all(np.isfinite(new)):
            raise ValueError(f'Invalid replacement shape or values: {name}')
        rounded = mx.array(new).astype(parameters[name].dtype)
        after = np.array(rounded.astype(mx.float32))
        changed = int(np.count_nonzero(after != before))
        total += changed
        evidence.append(dict(tensor=name,changed=changed,
            delta_norm=float(np.linalg.norm(after-before)),
            original_norm=float(np.linalg.norm(before))))
        replacements.append((name,rounded))
    if total > max_changed or total == 0:
        raise ValueError(f'Changed {total} weights; require 1..{max_changed}')
    model.update(tree_unflatten(replacements))
    mx.eval(model.parameters())
    return dict(code_sha256=hashlib.sha256(code.encode()).hexdigest(),
        weights_changed=total,percent=100*total/596049920,tensors=evidence)


def describe_weights(model,out):
    import mlx.core as mx
    rows=[];sample={}
    for i,layer in enumerate(model.layers):
        w=np.array(layer.mlp.down_proj.weight.astype(mx.float32))
        norms=np.linalg.norm(w,axis=0)
        ids=np.argsort(norms)[-64:]
        rows.append(dict(layer=i,down_shape=list(w.shape),mean=float(w.mean()),
            std=float(w.std()),min=float(w.min()),max=float(w.max()),
            sampled_neurons=ids.tolist(),sampled_column_norms=norms[ids].tolist()))
        sample[f'layer_{i}_neuron_ids']=ids
        sample[f'layer_{i}_down']=w[:,ids]
        sample[f'layer_{i}_gate']=np.array(layer.mlp.gate_proj.weight.astype(mx.float32))[ids,:]
        sample[f'layer_{i}_up']=np.array(layer.mlp.up_proj.weight.astype(mx.float32))[ids,:]
    (out/'weights.json').write_text(json.dumps(dict(layers=rows,
        scope='64 largest down-projection column norms per layer; paired gate/up rows. Sampled weight evidence, not a complete circuit analysis.'),indent=2))
    np.savez_compressed(out/'sampled-weights.npz',**sample)


def matched_random_control(model,original,tensor_names):
    import mlx.core as mx
    from mlx.utils import tree_flatten,tree_unflatten
    current=dict(tree_flatten(model.parameters()))
    rng=np.random.default_rng(20261107)
    replacements=[];records=[]
    for name in sorted(set(tensor_names)):
        before=np.array(original[name].astype(mx.float32))
        target=np.array(current[name].astype(mx.float32))
        mask=target!=before
        count=int(mask.sum())
        if not count:continue
        noise=rng.normal(size=count).astype(np.float32)
        target_norm=float(np.linalg.norm((target-before)[mask]))
        noise*=target_norm/np.linalg.norm(noise)
        randomized=before.copy();randomized[mask]+=noise
        rounded=mx.array(randomized).astype(original[name].dtype)
        actual=np.array(rounded.astype(mx.float32))
        records.append(dict(tensor=name,target_support=count,
            actual_random_changes=int(np.count_nonzero(actual!=before)),target_delta_norm=target_norm,
            actual_random_delta_norm=float(np.linalg.norm(actual-before))))
        replacements.append((name,rounded))
    model.update(tree_unflatten(replacements));mx.eval(model.parameters())
    return dict(seed=20261107,matching='Net changed coordinates and pre-rounding perturbation norm; final dtype rounding can change the exact support/norm.',tensors=records)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--patch',type=Path,action='append',default=[])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int,default=12)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-tokens',type=int,default=2048)
    p.add_argument('--describe-only',action='store_true')
    p.add_argument('--matched-random',action='store_true')
    p.add_argument('--resume',action='store_true',help='Continue a partial run with identical code/data/settings')
    p.add_argument('--must-beat',type=int,help='Discovery-only early rejection when a strict accuracy gain becomes impossible')
    args=p.parse_args()
    import mlx.core as mx
    from mlx_lm import load,stream_generate
    from mlx_lm.sample_utils import make_sampler
    args.out.mkdir(parents=True,exist_ok=args.resume)
    model,tokenizer=load(str(ROOT/'work/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots'/REVISION))
    from mlx.utils import tree_flatten
    original=dict(tree_flatten(model.parameters())) if args.matched_random else None
    patch=[patch_model(model,path) for path in args.patch]
    random_control=matched_random_control(model,original,[t['tensor'] for step in patch for t in step['tensors']]) if args.matched_random else None
    gc.collect();mx.clear_cache()
    if args.describe_only:
        describe_weights(model,args.out)
        print('Saved real weight statistics and sampled paired MLP weights',flush=True)
        return
    data_path=ROOT/'work/data/gsm8k-train.jsonl'
    data=[json.loads(s) for s in data_path.read_text().splitlines()]
    metadata=dict(revision=REVISION,offset=args.offset,limit=args.limit,seed=args.seed,
        max_tokens=args.max_tokens,thinking=True,temperature=0.6,top_p=0.95,top_k=20,
        dataset_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),patch=patch,matched_random=random_control)
    if args.resume and (args.out/'metadata.json').exists():
        previous=json.loads((args.out/'metadata.json').read_text())
        for key in ('revision','offset','limit','seed','max_tokens','thinking','temperature','top_p','top_k','dataset_sha256'):
            if previous[key]!=metadata[key]:raise ValueError(f'Resume setting differs: {key}')
        if [x['code_sha256'] for x in previous['patch']] != [x['code_sha256'] for x in metadata['patch']]:
            raise ValueError('Resume patch code differs')
        if bool(previous.get('matched_random')) != bool(random_control):raise ValueError('Resume control differs')
    else:(args.out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    rows=[json.loads(s) for s in (args.out/'traces.jsonl').read_text().splitlines()] if args.resume and (args.out/'traces.jsonl').exists() else []
    completed={row['id'] for row in rows}
    for i,item in enumerate(data[args.offset:args.offset+args.limit],args.offset):
        if f'gsm8k-train-{i:04}' in completed:continue
        summary=summarize(rows,args.limit,args.must_beat)
        if summary['early_rejected']:
            (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
            print(f"Early rejection: at most {summary['max_possible_correct']}/{args.limit} correct; must exceed {args.must_beat}",flush=True)
            break
        mx.random.seed(args.seed)
        prompt=tokenizer.apply_chat_template([dict(role='user',content=item['question']+
            '\nEnd your answer with FINAL: followed by the integer answer.')],
            tokenize=False,add_generation_prompt=True,enable_thinking=True)
        chunks,ids=[],[]
        started=time.perf_counter()
        for response in stream_generate(model,tokenizer,prompt,max_tokens=args.max_tokens,
            sampler=make_sampler(temp=0.6,top_p=0.95,top_k=20)):
            chunks.append(response.text);ids.append(response.token)
        answer=int(item['answer'].split('####')[-1].strip().replace(',',''))
        text=''.join(chunks)
        predicted,correct=score(text,answer,thinking=True)
        row=dict(id=f'gsm8k-train-{i:04}',question=item['question'],answer=answer,
            predicted=predicted,correct=correct,response=text,output_tokens=response.generation_tokens,
            hit_token_limit=response.finish_reason=='length',repeated=repeated(ids),seconds=time.perf_counter()-started)
        rows.append(row)
        with (args.out/'traces.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        summary=summarize(rows,args.limit,args.must_beat)
        (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
        print(f"{row['id']} correct={correct} tokens={row['output_tokens']}",flush=True)


if __name__=='__main__':main()
