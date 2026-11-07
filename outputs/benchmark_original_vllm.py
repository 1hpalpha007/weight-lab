"""CUDA/vLLM protocol runner. Not executable on this Mac's GPU.

Full benchmark scores are measured here, not imported from the paper. Each arm
runs in its own process. Default: MATH-500, four samples, original token cap.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

from reproduce_original import ROOT,REVISION,original_grader


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=['both','base','edited'],default='both')
    p.add_argument('--dataset',choices=['math500','gsm8k'],default='math500')
    p.add_argument('--limit',type=int,help='Optional smoke subset; omitted means full benchmark')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.arm=='both':
        for arm in ['base','edited']:
            command=[sys.executable,__file__,'--arm',arm,'--dataset',args.dataset,'--out',str(args.out/arm)]
            if args.limit:command.extend(['--limit',str(args.limit)])
            subprocess.run(command,check=True)
        return
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    grader=original_grader()
    repo='HuggingFaceH4/MATH-500' if args.dataset=='math500' else 'openai/gsm8k'
    revision=HfApi().dataset_info(repo).sha
    dataset=load_dataset(repo,*(['main'] if args.dataset=='gsm8k' else []),split='test',revision=revision)
    rows=[]
    for i,item in enumerate(dataset):
        if args.limit is not None and i>=args.limit:break
        rows.append(dict(id=item.get('unique_id',f'gsm8k_test_{i}'),
            problem=item['problem'] if args.dataset=='math500' else item['question'],
            answer=item['answer'] if args.dataset=='math500' else item['answer'].split('####')[-1].strip().replace(',','')))
    checkpoint=(ROOT/'work/replication-hf/hub/models--Qwen--Qwen3.5-0.8B/snapshots'/REVISION if args.arm=='base'
        else ROOT/'work/original-replication/rebuilt-checkpoint')
    args.out.mkdir(parents=True,exist_ok=False)
    tokenizer=AutoTokenizer.from_pretrained(checkpoint)
    prompts=[tokenizer.apply_chat_template([dict(role='user',content=grader['build_prompt'](row['problem']))],
        tokenize=False,add_generation_prompt=True,enable_thinking=True) for row in rows]
    samples=4 if args.dataset=='math500' else 2
    sampling=dict(n=samples,temperature=0.6,top_p=0.95,top_k=20,presence_penalty=1.5,max_tokens=32768,seed=0)
    metadata=dict(arm=args.arm,dataset=repo,dataset_revision=revision,problems=len(rows),sampling=sampling,
        base_revision=REVISION,smoke_subset=args.limit is not None,
        prompt_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        versions={name:importlib.metadata.version(name) for name in ['vllm','transformers','math-verify']})
    (args.out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    llm=LLM(model=str(checkpoint),dtype='bfloat16',max_model_len=34816,
        limit_mm_per_prompt={'image':0,'video':0},gpu_memory_utilization=0.9)
    generations=llm.generate(prompts,SamplingParams(**sampling))
    records=[]
    for row,result in zip(rows,generations):
        for i,sample in enumerate(result.outputs):
            if sample.finish_reason not in ('stop','length'):raise RuntimeError('Incomplete generation')
            pred,_=grader['extract'](sample.text)
            record=dict(id=row['id'],sample=i,predicted=pred,gold=row['answer'],
                correct=grader['is_correct'](pred,row['answer']),tokens=len(sample.token_ids),
                finish_reason=sample.finish_reason,response=sample.text)
            records.append(record)
            with (args.out/'traces.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    summary=dict(problems=len(rows),samples_per_problem=samples,generations=len(records),
        accuracy=sum(r['correct'] for r in records)/len(records),
        cap_share=sum(r['finish_reason']=='length' for r in records)/len(records),
        mean_tokens=sum(r['tokens'] for r in records)/len(records))
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
