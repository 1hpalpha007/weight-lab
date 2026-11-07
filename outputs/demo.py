"""Live terminal demo: unchanged checkpoint followed by an exploratory edit."""
import argparse
import json
from pathlib import Path
import time

from phase1 import ROOT, score


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--case', type=int, default=11, help='GSM8K training row, not a test question')
    p.add_argument('--max-tokens', type=int, default=2048)
    p.add_argument('--edit', choices=['projection','random'], default='projection')
    args = p.parse_args()
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    from weight_edit import apply_edit
    data = ROOT/'work/data/gsm8k-train.jsonl'
    case = json.loads(data.read_text().splitlines()[args.case])
    expected = int(case['answer'].split('####')[-1].strip().replace(',',''))
    checkpoint = ROOT/'work/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca'
    model, tokenizer = load(str(checkpoint))
    out = ROOT/'outputs'/('demo-'+time.strftime('%Y%m%d-%H%M%S'))
    out.mkdir()
    prompt = tokenizer.apply_chat_template([dict(role='user',content=case['question']+
        '\nEnd your answer with FINAL: followed by the integer answer.')],
        tokenize=False,add_generation_prompt=True,enable_thinking=True)
    print('Exploratory weight-edit demo. Improvement is not established. Training question only.',flush=True)
    print(case['question'],flush=True)
    records = []
    for kind in ('none',args.edit):
        if kind != 'none':
            patch = apply_edit(model,tokenizer,kind,out)
            print(f"\nChanged {patch['weights_changed']:,} weights in memory; original checkpoint untouched.",flush=True)
        print(f'\n--- {kind.upper()} ---',flush=True)
        mx.random.seed(42)
        text = ''
        for response in stream_generate(model,tokenizer,prompt,max_tokens=args.max_tokens,
                sampler=make_sampler(temp=0.6,top_p=0.95,top_k=20)):
            print(response.text,end='',flush=True)
            text += response.text
        predicted,correct = score(text,expected,thinking=True)
        row = dict(edit=kind,case=args.case,seed=42,max_tokens=args.max_tokens,
            expected=expected,predicted=predicted,correct=correct,
            tokens=response.generation_tokens,finish=response.finish_reason,response=text)
        records.append(row)
        (out/'comparison.json').write_text(json.dumps(records,indent=2))
        print(f'\nCorrect: {correct} | Expected: {expected} | Tokens: {response.generation_tokens} | Finish: {response.finish_reason}',flush=True)
    print(f'\nSaved: {out}',flush=True)


if __name__ == '__main__':
    main()
