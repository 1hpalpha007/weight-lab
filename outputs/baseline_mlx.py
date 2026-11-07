"""Unquantized Apple-native baseline. Uses practice data only."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

from phase1 import ROOT, cases, repeated, score


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['pilot', 'gsm8k', 'math'], default='gsm8k')
    p.add_argument('--limit', type=int, default=12)
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--edit', choices=['none', 'projection', 'random'], default='none')
    p.add_argument('--strength', type=float, default=1.0)
    p.add_argument('--max-tokens', type=int, default=2048)
    p.add_argument('--mode', choices=['thinking', 'nonthinking'], default='thinking')
    args = p.parse_args()
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    revision = 'c1899de289a04d12100db370d81485cdf75e47ca'
    model_path = ROOT/'work/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots'/revision
    model, tokenizer = load(str(model_path))
    thinking = args.mode == 'thinking'
    if args.dataset == 'pilot':
        examples = cases('practice')
        data_digest = None
    elif args.dataset == 'math':
        data_path = ROOT/'work/data/math-practice-integers.jsonl'
        data_digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
        examples = [json.loads(s) for s in data_path.read_text().splitlines()]
    else:
        data_path = ROOT/'work/data/gsm8k-train.jsonl'
        data_digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
        examples = []
        for i, line in enumerate(data_path.read_text().splitlines()):
            item = json.loads(line)
            examples.append(dict(id=f'gsm8k-train-{i:04}', question=item['question'],
                answer=int(item['answer'].split('####')[-1].strip().replace(',', ''))))
    out = ROOT/'outputs'/('mlx-'+time.strftime('%Y%m%d-%H%M%S'))
    out.mkdir()
    from weight_edit import apply_edit
    edit_metadata = apply_edit(model, tokenizer, args.edit, out, args.strength)
    metadata = dict(args=vars(args), revision=revision, backend='mlx',
        mlx=importlib.metadata.version('mlx'), mlx_lm=importlib.metadata.version('mlx-lm'),
        data_sha256=data_digest, quantized=False, seed=args.seed, edit=edit_metadata,
        caveats='Training split only. One seed. Different runtime from PyTorch; rerun baseline and edits in this same runtime. A token cap is not evidence of a loop.')
    (out/'metadata.json').write_text(json.dumps(metadata, indent=2))
    rows = []
    print('Loaded original unquantized checkpoint on MLX', flush=True)
    selected = examples[args.offset:args.offset+args.limit]
    for case in selected:
        mx.random.seed(args.seed)
        prompt = tokenizer.apply_chat_template([dict(role='user', content=case['question']+
            '\nEnd your answer with FINAL: followed by the integer answer.')],
            tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        started = time.perf_counter()
        chunks, ids, last = [], [], None
        for result in stream_generate(model, tokenizer, prompt, max_tokens=args.max_tokens,
            sampler=make_sampler(temp=0.6 if thinking else 0.7, top_p=0.95 if thinking else 0.8, top_k=20)):
            chunks.append(result.text)
            ids.append(result.token)
            last = result
        text = ''.join(chunks)
        # MLX detokenization may hide the opening think marker but retains its close.
        predicted, correct = score(text, case['answer'], thinking=thinking)
        row = dict(**case, thinking=thinking, predicted=predicted, correct=correct,
            response=text, output_tokens=last.generation_tokens,
            hit_token_limit=last.finish_reason == 'length', repeated=repeated(ids),
            seconds=time.perf_counter()-started, tokens_per_second=last.generation_tps)
        rows.append(row)
        with (out/'traces.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        summary = dict(completed=len(rows), requested=len(selected),
            accuracy=sum(r['correct'] for r in rows)/len(rows),
            token_limit_rate=sum(r['hit_token_limit'] for r in rows)/len(rows),
            repetition_rate=sum(r['repeated'] for r in rows)/len(rows),
            mean_tokens=sum(r['output_tokens'] for r in rows)/len(rows))
        (out/'summary.json').write_text(json.dumps(summary, indent=2))
        print(f"{case['id']}: correct={correct}, tokens={last.generation_tokens}, tps={last.generation_tps:.1f}, finish={last.finish_reason}",flush=True)
    print(f'Results: {out}',flush=True)


if __name__ == '__main__':
    main()
