"""Qwen3 baseline: no training or weight edits. Run from any directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import time

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault('HF_HOME', str(ROOT / 'work/huggingface'))


def cases(split):
    rng = random.Random(731 if split == 'practice' else 940)
    result = []
    for i in range(24):
        a, b, c = rng.randint(11, 99), rng.randint(2, 19), rng.randint(2, 15)
        kind = i % 3
        if kind == 0:
            question, answer = f'Calculate ({a} * {b}) - {c}.', a*b-c
        elif kind == 1:
            question, answer = f'A shop has {a} boxes with {b} pencils each. It sells {c} pencils. How many pencils remain?', a*b-c
        else:
            question, answer = f'Solve for x: {b}*x + {c} = {b*a+c}.', a
        result.append(dict(id=f'{split}-{i:02}', question=question, answer=answer))
    return result


def score(text, expected, thinking=False):
    # Never extract a number from unfinished thinking as a final answer.
    if thinking and '</think>' not in text:
        return None, False
    final = text.rsplit('</think>', 1)[-1] if '</think>' in text else text
    final = re.sub(r'<\|[^>]+\|>', '', final)
    # Accept explicit final-answer markers, never an arbitrary last number.
    boxed = re.findall(r'\\boxed\{\s*(-?\d+)\s*\}', final)
    normalized = final.replace('<integer>', '').replace('**', '').replace('$', '')
    matches = re.findall(r'(?im)(?:^|\n)\s*#*\s*FINAL(?:\s+ANSWER)?:\s*(-?\d+)\s*(?=\n|$)', normalized)
    values = matches or boxed
    predicted = int(values[-1]) if values else None
    return predicted, predicted == expected


def repeated(ids, width=32):
    return any(ids[i:i+width] == ids[i+width:i+2*width] == ids[i+2*width:i+3*width]
               for i in range(max(0, len(ids)-3*width+1)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--limit', type=int, default=12)
    p.add_argument('--max-new-tokens', type=int, default=512)
    p.add_argument('--split', choices=['practice', 'heldout'], default='practice')
    p.add_argument('--revision', default='main')
    p.add_argument('--device', choices=['auto', 'mps', 'cpu'], default='auto')
    p.add_argument('--modes', choices=['both', 'thinking', 'nonthinking'], default='both')
    args = p.parse_args()
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = ('mps' if torch.backends.mps.is_available() else 'cpu') if args.device == 'auto' else args.device
    print(f'Loading Qwen3-0.6B on {device}', flush=True)
    snapshot = Path(snapshot_download('Qwen/Qwen3-0.6B', revision=args.revision,
        allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja', '*.model']))
    revision = snapshot.name
    out = ROOT / 'outputs' / ('phase1-' + time.strftime('%Y%m%d-%H%M%S'))
    out.mkdir()
    inventory = []
    for file in sorted(snapshot.glob('*.safetensors')):
        digest = hashlib.sha256()
        with file.open('rb') as f:
            for chunk in iter(lambda: f.read(8*1024*1024), b''):
                digest.update(chunk)
        tensors = []
        with safe_open(str(file), framework='pt', device='cpu') as f:
            for name in f.keys():
                s = f.get_slice(name)
                tensors.append(dict(name=name, shape=s.get_shape(), dtype=s.get_dtype()))
        inventory.append(dict(file=file.name, sha256=digest.hexdigest(), tensors=tensors))
    (out/'inventory.json').write_text(json.dumps(inventory, indent=2))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
        torch_dtype=torch.float32 if device == 'cpu' else torch.bfloat16,
        attn_implementation='eager').to(device).eval()
    metadata = dict(model='Qwen/Qwen3-0.6B', revision=revision, device=device,
        dtype=str(model.dtype), python=platform.python_version(), torch=torch.__version__,
        transformers=transformers.__version__, args=vars(args), seed=42,
        parameters=sum(p.numel() for p in model.parameters()),
        limitation='Synthetic arithmetic pilot; not MATH-500 or GSM8K. One seed. Token cap can truncate valid reasoning. Repetition is a consecutive 32-token triple heuristic.')
    (out/'metadata.json').write_text(json.dumps(metadata, indent=2))
    rows = []
    modes = (True, False) if args.modes == 'both' else (args.modes == 'thinking',)
    for thinking in modes:
        for case in cases(args.split)[:args.limit]:
            torch.manual_seed(42)
            prompt = case['question'] + '\nEnd your answer with a separate line: FINAL: <integer>'
            text = tokenizer.apply_chat_template([dict(role='user', content=prompt)],
                tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
            inputs = tokenizer(text, return_tensors='pt').to(device)
            started = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                    do_sample=True, temperature=0.6 if thinking else 0.7,
                    top_p=0.95 if thinking else 0.8, top_k=20,
                    pad_token_id=tokenizer.eos_token_id)
            if device == 'mps':
                torch.mps.synchronize()
            ids = generated[0, inputs.input_ids.shape[1]:].tolist()
            response = tokenizer.decode(ids, skip_special_tokens=False)
            clean = tokenizer.decode(ids, skip_special_tokens=True)
            predicted, correct = score(clean, case['answer'], thinking=thinking)
            eos = model.generation_config.eos_token_id
            eos = [eos] if isinstance(eos, int) else (eos or [])
            row = dict(**case, thinking=thinking, predicted=predicted, correct=correct,
                output_tokens=len(ids), hit_token_limit=len(ids) == args.max_new_tokens and ids[-1] not in eos,
                repeated=repeated(ids), seconds=time.perf_counter()-started, response=response)
            rows.append(row)
            with (out/'traces.jsonl').open('a') as f:
                f.write(json.dumps(row)+'\n')
            print(f"thinking={thinking} {case['id']} correct={correct} tokens={len(ids)}", flush=True)
    summaries = []
    for mode in modes:
        subset = [r for r in rows if r['thinking'] == mode]
        summaries.append(dict(thinking=mode, n=len(subset),
            accuracy=sum(r['correct'] for r in subset)/len(subset),
            token_limit_rate=sum(r['hit_token_limit'] for r in subset)/len(subset),
            repetition_rate=sum(r['repeated'] for r in subset)/len(subset),
            format_failure_rate=sum(r['predicted'] is None for r in subset)/len(subset),
            mean_tokens=sum(r['output_tokens'] for r in subset)/len(subset)))
    (out/'summary.json').write_text(json.dumps(summaries, indent=2))
    print(json.dumps(summaries, indent=2), flush=True)
    print(f'Results: {out}', flush=True)


if __name__ == '__main__':
    main()
