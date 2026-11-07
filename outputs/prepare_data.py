"""Download only training splits and record their identity."""
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT/'work/data'
SOURCES = {
    'gsm8k-train.jsonl': 'https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl',
    'math-algebra-train-preview.json': 'https://datasets-server.huggingface.co/rows?dataset=EleutherAI/hendrycks_math&config=algebra&split=train&offset=0&length=30',
}


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, url in SOURCES.items():
        path = DATA/name
        if not path.exists():
            with urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
        manifest.append(dict(file=name,url=url,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    rows = json.loads((DATA/'math-algebra-train-preview.json').read_text())['rows']
    examples = []
    for item in rows:
        row = item['row']
        answers = re.findall(r'\\boxed\{(-?\d+)\}', row['solution'])
        if answers and '[asy]' not in row['problem'] and row['level'] in ('Level 4','Level 5'):
            examples.append(dict(id=f'math-algebra-train-{item["row_idx"]:04}',
                question=row['problem'], answer=int(answers[-1]), level=row['level']))
    (DATA/'math-practice-integers.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in examples))
    manifest.append(dict(file='math-practice-integers.jsonl',count=len(examples),
        selection='First 30 algebra training rows; Level 4/5; plain boxed integer; no Asymptote diagrams. Biased diagnostic subset, not MATH benchmark.'))
    (ROOT/'outputs/data-manifest.json').write_text(json.dumps(manifest,indent=2))
    print(f'Training data prepared; {len(examples)} selected MATH questions. Test sets untouched.')


if __name__ == '__main__':
    main()
