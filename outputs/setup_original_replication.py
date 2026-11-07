"""Fetch pinned original artifacts without downloading the entire logs repository."""
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parent.parent
COMMIT='4d09ba6d6a7e891dd8063974dfe81b3d78e3494f'
REVISION='2fc06364715b967f1860aea9cf38778875588b17'
PATHS=['LICENSE','exp8_math/README.md','exp8_math/code/apply_edit.py','exp8_math/code/st_numpy.py',
    'exp8_math/code/mathqa.py','exp8_math/code/evaluate.py','exp8_math/code/profiles.py',
    'exp8_math/runs/p50c/edit/manifest.json','exp8_math/runs/p50c/edit/edit.npz',
    'exp8_math/runs/p50c/turns/t001/prompt.txt','exp8_math/runs/p50c/final_answer.md',
    'exp8_math/practice/gsm8k_train.jsonl','exp8_math/practice/math_train.jsonl',
    'exp8_math/practice/stats.json','exp8_math/base_model/Qwen3.5-0.8B-text/chat_template.jinja',
    'harness/codex_config.toml']


def main():
    source=ROOT/'work/original-replication'
    manifest=[]
    for name in PATHS:
        target=source/name;target.parent.mkdir(parents=True,exist_ok=True)
        url=f'https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/{COMMIT}/{name}'
        if not target.exists():
            with urlopen(url,timeout=60) as response:target.write_bytes(response.read())
        manifest.append(dict(path=name,url=url,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    os.environ.setdefault('HF_HOME',str(ROOT/'work/replication-hf'))
    from huggingface_hub import snapshot_download
    snapshot_download('Qwen/Qwen3.5-0.8B',revision=REVISION,
        allow_patterns=['*.safetensors','*.json','*.jinja','*.txt','*.model'])
    (ROOT/'outputs/original-source-manifest.json').write_text(json.dumps(dict(
        authors_repository='https://github.com/RikiyaT/lm_understand-logs',commit=COMMIT,
        base_revision=REVISION,files=manifest),indent=2))
    print('Original artifacts and pinned model ready. Attribution/license retained in work/original-replication/LICENSE.')


if __name__=='__main__':main()
