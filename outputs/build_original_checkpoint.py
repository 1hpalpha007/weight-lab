"""Build a portable HF checkpoint with the authors' exact edit; bounded RAM use."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from reproduce_original import ROOT,SOURCE,REVISION


def main():
    sys.path.insert(0,str(SOURCE/'exp8_math/code'))
    import st_numpy as S
    from apply_edit import rebuild
    base=ROOT/'work/replication-hf/hub/models--Qwen--Qwen3.5-0.8B/snapshots'/REVISION
    output=ROOT/'work/original-replication/rebuilt-checkpoint'
    output.mkdir(parents=True,exist_ok=True)
    for path in base.iterdir():
        if path.is_file() and path.suffix in ('.json','.jinja','.txt','.model'):
            shutil.copy2(path,output/path.name)
    manifest=json.loads((SOURCE/'exp8_math/runs/p50c/edit/manifest.json').read_text())
    edits=np.load(SOURCE/'exp8_math/runs/p50c/edit/edit.npz')
    verification=[]
    for shard in base.glob('*.safetensors'):
        target=output/shard.name
        if target.exists():raise FileExistsError(f'Refusing to overwrite existing checkpoint: {target}')
        shutil.copyfile(shard,target)
        header,offset=S.read_header(shard)
        names=[t['name'] for t in manifest['tensors'] if t['name'] in header]
        tensors=S.load(shard,names)
        for index,tensor in enumerate(manifest['tensors']):
            name=tensor['name']
            if name not in tensors:continue
            dtype,bits=tensors[name]
            assert dtype=='BF16'
            assert hashlib.sha256(bits.tobytes()).hexdigest()==tensor['base_sha256']
            edited=rebuild(bits,tensor,edits,index)
            assert hashlib.sha256(edited.tobytes()).hexdigest()==tensor['edited_sha256']
            view=np.memmap(target,mode='r+',dtype=np.uint16,offset=offset+header[name]['data_offsets'][0],shape=bits.shape)
            view[:]=edited;view.flush()
            assert hashlib.sha256(view.tobytes()).hexdigest()==tensor['edited_sha256']
            del view
            verification.append(dict(name=name,edited_sha256=tensor['edited_sha256'],verified=True))
    if len(verification)!=2:raise RuntimeError('Did not rebuild exactly two edited tensors')
    (ROOT/'outputs/original-checkpoint-verification.json').write_text(json.dumps(dict(
        checkpoint=str(output.relative_to(ROOT)),base_revision=REVISION,tensors=verification),indent=2))
    print(f'Hash-verified checkpoint ready: {output}')


if __name__=='__main__':main()
