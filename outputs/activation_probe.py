"""Observe MLP activity while replaying existing practice traces; no training.

Replay windows compare different token/context distributions. Associations here
do not identify causal error features. No validation/test trace is used.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from phase1 import ROOT


def main():
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    path=ROOT/'work/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca'
    model,tokenizer=load(str(path))
    out=ROOT/'outputs'/('activation-probe-'+time.strftime('%Y%m%d-%H%M%S'));out.mkdir()
    sources=[('failed_thinking',ROOT/'outputs/mlx-20261107-160620/traces.jsonl',True),
             ('successful_nonthinking',ROOT/'outputs/mlx-20261107-164317/traces.jsonl',False)]
    records={};arrays={};source_metadata=[]
    layer_index={id(layer.mlp):i for i,layer in enumerate(model.layers)}
    cls=type(model.layers[0].mlp);original_call=cls.__call__
    state={}

    def observe(self,x):
        activation=nn.silu(self.gate_proj(x))*self.up_proj(x)
        result=self.down_proj(activation)
        values=np.array(activation.astype(mx.float32))[0]
        positions=np.arange(state['cursor'],state['cursor']+len(values))-state['prompt_tokens']
        layer=layer_index[id(self)]
        for window,(start,end) in state['windows'].items():
            selected=values[(positions>=start)&(positions<end)]
            if not len(selected):continue
            key=(state['label'],window,layer)
            if key not in records:
                records[key]=dict(count=0,sum_abs=np.zeros(values.shape[-1],dtype=np.float64),sum_sq=np.zeros(values.shape[-1],dtype=np.float64))
            record=records[key]
            record['count']+=len(selected)
            record['sum_abs']+=np.abs(selected).sum(axis=0,dtype=np.float64)
            record['sum_sq']+=(selected.astype(np.float64)**2).sum(axis=0)
        return result

    cls.__call__=observe
    try:
        for label,source,thinking in sources:
            trace=next(json.loads(s) for s in source.read_text().splitlines()
                if json.loads(s)['id']=='gsm8k-train-0011')
            prompt=tokenizer.apply_chat_template([dict(role='user',content=trace['question']+
                '\nEnd your answer with FINAL: followed by the integer answer.')],
                tokenize=False,add_generation_prompt=True,enable_thinking=thinking)
            prompt_ids=tokenizer.encode(prompt,add_special_tokens=False)
            response_ids=tokenizer.encode(trace['response'],add_special_tokens=False)[:2048]
            ids=prompt_ids+response_ids
            state.update(label=label,prompt_tokens=len(prompt_ids),
                windows={'early':(0,256),'late':(1536,2048)} if thinking else {'answer':(0,len(response_ids))})
            cache=make_prompt_cache(model)
            for cursor in range(0,len(ids),128):
                state['cursor']=cursor
                result=model.model(mx.array([ids[cursor:cursor+128]]),cache=cache)
                mx.eval(result)
                print(f'{label}: replayed {min(cursor+128,len(ids))}/{len(ids)} tokens',flush=True)
            source_metadata.append(dict(label=label,source=str(source.relative_to(ROOT)),
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),response_tokens=len(response_ids),
                thinking=thinking,original_correct=trace['correct']))
    finally:
        cls.__call__=original_call
    ranking=[]
    for i,layer in enumerate(model.layers):
        norm=np.linalg.norm(np.array(layer.mlp.down_proj.weight.astype(mx.float32)),axis=0)
        measures={}
        for label,window in [('failed_thinking','early'),('failed_thinking','late'),('successful_nonthinking','answer')]:
            record=records[(label,window,i)]
            mean=record['sum_abs']/record['count']
            measures[label+'_'+window]=mean*norm
            arrays[f'layer_{i}_{label}_{window}_mean_abs']=mean.astype(np.float32)
            arrays[f'layer_{i}_{label}_{window}_rms']=np.sqrt(record['sum_sq']/record['count']).astype(np.float32)
        early=measures['failed_thinking_early'];late=measures['failed_thinking_late']
        success=measures['successful_nonthinking_answer']
        # A screening score, not causal attribution. Contribution norms ignore cancellation.
        differential=(late-early)/(late+early+1e-6)*late
        for neuron in np.argsort(differential)[-16:]:
            ranking.append(dict(layer=i,neuron=int(neuron),screening_score=float(differential[neuron]),
                failed_early=float(early[neuron]),failed_late=float(late[neuron]),
                successful_nonthinking=float(success[neuron])))
    ranking.sort(key=lambda x:x['screening_score'],reverse=True)
    summary=dict(sources=source_metadata,top_candidates=ranking[:64],
        measurement='Mean absolute SiLU(gate)*up neuron activation times norm of its down-projection column.',
        limitations=['Teacher-forced replay of existing generated text, not fresh generation.',
            'Text is retokenized; token boundaries may differ from the original sampling run.',
            'Early and late windows differ in context and token content; causality is not established.',
            'Successful reference also changes thinking mode and token content.',
            'Single question and seed; no generalization claim. Contribution norms ignore vector cancellation.'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    np.savez_compressed(out/'activations.npz',**arrays)
    print(f'Activation evidence: {out}',flush=True)


if __name__=='__main__':main()
