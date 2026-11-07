"""Bounded LLM-driven search. Codex reads code; a separate process grades edits.

LLM-generated Python is trusted experimental code, not a security sandbox.
No scheduled background automation is installed. Each invocation is bounded.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from phase1 import ROOT


SCHEMA = {'type':'object','additionalProperties':False,
    'properties':{'hypothesis':{'type':'string'},'code_refs':{'type':'array','items':{'type':'string'},'minItems':1},
        'evidence':{'type':'string'},'expected_effect':{'type':'string'},'patch_code':{'type':'string'}},
    'required':['hypothesis','code_refs','evidence','expected_effect','patch_code']}


def checked_code(code):
    tree=ast.parse(code)
    if not tree.body or any(not isinstance(x,ast.FunctionDef) for x in tree.body):
        raise ValueError('Only function definitions allowed at module scope')
    if not any(x.name=='propose' for x in tree.body):
        raise ValueError('Missing propose(weights) function')
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal)):
            raise ValueError('Imports and global state are not part of the patch contract')
        if isinstance(node,ast.Name) and node.id in {'open','exec','eval','compile','__import__','globals','locals','getattr','setattr'}:
            raise ValueError('Patch must perform array arithmetic only')
        if isinstance(node,ast.Attribute) and (node.attr.startswith('__') or node.attr in {'load','save','savez','savez_compressed','loadtxt','savetxt','fromfile','tofile','memmap'}):
            raise ValueError('Patch cannot read/write files')
    return code


def resolve_references(context,references):
    resolved=[]
    for reference in references:
        path=(context/reference.split()[0].split(':')[0]).resolve()
        if not path.is_relative_to(context.resolve()) or not path.is_file():
            raise ValueError(f'Unresolvable code reference: {reference}')
        resolved.append(path)
    return resolved


def evaluate(out,patches,args,offset=0,limit=None,matched_random=False,must_beat=None):
    command=[sys.executable,str(ROOT/'outputs/evaluate_candidate.py'),'--out',str(out),
        '--offset',str(offset),'--limit',str(limit or args.limit),'--seed',str(args.seed),
        '--max-tokens',str(args.max_tokens)]
    if out.exists():command.append('--resume')
    for patch in patches:command.extend(['--patch',str(patch)])
    if matched_random:command.append('--matched-random')
    if must_beat is not None:command.extend(['--must-beat',str(must_beat)])
    with out.with_suffix('.log').open('a') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=args.eval_timeout)
    summary=json.loads((out/'summary.json').read_text())
    if summary['completed']!=summary['requested'] and not summary.get('early_rejected'):
        raise ValueError('Incomplete evaluation cannot be promoted')
    return summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--iterations',type=int,default=3)
    p.add_argument('--resume',type=Path,help='Resume an unvalidated search directory; iterations is total rounds')
    p.add_argument('--activation-evidence',type=Path,help='Directory with activation-probe summary.json and activations.npz')
    p.add_argument('--limit',type=int,default=12)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-tokens',type=int,default=2048)
    p.add_argument('--editor-timeout',type=int,default=600)
    p.add_argument('--eval-timeout',type=int,default=1800)
    p.add_argument('--validation-limit',type=int,default=12)
    p.add_argument('--editor-model',help='Optional explicit model; otherwise uses the configured Codex model')
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    if not 1<=args.iterations<=20 or not 1<=args.limit<=50 or not 1<=args.validation_limit<=50:
        p.error('Use 1..20 rounds and 1..50 discovery/validation questions')
    run=args.resume.resolve() if args.resume else ROOT/'outputs'/('agent-search-'+time.strftime('%Y%m%d-%H%M%S'))
    if args.resume:
        previous_manifest=json.loads((run/'manifest.json').read_text())
        for key in ('limit','seed','max_tokens','validation_limit'):
            if previous_manifest['settings'][key]!=getattr(args,key):
                p.error(f'Resuming requires the same {key}')
        if (run/'report.json').exists() and 'validation_original' in json.loads((run/'report.json').read_text()):
            p.error('Search already used its validation block; start a fresh experiment with fresh validation data')
    context=run/'context';(context/'model_code').mkdir(parents=True,exist_ok=True)
    source=Path(sys.executable).resolve().parents[1]/'lib/python3.11/site-packages/mlx_lm/models/qwen3.py'
    if not source.exists():
        import importlib.util
        source=Path(importlib.util.find_spec('mlx_lm.models.qwen3').origin)
    shutil.copy2(source,context/'model_code/qwen3.py')
    for name in ['weight_edit.py','phase1-findings.md']:
        shutil.copy2(ROOT/'outputs'/name,context/name)
    if args.activation_evidence:
        target=context/'activation-evidence';target.mkdir(exist_ok=True)
        for name in ('summary.json','activations.npz'):
            shutil.copy2(args.activation_evidence/name,target/name)
    (run/'schema.json').write_text(json.dumps(SCHEMA,indent=2))
    data=ROOT/'work/data/gsm8k-train.jsonl'
    # Only discovery examples go into the editor's context. Never copy validation traces there.
    practice=[json.loads(s) for s in data.read_text().splitlines()[:args.limit]]
    (context/'practice.json').write_text(json.dumps(practice,indent=2))
    manifest=dict(settings=vars(args),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),validation_offset=100,
        validation_policy='One final check after discovery search; feedback is not returned to the editor. Small-sample evidence only.')
    (run/'manifest.json').write_text(json.dumps(manifest,indent=2,default=str))
    print(f'Run: {run}',flush=True)
    if args.prepare_only:return
    probe_command=[sys.executable,str(ROOT/'outputs/evaluate_candidate.py'),'--out',str(context/'weight-probe'),'--describe-only']
    if not (context/'weight-probe').exists():
        with (run/'weight-probe.log').open('w') as log:
            subprocess.run(probe_command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
    # Reuse the exact completed original-model run only when settings match.
    cached=ROOT/'outputs/mlx-20261107-160153'
    if args.limit==12 and args.seed==42 and args.max_tokens==2048 and cached.exists():
        if not (run/'baseline').exists():shutil.copytree(cached,run/'baseline')
        traces=[json.loads(s) for s in (cached/'traces.jsonl').read_text().splitlines()]
        baseline=dict(completed=12,requested=12,correct=sum(r['correct'] for r in traces),
            accuracy=sum(r['correct'] for r in traces)/12,mean_tokens=sum(r['output_tokens'] for r in traces)/12)
    else:baseline=evaluate(run/'baseline',[],args)
    shutil.copy2(run/'baseline/traces.jsonl',context/'baseline-traces.jsonl')
    ledger=json.loads((run/'ledger.json').read_text()) if args.resume and (run/'ledger.json').exists() else []
    if ledger and ledger[-1].get('error','').startswith('Unresolvable code reference:'):
        with (run/'repairs.jsonl').open('a') as f:f.write(json.dumps(dict(retry=ledger[-1],reason='Reference parser now accepts descriptive suffixes'))+'\n')
        ledger.pop()
    best=baseline;chain=[]
    for entry in ledger:
        if entry.get('promoted_for_discovery'):
            chain.append(run/f"round-{entry['round']:02}"/'candidate.py');best=entry['result']
    for iteration in range(len(ledger)+1,args.iterations+1):
        (context/'feedback.json').write_text(json.dumps(dict(baseline=baseline,best=best,history=ledger),indent=2))
        iteration_path=run/f'round-{iteration:02}';iteration_path.mkdir(exist_ok=True)
        prompt=f'''You are the general-purpose LLM editor in a weight-space programming experiment.
Inspect the actual model code in model_code/qwen3.py with tools before proposing a patch.
Read baseline-traces.jsonl, feedback.json, practice.json, and phase1-findings.md.
Inspect weight-probe/weights.json and sampled-weights.npz with Python/NumPy as needed.
These contain actual weight statistics and paired gate/up/down weights for 64 sampled
neurons per layer. They are original-checkpoint observations, not a discovered circuit.
Python with NumPy is available at {sys.executable}. Do not run forward passes yourself.
If activation-evidence exists, inspect its summary and arrays. They measure real
MLP activity while replaying a failed trace and a successful reference. Prioritize
testable behavioral evidence over raw weight cosine. Respect the listed confounds:
teacher forcing, different token content, and thinking-mode differences mean these
associations are not causal features. Explain how a proposed intervention tests them.
Previous reflection-token projection and matched random edits damaged performance. Do not blindly repeat them.
Goal: increase correct final answers on the discovery questions with unchanged prompts, sampling and token budget.
Only propose changes to internal weight tensors; no gradients, optimizer, training loop, architecture or inference changes.
Return structured JSON with a falsifiable hypothesis, exact source-code references, evidence and executable patch_code.
Patch contract: define propose(weights), where weights maps actual MLX internal parameter names
to READ-ONLY float32 NumPy arrays. np is prebound. Return a dict of changed tensor names to complete
replacement arrays of identical shape. Copy arrays before changing them. Only function definitions
at module scope; no imports, file I/O, shell, network, model calls or global mutation.
Parameter keys follow model.layers.N.mlp.down_proj.weight, model.layers.N.mlp.gate_proj.weight,
model.layers.N.mlp.up_proj.weight, self_attn projections and layer norms from the code.
At most 596049 scalar BF16 values may change per step (0.1% of parameters). Respect shapes.
Use array arithmetic to reason about the available weights; do not fit targets or memorize answers.
If champion patches exist, propose(weights) receives the champion's current weights; its chain is in feedback.
The evaluator independently applies and grades the proposal. Do not alter the scorer, questions or harness.
Do not access validation/test questions or other personal files. Use only this supplied experiment context.
You are not asked to train or generate target answers. Return one proposal, not a claimed measured result.
Current round {iteration}/{args.iterations}. Be specific about why your code change should alter behavior.'''
        command=['codex','exec','--skip-git-repo-check','--sandbox','read-only','--ephemeral',
            '--output-schema',str(run/'schema.json'),'--output-last-message',str(iteration_path/'proposal.json'),'-']
        if args.editor_model:command[2:2]=['--model',args.editor_model]
        try:
            if not (iteration_path/'proposal.json').exists():
                with (iteration_path/'editor.log').open('w') as log:
                    subprocess.run(command,input=prompt,text=True,cwd=context,stdout=log,stderr=subprocess.STDOUT,
                        check=True,timeout=args.editor_timeout)
            proposal=json.loads((iteration_path/'proposal.json').read_text())
            shutil.copy2(iteration_path/'proposal.json',context/f'round-{iteration:02}-proposal.json')
            resolve_references(context,proposal['code_refs'])
            code=checked_code(proposal['patch_code'])
            candidate=iteration_path/'candidate.py';candidate.write_text(code)
            result=evaluate(iteration_path/'evaluation',chain+[candidate],args,must_beat=best['correct'])
            # Discovery only: ties and latency-only gains are not accuracy improvements.
            promoted=result['correct']>best['correct']
            if promoted:
                chain.append(candidate);best=result
                shutil.copy2(candidate,context/f'champion-step-{len(chain)}.py')
            entry=dict(round=iteration,hypothesis=proposal['hypothesis'],code_refs=proposal['code_refs'],
                result=result,promoted_for_discovery=promoted,champion_steps=len(chain))
            shutil.copy2(iteration_path/'evaluation/traces.jsonl',context/f'round-{iteration:02}-traces.jsonl')
        except Exception as error:
            entry=dict(round=iteration,error=str(error),promoted_for_discovery=False,champion_steps=len(chain))
        ledger.append(entry)
        (run/'ledger.json').write_text(json.dumps(ledger,indent=2))
        print(json.dumps(entry),flush=True)
    report=dict(baseline=baseline,discovery_best=best,accepted_chain=[str(x.relative_to(run)) for x in chain],
        status='no_discovery_improvement',general_accuracy_improvement_established=False)
    if chain:
        original=evaluate(run/'validation-original',[],args,offset=100,limit=args.validation_limit)
        edited=evaluate(run/'validation-edited',chain,args,offset=100,limit=args.validation_limit)
        control=evaluate(run/'validation-random',chain,args,offset=100,limit=args.validation_limit,matched_random=True)
        report.update(validation_original=original,validation_edited=edited,validation_random=control,
            status='provisional_validation_gain' if edited['correct']>max(original['correct'],control['correct']) else 'validation_did_not_beat_both_controls')
    (run/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
