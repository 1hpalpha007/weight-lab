"""Local weight-space comparison UI. One persistent, hash-verified MLX worker."""
from __future__ import annotations
import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import sys
import threading
import time
import uuid

APP=Path(__file__).resolve().parent
ROOT=APP.parents[1]
sys.path.insert(0,str(ROOT/'outputs'))


class Demo:
    def __init__(self,load_model=True,result_root=None):
        self.lock=threading.RLock();self.condition=threading.Condition(self.lock)
        self.jobs={};self.queue=queue.Queue();self.ready=False;self.error=None;self.active=None
        self.proof=[]
        self.result_root=result_root or ROOT/'outputs'
        self.result_root.mkdir(parents=True,exist_ok=True)
        if load_model:threading.Thread(target=self.worker,daemon=True).start()

    def emit(self,job,kind,**payload):
        with self.condition:
            event=dict(type=kind,**payload)
            job['events'].append(event)
            self.condition.notify_all()

    def status(self):
        with self.lock:
            return dict(ready=self.ready,error=self.error,active_job=self.active,
                model='Qwen3.5-0.8B',backend='MLX · local Mac',verified_tensors=len(self.proof),
                changed_weights=sum(x['changed'] for x in self.proof))

    def create(self,body):
        problem=str(body.get('problem','')).strip()
        gold=str(body.get('answer','')).strip()
        if not problem or len(problem)>3000:raise ValueError('Enter a problem of 1–3,000 characters.')
        if len(gold)>200:raise ValueError('Reference answer must be at most 200 characters.')
        budget=int(body.get('max_tokens',4096))
        if not 8<=budget<=32768:raise ValueError('Token budget must be between 8 and 32,768.')
        with self.lock:
            if not self.ready:raise RuntimeError(self.error or 'The model is still loading.')
            if self.active:raise RuntimeError('A comparison is already running. Stop it before starting another.')
            job=dict(id=uuid.uuid4().hex,problem=problem,answer=gold,max_tokens=budget,
                events=[],cancel=threading.Event(),status='queued',created=time.time())
            self.jobs[job['id']]=job;self.active=job['id']
            # Keep bounded in-memory history; full results are written to disk.
            completed=[k for k,v in self.jobs.items() if v['status'] in ('complete','cancelled','error')]
            for key in completed[:-9]:del self.jobs[key]
            self.queue.put(job)
            return job['id']

    def cancel(self,job_id):
        with self.lock:
            job=self.jobs.get(job_id)
            if job:job['cancel'].set()
            return bool(job)

    def worker(self):
        try:
            import hashlib
            import numpy as np
            import mlx.core as mx
            from mlx_lm import load,stream_generate
            from mlx_lm.sample_utils import apply_top_k,apply_top_p,make_presence_penalty
            from reproduce_original import SOURCE,REVISION,original_grader
            sys.path.insert(0,str(SOURCE/'exp8_math/code'))
            import st_numpy as S
            from apply_edit import rebuild
            checkpoint=ROOT/'work/replication-hf/hub/models--Qwen--Qwen3.5-0.8B/snapshots'/REVISION
            model,tokenizer=load(str(checkpoint))
            manifest=json.loads((SOURCE/'exp8_math/runs/p50c/edit/manifest.json').read_text())
            diff=np.load(SOURCE/'exp8_math/runs/p50c/edit/edit.npz')
            originals={};edited={}
            for i,t in enumerate(manifest['tensors']):
                layer=int(t['name'].split('.layers.')[1].split('.')[0])
                w=model.model.layers[layer].mlp.down_proj.weight
                originals[layer]=w
                bits=S.bf16_bits(np.array(w.astype(mx.float32)))
                if hashlib.sha256(bits.tobytes()).hexdigest()!=t['base_sha256']:
                    raise RuntimeError(f'Base weight verification failed in layer {layer}.')
                new=rebuild(bits,t,diff,i)
                value=mx.array(S.bf16_to_f32(new)).astype(w.dtype)
                actual=S.bf16_bits(np.array(value.astype(mx.float32)))
                if hashlib.sha256(actual.tobytes()).hexdigest()!=t['edited_sha256']:
                    raise RuntimeError(f'Edited weight verification failed in layer {layer}.')
                edited[layer]=value
                self.proof.append(dict(layer=layer,changed=int(np.count_nonzero(actual!=bits)),sha256=t['edited_sha256']))
            grader=original_grader()
            with self.lock:self.ready=True
            print('Local model ready: both published tensor hashes verified.',flush=True)
        except Exception as error:
            with self.lock:self.error=f'{type(error).__name__}: {error}'
            return

        while True:
            job=self.queue.get()
            results=[]
            save_dir=self.result_root/('web-demo-'+job['id'][:10]);save_dir.mkdir(exist_ok=True)
            metadata=dict(problem=job['problem'],reference=job['answer'] or None,max_tokens=job['max_tokens'],
                seed=0,thinking=True,temperature=0.6,top_p=0.95,top_k=20,presence_penalty=1.5,
                base_revision=REVISION,patch='Released p50c edit, not discovered by this app',weight_proof=self.proof,
                runtime='MLX on Mac; not the original CUDA/vLLM runtime')
            (save_dir/'metadata.json').write_text(json.dumps(metadata,indent=2))
            job['status']='running';self.emit(job,'started',max_tokens=job['max_tokens'])
            try:
                for arm,weights in [('edited',edited),('base',originals)]:
                    if job['cancel'].is_set():break
                    for layer,w in weights.items():model.model.layers[layer].mlp.down_proj.weight=w
                    mx.eval(model.parameters());mx.clear_cache();mx.random.seed(0)
                    prompt=tokenizer.apply_chat_template([dict(role='user',content=grader['build_prompt'](job['problem']))],
                        tokenize=False,add_generation_prompt=True,enable_thinking=True)
                    ids=tokenizer.encode(prompt,add_special_tokens=False)
                    penalty=make_presence_penalty(1.5,32768)
                    def presence(tokens,logits):return penalty(tokens[len(ids):],logits)
                    def sampler(logprobs):
                        scaled=logprobs.astype(mx.float32)/0.6
                        scaled-=mx.logsumexp(scaled,axis=-1,keepdims=True)
                        return mx.random.categorical(apply_top_p(apply_top_k(scaled,20),0.95))
                    text='';started=time.perf_counter();last=None
                    self.emit(job,'arm_start',arm=arm)
                    generator=stream_generate(model,tokenizer,ids,max_tokens=job['max_tokens'],sampler=sampler,logits_processors=[presence])
                    try:
                        for response in generator:
                            last=response;text+=response.text
                            self.emit(job,'token',arm=arm,text=response.text,tokens=response.generation_tokens,
                                seconds=time.perf_counter()-started)
                            if job['cancel'].is_set():break
                    finally:generator.close()
                    cancelled=job['cancel'].is_set()
                    pred=grader['extract'](text)[0] if not cancelled else None
                    correct=grader['is_correct'](pred,job['answer']) if job['answer'] and not cancelled else None
                    result=dict(arm=arm,predicted=pred,correct=correct,response=text,
                        output_tokens=last.generation_tokens if last else 0,seconds=time.perf_counter()-started,
                        finish_reason='cancelled' if cancelled else last.finish_reason if last else 'error')
                    results.append(result)
                    (save_dir/'results.json').write_text(json.dumps(results,indent=2))
                    self.emit(job,'arm_done',**result)
                with self.condition:
                    job['status']='cancelled' if job['cancel'].is_set() else 'complete'
                    self.active=None
                    self.emit(job,'done',status=job['status'],results=results,save_path=str(save_dir.relative_to(ROOT)))
            except Exception as error:
                with self.condition:
                    job['status']='error';self.active=None
                    self.emit(job,'error',message=f'{type(error).__name__}: {error}')
            finally:
                with self.lock:
                    if self.active==job['id']:self.active=None
                mx.clear_cache();self.queue.task_done()


def recorded_runs():
    entries=[]
    for name,label in [('original-replication-20261107-185026','Linear equation'),('original-replication-20261107-181523','Clips sold')]:
        folder=ROOT/'outputs'/name
        if not (folder/'traces.jsonl').exists():continue
        with (folder/'traces.jsonl').open() as f:rows=[json.loads(line) for line in f]
        entries.append(dict(id=name,label=label,problem=rows[0]['problem'],answer=rows[0]['gold'],
            max_tokens=json.loads((folder/'metadata.json').read_text())['settings']['max_tokens'],results=rows,
            source='recorded',recorded=True))
    return entries


class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*args):pass
    def send_json(self,data,status=200):
        content=json.dumps(data).encode()
        self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(content)))
        self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(content)
    def do_GET(self):
        from urllib.parse import urlparse,parse_qs
        parsed=urlparse(self.path)
        if parsed.path=='/api/status':return self.send_json(self.server.demo.status())
        if parsed.path=='/api/recorded':return self.send_json(recorded_runs())
        if parsed.path.startswith('/api/jobs/') and parsed.path.endswith('/events'):
            job_id=parsed.path.split('/')[3]
            with self.server.demo.lock:job=self.server.demo.jobs.get(job_id)
            if not job:return self.send_json({'error':'Run not found.'},404)
            cursor=int(self.headers.get('Last-Event-ID') or parse_qs(parsed.query).get('after',['0'])[0])
            self.send_response(200);self.send_header('Content-Type','text/event-stream')
            self.send_header('Cache-Control','no-cache');self.send_header('Connection','close');self.end_headers()
            try:
                while True:
                    with self.server.demo.condition:
                        events=job['events'][cursor:]
                        if not events and job['status'] in ('complete','cancelled','error'):break
                        if not events:self.server.demo.condition.wait(10)
                    for event in events:
                        cursor+=1
                        self.wfile.write(f'id: {cursor}\ndata: {json.dumps(event)}\n\n'.encode());self.wfile.flush()
                    if not events:self.wfile.write(b': keepalive\n\n');self.wfile.flush()
            except (BrokenPipeError,ConnectionResetError):pass
            return
        paths={'/':'index.html','/app.js':'app.js','/style.css':'style.css'}
        if parsed.path not in paths:return self.send_json({'error':'Not found.'},404)
        file=APP/paths[parsed.path]
        content=file.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type',{'html':'text/html; charset=utf-8','js':'text/javascript','css':'text/css'}[file.suffix[1:]])
        self.send_header('Content-Length',str(len(content)));self.send_header('Cache-Control','no-store')
        self.end_headers();self.wfile.write(content)
    def do_POST(self):
        try:
            origin=self.headers.get('Origin')
            if origin and origin!=f'http://{self.headers.get("Host")}':return self.send_json({'error':'Local origin required.'},403)
            if not self.headers.get('Content-Type','').startswith('application/json'):
                return self.send_json({'error':'JSON required.'},415)
            length=int(self.headers.get('Content-Length','0'))
            if length>10000:return self.send_json({'error':'Request too large.'},413)
            body=json.loads(self.rfile.read(length) or '{}')
            if self.path=='/api/jobs':return self.send_json({'id':self.server.demo.create(body)},201)
            if self.path.startswith('/api/jobs/') and self.path.endswith('/cancel'):
                return self.send_json({'cancelled':self.server.demo.cancel(self.path.split('/')[3])})
            return self.send_json({'error':'Not found.'},404)
        except ValueError as error:return self.send_json({'error':str(error)},400)
        except RuntimeError as error:return self.send_json({'error':str(error)},409)


def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8765);args=p.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    server.daemon_threads=True;server.demo=Demo()
    print(f'Local demo: http://127.0.0.1:{args.port} (model warming up)',flush=True)
    server.serve_forever()


if __name__=='__main__':main()
