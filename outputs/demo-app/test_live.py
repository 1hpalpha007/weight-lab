"""Real worker integration test: tiny generation budgets, plus cancellation."""
import argparse
import time
from server import Demo,ROOT


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:parser.error('Pass --run to load the real local model and generate tokens.')
    demo=Demo(result_root=ROOT/'work/demo-integration-results');deadline=time.monotonic()+180
    while not demo.ready:
        if demo.error:raise RuntimeError(demo.error)
        if time.monotonic()>deadline:raise TimeoutError('Model startup timed out')
        time.sleep(.2)
    assert len(demo.proof)==2
    assert sum(p['changed'] for p in demo.proof)==130188
    print('Original and edited tensor hashes verified.',flush=True)
    job_id=demo.create({'problem':'Solve for x: 3x + 7 = 22.','answer':'5','max_tokens':32})
    job=demo.jobs[job_id];deadline=time.monotonic()+180
    while job['status'] not in ('complete','cancelled','error'):
        if time.monotonic()>deadline:demo.cancel(job_id);raise TimeoutError('Short inference test timed out')
        time.sleep(.2)
    assert job['status']=='complete',job['events'][-1]
    results=[e for e in job['events'] if e['type']=='arm_done']
    assert {r['arm'] for r in results}=={'base','edited'}
    assert all(r['output_tokens']==32 and r['finish_reason']=='length' for r in results)
    print('Both arms generated 32 real tokens and reported the limit correctly.',flush=True)
    job_id=demo.create({'problem':'What is 17 times 23?','max_tokens':512})
    job=demo.jobs[job_id];deadline=time.monotonic()+120
    while not any(e['type']=='token' for e in job['events']):
        if time.monotonic()>deadline:demo.cancel(job_id);raise TimeoutError('Cancellation test timed out')
        time.sleep(.1)
    demo.cancel(job_id)
    while job['status'] not in ('cancelled','error'):
        if time.monotonic()>deadline:raise TimeoutError('Cancellation failed')
        time.sleep(.1)
    assert job['status']=='cancelled'
    assert demo.active is None
    assert all(e['predicted'] is None and e['correct'] is None for e in job['events'] if e['type']=='arm_done')
    print('Cancellation stopped generation, cleared the worker and left the partial answer ungraded.',flush=True)


if __name__=='__main__':main()
