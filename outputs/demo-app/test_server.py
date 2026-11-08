"""HTTP handler tests use in-memory request/response streams, not browser access."""
import io
import json
from types import SimpleNamespace
import unittest

from server import Demo,Handler,recorded_runs


class Connection:
    def __init__(self,request):self.input=io.BytesIO(request);self.output=io.BytesIO()
    def makefile(self,*args):return self.input
    def sendall(self,data):self.output.write(data)


class ServerTests(unittest.TestCase):
    def setUp(self):self.demo=Demo(load_model=False);self.demo.ready=True
    def request(self,path,method='GET',body=None,headers=None):
        data=json.dumps(body).encode() if body is not None else b''
        head={'Host':'127.0.0.1:8765','Connection':'close',**(headers or {})}
        if body is not None:head.update({'Content-Type':'application/json','Content-Length':str(len(data))})
        raw=(f'{method} {path} HTTP/1.1\r\n'+''.join(f'{k}: {v}\r\n' for k,v in head.items())+'\r\n').encode()+data
        connection=Connection(raw)
        Handler(connection,('127.0.0.1',12345),SimpleNamespace(demo=self.demo))
        response=connection.output.getvalue();header,content=response.split(b'\r\n\r\n',1)
        return int(header.split()[1]),content

    def test_recorded_measurements_are_real(self):
        runs=recorded_runs();r=next(x for x in runs if x['label']=='Linear equation')
        values={x['arm']:x for x in r['results']}
        self.assertEqual(values['base']['output_tokens'],1494)
        self.assertEqual(values['edited']['output_tokens'],926)
        self.assertTrue(all(x['correct'] for x in values.values()))
        self.assertTrue(r['recorded'])

    def test_page_and_status(self):
        status,body=self.request('/');self.assertEqual(status,200);self.assertIn(b'WEIGHT LAB',body)
        status,body=self.request('/api/status');self.assertTrue(json.loads(body)['ready'])

    def test_one_job_at_a_time_and_cancel(self):
        status,body=self.request('/api/jobs','POST',{'problem':'3x+7=22','answer':'5','max_tokens':32})
        self.assertEqual(status,201);job_id=json.loads(body)['id']
        self.assertEqual(self.request('/api/jobs','POST',{'problem':'2+2'})[0],409)
        self.request(f'/api/jobs/{job_id}/cancel','POST',{})
        self.assertTrue(self.demo.jobs[job_id]['cancel'].is_set())

    def test_invalid_input(self):
        self.assertEqual(self.request('/api/jobs','POST',{'problem':''})[0],400)
        self.assertEqual(self.request('/api/jobs','POST',{'problem':'2+2','max_tokens':40000})[0],400)

    def test_foreign_origin_is_rejected(self):
        self.assertEqual(self.request('/api/jobs','POST',{'problem':'2+2'},headers={'Origin':'https://example.com'})[0],403)

    def test_missing_route(self):self.assertEqual(self.request('/../server.py')[0],404)

    def test_event_stream_replays_ids_and_terminal_event(self):
        job_id=self.demo.create({'problem':'2+2','max_tokens':32})
        job=self.demo.jobs[job_id]
        self.demo.emit(job,'started')
        job['status']='complete';self.demo.emit(job,'done',status='complete',results=[])
        status,body=self.request(f'/api/jobs/{job_id}/events')
        self.assertEqual(status,200);self.assertIn(b'id: 1',body);self.assertIn(b'"type": "done"',body)


if __name__=='__main__':unittest.main()
