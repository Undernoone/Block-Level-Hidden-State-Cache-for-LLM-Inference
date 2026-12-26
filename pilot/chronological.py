import json, sys, time, http.client,hashlib
import concurrent.futures, threading
local=threading.local()
def run(prompt):
    if not hasattr(local,'conn'):
        local.conn=http.client.HTTPConnection('127.0.0.1',int(sys.argv[1]),timeout=180)
    conn=local.conn
    body=json.dumps(dict(model='qwen',prompt=prompt,temperature=0,max_tokens=1,stream=True))
    t=time.perf_counter()
    conn.request('POST','/v1/completions',body,{'Content-Type':'application/json'})
    r=conn.getresponse()
    if r.status!=200: raise RuntimeError(r.read())
    first=None
    out=''
    for line in r:
        if not line.startswith(b'data:') or b'[DONE]' in line: continue
        obj=json.loads(line[5:])
        if obj.get('choices'):
            out+=obj['choices'][0]['text']
            if out and first is None: first=(time.perf_counter()-t)*1000
    return first,(time.perf_counter()-t)*1000,hashlib.sha256(out.encode()).hexdigest()
for _ in range(6): run('What is the capital of France?')
for i,x in json.load(open('trace512.json')):
    print(json.dumps([i,len(x),run(x)]),flush=True)
