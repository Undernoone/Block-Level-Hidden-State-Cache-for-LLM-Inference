import json, sys, time, http.client,hashlib
import concurrent.futures, threading
local=threading.local()
def run(prompt):
    if not hasattr(local,'conn'):
        local.conn=http.client.HTTPConnection('127.0.0.1',int(sys.argv[1]),timeout=180)
    conn=local.conn
    body=json.dumps(dict(model='qwen',prompt=prompt,temperature=0,max_tokens=16,stream=True))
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
data=json.load(open('samples2.json'))
for _ in range(3): run('What is the capital of France?')
if sys.argv[2]=='pairs':
    for group,i,x in data:
        print(json.dumps([group,i,len(x),run(x),run(x)]),flush=True)
elif sys.argv[2]=='trace':
    for i,x in json.load(open('trace.json')):
        print(json.dumps([i,len(x),run(x)]),flush=True)
else:
    active=data[64:72]+data[-8:]
    for g,i,x in active: run(x)
    for concurrency in (1,8,32):
        with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
            list(pool.map(run,[x for _,_,x in active]*2))
            start=time.perf_counter()
            jobs=active*(2 if concurrency==1 else 8)
            results=list(pool.map(run,[x for _,_,x in jobs]))
            elapsed=time.perf_counter()-start
            print(json.dumps([concurrency,elapsed,results]),flush=True)
