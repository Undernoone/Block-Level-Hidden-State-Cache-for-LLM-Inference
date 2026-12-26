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
import math,random
hot=[x for _,_,x in json.load(open('samples2.json'))[64:96]]
cold=iter(x for _,x in json.load(open('trace512.json')) if x not in hot)
rng=random.Random(23)
for x in hot: run(x)
for n in (8,32):
    with concurrent.futures.ThreadPoolExecutor(n) as pool:
        for ratio in (0,25,50,75,100):
            results=[]
            elapsed=0
            for rep in range(4):
                k=n*ratio//100
                jobs=rng.sample(hot,k)+[next(cold) for _ in range(n-k)]
                rng.shuffle(jobs)
                start=time.perf_counter()
                results.extend(pool.map(run,jobs))
                elapsed+=time.perf_counter()-start
            ts=sorted(x[0] for x in results if x[0] is not None)
            print(json.dumps(dict(concurrency=n,hot_pct=ratio,rps=len(results)/elapsed,
                p50=ts[math.ceil(.5*len(ts))-1],p95=ts[math.ceil(.95*len(ts))-1],rows=results)),flush=True)
