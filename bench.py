import json, sys, time, random, http.client, statistics
conn = http.client.HTTPConnection('127.0.0.1', int(sys.argv[1]), timeout=180)
def run(prompt):
    body = json.dumps(dict(model='qwen',prompt=prompt,temperature=0,max_tokens=1,stream=True))
    t=time.perf_counter()
    conn.request('POST','/v1/completions',body,{'Content-Type':'application/json'})
    r=conn.getresponse()
    if r.status!=200: raise RuntimeError(r.read())
    first=None
    for line in r:
        if not line.startswith(b'data:') or b'[DONE]' in line: continue
        obj=json.loads(line[5:])
        if obj.get('choices') and first is None:
            first=((time.perf_counter()-t)*1000,obj['choices'][0]['text'])
    assert first
    return first
rng=random.Random(42)
print(run('The capital of France is'),flush=True)
for n in (512,4096,4097):
    rows=[]
    for i in range(25):
        prompt=[2000+i+n]+[rng.randrange(100,15000) for _ in range(n-1)]
        a,b=run(prompt),run(prompt)
        if i>=5: rows.append([a,b])
    print(json.dumps([n,rows]),flush=True)
    print(n,[round(statistics.median(r[j][0] for r in rows),3) for j in (0,1)],sum(a[1]!=b[1] for a,b in rows),flush=True)
