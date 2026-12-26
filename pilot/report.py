from pathlib import Path
import json, math, statistics
here=Path(__file__).resolve().parent

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def stats(values):
    return [round(statistics.median(values),2),round(sorted(values)[math.ceil(.95*len(values))-1],2)]

for name in ('v','s'):
    test=here/(name+'pairs.jsonl')
    if not test.exists(): continue
    base=rows(here.parent/'arena'/(name+'8.jsonl'))
    exp=rows(test)
    assert len(base)==len(exp)==112
    assert all(x[:3]==y[:3] for x,y in zip(base,exp))
    print(name, 'cold, repeat first-text p50/p95 (ms), repeat total p50/p95, different output pairs')
    for label,rs in [('native',base),('replay',exp)]:
        print(label,stats([r[3][0] for r in rs]),stats([r[4][0] for r in rs]),
              stats([r[4][1] for r in rs]),sum(r[3][2]!=r[4][2] for r in rs))
    print('replay mismatches vs native first and repeat',
          [sum(x[j][2]!=y[4][2] for x,y in zip(base,exp)) for j in (3,4)])
    expected=[r[3][2] for r in base[64:72]+base[-8:]]
    for label in ('basehot','hot'):
        f=here/(name+label+'.jsonl')
        if not f.exists(): continue
        for c,seconds,out in rows(f):
            print(label,c,len(out),stats([x[0] for x in out]),stats([x[1] for x in out]),
                  round(len(out)/seconds,2),'vs native first',sum(x[2]!=expected[i%16] for i,x in enumerate(out)))
