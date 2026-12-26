from pathlib import Path
import json, statistics, math
root=Path(__file__).parent
def read(n):
    return list(map(json.loads,(root/(n+'.jsonl')).read_text().splitlines()))
for f in ['v','s']:
    if not (root/(f+'off.jsonl')).exists(): continue
    a,b=read(f+'off'),read(f+'on')
    assert len(a)==len(b)==512 and all(i[:2]==j[:2] for i,j in zip(a,b))
    for data in [a,b]:
        t=sorted(r[2][0] for r in data if r[2][0] is not None)
        print(f,len(t),round(statistics.median(t),2),round(t[math.ceil(.95*len(t))-1],2),round(statistics.mean(t),2))
    print('output differences',sum(i[2][2]!=j[2][2] for i,j in zip(a,b)))
    for x,y in zip(read(f+'basehot'),read(f+'hot')):
        print('hot differences',x[0],sum(i[2]!=j[2] for i,j in zip(x[2],y[2])))
