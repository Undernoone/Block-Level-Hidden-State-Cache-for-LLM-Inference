import json
from pathlib import Path
root=Path(__file__).parent
for f in 'vs':
    def load(label):
        rows=[json.loads(x) for x in (root/(f+label+'.jsonl')).read_text().splitlines()]
        assert len(rows)==10
        return rows
    base=load('base')
    for label in ['control','adaptive','mix']:
        for a,b in zip(base,load(label)):
            assert (a['concurrency'],a['hot_pct'],len(a['rows']))==(b['concurrency'],b['hot_pct'],len(b['rows']))
            print(f,label,a['concurrency'],a['hot_pct'],*[round(100*(b[k]/a[k]-1),2) for k in ('p50','p95','rps')],sum(i[2]!=j[2] for i,j in zip(a['rows'],b['rows'])))
