import json,statistics,math,sys
for name in sys.argv[1:]:
    rows=[json.loads(l) for l in open(name)]
    if 'replay' in name:
        print(name,len(rows),[round(statistics.median(r[k] for r in rows),4) for k in [2,3,4]],sum(r[5] for r in rows),sum(r[6] for r in rows),max(r[7] for r in rows))
        continue
    for g in ('natural','aligned','long'):
        d=[r for r in rows if r[0]==g]
        print(name,g,len(d),sum(r[2]%16==0 for r in d),sum(r[3][2]!=r[4][2] for r in d))
        for idx in (3,4):
            ts=sorted(r[idx][0] for r in d if r[idx][0]!=None)
            print(len(ts),round(statistics.median(ts),2),round(ts[math.ceil(.95*len(ts))-1],2),round(statistics.median(r[idx][1] for r in d),2))
