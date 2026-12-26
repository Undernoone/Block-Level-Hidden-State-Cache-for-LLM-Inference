import sys, glob, json
sys.path.append(glob.glob('tools/lib/python*/site-packages')[0])
import pyarrow.parquet as pq
from transformers import AutoTokenizer
t=AutoTokenizer.from_pretrained('models/Qwen3-8B')
rs=pq.ParquetFile(glob.glob('arena.*.parquet')[0]).read(columns=['conversation_a','toxic_chat_tag','tstamp']).to_pylist()
rows=[]
for i,r in sorted(enumerate(rs),key=lambda ir:ir[1]['tstamp']):
    m=r['conversation_a'][0]
    if any(f['flagged'] for f in r['toxic_chat_tag'].values()) or m['role']!='user' or not m['content'].strip(): continue
    x=t.apply_chat_template([m],add_generation_prompt=True,enable_thinking=False)
    if len(x)<=4096: rows.append([i,x])
seen=set()
prefix=set()
for i,x in rows:
    key=tuple(x)
    print(i,len(x),int(key in seen),int(key in prefix))
    seen.add(key)
    for j in range(16,len(x)+1,16): prefix.add(key[:j])
