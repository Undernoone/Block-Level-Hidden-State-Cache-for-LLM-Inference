import glob,json,random,sys
sys.path.append(glob.glob('tools/lib/python*/site-packages')[0])
import pyarrow.parquet as pq
from transformers import AutoTokenizer
t=AutoTokenizer.from_pretrained('models/Qwen3-8B')
rows=pq.ParquetFile(glob.glob('arena.*.parquet')[0]).read(columns=['conversation_a','toxic_chat_tag']).to_pylist()
order=list(range(len(rows)))
random.Random(2026).shuffle(order)
seen=set()
samples=[]
extra=0
long=[]
for i in order:
    r=rows[i]
    if any(tg['flagged'] for tg in r['toxic_chat_tag'].values()): continue
    msg=r['conversation_a'][0]
    if msg['role']!='user' or not msg['content'].strip(): continue
    x=t.apply_chat_template([msg],add_generation_prompt=True,enable_thinking=False)
    if not 16<=len(x)<=4096 or tuple(x) in seen: continue
    seen.add(tuple(x))
    if len(samples)<64: group='natural'
    elif len(x)>=512 and len(long)<16:
        long.append(['long',i,x]); continue
    elif len(x)%16==0 and extra<32: group='aligned'; extra+=1
    else: continue
    samples.append([group,i,x])
    if extra==32 and len(long)==16: break
samples.extend(long)
json.dump(samples,open('samples2.json','w'))
print(len(samples),len(seen))
