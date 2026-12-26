import torch, json, time
from transformers import AutoModelForCausalLM
model=AutoModelForCausalLM.from_pretrained('models/Qwen3-8B',dtype=torch.bfloat16,attn_implementation='sdpa').eval().cuda()
buf=torch.empty((256,model.config.hidden_size),device='cuda',dtype=torch.bfloat16)
@torch.inference_mode()
def test(ids):
    n=len(ids)
    x=torch.tensor([ids],device='cuda')
    y=model.model(x,use_cache=True)
    cache=y.past_key_values
    idx=torch.arange(15,n,16,device='cuda')
    dest=buf[:n//16]
    def measure(fn):
        torch.cuda.synchronize()
        t=time.perf_counter()
        out=fn()
        torch.cuda.synchronize()
        return out,(time.perf_counter()-t)*1000
    _,save=measure(lambda: torch.index_select(y.last_hidden_state[0],0,idx,out=dest))
    ref=model.lm_head(y.last_hidden_state[:,-1])
    z,replay=measure(lambda:model.lm_head(dest[-1:]))
    assert torch.equal(ref,z)
    def decode(logits):
        ys=[]
        for j in range(16):
            token=logits.argmax(-1,keepdim=True)
            ys.append(token)
            if j<15:
                logits=model.lm_head(model.model(token,past_key_values=cache,use_cache=True).last_hidden_state[:,-1])
        return torch.cat(ys,1)
    a=decode(z)
    cache.crop(n-16)
    prev,redo=measure(lambda:model.lm_head(model.model(x[:,-16:],past_key_values=cache,use_cache=True).last_hidden_state[:,-1]))
    b=decode(prev)
    return [save,replay,redo,ref.argmax().item()==prev.argmax().item(),torch.equal(a,b),(z-prev).abs().max().item()]
data=[(i,x) for g,i,x in json.load(open('samples2.json')) if g=='aligned']
for i,x in data[:2]: test(x)
for i,x in data: print(json.dumps([i,len(x),*test(x)]),flush=True)
