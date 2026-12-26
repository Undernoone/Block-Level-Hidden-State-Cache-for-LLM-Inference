import torch, statistics, json, sys
from transformers import AutoModelForCausalLM, AutoTokenizer
path = 'models/Qwen3-'+sys.argv[1]
tok=AutoTokenizer.from_pretrained(path)
model=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,attn_implementation='sdpa').eval().cuda()
@torch.inference_mode()
def experiment(n,block):
    ids=tok.encode('The history of science and technology in the twentieth century. ' * 500)[:n]
    x=torch.tensor([ids],device='cuda')
    y=model.model(x,use_cache=True)
    slots=torch.arange(block-1,n,block,device='cuda')
    buf=torch.empty((len(slots),model.config.hidden_size),device='cuda',dtype=torch.bfloat16)
    def save():
        torch.index_select(y.last_hidden_state[0],0,slots,out=buf)
    save()
    ref=model.lm_head(y.last_hidden_state[:,-1])
    cache=y.past_key_values
    def replay():
        return model.lm_head(buf[-1:])
    def recompute():
        cache.crop(n-block)
        return model.lm_head(model.model(x[:,-block:],past_key_values=cache,use_cache=True).last_hidden_state[:,-1])
    assert torch.equal(replay(),ref)
    z=recompute()
    timings={}
    for f in (save,recompute,replay):
        for _ in range(5): f()
        pairs=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(30)]
        for a,b in pairs:
            a.record()
            f()
            b.record()
        torch.cuda.synchronize()
        timings[f.__name__]=round(statistics.median(a.elapsed_time(b) for a,b in pairs),5)
    print(json.dumps([n,block,ref.argmax().item(),z.argmax().item(),(z-ref).abs().max().item(),timings]),flush=True)
for b in [16,256]: experiment(4096,b)
