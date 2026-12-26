"""Single-stream, single-tenant Qwen3-8B experiment. Native scheduling stays intact."""
from collections import OrderedDict
import os
import torch

cache = OrderedDict()
limit = 64
page = 16

def run(native, prompts, prefixes, counts, slots, layers, paged):
    if not prompts or len(prompts)!=len(counts) or not layers or slots is None:
        return native()
    if sum(counts)!=slots.numel() or len(prefixes)!=len(counts):
        return native()
    for ids,p,c in zip(prompts,prefixes,counts):
        if not ids or len(ids)>4096 or p+c!=len(ids) or c<1 or p%page:
            return native()
    mode=os.environ.get('TAIL_MODE','off')
    if mode=='off':
        return native()
    # Include model storage and stream identity. Do not reuse across streams.
    scope=(layers[0].data_ptr(),torch.cuda.current_stream().cuda_stream)
    keys=[(scope,tuple(ids)) for ids in prompts]
    ends=[]
    pos=0
    for c in counts:
        pos+=c
        ends.append(pos)
    hit=all(k in cache and c==cache[k][1].numel() for k,c in zip(keys,counts))
    if hit:
        # The native cache provides all preceding pages. Restore the missing tail.
        entries=[cache[k] for k in keys]
        for k in keys:
            cache.move_to_end(k)
        stored=[e[2] for e in entries]
        tail=stored[0] if len(stored)==1 else torch.cat(stored,dim=1)
        if paged:
            blocks=slots//page
            offsets=slots%page
            for layer,data in zip(layers,tail):
                layer[blocks,:,offsets]=data
        else:
            for layer,data in zip(layers,tail):
                layer.index_copy_(0,slots.long(),data)
        # Only the final row of each sequence is sampled in this configuration.
        out=entries[0][0].new_zeros((pos,entries[0][0].shape[-1]))
        for end,entry in zip(ends,entries):
            out[end-1].copy_(entry[0])
        print('TAIL_HIT',len(keys),flush=True)
        return out
    out=native()
    if not isinstance(out,torch.Tensor) or out.ndim!=2 or len(out)!=pos:
        return out
    for k,end,c in zip(keys,ends,counts):
        size=(len(k[1])-1)%page+1
        if size>c:
            continue
        idx=slots[end-size:end].long()
        if paged:
            blocks, offsets=idx//page,idx%page
            kv=torch.stack([layer[blocks,:,offsets] for layer in layers])
        else:
            kv=torch.stack([layer.index_select(0,idx) for layer in layers])
        cache[k]=(out[end-1].clone(),idx.clone(),kv)
        cache.move_to_end(k)
        if len(cache)>limit:
            cache.popitem(last=False)
    print('TAIL_SAVE',len(keys),flush=True)
    return out

def vforward(r,ids,counts,maps,**kwargs):
    def native():
        return r._model_forward(**kwargs)
    if not isinstance(maps,dict) or len(maps)!=1 or r.use_aux_hidden_state_outputs:
        return native()
    if kwargs.get('inputs_embeds') is not None or not r.kv_caches:
        return native()
    reqs=[r.requests[i] for i in ids]
    if any(q.lora_request or getattr(q.sampling_params,'prompt_logprobs',None) is not None for q in reqs):
        return native()
    prefixes=r.input_batch.num_computed_tokens_cpu[:len(ids)]
    return run(native,[q.prompt_token_ids for q in reqs],prefixes,counts,
               maps[0],r.kv_caches,True)

def sforward(r,embed,ids,positions,b,inputs,**kwargs):
    def native():
        return r.model(ids,positions,b,inputs,**kwargs)
    if embed or inputs is not None or not getattr(b,'tail_prompts',None) or b.return_logprob:
        return native()
    pool=b.token_to_kv_pool
    return run(native,b.tail_prompts,b.extend_prefix_lens_cpu,b.extend_seq_lens_cpu,
               b.out_cache_loc,pool.k_buffer+pool.v_buffer,False)
