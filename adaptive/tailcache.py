"""Single-stream, single-tenant Qwen3-8B experiment. Native scheduling stays intact."""
from collections import OrderedDict
import os
import torch

from policy import Policy
policy=Policy()
adaptive=os.getenv('TAIL_MODE')=='adaptive'
cache = OrderedDict()
limit = 64
page = 16

from copy import copy
from itertools import accumulate

def run(native,prompts,prefixes,counts,slots,layers,paged,subset):
    counts=list(map(int,counts))
    ends=list(accumulate(counts))
    if (not ends or min(counts)<1 or len(prompts)!=len(counts)
        or len(prefixes)!=len(counts) or slots is None or ends[-1]!=slots.numel()):
        return native()
    scope=(layers[0].data_ptr(),torch.cuda.current_stream().cuda_stream)
    keys=[(scope,tuple(ids)) if ids and len(ids)<=4096 and p+c==len(ids) and p%page==0 else None
          for ids,p,c in zip(prompts,prefixes,counts)]
    if not any(keys):
        return native()
    hits=[i for i,k in enumerate(keys) if k in cache and cache[k][1].numel()==counts[i]]
    if adaptive:
        use,admit=policy.decide(keys,hits,paged)
        print('GATE',len(keys),len(hits),int(use),len(admit),flush=True)
        if not use:
            if not admit:
                return native()
            hits=[]
    live=[i for i in range(len(keys)) if i not in hits]
    def rows(indices):
        return torch.tensor([j for i in indices for j in range(ends[i]-counts[i],ends[i])],
                            device=slots.device,dtype=torch.long)
    if hits:
        entries=[cache[keys[i]] for i in hits]
        if live:
            ix=rows(live)
            small=subset(live,ix,[counts[i] for i in live])
            if small is None:
                return native()
        for i in hits:
            cache.move_to_end(keys[i])
        idx=slots.index_select(0,rows(hits)).long()
        tail=entries[0][2] if len(hits)==1 else torch.cat([e[2] for e in entries],1)
        if paged:
            blocks,offsets=idx//page,idx%page
            for layer,data in zip(layers,tail):
                layer[blocks,:,offsets]=data
        else:
            for layer,data in zip(layers,tail):
                layer.index_copy_(0,idx,data)
        out=entries[0][0].new_zeros((ends[-1],entries[0][0].shape[-1]))
        if live:
            out.index_copy_(0,ix,small)
        for i,e in zip(hits,entries):
            out[ends[i]-1].copy_(e[0])
        print('MIXED_HIT' if live else 'FULL_HIT',len(hits),len(live),sum(keys[i] is not None for i in live),flush=True)
    else:
        out=native()
    for i in live:
        k,end,c=keys[i],ends[i],counts[i]
        if k is None or (adaptive and i not in admit):
            continue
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
    def subset(live,ix,lens):
        from vllm.forward_context import get_forward_context
        ctx=get_forward_context()
        meta,sm=ctx.attn_metadata,ctx.slot_mapping
        if not isinstance(meta,dict) or not isinstance(sm,dict) or not meta:
            return None
        if any(type(m).__name__!='TritonAttentionMetadata' or m.use_cascade for m in meta.values()):
            return None
        compact=dict(kwargs)
        for name in ('input_ids','positions'):
            compact[name]=kwargs[name].index_select(0,ix)
        ri=ix.new_tensor(live)
        slots=maps[0].index_select(0,ix)
        starts=ix.new_tensor([0,*accumulate(lens)],dtype=torch.int32)
        by_id={}
        for m in meta.values():
            if id(m) in by_id:
                continue
            n=by_id[id(m)]=copy(m)
            n.num_actual_tokens=len(ix)
            n.max_query_len=max(lens)
            n.query_start_loc=starts
            n.seq_lens=m.seq_lens.index_select(0,ri)
            n.block_table=m.block_table.index_select(0,ri)
            n.slot_mapping=slots
        try:
            ctx.attn_metadata={k:by_id[id(m)] for k,m in meta.items()}
            ctx.slot_mapping={k:slots for k in sm}
            return r._model_forward(**compact)
        finally:
            ctx.attn_metadata,ctx.slot_mapping=meta,sm
    prefixes=r.input_batch.num_computed_tokens_cpu[:len(ids)]
    return run(native,[q.prompt_token_ids for q in reqs],prefixes,counts,
               maps[0],r.kv_caches,True,subset)

def sforward(r,embed,ids,positions,b,inputs,**kwargs):
    def native():
        return r.model(ids,positions,b,inputs,**kwargs)
    if embed or inputs is not None or not getattr(b,'tail_prompts',None) or b.return_logprob:
        return native()
    def subset(live,ix,lens):
        if b.spec_info is not None:
            return None
        n=copy(b)
        ri=ix.new_tensor(live)
        n.batch_size=len(live)
        for name in ('req_pool_indices','seq_lens','extend_seq_lens','extend_prefix_lens'):
            setattr(n,name,getattr(b,name).index_select(0,ri))
        if b.seq_lens_cpu is not None:
            n.seq_lens_cpu=b.seq_lens_cpu[live]
        n.extend_seq_lens_cpu=lens
        n.extend_prefix_lens_cpu=[b.extend_prefix_lens_cpu[i] for i in live]
        n.seq_lens_sum=sum(lens)+sum(n.extend_prefix_lens_cpu)
        n.extend_num_tokens=len(ix)
        n.extend_start_loc=b.extend_start_loc.new_tensor([0,*accumulate(lens[:-1])])
        n.input_ids=ids.index_select(0,ix)
        n.positions=positions.index_select(0,ix)
        n.out_cache_loc=b.out_cache_loc.index_select(0,ix)
        backend=b.attn_backend
        old=backend.forward_metadata
        try:
            backend.init_forward_metadata(n)
            return r.model(n.input_ids,n.positions,n,inputs,**kwargs)
        finally:
            backend.forward_metadata=old
    pool=b.token_to_kv_pool
    return run(native,b.tail_prompts,b.extend_prefix_lens_cpu,b.extend_seq_lens_cpu,
               b.out_cache_loc,pool.k_buffer+pool.v_buffer,False,subset)




