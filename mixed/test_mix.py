import torch
import tailcache as t
for paged in [True,False]:
    t.cache.clear()
    layer=torch.randn((8,2,16,3) if paged else (128,3),device='cuda')
    slots=torch.arange(128,device='cuda')
    states=torch.randn(6,5,device='cuda')
    t.run(lambda:states,[[1,2],[3,4,5,6]],[0,0],[2,4],slots[:6],[layer],paged,None)
    before=layer.clone()
    def compact(live,ix,lens):
        assert live==[1,3] and ix.tolist()==[2,3,8] and lens==[2,1]
        return states[:3]
    dst=slots[[64,65,32,33,16,17,18,19,90]]
    out=t.run(None,[[1,2],[7,8],[3,4,5,6],[9]],[0,0,0,5],[2,2,4,1],dst,[layer],paged,compact)
    torch.testing.assert_close(out[[1,2,3,7,8]],states[[1,0,1,5,2]])
    j=dst[[0,1,4,5,6,7]]
    if paged:
        torch.testing.assert_close(layer[j//16,:,j%16],before[0,:,:6].transpose(0,1))
    else:
        torch.testing.assert_close(layer[j],before[:6])
print('PASS')
