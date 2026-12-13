# compare unified_attention with window-aware multi-token segments vs the 2D path (reference) and time it
import torch,time,sys,importlib
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
torch.manual_seed(0)
dev='cuda'; H=8; KVH=1; D=128; BS=16; W=2048; NSEG=16
def run(seqlens,qlen,ctx,use3d,was=True):
    torch.manual_seed(1)
    ns=len(seqlens); nb=sum((s+BS-1)//BS for s in seqlens)+8
    kc=torch.randn(nb,BS,KVH,D,device=dev,dtype=torch.float16)*0.5; vc=torch.randn_like(kc)*0.5
    bt=torch.zeros(ns,max((s+BS-1)//BS for s in seqlens),dtype=torch.int32,device=dev)
    c=0
    for i,s in enumerate(seqlens):
        n=(s+BS-1)//BS; bt[i,:n]=torch.arange(c,c+n,device=dev,dtype=torch.int32); c+=n
    q=torch.randn(ns*qlen,H,D,device=dev,dtype=torch.float16)
    out=torch.empty_like(q)
    cu=torch.arange(0,ns*qlen+1,qlen,device=dev,dtype=torch.int32)
    sk=torch.tensor(seqlens,device=dev,dtype=torch.int32)
    T=ns*qlen
    so=torch.empty(T,H,NSEG,D,device=dev,dtype=torch.float32);sm=torch.empty(T,H,NSEG,device=dev,dtype=torch.float32);se=torch.empty_like(sm)
    kw=dict(seq_threshold_3D=(1000 if use3d else 0),num_par_softmax_segments=NSEG,softmax_segm_output=so,softmax_segm_max=sm,softmax_segm_expsum=se,window_aware_segments=was)
    f=lambda:unified_attention(q=q,k=kc,v=vc,out=out,cu_seqlens_q=cu,max_seqlen_q=qlen,seqused_k=sk,max_seqlen_k=max(seqlens),softmax_scale=D**-0.5,causal=True,window_size=(W-1,0),block_table=bt,softcap=0,q_descale=None,k_descale=None,v_descale=None,**kw)
    f();torch.cuda.synchronize()
    t=time.time()
    for _ in range(20): f()
    torch.cuda.synchronize()
    return out.clone(),(time.time()-t)/20*1e6
for seqlens,qlen in [([32000,32500],5),([300000,462000],5),([1500,3000],5),([32000,32500],1),([32000],8)]:
    o3,t3=run(seqlens,qlen,0,True)
    ob,tb=run(seqlens,qlen,0,True,False)
    o2,t2=run(seqlens,qlen,0,False)
    print(seqlens,qlen,'3D us',round(t3),'old3D us',round(tb),'2D us',round(t2),'diff_old',(ob.float()-o2.float()).abs().max().item(),'maxdiff',(o3.float()-o2.float()).abs().max().item())
