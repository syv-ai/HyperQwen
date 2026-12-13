import torch,sys,triton
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as I
dev='cuda';PS=16;W=8214
torch.manual_seed(0)
bad=0
for NR in (1,2):
  for DQL in (1,2,3,4,5,6,7,8):
    for VIS in (5,31,64,1000,47500,100003):
        nb=NR*(VIS//PS+3)
        kc=(torch.randn(nb,PS,1,128,device=dev)*0.3).half()
        perm=torch.randperm(nb,device=dev).int()   # non-contiguous pages
        pt=torch.zeros(NR,W,dtype=torch.int32,device=dev)
        n=VIS//PS+1
        for r in range(NR): pt[r,:n]=perm[r*n:(r+1)*n]
        q=torch.randn(NR*DQL,4,128,device=dev).half()
        vis=torch.randint(max(1,VIS-DQL),VIS+1,(NR*DQL,),dtype=torch.int32,device=dev)
        vis[-1]=VIS
        cols=W*PS
        ref=torch.zeros(NR*DQL,cols,device=dev);out=torch.zeros_like(ref)
        bn=32
        I._qsa_mqa_paged_uniform_kernel[(NR,triton.cdiv(cols,bn))](q,kc,pt,vis,ref,*q.stride()[:-1],*kc.stride()[:2],*pt.stride()[:-1],*ref.stride()[:-1],PAGE_SIZE=PS,PAGE_TABLE_WIDTH=W,NUM_HEADS=4,HEAD_DIM=128,DECODE_QUERY_LEN=DQL,BLOCK_N=bn,TILES_PER_PROG=1,STAGES=2,launch_pdl=False,num_warps=4)
        I._qsa_mqa_paged_mma_kernel[(NR,triton.cdiv(cols,64))](q.view(torch.int32),kc.view(torch.int32),pt,vis,out,q.stride(0)//2,q.stride(1)//2,kc.stride(0)//2,kc.stride(1)//2,pt.stride(0),out.stride(0),PAGE_SIZE=PS,PAGE_TABLE_WIDTH=W,DECODE_QUERY_LEN=DQL,TILES_PER_PROG=1,num_warps=4)
        torch.cuda.synchronize()
        e=(ref-out).abs().max().item()
        if e>1e-3 or not torch.isfinite(out).all(): bad+=1;print('BAD',NR,DQL,VIS,e)
print('done bad=',bad)
