import torch,time,sys
from vllm.v1.sample.ops import topk_topp_triton as T
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
T._supported_device.cache_clear()
T._supported_device=lambda:True
torch.manual_seed(0)
B,V=10,248320
x=(torch.randn(B,V,device='cuda')*3).float()
p=torch.full((B,),0.95,device='cuda'); k=None
ref=apply_top_k_top_p_pytorch(x.clone(),k,p)
out=T.apply_top_k_top_p_triton(x.clone(),k,p)
print('mismatch',((ref==-float('inf'))!=(out==-float('inf'))).sum().item(),'kept',(ref>-float('inf')).sum(1).tolist())
torch.cuda.synchronize();t=time.time()
for _ in range(50): T.apply_top_k_top_p_triton(x.clone(),k,p)
torch.cuda.synchronize();print('triton ms',(time.time()-t)/50*1e3)
t=time.time()
for _ in range(50): apply_top_k_top_p_pytorch(x.clone(),k,p)
torch.cuda.synchronize();print('torch ms',(time.time()-t)/50*1e3)
