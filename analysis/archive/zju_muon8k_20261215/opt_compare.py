import torch,time,os
from test_zju_muon import scalar_step
from zju_muon import LoRAMuon
torch.use_deterministic_algorithms(True)
torch.manual_seed(23)
params=[torch.nn.Parameter(torch.zeros(s,device='cuda')) for _ in range(128) for s in [(8,4096),(4096,8)]]
opt=LoRAMuon(params,lr=.0001)
ref=[torch.zeros_like(p) for p in params]
buf=[torch.zeros_like(p) for p in params]
for j in range(4):
 for i,p in enumerate(params):
  p.grad=(torch.randn_like(p)*10**(-i%7-6) if j or i%2 else torch.zeros_like(p))
  scalar_step(ref[i],p.grad,buf[i],1e-4)
 opt.step()
 delta=torch.stack([(r-p.detach()).abs().max() for p,r in zip(params,ref)])
 rdiff=torch.cat([(r-p.detach()).flatten() for p,r in zip(params,ref)]).norm()/torch.cat([r.flatten() for r in ref]).norm()
 md=torch.stack([(opt.state[p]['momentum_buffer']-m).abs().max() for p,m in zip(params,buf)]).max()
 print(j,'max',float(delta.max()),'relative norm',float(rdiff),'momentum diff',float(md),'equal tensors',int((delta==0).sum()))
torch.cuda.synchronize()
start=time.monotonic()
for i in range(40):opt.step()
torch.cuda.synchronize()
print('optimizer ms',(time.monotonic()-start)*1000/40)
