from zju_flow import model_with_lora,FlowStep
import os,torch,time
from safetensors.torch import load_file
b=load_file(os.environ['B']+'/features.safetensors')
torch.manual_seed(23)
torch.use_deterministic_algorithms(True)
net,params=model_with_lora(os.environ['M'])
step=FlowStep(net,b,'lfp')
p=list(params.values())
opt=torch.optim.AdamW(p,lr=1e-4,weight_decay=1e-4,fused=True)
def data(i):
 return [b[k][i:i+1].cuda() for k in ('condition','target','prompt','mask')]+[torch.randn_like(step.fixed[1]),torch.tensor([.4],device='cuda'),torch.tensor([.4],device='cuda',dtype=torch.bfloat16)]
d=data(0)
step.prepare(d,p)
for i in range(34):
 if i==4:
  torch.cuda.synchronize()
  t=time.monotonic()
 d=data(i)
 s=step(d)
 if i in [0,1,3,26,33]:
  with torch.no_grad():torch.testing.assert_close(s,step.compute(d,True),atol=1e-6,rtol=1e-5)
  print(i,s.tolist(),flush=True)
 torch.nn.utils.clip_grad_norm_(p,1.)
 opt.step()
torch.cuda.synchronize()
print('sec/step',(time.monotonic()-t)/30,'allocated MiB',torch.cuda.max_memory_allocated()/2**20,'reserved MiB',torch.cuda.max_memory_reserved()/2**20)
