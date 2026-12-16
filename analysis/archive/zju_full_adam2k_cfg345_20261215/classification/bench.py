"""Check dynamic LR, graph, BN and training resume against an eager optimizer."""
from pathlib import Path
import numpy as np, torch,os,time,json
from zju_cls_engine import Classifier,normalized,check_input,pretrained,read
from zju_full_detector import deterministic
deterministic()
root=Path(os.environ['CL'])
p=read(root/'protocol.json')
weights=pretrained(root)
stream=torch.cuda.Stream()
with torch.cuda.stream(stream):
 x=normalized(np.load(check_input(root,'cfg-3.npy')))
 fast=Classifier(x,p,weights,42)
 slow=Classifier(x,p,weights,42,use_graph=False)
 assert fast.initial==slow.initial and fast.schedule_sha==slow.schedule_sha
 for j in range(12):
  ep=0 if j<6 else 32 if j<9 else 36
  fast.set_epoch(ep);slow.set_epoch(ep)
  a=fast.step(fast.order[0,j])
  b=slow.step(slow.order[0,j])
  print(j+1,a.tolist(),b.tolist(),float(fast.lr),flush=True)
  torch.testing.assert_close(a,b,atol=0,rtol=0)
  fast.check_steps(j+1)
  slow.check_steps(j+1)
 diff=max((v-slow.net.state_dict()[k]).abs().max().item() for k,v in fast.net.state_dict().items())
 print('max param and buffer error',diff,flush=True)
 assert diff==0
 del slow
 file=root/'bench.pt'
 torch.save(dict(net=fast.net.state_dict(),opt=fast.opt.state_dict(),steps=12,
                cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()),file)
 restored=Classifier(x,p,weights,42)
 restored.restore(torch.load(file,map_location='cpu',weights_only=True))
 for j in range(12,20):
  fast.set_epoch(36);restored.set_epoch(36)
  a=fast.step(fast.order[0,j]);b=restored.step(restored.order[0,j])
  torch.testing.assert_close(a,b,atol=0,rtol=0)
 restored.check_steps(20)
 diff=max((v-restored.net.state_dict()[k]).abs().max().item() for k,v in fast.net.state_dict().items())
 print('resume delta',diff,flush=True)
 assert diff==0
 del restored
 torch.cuda.synchronize()
 t=time.monotonic()
 for j in range(20,270):a=fast.step(fast.order[0,j])
 torch.cuda.synchronize()
 seconds=time.monotonic()-t
 fast.check_steps(270)
 print('seconds/step',seconds/250, 'peak MiB',torch.cuda.max_memory_allocated()/2**20)
