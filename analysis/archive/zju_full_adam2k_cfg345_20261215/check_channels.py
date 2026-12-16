import os,torch,time,json,random
import numpy as np
from pathlib import Path
from zju_full_detector import check_loss,hash_bytes,make_schedule,gpu_focal,atomic_save
from zju_localization_probe import DiscriminativeSubNetwork,init,FocalLoss,rgb,mask,tensor
d=Path(os.environ['F'])
source=Path(os.environ['G'])
pilot=Path(os.environ['A'])
out=d/'smoke_channels'
out.mkdir()
read=lambda p:json.loads(p.read_text())
rows=read(d/'inputs/bank0/manifest.json')[:64]
pos=[rgb(d/f'bank0/cfg-3/{r["key"]}.png') for r in rows]
neg=[rgb(source/f'data/pairs/{r["key"]}/base.png') for r in rows]
x=tensor(pos+neg)
gt=np.stack([mask(source/f'data/pairs/{r["key"]}/mask.png') for r in rows])
y=torch.from_numpy(np.concatenate([gt,np.zeros_like(gt)],0)).cuda()
order=make_schedule(len(rows),6,0)
idx=torch.from_numpy(np.concatenate([order,order+len(rows)],2)).cuda().reshape(-1,8)
torch.use_deterministic_algorithms(True)
torch.utils.deterministic.fill_uninitialized_memory=False
stats=check_loss('cuda')
print(stats)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
def setup(seed):
 torch.manual_seed(seed)
 net=DiscriminativeSubNetwork(in_channels=3,out_channels=2,base_channels=64).cuda()
 net.apply(init)
 net.to(memory_format=torch.channels_last)
 first=hash_bytes(next(net.parameters()).detach().cpu().numpy())
 saved=read(pilot/f'probe/results/lora/{seed}/result.json')
 assert first==saved['init'],(first,saved['init'])
 print('match pilot seed',seed,first[:15])
 opt=torch.optim.Adam(net.parameters(),lr=1e-4)
 sch=torch.optim.lr_scheduler.MultiStepLR(opt,[16,18],gamma=.2)
 return net,opt,sch
for seed in [7,42]:
 net,opt,sch=setup(seed);del net,opt,sch
net,opt,sch=setup(0)
net.train()
losses=[]
def train_step(net,opt,ids):
 opt.zero_grad(set_to_none=True)
 loss=gpu_focal(net(x.index_select(0,ids).contiguous(memory_format=torch.channels_last)),y.index_select(0,ids))
 loss.backward();opt.step()
 return loss.detach()
start=time.monotonic()
for j,ids in enumerate(idx):
 if j==16:
  torch.cuda.synchronize()
  start=time.monotonic()
 losses.append(train_step(net,opt,ids))
 if (j+1)%16==0:sch.step()
values=torch.stack(losses).cpu().numpy()
elapsed=time.monotonic()-start
print('seconds per step',elapsed/80, 'end loss',values[-1])
assert np.isfinite(values).all()
atomic_save(dict(model=net.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()),out/'probe.pt')
a=train_step(net,opt,idx[0])
ref={k:v.detach().cpu() for k,v in net.state_dict().items()}
del net,opt,sch
net,opt,sch=setup(0)
state=torch.load(out/'probe.pt',weights_only=True,map_location='cpu')
net.load_state_dict(state['model'],strict=True)
opt.load_state_dict(state['optimizer'])
sch.load_state_dict(state['scheduler'])
assert len(opt.state)>0 and all(int(s['step'])==96 for s in opt.state.values())
torch.set_rng_state(state['cpu_rng']);torch.cuda.set_rng_state(state['gpu_rng'])
b=train_step(net,opt,idx[0])
assert torch.equal(a,b)
delta=max(float((ref[k]-v.detach().cpu()).abs().max()) for k,v in net.state_dict().items())
print('replay loss diff',float((a-b).abs()),'max param delta',delta)
stats.update(seed_init='matched',sample_count=64,seconds_per_step=elapsed/80,max_param_diff=delta,replay_loss_error=float((a-b).abs()))
(out/'check.json').write_text(json.dumps(stats,indent=2))
