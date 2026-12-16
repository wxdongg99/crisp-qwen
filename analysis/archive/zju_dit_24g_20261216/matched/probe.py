"""Deterministic single-image steps. Benchmark only, never export parameters or mutate checkpoints."""
import os, sys, time, json, statistics, resource, subprocess, atexit
from pathlib import Path
import torch, diffusers, psutil
from diffusers import QwenImage21Transformer2DModel, FlowMatchEulerDiscreteScheduler
from safetensors.torch import load_file
from zju_flow import FlowStep, model_with_lora

out=Path(__file__).resolve().parent
mode=sys.argv[1]
assert mode in ('lora','last2','last3','last4ada','fullcpu')
cpu=mode=='fullcpu'
ada=mode.endswith('ada')
ckpt=mode in ('fullcpu','last3','last4ada')
assert torch.cuda.device_count()==1
if cpu:
    assert psutil.virtual_memory().available>145*2**30
torch.use_deterministic_algorithms(True)
torch.utils.deterministic.fill_uninitialized_memory=False
torch.manual_seed(23)
steps=4 if mode in ("fullcpu","last3","last4ada") else 16
M=os.environ['M']
bank=load_file(str(out/'inputs.safetensors'))
sched=FlowMatchEulerDiscreteScheduler.from_pretrained(M,subfolder='scheduler',local_files_only=True)
ts=sched.timesteps.cuda()/1000
sigmas=sched.sigmas.to('cuda',torch.bfloat16)
gen=torch.Generator(device='cuda')
def data(j):
    seed=230_000_000+j
    j=j%4
    t=(125,375,625,875)[j]
    parts=[bank[k][j:j+1].cuda() for k in ('condition','target','prompt','mask')]
    noise=torch.randn((1,64,256),device='cuda',dtype=torch.bfloat16,generator=gen.manual_seed(seed)).transpose(1,2)
    return parts+[noise,ts[t:t+1],sigmas[t:t+1]]
def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()
def mem():
    return dict(alloc_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                host_peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
raw=out/(mode+'.gpu.csv')
f=open(raw,'w')
sampler=subprocess.Popen(['nvidia-smi','-i','0','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits','-lms','100'],stdout=f)
def close():
    if sampler.poll() is None:
        sampler.terminate()
        sampler.wait()
    f.close()
atexit.register(close)
info=dict(mode=mode,pid=os.getpid(),gradient_checkpointing=ckpt,device=torch.cuda.get_device_name(),
          torch=torch.__version__,diffusers=diffusers.__version__,threads=torch.get_num_threads(),
          free_start_GiB=torch.cuda.mem_get_info()[0]/2**30,steps=[])
print('starting',info)
if mode=='lora':
    net, named=model_with_lora(M)
else:
    net=QwenImage21Transformer2DModel.from_pretrained(M,subfolder='transformer',torch_dtype=torch.bfloat16,local_files_only=True)
    net.requires_grad_(cpu)
    if not cpu:
        for b in net.transformer_blocks[-int(mode[4]):]:
            b.float().requires_grad_(True)
    net.cuda().train()
    named={k:p for k,p in net.named_parameters() if p.requires_grad}
    assert sum(p.numel() for p in net.parameters())==7115124736
    assert all('lora_' not in k for k in named)
if ckpt: net.enable_gradient_checkpointing()
params=list(named.values())
info.update(trainable=sum(p.numel() for p in params),tensors=len(params),dtypes=sorted(set(str(p.dtype) for p in params)))
print(info,mem())
flow=FlowStep(net,bank,'global')
if cpu:
    masters=[torch.nn.Parameter(p.detach().cpu().float()) for p in params]
    mapping={id(p):m for p,m in zip(params,masters)}
    def offload(p):
        m=mapping[id(p)]
        assert p.grad is not None and m.grad is None
        m.grad=p.grad.detach().cpu().float()
        p.grad=None
    handles=[p.register_post_accumulate_grad_hook(offload) for p in params]
else:
    masters=params
assert all(m.dtype==torch.float32 for m in masters)
lr=0.001 if ada else (1e-4 if mode=='lora' else 5e-6)
if ada: opt=torch.optim.Adafactor(masters,lr=lr,weight_decay=1e-4,foreach=False)
else: opt=torch.optim.AdamW(masters,lr=lr,fused=True,weight_decay=1e-4)
info.update(optimizer=type(opt).__name__,lr=lr)
print('ready',mem())
def sample():
    # A small, uniformly strided view from each trainable tensor in compute precision.
    return [p.detach().view(-1)[::max(1,p.numel()//2048)].bfloat16().clone() for p in params]
initial=sample()
for j in range(steps):
    opt.zero_grad(set_to_none=True)
    start=stamp()
    result=flow.compute(data(j),reference=True)
    fw=stamp()
    result[0].backward()
    bw=stamp()
    assert all(m.grad is not None for m in masters)
    if cpu: assert all(p.grad is None for p in params)
    norm=torch.nn.utils.clip_grad_norm_(masters,1.,foreach=True,error_if_nonfinite=True)
    opt.step()
    upd=stamp()
    if cpu:
        with torch.no_grad():
            for p,m in zip(params,masters):
                p.copy_(m.bfloat16())
    end=stamp()
    row=dict(step=j+1,global_fg_bg=result.detach().tolist()[1:],grad_norm=float(norm),fw_s=fw-start,bw_s=bw-fw,opt_s=upd-bw,sync_weights_s=end-upd,step_s=end-start,**mem())
    assert result.isfinite().all() and len(opt.state)==len(params)
    print(row)
    info['steps'].append(row)
    del result
assert all(int(v['step'].item())==steps for v in opt.state.values())
final=sample()
assert torch.stack([v.isfinite().all() for v in final]).all()
diff=torch.stack([torch.count_nonzero(x!=y) for x,y in zip(initial,final)]).tolist()
blocks=sorted({int(k.split('.')[1]) for k,c in zip(named,diff) if c and k.startswith('transformer_blocks.')})
assert len(blocks)==(32 if cpu or mode=='lora' else int(mode[4]))
info.update(sample_changed=sum(diff),sample_total=sum(x.numel() for x in initial),blocks_changed=blocks,
            optimizer_states=len(opt.state),median_s=statistics.median(s['step_s'] for s in info['steps'][steps//4:]),**mem())
close()
used=[int(s.split(',')[1]) for s in raw.read_text().splitlines() if s.startswith(str(os.getpid())+',') and s.split(',')[1].strip().isdigit()]
info.update(smi_peak_process_GiB=max(used)/1024 if used else None)
(out/(mode+'.json')).write_text(json.dumps(info,indent=2)+'\n')
print('verified', {k:v for k,v in info.items() if k!='steps'})
