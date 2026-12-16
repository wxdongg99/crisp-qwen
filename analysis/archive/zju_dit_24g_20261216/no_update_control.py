"""Four single-image steps. Benchmark only, never export parameters or mutate checkpoints."""
import os, sys, time, json, statistics, resource, subprocess, atexit
from pathlib import Path
import torch, diffusers, psutil
from diffusers import QwenImage21Transformer2DModel, FlowMatchEulerDiscreteScheduler
from safetensors.torch import load_file
from zju_flow import FlowStep, model_with_lora

out=Path(__file__).resolve().parent
mode='no_update_control'
cpu=False
ada=mode.endswith('ada')
ckpt=True
assert torch.cuda.device_count()==1
if cpu:
    assert psutil.virtual_memory().available>145*2**30
torch.manual_seed(23)
M=os.environ['M']
bank=load_file(str(out/'inputs.safetensors'))
sched=FlowMatchEulerDiscreteScheduler.from_pretrained(M,subfolder='scheduler',local_files_only=True)
ts=sched.timesteps.cuda()/1000
sigmas=sched.sigmas.to('cuda',torch.bfloat16)
gen=torch.Generator(device='cuda')
def data(j):
    t=(125,375,625,875)[j]
    parts=[bank[k][j:j+1].cuda() for k in ('condition','target','prompt','mask')]
    noise=torch.randn((1,64,256),device='cuda',dtype=torch.bfloat16,generator=gen.manual_seed(230_000_000+j)).transpose(1,2)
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
net=QwenImage21Transformer2DModel.from_pretrained(M,subfolder='transformer',torch_dtype=torch.bfloat16,local_files_only=True)
net.requires_grad_(True).cuda().train()
net.enable_gradient_checkpointing()
named=dict(net.named_parameters())
params=list(named.values())
assert sum(p.numel() for p in params)==7115124736 and all(p.dtype==torch.bfloat16 for p in params)
lr=3.e-4
info.update(optimizer='torch.optim.Adafactor in backward, stochastic BF16 rounding',relative_lr=lr,
            trainable=sum(p.numel() for p in params),tensors=len(params),dtypes=['torch.bfloat16'])
flow=FlowStep(net,bank,'global')
rng=torch.Generator(device='cuda').manual_seed(2387)
# A zero-sized placeholder per parameter keeps only FP32 Adafactor state between steps.
# Only the current parameter and gradient are materialized in FP32.
slots={p:torch.nn.Parameter(torch.empty(0,device=p.device,dtype=torch.float32)) for p in params}
opts={p:torch.optim.Adafactor([s],lr=lr,weight_decay=1e-4,foreach=False) for p,s in slots.items()}
trace={}
changed={}
def fingerprint(p):
    g=p.grad
    trace[p]=(g.float().norm(),g.flatten()[::max(1,g.numel()//2048)].clone())
def fingerprints():
    assert len(trace)==len(params) and all(p.grad is None for p in params)
    return torch.stack([trace[p][0] for p in params]),torch.cat([trace[p][1] for p in params])
def run(j):
    t0=stamp()
    result=flow.compute(data(j),reference=True)
    t1=stamp()
    result[0].backward()
    t2=stamp()
    assert result.isfinite().all()
    return result.detach(),t1-t0,t2-t1

@torch.no_grad()
def backward_only(p):
    assert p not in trace
    fingerprint(p)
    p.grad=None
# Capture the loss and gradient signatures with deferred/no updates at the original weights.
handles=[p.register_post_accumulate_grad_hook(backward_only) for p in params]
ref,_,_=run(0)
refn,refg=fingerprints()
checks=[]
for k in range(3):
    trace.clear()
    ref2,_,_=run(0)
    refn2,refg2=fingerprints()
    row=dict(loss_max_abs=float((ref-ref2).abs().max()),gradient_norms_max_abs=float((refn-refn2).abs().max()),sampled_gradients_max_abs=float((refg-refg2).abs().max()))
    checks.append(row)
    print('control no updates',row)
close()
(out/'no_update_control.json').write_text(json.dumps(checks,indent=2)+'\n')
