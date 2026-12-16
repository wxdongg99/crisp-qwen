"""Four single-image steps. Benchmark only, never export parameters or mutate checkpoints."""
import os, sys, time, json, statistics, resource, subprocess, atexit
from pathlib import Path
import torch, diffusers, psutil
from diffusers import QwenImage21Transformer2DModel, FlowMatchEulerDiscreteScheduler
from safetensors.torch import load_file
from zju_flow import FlowStep, model_with_lora

out=Path(__file__).resolve().parent
mode='fullgpu'
cpu=False
ada=mode.endswith('ada')
ckpt=True
assert torch.cuda.device_count()==1
if cpu:
    assert psutil.virtual_memory().available>145*2**30
torch.manual_seed(23)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_cudnn_sdp(False)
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
trace.clear()
ref2,_,_=run(0)
refn2,refg2=fingerprints()
print("control ref vs ref", (ref-ref2).abs().max().item(),(refn-refn2).abs().max().item(),(refg-refg2).abs().max().item())
assert torch.equal(ref,ref2) and torch.equal(refn,refn2) and torch.equal(refg,refg2)
for h in handles: h.remove()
trace.clear()
print('preflight',ref.tolist(),float(refn.norm()),mem())
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

@torch.no_grad()
def local_step(p):
    assert p not in trace
    fingerprint(p)
    s=slots[p]
    s.set_(p.detach().float())
    s.grad=p.grad.float()
    p.grad=None
    opts[p].step()
    s.grad=None
    # BF16 uses the upper 16 bits of an IEEE FP32. Dither the low bits before truncation.
    # This keeps sub-ULP updates unbiased even without a persistent full-size FP32 master.
    bits=s.detach().view(torch.int32)
    bits.add_(torch.randint(65536,bits.shape,dtype=torch.int32,device=bits.device,generator=rng)).bitwise_and_(-65536)
    new=s.detach().bfloat16()
    changed[p]=torch.count_nonzero(p!=new)
    p.copy_(new)
    s.set_(torch.empty(0,device=p.device,dtype=torch.float32))
handles=[p.register_post_accumulate_grad_hook(local_step) for p in params]
for j in range(4):
    trace.clear()
    changed.clear()
    result,fw,bw=run(j)
    norms,grads=fingerprints()
    assert torch.isfinite(norms).all() and torch.isfinite(grads).all()
    if j==0:
        info['first_step_ref_check']=dict(loss_max_abs=float((result-ref).abs().max()),
           gradient_norms_max_abs=float((norms-refn).abs().max()),sampled_gradients_max_abs=float((grads-refg).abs().max()),sample_size=refg.numel())
        print('vs no-update backward',info['first_step_ref_check'])
        torch.testing.assert_close(result,ref)
        torch.testing.assert_close(norms,refn,atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(grads,refg,atol=1e-6,rtol=1e-5)
    counts=torch.stack([changed[p] for p in params]).tolist()
    blocks=sorted({int(k.split('.')[1]) for k,c in zip(named,counts) if c and k.startswith('transformer_blocks.')})
    assert len(blocks)==32 and all(s.numel()==0 for s in slots.values())
    assert all(int(opt.state[slots[p]]['step'].item())==j+1 for p,opt in opts.items())
    row=dict(step=j+1,global_fg_bg=result.tolist()[1:],grad_norm=float(norms.norm()),fw_s=fw,bw_and_opt_s=bw,step_s=fw+bw,**mem(),
             params_changed=sum(counts),tensors_changed=sum(c>0 for c in counts),blocks_changed=len(blocks))
    print(row)
    info['steps'].append(row)
# Check all weights in slices so post-validation doesn't introduce a large allocation.
assert torch.stack([torch.isfinite(x).all() for p in params for x in p.detach().view(-1).split(2**23)]).all()
state=[v for p,opt in opts.items() for k,v in opt.state[slots[p]].items() if k!='step']
assert all(v.is_cuda and v.dtype==torch.float32 for v in state)
info.update(optimizer_states=len(opts),state_MiB=sum(v.numel()*v.element_size() for v in state)/2**20,
            blocks_changed=blocks,median_s_2_4=statistics.median(s['step_s'] for s in info['steps'][1:]),**mem())
close()
used=[int(s.split(',')[1]) for s in raw.read_text().splitlines() if s.startswith(str(os.getpid())+',') and s.split(',')[1].strip().isdigit()]
info.update(smi_peak_process_GiB=max(used)/1024 if used else None)
(out/(mode+'.json')).write_text(json.dumps(info,indent=2)+'\n')
print('verified', {k:v for k,v in info.items() if k!='steps'})
