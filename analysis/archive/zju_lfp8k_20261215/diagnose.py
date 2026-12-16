"""Post-hoc diagnostic. Apply the same official forward to clean support and fixed validation views."""
from pathlib import Path
import csv
import json
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from safetensors.torch import load_file
from zju_flow import FlowStep,model_with_lora
from zju_lfp import digest
from statistics import mean

root=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
cfg=read(root/'lfp/config.json')
info=read(root/'inputs/views.json')
rows=info['rows']
bank=load_file(root/'features.safetensors')
assert digest(root/'features.safetensors')==cfg['cache_sha']
assert digest(root/'inputs/views.json')==cfg['views_sha']
assert cfg['steps']==8000
idx=[i for i,r in enumerate(rows) if r['view']==0]
assert len(idx)==36
gen=torch.Generator(device='cuda')
torch.use_deterministic_algorithms(True)
torch.utils.deterministic.fill_uninitialized_memory=False
torch.manual_seed(cfg['seed'])
sched=FlowMatchEulerDiscreteScheduler.from_pretrained(cfg['model'],subfolder='scheduler')
times=sched.timesteps.cuda()/1000
sigmas=sched.sigmas.to('cuda',torch.bfloat16)
model,params=model_with_lora(cfg['model'])
model.eval()
fields=['objective','global','foreground','background']
metrics=[]
allrows=[]
for arm in ('lfp','global'):
    flow=FlowStep(model,bank,arm)
    for step in [120,2000,4000,8000]:
        d=root/arm/f'step-{step:05}'
        receipt=read(d/'validation.json')
        assert digest(d/'state.pt')==receipt['state_sha']
        state=torch.load(d/'state.pt',map_location='cpu',weights_only=True)
        assert state['step']==step and state['config']['objective']==arm
        assert params.keys()==state['trainable'].keys()
        for k,p in params.items():p.data.copy_(state['trainable'][k])
        ref={(r['key'],r['index']):r for r in receipt['metrics']['records']}
        maxdiff=0
        scores=[]
        with torch.no_grad():
            for row_id,i in enumerate(idx):
                r=rows[i]
                split=r['split']
                assert split in ('train','val')
                batch=[bank[key][i:i+1].cuda() for key in ('condition','target','prompt','mask')]
                for j,t in enumerate(cfg['validation_indices']):
                    seed=(700000+4*(row_id-24)+j if split=='val' else 800000+4*row_id+j)
                    noise=torch.randn((1,64,256),device='cuda',dtype=torch.bfloat16,generator=gen.manual_seed(seed)).transpose(1,2)
                    stats=flow.compute(batch+[noise,times[t:t+1],sigmas[t:t+1]],reference=True)
                    assert torch.isfinite(stats).all()
                    result=dict(arm=arm,step=step,key=r['key'],split=split,index=t,seed=seed,**dict(zip(fields,stats.tolist())))
                    if split=='val':
                        source=ref[r['key'],t]
                        maxdiff=max(maxdiff,max(abs(source[k]-result[k]) for k in fields))
                    scores.append(result)
        if maxdiff>1e-5:raise ValueError(f'Validation replay mismatch {arm} {step}: {maxdiff}')
        allrows.extend(scores)
        for split in ('train','val'):
            selected=[v for v in scores if v['split']==split]
            assert len(selected)==(96 if split=='train' else 48)
            m=dict(arm=arm,step=step,split=split,count=len(selected),max_validation_delta=maxdiff,
                   **{k:mean(v[k] for v in selected) for k in fields})
            metrics.append(m)
            print(m,flush=True)
for filename,records in [('fit_check.csv',metrics),('fit_per_image.csv',allrows)]:
    with (root/filename).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)
