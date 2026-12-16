"""Read FP32 LoRA checkpoints without allocating dense 4096x4096 products."""
import csv,hashlib,math,json
from pathlib import Path
import torch
r=Path(__file__).parent
baseline=r.parent/'zju_lfp8k_20261215'
rows=[]
for arm in ('global','lfp'):
 for step in [120,*range(1000,8001,1000)]:
  if not (r/arm/f'step-{step:05}/validation.json').is_file():break
  for folder,method in ((baseline,'AdamW'),(r,'Muon')):
   d=folder/arm/f'step-{step:05}'
   v=json.loads((d/'validation.json').read_text())
   s=torch.load(d/'state.pt',map_location='cpu',weights_only=True)
   assert v['state_sha']==hashlib.sha256((d/'state.pt').read_bytes()).hexdigest()
   assert s['config']['optimizer']==method
   assert s['config']['rank']==s['config']['alpha']==8
   weights=s['trainable']
   akeys=[k for k in weights if '.lora_A.' in k]
   keys=[k.replace('.lora_A.','.lora_B.') for k in akeys]
   assert len(keys)==128
   a=torch.stack([weights[k] for k in akeys]).double()
   b=torch.stack([weights[k] for k in keys]).double()
   # ||BA||_F^2 = trace(AA^T B^T B).
   squared=((a@a.mT)*(b.mT@b)).sum((1,2))
   assert squared.min()>0
   record=dict(arm=arm,step=step,optimizer=method,
               A_norm=a.norm().item(),B_norm=b.norm().item(),
               combined_norm=math.sqrt(float(squared.sum())),median_matrix_norm=squared.sqrt().median().item(),
               peak_mib=v['peak_mib'],training_state_bytes=(d/'state.pt').stat().st_size)
   rows.append(record)
with (r/'weight_norms.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]))
 w.writeheader()
 w.writerows(rows)
for a,b in zip(rows[::2],rows[1::2]):
 print(a['arm'],a['step'],*[round(z['combined_norm'],3) for z in (a,b)],'ratio',round(b['combined_norm']/a['combined_norm'],3))
