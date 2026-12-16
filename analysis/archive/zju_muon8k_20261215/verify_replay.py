"""Audit every replayed validation draw, including the baseline, across both arms."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

root=Path(__file__).parent
old=root.parent/'zju_lfp8k_20261215'
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
check_data=read(root/'audit-8000.json')
for k in ('init_sha256','cache_sha256','schedule_sha256','snapshots','steps_per_arm'):
    assert read(old/'audit-8000.json')[k]==check_data[k]
assert check_data['snapshots']==18
raw=read(root/'inputs/views.json')['rows']
samples={'train':[r['key'] for r in raw if r['split']=='train' and r['view']==0],
         'val':[r['key'] for r in raw if r['split']=='val']}
assert len(samples['train'])==24 and len(samples['val'])==12
assert not set(samples['val'])&set(samples['train'])
keys=['objective','global','foreground','background']
steps=[120]+list(range(1000,8001,1000))
mismatch=[]
new_rows=[]
for arm in ['global','lfp']:
    for directory in [root,old]:
        for step in steps:
            path=directory/arm/f'step-{step:05}'
            receipt=read(path/'validation.json')
            assert receipt['step']==step
            assert receipt['state_sha']==sha(path/'state.pt')
            assert receipt['adapter_sha']==sha(path/'pytorch_lora_weights.safetensors')
    df=pd.read_csv(root/f'replay-{arm}.csv')
    assert len(df)==1344 and (df.arm==arm).all()
    assert np.isfinite(df[keys].to_numpy()).all()
    np.testing.assert_allclose(df.objective,(df.foreground+df.background)/2 if arm=='lfp' else df['global'],rtol=1e-6,atol=1e-9)
    for step in [2000,8000]:
        for method,base in [('AdamW',old),('Muon',root)]:
            expected=read(base/arm/f'step-{step:05}/validation.json')['metrics']['records']
            cond=df[(df.step==step)&(df.optimizer==method)]
            for split,which,offset,n in [('original','val',700000,1),('fresh','val',900000,4),('train','train',800000,1)]:
                rows=cond[cond.split==split]
                slots={(key,t,offset+rep*1000+4*i+z) for i,key in enumerate(samples[which]) for z,t in enumerate([125,375,625,875]) for rep in range(n)}
                assert len(rows)==len(slots) and set(zip(rows.key,rows['index'],rows.seed))==slots
                if split=='original':
                    a=rows.sort_values(['key','index'])[keys].values
                    b=pd.DataFrame(expected).sort_values(['key','index'])[keys].values
                    mismatch.append(abs(a-b).max())
            assert len(cond)==336
        for split in ['original','fresh']:
            z=df[(df.step==step)&(df.split==split)].groupby(['key','optimizer']).objective.mean().unstack()
            assert not z.isna().to_numpy().any() and len(z)==12
            rng=np.random.default_rng(23)
            indices=np.concatenate([rng.choice(np.flatnonzero(z.index.str.startswith(f'pattern{i}_')),size=(10000,3)) for i in range(16,20)],axis=1)
            a,b=z.AdamW.values,z.Muon.values
            d=(b-a).mean()/a.mean()
            distr=(b-a)[indices].mean(1)/a[indices].mean(1)
            ci=np.percentile(distr*100,[2.5,97.5])
            new_rows.append(dict(arm=arm,step=step,noise=split,AdamW=a.mean(),Muon=b.mean(),Muon_lower=(b<a).sum(),
                                 change_pct=d*100,ci_lo=ci[0],ci_hi=ci[1]))
assert max(mismatch)<1e-6
result=dict(momentum_check='passed',train_snapshots=18,baseline_snapshots=18,validation_images=12,
            original_draws=384,additional_draws=1536,train_draws=768,max_validation_difference=float(max(mismatch)),
            code=(root/'code_version.txt').read_text().strip())
print(result)
(root/'verified.json').write_text(json.dumps(result,indent=2))
evidence=pd.DataFrame(new_rows)
evidence.to_csv(root/'paired-intervals.csv',index=False)
print(evidence.round(6).to_string(index=False))
