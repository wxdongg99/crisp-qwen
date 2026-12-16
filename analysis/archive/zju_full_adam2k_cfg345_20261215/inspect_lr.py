from pathlib import Path
import sys,torch,json,numpy as np
r=Path(__file__).resolve().parent
log=[]
for f in sorted((r/'localization').glob('cfg-*/*/last.pt')):
 ck=torch.load(f,map_location='cpu',weights_only=True)
 epoch=ck['epoch']; key=f.parent.relative_to(r/'localization')
 assert ck['scheduler']['last_epoch']==epoch
 rates=ck['learning_rates']; expected=([1e-4]*16+[2e-5]*2+[4e-6]*2)
 np.testing.assert_allclose(rates,expected[:epoch],rtol=1e-12)
 lr=ck['optimizer']['param_groups'][0]['lr']
 np.testing.assert_allclose(lr,expected[min(19,epoch)],rtol=1e-12)
 assert all(int(v['step'])==epoch*500 for v in ck['optimizer']['state'].values())
 prior=r/'scheduler_precheck/localization'/key/'last.pt'
 delta=None
 if prior.exists():
  old=torch.load(prior,map_location='cpu',weights_only=True)
  n=min(len(old['loss']),len(ck['loss']))
  delta=float(np.max(np.abs(np.array(ck['loss'][:n])-old['loss'][:n])))
  assert delta==0
  del old
 rec=dict(run=str(key),epoch=epoch,updates=epoch*500,scheduler=ck['scheduler']['last_epoch'],lr=lr,prior_max_delta=delta)
 print(rec,flush=True);log.append(rec)
 del ck
(r/'learning_rates.json').write_text(json.dumps(log,indent=2))
