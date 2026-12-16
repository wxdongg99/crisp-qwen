from pathlib import Path
import hashlib,os,json,sys
from PIL import Image
from collections import Counter
import numpy as np
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
root,g=map(lambda x:Path(os.environ[x]),('F','G'))
keys=set()
out=[]
for i in (0,1):
 d=root/f'probe{i}'; inputs=root/'inputs'/d.name/'manifest.json'
 cfg=read(d/'launch.json')
 rows={r['key']:r for r in read(inputs)}
 assert cfg['keys']==list(rows) and cfg['weight_sha']==read(g/'audit.json')['weights']['adam_2k']
 assert cfg['scales']==[3,4,5] and cfg['steps']==40 and cfg['negative']=='' and cfg['input_sha']==sha(inputs)
 assert len(rows)==16 and not keys.intersection(rows)
 keys.update(rows)
 files=[json.loads(x) for x in (d/'records.jsonl').read_text().splitlines()]
 assert len(files)==len(set((z['key'],z['scale']) for z in files))==48
 for z in files:
  r=rows[z['key']]
  assert all(r[k]==z[k] for k in ['seed','guide_sha','mask_sha']) and z['calls']==[40,40]
  p=d/f"cfg-{z['scale']:g}"/(z['key']+'.png')
  assert sha(p)==z['sha256'] and Image.open(p).size==(256,256)
  if z['scale']==3: assert z['sha256']==sha(g/'adam_2k_sweep/cfg-3'/p.name)
 for k in rows:
  images=[d/f'cfg-{scale}'/(k+'.png') for scale in (3,4,5)]
  arrays=[np.asarray(Image.open(p).convert('RGB'),dtype='float32') for p in images]
  out.append(dict(key=k,mae34=float(abs(arrays[0]-arrays[1]).mean()),mae35=float(abs(arrays[0]-arrays[2]).mean())))
assert set(r['key'] for r in read(g/'data/preview.json'))==keys
report=dict(cases=len(keys),images=96,byte_exact_cfg3=len(keys),changed_3_to_4=sum(r['mae34']>0 for r in out),
            changed_3_to_5=sum(r['mae35']>0 for r in out),checks=out)
(root/'preview_verified.json').write_text(json.dumps(report,indent=2))
print({k:v for k,v in report.items() if k!='checks'})
