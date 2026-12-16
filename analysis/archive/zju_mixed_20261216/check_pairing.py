from pathlib import Path
import os,json,csv,hashlib
from collections import Counter
from zju_maskbank import validate_rotation
p=Path(os.environ['MX'])
f=Path(os.environ['F'])
g=Path(os.environ['G'])
read=lambda f:json.loads(f.read_text())
ldm=list(csv.DictReader((p/'ldm_normal_20k.csv').open()))
ref={(r['pattern'],int(r['filename'].split('.')[0])):r['base_id']+'.jpg' for r in ldm}
old=read(f/'sets/manifest.json')
new=read(p/'data/manifest.json')
assert len(ref)==len(old)==len(new)==2000
assert validate_rotation(old)=='matched' and validate_rotation(new)=='mixed'
assert [r['key'] for r in read(g/'data/preview.json')]==[r['key'] for r in read(p/'data/preview.json')]
pairs=[]
for r,s in zip(old,new):
 assert all(r[k]==s[k] for k in ['key','label','number','caption','mask','mask_sha','mask_file_sha','seed'])
 assert ref[s['label'],s['number']]==s['base']
 assert (r['base']==s['base'])==(r['base_sha']==s['base_sha'])==(r['guide_sha']==s['guide_sha'])
 pairs.append(dict(key=r['key'],label=r['label'],old_normal=r['base'],new_normal=s['base'],source=s['base_pattern'],mask=r['mask'],seed=r['seed'],ldm_normal=ref[s['label'],s['number']]))
with (p/'pairs.csv').open('w') as out:
 w=csv.DictWriter(out,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
stats=dict(ldm_exact=len(pairs),unchanged=sum(r['new_normal']==r['old_normal'] for r in pairs),
           new_match=sum(r['label']==r['source'] for r in pairs),pool=Counter(r['new_normal'] for r in pairs),
           targets={label:Counter(r['source'] for r in pairs if r['label']==label) for label in sorted(set(r['label'] for r in pairs))})
print(stats)
(p/'pairing.json').write_text(json.dumps(stats,indent=2))
