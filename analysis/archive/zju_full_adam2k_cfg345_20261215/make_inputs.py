import os,hashlib,json
from collections import Counter
from pathlib import Path
from PIL import Image
import numpy as np
from zju_pairs import fingerprint, mark,prompt_for
read=lambda f:json.loads(f.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
r,g,b,w,m,z,raw=[Path(os.environ[k]) for k in ('F','G','B','W','MASKS','Z','RAW')]
cfg=read(w.parent/'config.json')
assert (cfg['optimizer'],cfg['objective'],cfg['rank'])==('AdamW','global',8)
v=read(w/'validation.json')
assert v['step']==2000 and v['adapter_sha']==sha(w/'pytorch_lora_weights.safetensors')==read(g/'audit.json')['weights']['adam_2k']
src=read(g/'data/manifest.json')
preview=read(g/'data/preview.json')
bykey={x['key']:x for x in src}
assert len(src)==len(bykey)==2000 and len(preview)==32
assert all(bykey[x['key']]==x for x in preview)
covered={r['key'] for r in preview}
ids={f'pattern{i}':set(read(raw/f'ImageSets/Patterns/pattern{i}.json')['normal']['train']) for i in range(16,20)}
for x in src:
 label=x['label']; k=x['key']; n=x['number']; folder=g/'data/pairs'/k
 assert k==f'{label}_{n:03}' and 0<=n<500 and x['seed']==420000+int(label[-2:])*1000+n
 assert x['caption']==prompt_for(label)
 mask=m/'fabric'/label/f'{n}.jpg'
 base=z/'data/fabric/train/good/all'/x['base']
 assert base.stem in ids[label] and sha(base)==x['base_file_sha'] and sha(mask)==x['mask_file_sha']
 a=np.array(Image.open(mask).convert('L'))>=128
 assert hashlib.sha256(a.tobytes()).hexdigest()==x['mask_sha'] and np.array_equal(np.array(Image.open(folder/'mask.png'))>0,a)
 bg=Image.open(base).convert('RGB')
 assert fingerprint(bg)==fingerprint(Image.open(folder/'base.png'))==x['base_sha']
 assert fingerprint(mark(bg,a))==x['guide_sha']==fingerprint(Image.open(folder/'guide.png'))
print('validated',len(src),'binary shapes',len({r['mask_sha'] for r in src}),'bases',Counter(x['base'] for x in src))
assert len(set(x['seed'] for x in src))==2000
out={}
for name,rows in [('probe',preview),('bank',[x for x in src if x['key'] not in covered])]:
 groups=[[x for x in rows if x['label']==label] for label in ids]
 assert len({len(group) for group in groups})==1
 mixed=[x for batch in zip(*groups) for x in batch]
 for i in range(2):
  d=r/'inputs'/f'{name}{i}'
  d.mkdir(parents=True)
  d.joinpath('pairs').symlink_to(g/'data/pairs',target_is_directory=True)
  part=[row for j,row in enumerate(mixed) if (j//4)%2==i]
  assert len(part)%4==0
  dest=d/'manifest.json'; dest.write_text(json.dumps(part,indent=2))
  out[name+str(i)]=dict(n=len(part),sha256=sha(dest))
(r/'inputs/manifest.json').write_text(json.dumps(dict(weight=v['adapter_sha'],data=sha(g/'data/manifest.json'),preview=sha(g/'data/preview.json'),partitions=out),indent=2))
print(out)
