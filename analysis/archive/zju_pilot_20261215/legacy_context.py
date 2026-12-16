import hashlib, csv, os, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
p=Path(os.environ['A'])
base=Path(os.environ['Z'])/'data/fabric/train/good/all'
names=sorted(base.glob('*.jpg'))
ownership={}
for k in range(16,20):
    for name in json.load(open(Path(os.environ['RAW'])/f'ImageSets/Patterns/pattern{k}.json'))['normal']['train']:
        ownership[name]=k
legend=[ownership[x.stem] for x in names]; print('normal base ids',legend,flush=True)
items=[]
for k in range(16,20):
    d=Path.home()/f'stageA_gen_normal_20k/generated_dataset/fabric/pattern{k}'
    mapping=[hashlib.sha256((d/f'ori/{i}.jpg').read_bytes()).digest() for i in range(16)]
    for i in range(500):
        assert hashlib.sha256((d/f'ori/{i}.jpg').read_bytes()).digest()==mapping[i%16]
        x,y,r=[np.asarray(Image.open(d/f'{folder}/{i}.jpg').convert('L')).astype('float32') for folder in ('ori','image','recon')]
        m=np.asarray(Image.open(d/f'mask/{i}.jpg').convert('L'))>127
        far=np.asarray(Image.fromarray(m.astype('uint8')).filter(ImageFilter.MaxFilter(17)))==0
        items.append(dict(cls=k,id=i,assumed_base_pattern=legend[i%16],match=k==legend[i%16],pixels=int(m.sum()),
            inside=float(np.abs(x-y)[m].mean()) if m.any() else None,far=float(np.abs(x-y)[far].mean()) if far.any() else None,
            recon_far=float(np.abs(x-r)[far].mean()) if far.any() else None))
with (p/'legacy_context.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
for k in (16,17,18,19,None):
 v=[r for r in items if k is None or r['cls']==k]
 print(k,len(v),sum(i['match'] for i in v),{col:np.mean([i[col] for i in v if i[col]!=None]).item() for col in ('inside','far','recon_far')},flush=True)
