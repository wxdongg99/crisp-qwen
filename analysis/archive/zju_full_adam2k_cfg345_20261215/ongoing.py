import os,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image,ImageFilter
root=Path(os.environ['F']); source=Path(os.environ['G'])
meta={row['key']:row for row in json.loads((source/'data/manifest.json').read_text())}
rows=defaultdict(dict)
for part in ['probe0','probe1','bank0','bank1']:
 d=root/part
 for line in (d/'records.jsonl').read_text().splitlines():
  if not line.endswith('}'):continue
  rec=json.loads(line)
  k=rec['key']
  scale=int(rec['scale'])
  assert scale not in rows[k] and scale in (3,4,5) and rec['calls']==[40,40]
  assert all(meta[k][m]==rec[m] for m in ['seed','guide_sha','mask_sha'])
  f=d/f'cfg-{scale}'/(k+'.png')
  assert hashlib.sha256(f.read_bytes()).hexdigest()==rec['sha256']
  rows[k][scale]=f
complete=[k for k in rows if len(rows[k])==3]
def measure(k):
 d=source/'data/pairs'/k
 mask=Image.open(d/'mask.png')
 fg=np.array(mask)>0
 far=np.array(mask.filter(ImageFilter.MaxFilter(17)))==0
 base=np.asarray(Image.open(d/'base.png'),dtype='float32').mean(2)
 vals=[]
 for s in [3,4,5]:
  rgb=np.asarray(Image.open(rows[k][s]).convert('RGB'),dtype='float32')
  diff=np.abs(rgb.mean(2)-base)
  vals.append([float(diff[fg].mean()),float(diff[far].mean()),float(rgb.std()==0)])
 return vals
with ThreadPoolExecutor(max_workers=5) as pool:mat=np.asarray(list(pool.map(measure,complete)))
summary=dict(verified_files=sum(len(d) for d in rows.values()),fully_paired=len(complete),n=Counter(meta[k]['label'] for k in complete),inside=mat[:,:,0].mean(0).tolist(),far=mat[:,:,1].mean(0).tolist(),constant=mat[:,:,2].sum(0).tolist(),far_over10=(mat[:,:,1]>10).sum(0).tolist())
print(summary)
(root/'review'/f"partial_{len(complete)}.json").write_text(json.dumps(summary,indent=2))
