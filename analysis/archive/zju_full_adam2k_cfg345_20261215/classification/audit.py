import base64,hashlib,io,json,subprocess
import numpy as np,pandas as pd
from pathlib import Path
from bs4 import BeautifulSoup
from PIL import Image
root=Path(__file__).parent
read=lambda p:json.loads(p.read_text())
r=read(root/'verified.json')
assert r['runs']==20 and r['steps']==1000000 and r['gpu_logit_max_delta']==0
rows=read(root/'inputs/test_rows.json')
cache=np.load(root/'inputs/test.npy')
check=pd.read_csv(root/'precision_check.csv')
assert len(check)==20 and check.fp32_cpu_changes.sum()==0 and check.tf32_cpu_changes.sum()==2
p=pd.read_csv(root/'per_seed.csv')
d=pd.read_csv(root/'predictions.csv',dtype={'image':str})
assert len(d)==2400 and len(p)==80
assert len(d[d.prediction!=d.cpu_prediction])==2
assert len(d[(d.group=='holdout')&(d.prediction!=d.cpu_prediction)])==1
for row in pd.read_csv(root/'summary.csv').itertuples():
 v=p[(p.method==row.method)&(p.group==row.group)][row.metric]
 assert len(v)==5 and abs(v.mean()-row.mean)<1e-12 and abs(v.std()-row.sd)<1e-12
for filename in ['REPORT.html','CASES.html']:
 page=BeautifulSoup((root/filename).read_text(),'html.parser')
 for a in page.select('a[href]'):
  path=a['href']
  if path.startswith('#'):assert page.find(id=path[1:])
  else:assert (root/path).is_file(),path
 if filename=='CASES.html':
  code=page.find('script').string
  subprocess.run(['node','--check'],input=code,text=True,check=True)
  items=json.JSONDecoder().raw_decode(code.split('const data=',1)[1])[0]
  assert len(items)==84
  count=0
  for obj in items:
   for group in ('raw','filled'):
    if group not in obj:continue
    split=obj['group'] if group=='raw' else 'filled'
    j=next(j for j,row in enumerate(rows) if row['key']==obj['key'] and row['split']==split)
    image=np.array(Image.open(io.BytesIO(base64.b64decode(obj[group]['source'].split(',')[1]))))
    assert np.array_equal(image,cache[j]) and obj['label']==rows[j]['label']
    for method,classes in obj[group]['predictions'].items():
     expected=d[(d.method==method)&(d.group==split)&(d.image==obj['key'])].sort_values('seed')
     assert len(classes)==5 and expected.prediction.tolist()==classes
     count+=len(classes)
  assert count==2400
 else:
  assert len(page.select('.matrix'))==4
  print([h.get_text() for h in page.select('h2')])
 print(filename,'OK')
print('All input cases, predictions, links and seed summaries verified')
