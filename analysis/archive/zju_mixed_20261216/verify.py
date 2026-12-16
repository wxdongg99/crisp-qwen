from pathlib import Path
from bs4 import BeautifulSoup
import os,hashlib,base64,subprocess,json,re,csv
from collections import Counter
p=Path(os.environ['MX'])
f=Path(os.environ['F'])
read=lambda q:json.loads(q.read_text())
h=BeautifulSoup((p/'GALLERY.html').read_text(),'html.parser')
code=h.find('script').string
subprocess.run(['node','--check'],input=code,text=True,check=True)
cases=json.JSONDecoder().raw_decode(code.split('const all=',1)[1])[0]
assert len(cases)==32
old={r['key']:r for r in read(f/'sets/manifest.json')}
new={r['key']:r for r in read(p/'data/manifest.json')}
for c in cases:
 k=c['key']
 assert c['target']==new[k]['label'] and c['source']==new[k]['base_pattern']
 assert len(c['images'])==2
 for mode,ims in enumerate(c['images']):
  assert len(ims)==5
  r=new[k] if mode else old[k]
  for j,s in enumerate([3,4,5]):
   pic=p/('adam_2k_sweep' if s==3 else 'adam_2k_45')/f'cfg-{s}'/(k+'.png') if mode else f/f'sets/cfg-{s}/fabric'/r['label']/'image'/(str(r['number'])+'.png')
   assert base64.b64decode(ims[j+2].split(',')[1])==pic.read_bytes()
for link in h.select('a[href]'):assert (p/link['href']).exists()
for fp in ['docs/ZJU_CFG345.md','docs/ZJU_MASK500.md']:
 for part in re.findall(r'```bash\n(.*?)\n```',Path(fp).read_text(),re.S):subprocess.run(['bash','-n'],input=part,check=True,text=True)
for src in [Path('scripts/zju_gallery.html').read_text()]:
 subprocess.run(['node','--check'],input=src.split('<script>')[1].split('</script>')[0],text=True,check=True)
print('Checked all 192 embedded before/after outputs and gallery controls, links and documentation syntax')
for tag,bank in [('old',old),('new',new)]:
 table={}
 for row in bank.values():table.setdefault(row['base_sha'],Counter()).update([row['label']])
 print(tag,'training-label majority assignment using base only',sum(max(z.values()) for z in table.values()),'of',len(bank))
