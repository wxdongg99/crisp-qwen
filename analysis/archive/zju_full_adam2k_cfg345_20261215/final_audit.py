from pathlib import Path
import json,subprocess,io,base64,hashlib
import pandas as pd
import numpy as np
from PIL import Image
from bs4 import BeautifulSoup
r=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
for kind in ('REPORT','GALLERY','LOCALIZATION','PREVIEW'):
    soup=BeautifulSoup((r/f'{kind}.html').read_text(),'html.parser')
    for a in soup.select('a[href]'):
        dest=a['href']
        if dest.startswith('#'):assert soup.find(id=dest[1:]),dest
        else:assert (r/dest).exists(),dest
    for script in soup.select('script'):
        code=script.string
        subprocess.run(['node','--check'],input=code,text=True,check=True)
        if kind=='GALLERY':
            rows=json.JSONDecoder().raw_decode(code.split('const rows=',1)[1])[0]
            assert len(rows)==2000
            for k,v in rows.items():
                assert len(v['files'])==5 and all((r/p).exists() for p in v['files'])
                assert set(v['scores'])=={'3','4','5'}
        elif kind=='LOCALIZATION':
            cases=json.JSONDecoder().raw_decode(code.split('const data=',1)[1])[0]
            assert len(cases)==72
            def pixels(uri):
                return np.array(Image.open(io.BytesIO(base64.b64decode(uri.split(',')[1]))))
            gt=np.stack([pixels(v['mask'])>0 for v in cases])
            info=read(r/'localization/cfg-3/0/result.json')
            assert hashlib.sha256(gt.tobytes()).hexdigest()==info['gt_sha']
            assert [hashlib.sha256(pixels(v['image']).tobytes()).hexdigest() for v in cases]==info['test_sha']
            for s in (3,4,5):
                maps={str(j):np.load(r/f'localization/cfg-{s}/{j}/scores.npy') for j in (0,7,42)}
                maps['mean']=np.mean(list(maps.values()),axis=0)
                for j,source in maps.items():
                    rendered=np.stack([pixels(row['scores'][f'{s}-{j}']) for row in cases])
                    assert np.array_equal(rendered,np.rint(255*source).clip(0,255).astype('uint8'))
        else:
            assert len(json.JSONDecoder().raw_decode(code.split('const data=',1)[1])[0])==32
    print(kind,'link and data checks OK')
summary=pd.read_csv(r/'localization_summary.csv')
runs=pd.read_csv(r/'localization.csv')
assert len(runs)==9
for row in summary.itertuples():
    se=runs[runs.cfg==row.cfg][row.metric]
    assert abs(se.mean()-row.mean)<1e-12 and abs(se.std()-row.sample_sd)<1e-12
assert all(z['scheduler']==z['epoch']==20 and z['updates']==10000 for z in read(r/'learning_rates.json'))
assert len(read(r/'learning_rates.json'))==9
for fname in ('REPORT.html','LOCALIZATION.html','GALLERY.html','PREVIEW.html','localization.csv','localization_summary.csv','edits.csv','edits_summary.csv','sets/manifest.json','verified.json','protocol.json'):
 print(hashlib.sha256((r/fname).read_bytes()).hexdigest(),fname)
