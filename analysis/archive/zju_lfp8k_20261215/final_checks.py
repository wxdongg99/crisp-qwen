import json, os,hashlib,csv
import numpy as np
from pathlib import Path
from bs4 import BeautifulSoup
root=Path(__file__).resolve().parent
old=root.parent/'zju_pilot_20261215'
read=lambda p:json.loads(p.read_text())
digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
results=[]
seen=set()
for arm in ('lfp','global'):
    assert (root/arm/'latest').read_text()=='step-08000'
    for step in (120,8000):
        d=root/'eval'/f'{arm}-{step}'
        summary=read(d/'localization.json')
        for i in [0,7,42]:
            p=d/f'probe/results/lora/{i}'
            z=read(p/'result.json')
            baseline=read(old/f'probe/results/lora/{i}/result.json')
            for name in ('init','schedule_sha','test_sha','protocol_sha'):
                assert baseline[name]==z[name]
            assert z['steps']==240 and len(z['test_sha'])==72
            assert digest(p/'final.pt')==z['checkpoint_sha'] and digest(p/'scores.npy')==z['prediction_sha']
            record=next(r for r in summary['results'] if r['seed']==i)
            results.append(abs(z['metrics']['ap_p']-record['recomputed_ap']))
        for group in (['probe',''] if step==8000 else ['probe']):
            prev=[json.loads(x) for x in (old/group/'qwen_control/records.jsonl').read_text().splitlines()]
            prev={(r['key'],r['seed']):r for r in prev if r['mode']=='lora'}
            based=d/group/'qwen_control'
            assert read(based/'launch.json')['sha256']==digest(root/arm/f'step-{step:05}/pytorch_lora_weights.safetensors')
            count=0
            for line in (based/'records.jsonl').read_text().splitlines():
                r=json.loads(line)
                b=prev.pop((r['key'],r['seed']))
                assert r['sha256']==digest(based/'lora'/str(r['seed'])/(r['key']+'.png'))
                assert {k:v for k,v in r.items() if k!='sha256'}=={k:v for k,v in b.items() if k!='sha256'}
                seen.add((arm,step,r['key'],r['seed']))
                count+=1
            assert count==(48 if group else 96) and not prev
assert len(seen)==384 and len(results)==12 and max(results)<1e-10
fit=list(csv.DictReader((root/'fit_per_image.csv').open()))
assert len(fit)==1152
for page in ('REPORT','GALLERY','LFP'):
    p=root/(page+'.html')
    h=BeautifulSoup(p.read_text(),'html.parser')
    for node in h.select('a[href]'):
        href=node['href']
        if href.startswith('#'):assert h.find(id=href[1:])
        else:assert (root/href).exists(),href
    if page=='GALLERY':
        records=json.loads(p.read_text().split('const data=',1)[1].split(';\nconst id=',1)[0])
        assert len(records)==96 and all(len(r['images'])==8 for r in records)
        for r in records:
            for _,path in r['images']:assert (root/path).is_file()
audit=dict(checked_render_png=len(seen),paired_conditions_prompts_seeds='identical to pilot',
          detectors=len(results),max_abs_ap_delta=max(results),replay_samples=len(fit),validation_replays=384,
          checkpoints=read(root/'audit-8000.json')['snapshots'],html_links_checked=True,
          code=(root/'code_revision.txt').read_text().strip())
(root/'completed.json').write_text(json.dumps(audit,indent=2))
print(audit)
