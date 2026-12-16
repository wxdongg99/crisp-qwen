from pathlib import Path
import os,json,base64,hashlib
import numpy as np
from PIL import Image
from score_zju_edits import diagnostics,pixels
import pandas as pd
r=Path(os.environ['F']);g=Path(os.environ['G'])
samples=json.loads((g/'data/preview.json').read_text())
meta={}
for i in (0,1):
 for row in json.loads((r/f'inputs/probe{i}/manifest.json').read_text()):
  meta[row['key']]=i
assert len(meta)==32
def url(p):
 return 'data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode('ascii')
measures=[];cases=[]
for m in samples:
 k=m['key'];src=g/'data/pairs'/k
 mask=np.asarray(Image.open(src/'mask.png'))>0
 base=pixels(src/'base.png')[0]
 guide=src/'guide.png'
 row={'label':m['label'],'id':m['number'],'key':k,'seed':m['seed'],'area':int(mask.sum()),'file':m['base'],'images':{'base':url(src/'base.png'),'guide':url(guide)},'metrics':{}}
 for s in [3,4,5]:
  file=r/f'probe{meta[k]}/cfg-{s}/{k}.png'
  x,alpha=pixels(file)
  v=diagnostics(x,alpha,base,mask)
  measures.append(dict(key=k,scale=s,**v))
  row['images'][str(s)]=url(file)
  row['metrics'][str(s)]=[round(v['inside'],2), round(v['far'],2)]
 cases.append(row)
df=pd.DataFrame(measures)
df.to_csv(r/'review/preview.csv',index=False)
print(df.groupby('scale')[['inside','far','edit_ap','pink_fraction']].mean().round(4))
print(df.groupby('scale').far.max())
body="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ZJU · 同种子 CFG 3/4/5 预检</title>
<style>body{background:#eef3f6;color:#193549;font:16px/1.7 system-ui,sans-serif;margin:0}main{background:white;max-width:1380px;margin:20px auto;padding:28px;border-radius:14px}
h1{font-size:29px;margin:0}nav{display:flex;align-items:center;flex-wrap:wrap;gap:9px}button,select{padding:8px 12px;font-size:15px;color:#15425a;background:#fff;border-radius:7px;border:1px solid #a2bfcd;cursor:pointer}
button:hover,button.active{background:#076b5e;color:#fff}section{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px}figure{margin:0}figure div{overflow:hidden;border-radius:6px}
img{width:100%;display:block;image-rendering:pixelated}small{display:block;color:#4a686e}#info{color:#006254;background:#e6f4f1;border-radius:7px;padding:10px}
@media(max-width:900px){section{grid-template-columns:repeat(2,1fr)} main{padding:16px}}
</style><main><h1>CFG 3、4、5 的局部变化</h1><p>Qwen-Image-2.1 · AdamW 全图 2k · 40 步 · 32 组预检图已包含在全量实验中</p>
<nav><button id="prev">←</button><select id="select"></select><button id="next">→</button><button id="zoom">同步放大 3×</button><button id="blink">按住看底图</button></nav><p id="info"></p><section id="grid"></section>
<p>图片来自真实渲染文件，未调整对比度。移动指针可同步查看局部，点击图片可保存 PNG。数值表示标注区内和远处背景的平均绝对灰度变化，单位为 0–255。此页只展示预先选出的 32 组。</p></main>
<script>
const data=DATA, el=id=>document.getElementById(id),sel=el('select');
let zoom=false,held=false;
data.forEach((v,i)=>sel.add(new Option(v.label+' #'+v.id,i)));
function change(i){
 sel.value=(i+data.length)%data.length;
 const v=data[+sel.value];
 el('info').textContent=v.label+'　·　掩膜 '+v.id+'.jpg　·　底图 '+v.file+'　·　面积 '+(100*v.area/65536).toFixed(2)+'%　·　种子 '+v.seed;
 const panel=el('grid');panel.replaceChildren();
 for(const k of ['base','guide','3','4','5']){
  const f=document.createElement('figure'),crop=document.createElement('div'),a=document.createElement('a'),im=new Image(),b=document.createElement('b'),s=document.createElement('small');
  im.src=held?v.images.base:v.images[k];im.alt=k;im.style.transform=zoom?'scale(3)':'none';
  b.textContent=({base:'正常底图',guide:'指定缺陷区域'})[k]||'CFG '+k;
  if(v.metrics[k])s.textContent='区内 '+v.metrics[k][0].toFixed(2)+'　远处 '+v.metrics[k][1].toFixed(2);
  a.href=v.images[k];a.download=v.key+'_'+k+'.png';a.append(im);crop.append(a);f.append(crop,b,s);panel.append(f);
  crop.onpointermove=e=>{if(zoom){const box=crop.getBoundingClientRect(),xy=((e.clientX-box.x)/box.width*100)+'% '+((e.clientY-box.y)/box.height*100)+'%';panel.querySelectorAll('img').forEach(x=>x.style.transformOrigin=xy)}}
 }
}
el('prev').onclick=()=>change(+sel.value-1);el('next').onclick=()=>change(+sel.value+1);sel.onchange=()=>change(+sel.value);
el('zoom').onclick=()=>{zoom=!zoom;el('zoom').classList.toggle('active',zoom);change(+sel.value)};
el('blink').onpointerdown=e=>{el('blink').setPointerCapture(e.pointerId);held=true;change(+sel.value)};
el('blink').onlostpointercapture=()=>{held=false;change(+sel.value)};change(4);
</script></html>"""
(r/'PREVIEW.html').write_text(body.replace('data=DATA','data='+json.dumps(cases)))
