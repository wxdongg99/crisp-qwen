"""One real example per column triplet, with matched seed and score display."""
import os
from pathlib import Path
import io,json,base64
import numpy as np
from PIL import Image
p=Path(__file__).resolve().parent
a=p.parent/'zju_pilot_20261215'
read=lambda f:json.loads(f.read_text())
def png(arr):
    stream=io.BytesIO()
    Image.fromarray(arr).save(stream,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode()
records=[]
for r in read(a/'data/manifest.json'):
    if r['split']!='holdout':continue
    d=a/'data/pairs'/r['key']
    def get(f):return np.array(Image.open(d/f))
    mask=get('mask.png')
    records.append(dict(label=r['label'],source=r['key'],image=png(get('target.png')),mask=png(mask),area=int((mask>0).sum())))
for r in read(a/'probe/test_normal.json'):
    records.append(dict(label=r['label'],source=r['base_id'],image=png(np.array(Image.open(a/'probe/test_normal'/(r['base_id']+'.png')))),mask=png(np.zeros((256,256),dtype='uint8')),area=0))
assert len(records)==72
for r in records:r['scores']={}
for cfg in [3,4,5]:
    arr={str(k):np.load(p/f'localization/cfg-{cfg}/{k}/scores.npy',allow_pickle=False) for k in [0,7,42]}
    arr['mean']=np.mean(list(arr.values()),axis=0)
    for key,z in arr.items():
        assert z.shape==(72,256,256) and np.isfinite(z).all()
        for j,r in enumerate(records):
            r['scores'][f'{cfg}-{key}']=png(np.rint(z[j]*255).clip(0,255).astype('uint8'))
page="""<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>真实测试图 · 定位预测对照</title>
<style>CSS
#grid{gap:12px}label{display:flex;align-items:center;gap:8px}#legend{background:linear-gradient(to right,#0a1935,#145e88,#00a998,#f8da64,#fa5032);width:175px;height:14px;border-radius:4px}figcaption{font-weight:700}canvas{image-rendering:pixelated}
</style>
<main><div class="kicker">ZJU-LEAPER　/　真实异常 36 张　/　独立正常 36 张</div>
<h1>不同 CFG 训练出的定位器，怎样看同一张真实图</h1>
<p>前两列是真实测试图与标注，后面三列为使用不同合成数据训练的定位器预测。切换种子可查看单次训练，均值叠图只用于观察，主表报告的是三次独立评估的平均分。</p>
<nav><button id="prev">上一张</button><select id="case"></select><button id="next">下一张</button>
<select id="seed"><option value="mean">三个种子平均预测</option><option>0</option><option>7</option><option>42</option></select>
<button id="prob">概率图</button><button id="overlay">叠加原图</button><button id="binary">阈值分割</button>
<label>阈值<input type="range" min="0" max="100" value="50" id="threshold"><span id="value">0.50</span></label></nav>
<p class="callout" id="info">正在载入</p>
<section id="grid"></section>
<nav>0 <span id="legend"></span> 1　<span>所有列共用同一色标。未对单张预测做归一化。</span></nav>
<p>展示用概率值量化至 8 位，原始评分使用未量化的 float32 预测。调整阈值只改变预览，已发布的评测结果保持不变。允许切换布种、测试编号和正常样本。</p>
<nav><a href="REPORT.html">查看指标</a><a href="GALLERY.html">生成图对照</a><a href="localization.csv">逐种子 CSV</a></nav></main>
<script>
const data=DATA,el=k=>document.getElementById(k),sel=el('case'),seeds=el('seed'),thr=el('threshold');
data.forEach((r,j)=>sel.add(new Option((r.area?'异常':'正常')+' · '+r.label+' · '+r.source,j)));
let mode='overlay',serial=0;
const colors=[[10,25,53],[20,94,136],[0,169,152],[248,218,100],[250,80,50]];
const palette=Array.from({length:256},(_,k)=>{const t=k*4/255,j=Math.min(3,Math.floor(t));return colors[j].map((x,i)=>Math.round(x+(colors[j+1][i]-x)*(t-j)))});
async function load(src){
 const image=new Image();image.src=src;await image.decode();
 const c=document.createElement('canvas');c.width=c.height=256;
 const ctx=c.getContext('2d');ctx.drawImage(image,0,0);return ctx.getImageData(0,0,256,256)
}
async function draw(){
 const tag=++serial,row=data[+sel.value],key=seeds.value,threshold=thr.value/100;
 el('info').textContent=row.label+' · '+row.source+'　·　'+(row.area?'标注占比 '+(100*row.area/65536).toFixed(2)+'%':'无缺陷的正常样本');
 el('value').textContent=threshold.toFixed(2);
 for(const k of ['prob','binary','overlay'])el(k).className=mode===k?'on':'';
 const fields=[row.image,row.mask,...[3,4,5].map(x=>row.scores[x+'-'+key])];
 const pixels=await Promise.all(fields.map(load));if(tag!==serial)return;
 el('grid').replaceChildren();
 pixels.forEach((src,i)=>{
  const figure=document.createElement('figure'),title=document.createElement('figcaption'),c=document.createElement('canvas'),note=document.createElement('small');
  c.width=c.height=256;const ctx=c.getContext('2d');const v=src.data,base=pixels[0].data;
  if(i>1){
   let count=0;
   for(let j=0;j<v.length;j+=4){
     const q=v[j],active=q/255>threshold;if(active)count++;
     for(let k=0;k<3;k++){
       v[j+k]=mode==='binary'?(active?255:0):mode==='prob'?palette[q][k]:Math.round(base[j+k]*(1-q/255)+palette[q][k]*(q/255))
     }
   }
   note.textContent='高于阈值 '+(100*count/65536).toFixed(2)+'%';
  }
  title.textContent=['真实输入','真实标注','CFG 3','CFG 4','CFG 5'][i];
  ctx.putImageData(src,0,0);figure.append(c,title,note);el('grid').append(figure)
 })
}
for(const k of ['prob','binary','overlay'])el(k).onclick=()=>{mode=k;draw()};
el('prev').onclick=()=>{sel.value=(+sel.value+71)%72;draw()};
el('next').onclick=()=>{sel.value=(+sel.value+1)%72;draw()};
thr.oninput=sel.onchange=seeds.onchange=draw;draw();
</script></html>"""
(p/'LOCALIZATION.html').write_text(page.replace('CSS',(p/'review/style.css').read_text()).replace('data=DATA','data='+json.dumps(records,separators=(',',':'))))
