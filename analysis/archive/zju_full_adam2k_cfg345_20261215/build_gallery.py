"""Build a light local index. Files stay in the lossless per-CFG directories."""
from pathlib import Path
import json,csv
from PIL import Image
import numpy as np

p=Path(__file__).resolve().parent
items=json.loads((p/'sets/manifest.json').read_text())
scores={}
with (p/'edits.csv').open() as f:
    for m in csv.DictReader(f):
        k=m['key']
        scores.setdefault(k,{})[m['cfg']]=[round(float(m[v]),3) for v in ('inside','far','edit_ap')]
rows={}
for row in items:
    k=row['key']
    assert set(scores[k])=={'3','4','5'}
    base=f"fabric/{row['label']}"
    name=f"{row['number']}.png"
    files=[f'sets/cfg-3/{base}/{t}/{name}' for t in ('ori','mask')]+[f'sets/cfg-{i}/{base}/image/{name}' for i in (3,4,5)]
    assert all((p/f).is_file() for f in files)
    m=np.array(Image.open(p/files[1]))>0
    y,x=np.where(m)
    j=np.argmin((y-y.mean())**2+(x-x.mean())**2)
    rows[k]=dict(base=row['base'],seed=row['seed'],area=int(m.sum()),files=files,
                 x=float(x[j]/255),y=float(y[j]/255),scores=scores[k])
assert len(rows)==2000
template="""<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>2,000 组 ZJU 生成结果</title><style>CSS</style>
<main><div class="kicker">ZJU-LEAPER　/　QWEN-IMAGE-2.1　/　ADAMW 2K</div>
<h1>2,000 组同底图生成对照</h1>
<p>4 种布 × 500 个编号，每组 3 张未融合的原始 PNG。点击图片查看单张，按左右键切换编号。</p>
<nav id="fabrics"></nav>
<nav><button id="prev">上一张</button><select id="num" aria-label="选择掩膜编号"></select><button id="next">下一张</button>
<button id="zoom">放大 3×</button><button id="hold">按住查看底图</button><button id="diff">显示 RGB 绝对差 ×6</button></nav>
<p class="callout" id="info"></p><div id="grid"></div>
<p>数值为掩膜内及远处背景的平均绝对灰度差。改动 AP 使用灰度差预测输入掩膜，按图计分。RGB 差异增强仅用于查看，不影响统计和下载文件。切换倍率后，移动指针可同步查看相同位置。</p>
<h2>每种布的所有编号</h2>
<p>小色块按 0–499 排列。颜色表示各编号在三档 CFG 上的平均掩膜内改变量。点击切换，所有结果都能查看。</p>
<div id="samples"></div>
<nav><a href="REPORT.html">查看实验报告</a><a href="LOCALIZATION.html">看真实定位预测</a><a href="edits.csv">逐图数据</a></nav></main>
<script>
const rows=DATA,el=k=>document.getElementById(k);
let fabric=16,n=273,zoom=false,held=false,diff=false,focus=[0,0];
const key=()=> 'pattern'+fabric+'_'+String(n).padStart(3,'0');
const preset=location.hash.slice(1);
if(rows[preset]){fabric=Number(preset.slice(7,9));n=Number(preset.slice(10))}
for(let i=0;i<500;i++)el('num').add(new Option('#'+i,i));
function draw(){
 const r=rows[key()];el('num').value=n;
 el('info').textContent='布 '+fabric+'　·　掩膜 #'+n+'　·　面积 '+(r.area*100/65536).toFixed(2)+'%　·　底图 '+r.base+'　·　种子 '+r.seed;
 el('fabrics').replaceChildren();
 for(let i=16;i<=19;i++){const b=document.createElement('button');b.textContent='布 '+i;b.className=fabric===i?'on':'';b.onclick=()=>{fabric=i;draw()};el('fabrics').append(b)}
 el('grid').replaceChildren();focus=[r.x,r.y];
 r.files.forEach((f,i)=>{
   const a=document.createElement('a'),crop=document.createElement('div'),b=document.createElement('b'),small=document.createElement('small');
   a.href=f;a.target='_blank';a.rel='noopener';crop.className='crop';
   const first=new Image(),pic=new Image();first.src=r.files[0];pic.src=f;
   pic.alt=['正常底图','二值掩膜','CFG 3','CFG 4','CFG 5'][i];first.alt='';b.textContent=pic.alt;crop.append(first,pic);
   if(i>=2){const z=r.scores[i+1];small.textContent='区内 '+z[0].toFixed(2)+'　远处 '+z[1].toFixed(2)+'　AP '+(100*z[2]).toFixed(1)+'%'}
   a.append(crop,b,small);el('grid').append(a);
   crop.onpointermove=e=>{if(zoom&&e.pointerType==='mouse'){const box=crop.getBoundingClientRect();focus=[(e.clientX-box.left)/box.width,(e.clientY-box.top)/box.height];style()}}
 });
 el('samples').replaceChildren();
 for(let j=0;j<500;j++){
   const btn=document.createElement('button');const c=rows['pattern'+fabric+'_'+String(j).padStart(3,'0')];
   const v=Object.values(c.scores).reduce((a,z)=>a+z[0],0)/3;
   btn.title='#'+j+' · '+v.toFixed(2);btn.textContent=j;
   const intensity=Math.min(1,v/9);btn.style.background='hsl(171 46% '+(97-68*intensity)+'%)';
   btn.style.color=intensity>.65?'white':'#0b3441';if(j===n)btn.className='active';
   btn.onclick=()=>{n=j;draw();el('info').scrollIntoView({block:'center'})};el('samples').append(btn)
 }
 style()
}
function style(){
 el('zoom').className=zoom?'on':'';el('diff').className=diff?'on':'';
 document.querySelectorAll('.crop').forEach((crop,i)=>{
 const layers=crop.querySelectorAll('img');
 for(const im of layers){im.style.transform=zoom?'scale(3)':'none';im.style.transformOrigin=focus.map(v=>(v*100)+'%').join(' ')}
 layers[1].style.opacity=held?0:1;
 const show=diff&&!held&&i>=2;
 crop.style.filter=show?'brightness(6)':'none';layers[1].style.mixBlendMode=show?'difference':'normal'
 })
}
el('prev').onclick=()=>{n=(n+499)%500;draw()};el('next').onclick=()=>{n=(n+1)%500;draw()};
el('num').onchange=()=>{n=+el('num').value;draw()};
el('hold').onpointerdown=e=>{el('hold').setPointerCapture(e.pointerId);held=true;style()};
el('hold').onlostpointercapture=()=>{held=false;style()};
el('zoom').onclick=()=>{zoom=!zoom;style()};el('diff').onclick=()=>{diff=!diff;style()};
window.onkeydown=e=>{if(e.target.tagName!=='SELECT'){if(e.key==='ArrowLeft')el('prev').click();if(e.key==='ArrowRight')el('next').click()}};
draw();
</script></html>"""
(p/'GALLERY.html').write_text(template.replace('CSS',(p/'review/style.css').read_text()).replace('const rows=DATA','const rows='+json.dumps(rows,separators=(',',':'))))
