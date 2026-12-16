"""Render grids of the actual training masks and measure coverage in Qwen token space."""
from pathlib import Path
import json, csv,base64,io
import numpy as np
import torch
from PIL import Image
from torch.nn.functional import interpolate

p=Path(__file__).parent
log=json.loads((p/'inputs/views.json').read_text())
z=np.load(p/'inputs/views.npz')
gt=z['mask'];lfp32=z['lfp32'];weight=z['coverage'].reshape(-1,16,16)
plain=(interpolate(torch.from_numpy(gt).float()[:,None],size=(16,16),mode="bilinear",align_corners=False)[:,0].numpy()>=0.5)
counts=gt.reshape(-1,16,16,16,16).sum((2,4))
def png(x):
    f=io.BytesIO()
    Image.fromarray(np.rint(x.astype(float)*255).astype('uint8')).save(f,format='PNG')
    return base64.b64encode(f.getvalue()).decode()
rows=[]
images=[]
for i,r in enumerate(log['rows']):
    case={k:r[k] for k in ['key','view','split','raw','bilinear','coverage','active']}
    for name,s in [('plain',plain[i]),('lfp',weight[i]>0)]:
        case[name+'_cells']=int(s.sum())
        case[name+'_recall']=float(counts[i][s].sum()/counts[i].sum())
        case[name+'_purity']=float((counts[i][s]>0).sum()/max(1,s.sum()))
    rows.append(case)
    images.append([png(arr[i]) for arr in (gt,plain,lfp32,weight)])
with (p/'mask_coverage.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
def summarize(rows):
    return dict(n=len(rows),**{name:{'empty':sum(r[name+'_cells']==0 for r in rows),'recall':float(np.mean([r[name+'_recall'] for r in rows])),
                 'mean_cells':float(np.mean([r[name+'_cells'] for r in rows])),
                 'full':sum(r[name+'_recall']==1 for r in rows)} for name in ['plain','lfp']})
stats={'training':summarize(rows[:576]),'original':summarize(rows[0:576:24]),'validation':summarize(rows[576:])}
print(stats)
(p/'mask_coverage.json').write_text(json.dumps(stats,indent=2))
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ZJU · CRISP LFP 掩膜投影</title>
<style>*{box-sizing:border-box}body{background:#f3f6f8;color:#153248;font:16px/1.8 system-ui,sans-serif;margin:0}main{max-width:1230px;padding:32px 36px;margin:25px auto;background:white;border-radius:12px}
h1{font-size:30px;margin:0 0 18px}strong{color:#06675d}select,button{font:inherit;padding:4px 11px;border:1px solid #b4cdd4;border-radius:5px;color:#143349;background:white;cursor:pointer}
button:hover{background:#cef1ec}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}article{min-width:0}img{display:block;width:100%;aspect-ratio:1;image-rendering:pixelated;border-radius:4px}
.l{margin:14px 0;display:flex;flex-wrap:wrap;gap:8px}.note{background:#edf8f5;padding:14px 20px;border-radius:9px}small{color:#557084}
@media(max-width:780px){.grid{grid-template-columns:repeat(2,1fr)}main{margin:0;padding:12px}}</style>
<main><h1>缺陷掩膜如何进入 Qwen 的训练损失</h1>
<div class="l"><select id="item" aria-label="选择样本"></select><select id="variant" aria-label="选择增强版本"></select><button onclick="go(0)">细线</button><button onclick="go(3)">3 个像素</button><button onclick="go(4)">大面积</button><button onclick="go(12)">暗底细线</button></div>
<p id="spec"></p>
<div class="grid"><article><img id="a" alt="像素标注"><b>原始标注 · 256 × 256</b><div id="gt"></div></article>
<article><img id="b" alt="直接双线性"><b>直接双线性 · 16 × 16</b><div id="bi"></div></article>
<article><img id="c" alt="CRISP 原始投影"><b id="tag"></b><div>原版 CRISP 的二值支持区域</div></article>
<article><img id="d" alt="实际训练权重"><b>Qwen 前景覆盖率 · 16 × 16</b><div id="lfp"></div></article></div>
<p class="note" id="stats"></p><p><strong>怎么读这四幅图</strong>　第一幅为对应目标图的标注。第二幅模拟直接缩放到 Qwen 网格再以 0.5 二值化，只作为诊断。第三幅是原版 CRISP 使用冻结的 LDM VAE 得到的结果，面积超过 20% 时按原规则退回双线性。第四幅是第三幅每 2 × 2 格的平均值，灰色对应部分覆盖。</p>
<p>“覆盖”是落在非零网格内的原标注像素比例。覆盖扩大也会带入附近背景，不能代替真实定位 AP-P。此处仅显示训练和验证样本。训练时前景和背景各自按覆盖面积归一化，再各占一半。</p>
<a href="mask_coverage.csv">逐样本 CSV</a>　<a href="inputs/views.json">增强参数</a>　<a href="protocol.json">实验协议</a></main>
<script>
const cases=CASES, images=IMAGES, stats=STATS;
const el=k=>document.getElementById(k),sel=el('item'),variant=el('variant');
const pc=x=>(x*100).toFixed(2)+'%';
const keys=cases.filter(x=>x.view===0);
keys.forEach((r,i)=>sel.add(new Option((r.split==='train'?'训练':'验证')+'　'+r.key,i)));
function go(i){sel.value=i;variant.replaceChildren();for(let j=0;j<(i<24?24:1);j++)variant.add(new Option(j===0?'原图':'增强 '+j,j));show()}
function show(){let i=+sel.value,j=i<24?i*24+(+variant.value):576+i-24,r=cases[j];
['a','b','c','d'].forEach((id,k)=>el(id).src='data:image/png;base64,'+images[j][k]);
el('spec').textContent=r.key+'　·　'+(r.bilinear?'大面积双线性回退':'LFP / TBF')+'　·　原标注比例 '+pc(r.raw/65536)+'　·　投影后的平均权重 '+pc(r.coverage);
el('tag').textContent=(r.bilinear?'CRISP 双线性':'CRISP LFP')+' · 32 × 32';
el('gt').textContent=r.raw.toLocaleString()+' 个缺陷像素';
for(const [k,n] of [['bi','plain'],['lfp','lfp']])el(k).textContent=r[n+'_cells']+' 个非零格 · 覆盖 '+pc(r[n+'_recall']);
}
sel.onchange=()=>go(+sel.value);variant.onchange=show;go(0);
const s=stats.training;
el('stats').textContent='共 '+s.n+' 个训练版本。直接双线性有 '+s.plain.empty+' 个空掩膜，平均覆盖 '+pc(s.plain.recall)+'。LFP 路径有 '+s.lfp.empty+' 个空掩膜，平均覆盖 '+pc(s.lfp.recall)+'。';
</script></html>"""
(p/'LFP.html').write_text(html.replace('CASES',json.dumps(rows)).replace('IMAGES',json.dumps(images)).replace('STATS',json.dumps(stats)))
