"""Compare identical masks/conditioning instructions across two normal-image policies."""
from pathlib import Path
from collections import Counter
import os,json,hashlib,base64,csv
import numpy as np
from PIL import Image
from score_zju_edits import diagnostics,pixels
p=Path(__file__).resolve().parent
f=Path(os.environ['F'])
g=Path(os.environ['G'])
read=lambda path:json.loads(path.read_text())
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
def url(path):
 return 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()
old={r['key']:r for r in read(f/'sets/manifest.json')}
meta=read(p/'data/preview.json')
ids=[r['key'] for r in meta]
records={}
for name,scales in [('adam_2k_sweep',[3]),('adam_2k_45',[4,5])]:
 folder=p/name
 spec=read(folder/'launch.json')
 assert spec['weight_sha']==read(g/'audit.json')['weights']['adam_2k']
 assert spec['keys']==ids and spec['input_sha']==sha(p/'data/preview.json') and spec['scales']==scales
 assert spec['negative']=='' and spec['steps']==40 and spec['batch']==4
 for line in (folder/'records.jsonl').read_text().splitlines():
  r=json.loads(line);slot=(r['key'],int(r['scale']))
  assert slot not in records and r['calls']==[40,40]
  records[slot]=(r,folder/f"cfg-{slot[1]}"/(r['key']+'.png'))
assert len(records)==96
equal=Counter();rows=[];cases=[]
for r in meta:
 k=r['key']
 v=old[k]
 assert all(r[q]==v[q] for q in ('caption','seed','mask_sha','number','label'))
 op=g/'data/pairs'/k;npth=p/'data/pairs'/k
 m=np.array(Image.open(npth/'mask.png'))>0
 case=dict(key=k,seed=r['seed'],base=r['base'],previous=v['base'],source=r['base_pattern'],target=r['label'],area=r['area'],same=v['base_sha']==r['base_sha'],images=[])
 for d in [op,npth]:
  case['images'].append([url(d/'base.png'),url(d/'guide.png')])
 for s in [3,4,5]:
  rec,new=records[k,s]
  former=f/f"sets/cfg-{s}/fabric/{r['label']}/image/{r['number']}.png"
  assert all(rec[q]==r[q] for q in ('seed','guide_sha','mask_sha'))
  assert sha(new)==rec['sha256'] and sha(former)==v['renders'][str(s)]['file_sha']
  same=rec['sha256']==v['renders'][str(s)]['file_sha']
  assert same==case['same']
  equal[s]+=same
  for j,(cond,out) in enumerate([(op,former),(npth,new)]):
   case['images'][j].append(url(out))
   x,a=pixels(out)
   vals=diagnostics(x,a,pixels(cond/'base.png')[0],m)
   rows.append(dict(key=k,mode=['matched','mixed'][j],scale=s,base_pattern=r['base_pattern'] if j else r['label'],**vals))
 cases.append(case)
print('same output',equal)
assert set(equal.values())=={8}
with (p/'preview_metrics.csv').open('w') as h:
 w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
stats=read(p/'pairing.json')
stats.update(checked_new_outputs=96,changed_previews=24,unchanged_previews=8,identical_render_pairs=sum(equal.values()))
(p/'verified.json').write_text(json.dumps(stats,indent=2))
page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Qwen · 正常底图对照</title><style>CSS
.line{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px}.line img{display:block;width:100%;border-radius:6px}.line a{border:0;padding:0;display:block;text-decoration:none}.line b{font-size:14px;color:#253f55}h3{margin:16px 0 6px;font-size:17px}#newtitle{color:#027065}
@media(max-width:760px){.line{grid-template-columns:repeat(2,minmax(0,1fr))}}</style>
<main><div class="kicker">ZJU · ADAMW 2K · 32 组同编号对照</div><h1>只改变正常底图的配对规则</h1>
<p>固定模型、目标标签、文本、掩膜与随机种子。原版按目标类别从 4 张图中选底图。新版与 LDM 一致，所有类别共用按编号排序的 16 张正常图。</p>
<nav><button id="prev">←</button><select id="pick" aria-label="样本编号"></select><button id="next">→</button><button id="different">只看换底图的 24 组</button><button id="all">全部 32 组</button></nav>
<p class="callout" id="info"></p><h3 id="oldtitle"></h3><div id="old" class="line"></div><h3 id="newtitle"></h3><div id="new" class="line"></div>
<p>点击图像可保存原始 PNG。预览中 8 组底图不变，对应 24 张生成图逐字节相同。其余 24 组只更换底图，不能用这些预览估算完整下游分数。</p>
<h2>完整输入清单的底图来源</h2><p>每个目标类别的 500 个掩膜都按编号对 16 取余，前 4 张各使用 32 次，后 12 张各使用 31 次。四类中的掩膜编号相同时，使用的底图也相同。</p>
<table><thead><tr><th>目标</th><th>底图 16</th><th>底图 17</th><th>底图 18</th><th>底图 19</th></tr></thead><tbody id="matrix"></tbody></table>
<nav><a href="pairs.csv">2,000 条新旧底图配对</a><a href="verified.json">配对核验</a><a href="preview_metrics.csv">逐图指标</a></nav></main>
<script>
const all=CASES, matrix=MATRIX, el=x=>document.getElementById(x),pick=el('pick');
let list;
function show(i){
 pick.value=(i+list.length)%list.length;
 const row=list[+pick.value];el('info').textContent='目标 '+row.key+'　·　掩膜面积 '+(row.area*100/65536).toFixed(2)+'%　·　种子 '+row.seed+'　·　'+(row.same?'底图相同':'底图已改变');
 el('oldtitle').textContent='原配对　'+row.target+' / '+row.previous;
 el('newtitle').textContent='共享轮换　'+row.source+' / '+row.base;
 row.images.forEach((images,j)=>{const dest=el(j?'new':'old');dest.replaceChildren();images.forEach((src,z)=>{
 const a=document.createElement('a'),pic=new Image(),b=document.createElement('b');b.textContent=['正常底图','带标记的输入','CFG 3','CFG 4','CFG 5'][z];pic.alt=b.textContent;pic.src=a.href=src;
 a.download=row.key+'_'+(j?'mixed':'matched')+'_'+z+'.png';a.append(pic,b);dest.append(a)})})
}
function init(d){list=all.filter(r=>!d||!r.same);pick.replaceChildren();list.forEach((r,i)=>pick.add(new Option(r.key+' · '+r.source+' 底图',i)));
 el('different').className=d?'on':'';el('all').className=d?'':'on';show(Math.max(0,list.findIndex(r=>r.key==='pattern16_042')))}
for(const [label,counts] of Object.entries(matrix)){const tr=el('matrix').insertRow();tr.insertCell().textContent=label;for(let i=16;i<=19;i++)tr.insertCell().textContent=counts['pattern'+i]}
el('prev').onclick=()=>show(+pick.value-1);el('next').onclick=()=>show(+pick.value+1);pick.onchange=()=>show(+pick.value);
el('different').onclick=()=>init(true);el('all').onclick=()=>init(false);init(false);
</script></html>"""
(p/'GALLERY.html').write_text(page.replace('CSS',(f/'review/style.css').read_text()).replace('all=CASES','all='+json.dumps(cases,separators=(',',':'))).replace('matrix=MATRIX','matrix='+json.dumps(stats['targets'])))
