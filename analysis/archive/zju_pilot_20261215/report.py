"""Build pilot report in place. The HTML links only to local originals."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
import markdown
import html
from bs4 import BeautifulSoup

a=Path(__file__).resolve().parent
def read(name):
    return json.loads((a/name).read_text())
names={'real':'真实异常','ldm':'LDM Normal 20k','qwen':'Qwen 原版','lora':'Qwen LoRA','tokens':'Qwen 文本反推','mix':'LDM + LoRA',
       'gate':'暗底图选 LDM','real_ldm':'真实 + LDM','real_lora':'真实 + LoRA','local_ldm':'LDM 局部融合','local_lora':'LoRA 局部融合','size_gate':'大掩膜选 LDM','recon':'LDM 仅重建'}
modes=list(names)[:-1]
s=read('localization.json')
scores=pd.read_csv(a/'localization.csv')
sizes=pd.read_csv(a/'localization_size.csv')
es=read('edit_size.json')
x=pd.read_csv(a/'edits.csv')
q=x[x.split=='holdout']
v=x[x.split=='val']
audit=read('verified.json')
assert len(s)==12 and audit['detectors']==36 and len(sizes)==72
def pm(z):
    return f"{z['mean']*100:.2f} ± {z['sd']*100:.2f}"
def table(cols,rows):
    def line(row):return '| '+' | '.join(map(str,row))+' |'
    return '\n'.join([line(cols),line(['---']+['---:']*(len(cols)-1))]+[line(r) for r in rows])
def loc(keys):
    return table(['训练正例','AP-P ↑','AUROC-P ↑','F1-P ↑','PRO ↑','AUROC-I ↑'],
                 [[names[k]]+[pm(s[k][f]) for f in ('ap_p','auroc_p','f1_p','pro','auroc_i')] for k in keys])
def split_table(keys):
    rows=[]
    for k in keys:
        row=[names[k]]
        for part in ('le20','gt20'):
            z=sizes[(sizes['mode']==k)&(sizes['size']==part)].ap_p*100
            row.append(f'{z.mean():.3f} ± {z.std():.3f}')
        row+=[f"{s[k]['pattern'+str(i)]['mean']*100:.2f}" for i in range(16,20)]
        rows.append(row)
    return table(['训练正例','≤20% 的 AP-P','>20% 的 AP-P','布 16','布 17','布 18','布 19'],rows)
def edit_table():
    rows=[]
    for k in ('ldm','qwen','tokens','lora','recon'):
        z=es['all']['models'][k]
        rows.append([names[k]]+[f"{es[p]['models'][k]['edit_ap']*100:.2f}" for p in ('all','le20','gt20')]+
                    [f"{z['far']:.2f}",f"{z['median_far']:.2f}",str(z['over10'])+'/72',f"{v.loc[v['mode']==k,'target_mae'].mean():.2f}"])
    return table(['方法','改动 AP','≤20%','>20%','远处误差均值','中位数','误差 >10','验证 MAE'],rows)
def edit_by_fabric():
    rows=[]
    for k in ('ldm','qwen','tokens','lora','recon'):
        p=q[q['mode']==k].groupby('pattern').edit_ap.mean()*100
        rows.append([names[k]]+[f'{n:.2f}' for n in p])
    return table(['改动 AP','布 16','布 17','布 18','布 19'],rows)
def seeds():
    return table(['训练正例','种子 0','种子 7','种子 42'],[[names[k]]+[f"{n*100:.2f}" for n in scores[scores['mode']==k].sort_values('seed').ap_p] for k in modes])

body=f"""# Qwen-Image-2.1 能补上 LDM 的哪些短板？

ZJU-Leaper · pattern16–19 · 256 × 256 · 2026 年 12 月 15 日 · 两张 RTX 4090 · 本地先导实验

**LoRA 改善了编辑位置控制，尚未改善真实缺陷定位。** 同一套 24 张训练图，原版 Qwen、文本反推、LoRA 的下游 AP-P 依次为 15.99、16.62、29.75。LDM 为 39.24，直接使用真实训练图为 51.18。三个检测器种子中 LoRA 都高于原版 Qwen，都低于 LDM。

## 01　生成图能否帮助真实定位

用每种来源的正例训练同样的定位器。每组 3 个种子，最后一轮在相同 36 张真实异常和 36 张独立正常图上打分。下表均为百分数的均值 ± 样本标准差。AP-P 把所有测试像素汇总后计算。F1-P 是 0.05 阈值网格的最高值，PRO 积分到假阳性率 0.3，AUROC-I 来自分割图的 21 × 21 平均池化最大值。

{loc(modes[:6])}

这六组在训练定位器前写入[主协议](probe/protocol.json)。LDM + LoRA 为每个掩膜各用一张，两者的渲染种子交替安排。它的 PRO 为 30.65，略高于 LDM 的 29.86，AP-P 下降 6.57 个百分点。这里只训练了定位器，没有做四分类，也没有选取测试集最优轮次。

## 02　小区域编辑比以前准，为什么总分还低

在同种布的新正常底图上，给定相同掩膜。把输出与底图逐像素灰度差的绝对值当作分数，计算它与掩膜的 AP，再按图平均。这个**改动 AP** 只回答改动落在哪里。下游 AP-P 则衡量定位器在真实异常图上的表现。

{edit_table()}

改动 AP 和远处误差来自 36 对正常底图和真实掩膜，每对渲染两次。改动 AP 列使用百分数。远处误差是掩膜向外扩 8 像素（17 × 17 方窗）之外的灰度 MAE，范围 0–255。最后一列单独用 12 张验证图做遮挡重建，按两次渲染的掩膜内 MAE 平均。

- **小区域**　31 对中 LoRA 的改动 AP 有 25 对高于 LDM，平均提升 9.15 个百分点。按布种在组内成对重采样 10,000 次，每对保留两个种子，差值的 95% 自助法区间为 +5.09 至 +13.75 个百分点。只描述这批图像的波动。
- **大区域**　5 对均为 LDM 更高。掩膜内灰度改变量为 LDM 14.07、LoRA 5.01。LoRA 可能低估强缺陷的对比度。这里没有配对的真实缺陷目标，不能据此断定哪种更逼真。
- **暗底失败**　LoRA 的远处误差中位数更低，但均值更高。pattern19_014 的两个种子和 pattern19_018 的种子 43 分别出现 71.61、97.21 和 76.15 的整幅漂移。全部保留计分。
- **零模型**　验证图只用可见邻域线性插值就达到 4.11，比各生成器都低。MAE 容易奖励平滑填充，单看这项指标无法判断缺陷是否学到。

{edit_by_fabric()}

每种布 9 个掩膜 × 2 次渲染。布 18 上的变化最明显。近黑底图上，局部变亮也能提高改动 AP。下方可直接看未经融合的 PNG。

[GALLERY]

## 03　按面积与布种复核定位

借用 CRISP 的面积分界事后拆分。5 张超过 20% 的图占测试异常像素的 91,086 / 121,399，约 75.0%。另 31 张只有 30,313 个异常像素。两个面积子集都加入全部 36 张正常图，异常像素占比分别约为 0.69%（小）和 3.39%（大）。这两列的 AP-P 不能直接相减或加权还原总分。布种列分别使用 9 张正常和 9 张异常，报三种子均值。

{split_table(modes)}

小区域上，LoRA 的真实 AP-P 为 0.771%，LDM 为 0.826%，真实图训练为 1.912%。三组都很低。按布种看，LoRA 在布 18、19 上略高于 LDM，在布 17 上落后 11.87 个百分点。面积与布种相互关联，大区域只出现在布 16、17。小区域的编辑优势还没有转成可靠的检测收益。

## 04　补充实验与负结果

以下六组是看到图像或主实验后增加的探索性检查。沿用同一批样本和训练预算，不能当成独立确认。

{loc(modes[6:])}

- [亮度分流](probe/gate_protocol.json)用底图决定生成器。至少一半像素灰度低于 12 时使用 LDM，其余用 LoRA。训练时 4 张底图走 LDM。
- [真实图混合](probe/supplement_protocol.json)把每个真实正例的第二次曝光换成一张合成图，真实和生成各 24 张。真实 + LDM 的 AUROC-I 提高，但 AP-P 低于纯真实。真实 + LoRA 的 AP-P 下降 11.58 个百分点。固定总预算意味着真实图曝光减半，无法据此判断增加总预算的增强效果。
- [局部融合](probe/blend_protocol.json)完整保留掩膜内生成像素，掩膜外用 8 像素余弦过渡并恢复底图。两组都下降，直接融合没有消除迁移问题。边缘伪影是可能的原因，尚未单独证明。
- [面积分流](probe/size_protocol.json)让训练集的 2 个大掩膜走 LDM，其余 22 个走 LoRA。测试只看图像。结果未超过单用 LDM。

## 05　可定位的 LDM 问题

1. **底图与布种错配。** 对历史 Stage-A Normal 20k 的 2,000 份 ori JPEG，逐个与 16 张训练底图的重编码字节做 SHA-256 比对，再查 ZJU 的 normal.train 布种。对应布种只有 500 / 2,000，分别为 128、124、124、124。pattern 表示布种，跨布种复用是生成流程的问题，不足以归因于 LDM 本身。本次所有新对照都按布种配底图。[完整映射](backgrounds.csv)
2. **背景重建存在误差。** 新对照中只走 LDM 的 VAE 编解码，远处 MAE 已有 3.27，完整生成为 3.37。重建值得单独排查，两个均值相近不能证明全部误差来自 VAE。[原始逐图数据](edits.csv)
3. **小缺陷的监督信号弱。** 训练集每类 6 张，只有 2 个大掩膜。256 像素下 LDM 的潜变量空间为 32 × 32 × 4，Qwen 为 16 × 16 × 64。更大的模型不能保证更细的空间控制。Qwen 还要从“遮住真实异常”迁移到“标记新正常布”，条件分布有变化。

## 06　实验范围与复核

- **数据**　每类 18 张编号异常图。001–006 用于训练，007–009 用于验证遮挡，010–018 用于编辑迁移诊断和下游真实测试。训练定位器只用 001–006 的掩膜。历史研究已评估过部分图像，且本次探索看过这些样本，后续正式确认须另取未用图像。
- **底图**　新选 ZJU normal.train 同布种样本。24 张用于训练合成，36 张用于迁移，12 张额外预备底图未参与打分。36 张 normal.test 仅用于定位测试。共 108 张正常和 72 张异常图检查过 RGB 指纹。按图像隔离，未证明不同布卷或拍摄批次互斥。
- **图像条件**　Qwen 用不透明洋红覆盖真实异常掩膜，目标为原图。覆盖区像素不见，外部仍可能有异常边缘。验证时 LDM 读插值底图与掩膜，Qwen 读同一可见背景加色块。迁移时均从独立正常底图出发。双方的原生接口、训练步数、噪声过程有别，比较的是现有两套方法。
- **生成器**　Qwen-Image-2.1，BF16，学习率 LoRA 1e-4、文本反推 1e-3，batch 1，种子 23，各 120 步。LoRA 的秩与 alpha 均为 8，8,388,608 个参数。文本反推替换 Qwen3-VL 输入中的单个 pattern 词元，每布种一个 4096 维向量，共 16,384 参数。两者其余基座冻结。Qwen 推理 40 步，CFG 1。LDM 用原版 PSP Stage-A Normal 20k 完整权重，训练代码 b359e11，推理代码 cece859，FP32，DDIM 200、CFG 3、tbf。两个渲染种子编号为 42 与 43，跨架构不共用噪声。
- **检测器**　CRISP DiscriminativeSubNetwork，64 起始通道，无额外增强。24 个训练掩膜每个两张正例，配 24 张独立正常图各重复两次。真实图基线也重复两次。每批 4 正 4 负，FocalLoss 与 Adam，20 轮共 240 步。仅在最终权重上评估。种子影响初始化和顺序，生成器只各训练一次，标准差只反映检测器波动。旧 8k 分数使用了不同分母和选轮方案，不能与这张表直接比较。

{seeds()}

**一致性**　{audit['checked_png']} 张渲染文件含 144 张重建对照，逐一校验 SHA-256。{audit['detectors']} 份定位权重和预测均核验，按预测分数重新分组积分，AP-P 最大差 {audit['max_ap_difference']:.2e}。抽查 pattern16_007，同批量同种子直接走官方管线，LoRA 和文本反推共 4 张都与缓存推理逐像素相同。改成单图推理会有小幅舍入差异。原始生成曾中断，LoRA 对比在核对 84 条既有记录后续跑。文本反推首次因图像序列长度错误在更新前失败，修正后从头跑完，保留原日志。

本地分支 codex/zju-qwen21-pilot 的 5d1ec36 实现编辑训练和推理，261aee8 实现对照和复算。整理代码后重导的 [477 份输入与配置](smoke/reexport.txt) 与实测文件逐字节一致。[LoRA 直接推理复核](smoke/direct_lora.json) · [反推直接推理复核](smoke/direct_tokens.json) · [独立对照页](GALLERY.html) · [代码和权重指纹](provenance.json)

[训练清单](data/manifest.json) · [训练底图](probe/manifest.json) · [测试正常图](probe/test_normal.json) · [逐种子定位](localization.csv) · [面积分组](localization_size.csv) · [改动统计](edit_size.json) · [复算记录](verified.json) · [LoRA 训练](adapter/train_receipt.json) · [文本反推训练](ti/train_receipt.json) · [基座哈希](model.sha256) · [复现指南](../../docs/ZJU_PILOT.md)

## 07　下一轮建议

保留真实图和 LDM 两条对照，先研究 LoRA 在小缺陷上的局部细节。固定同样的 24 张和优化步数，比较现有输入与对掩膜周边裁剪后放大的输入，用独立开发集观察缺陷对比度、背景漂移和小区域 AP-P。只有局部指标与真实定位一起改善，再用新的布卷和多个生成器种子确认。暂不扩大文本反推或掩膜融合实验。
"""
(a/'REPORT.md').write_text(body.replace('[GALLERY]','[打开逐张原图对照](GALLERY.html)'))
data=[]
for r in sorted((r for r in read('data/manifest.json') if r['split']!='train'),key=lambda r:(r['split']=='val',r['key'])):
    key=r['key']
    val=r['split']=='val'
    folder='data/pairs/'+key+'/'
    for seed in (42,43):
        paths={'插值底图' if val else '正常底图':folder+('proxy.png' if val else 'base.png'),'Qwen 输入':folder+('guide.png' if val else 'base_guide.png'),'掩膜':folder+'mask.png'}
        if val:paths['真实目标']=folder+'target.png'
        values={}
        controls=[] if val else [('recon','ldm_control')]
        for mode,base in controls+[('ldm','ldm_control'),('qwen','qwen_control'),('tokens','ti_control'),('lora','qwen_control')]:
            paths[names[mode]]=f'{base}/{mode}/{seed}/{key}.png'
            row=x[(x['mode']==mode)&(x['key']==key)&(x.seed==seed)].iloc[0]
            values[names[mode]]=f"改动 AP {100*row.edit_ap:.1f} · 远处误差 {row.far:.2f}"
        for f in paths.values():assert (a/f).is_file(),f
        data.append(dict(name=('验证' if val else '迁移')+'　'+key,seed=seed,images=paths,values=values,area=f"{100*r['area']/65536:.2f}%",base='真实图遮挡重建' if val else '正常底图 '+r['base_id']))
assert len(data)==96
choices=''.join(f'<option value="{i}">{r["name"]}</option>' for i,r in enumerate(data[::2]))
gallery="""<section id="gallery"><div class="kicker">逐张检查　/　36 组迁移 · 12 组重建</div>
<div class="controls"><button id="prev" aria-label="上一张">←</button><select id="pair" aria-label="选择图像">CHOICES</select><button id="next" aria-label="下一张">→</button>
<select id="seed" aria-label="选择种子"><option value="0">种子 42</option><option value="1">种子 43</option></select></div>
<div class="controls"><button onclick="go(3,0)">16_013 · 大区域</button><button onclick="go(18,0)">18_010 · 暗底局部变化</button><button onclick="go(19,0)">18_011 · 小区域</button><button onclick="go(31,1)">19_014 · 失效</button><button onclick="go(36,0)">16_007 · 重建</button></div>
<p id="info"></p><div id="photos"></div><small>点击图片可查看未经处理的原始 PNG。迁移图使用新底图，不存在一一对应的真实异常目标。</small></section>""".replace('CHOICES',choices)
js="""const data=DATA;
const elem=id=>document.getElementById(id);
const pick=elem('pair'),seed=elem('seed');
function go(i,s){
 pick.value=(i+48)%48;seed.value=s;
 const r=data[Number(pick.value)*2+Number(seed.value)];
 elem('info').textContent=r.base+'　·　掩膜面积 '+r.area+'　·　种子 '+r.seed;
 elem('photos').replaceChildren();
 for(const [name,path] of Object.entries(r.images)){
 const link=document.createElement('a');link.href=path;link.target='_blank';link.rel='noopener';
 const img=new Image();img.src=path;img.alt=name;
 const title=document.createElement('b');title.textContent=name;
 const foot=document.createElement('small');foot.textContent=r.values[name]||'';
 link.append(img,title,foot);elem('photos').append(link);
 }}
pick.onchange=seed.onchange=()=>go(+pick.value,+seed.value);
elem('prev').onclick=()=>go(+pick.value-1,+seed.value);
elem('next').onclick=()=>go(+pick.value+1,+seed.value);
go(19,0);""".replace('DATA',json.dumps(data,ensure_ascii=False))
css="""
*{box-sizing:border-box}body{margin:0;background:#f3f5f6;color:#183246;font:16px/1.85 system-ui,"Noto Sans CJK SC",sans-serif}
main{margin:34px auto;padding:44px clamp(18px,4vw,62px);max-width:1260px;background:white;border-radius:18px}
h1,h2{line-height:1.35;letter-spacing:-.025em}h1{font-size:clamp(26px,3.3vw,44px);margin:0 0 8px}h1+p,small{color:#547084}h2{margin-top:55px;font-size:25px;border-top:1px solid #d8e4ea;padding-top:27px}
a{color:#006c71;text-underline-offset:.22em}strong{color:#075f62}li{margin:.6em 0}nav,.controls{display:flex;flex-wrap:wrap;gap:9px;align-items:center}
nav{margin:0 0 32px}nav a,button,select{border:1px solid #bfd3d7;background:white;color:#144957;font:inherit;font-size:14px;padding:.35em .86em;border-radius:8px;cursor:pointer;text-decoration:none}
nav a:hover,button:hover{background:#ddf3ec}.kicker{color:#155963;font-size:.85em;letter-spacing:.075em;font-weight:bold}
.tablewrap{width:100%;overflow:auto;margin:22px auto}table{font-size:14px;line-height:1.5;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}thead{background:#14344b;color:white}tbody tr:nth-child(even){background:#f2f7f8}
td,th{padding:12px 13px}td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:inherit}tr{background:inherit}
tr.focus{background:#d9f5eb!important;color:#075550;font-weight:650}tr.ref{background:#e4edf9!important;color:#204974}
#gallery{background:#f1f6f7;padding:22px;border-radius:12px;margin-top:32px}#gallery p{font-size:14px}.controls{margin:10px 0}
#photos{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:12px 0}
#photos a{display:block;text-decoration:none}#photos img{display:block;width:100%;height:auto;border-radius:5px}#photos b{display:block;font-size:14px;margin-top:4px}
#photos small{display:block;font-size:12px}#photos a:hover img{outline:3px solid #0c9084}
@media(max-width:810px){main{margin:0;border-radius:0}#photos{grid-template-columns:repeat(2,minmax(0,1fr))}#gallery{padding:12px}body{font-size:15px}h2{font-size:22px}}
@media print{main{margin:0;padding:0}table{font-size:10px}td,th{padding:5px}nav,.controls{display:none}table,#gallery{break-inside:avoid}}
"""
soup=BeautifulSoup(markdown.markdown(body,extensions=['tables']),'html.parser')
for table_node in soup.find_all('table'):
    table_node.wrap(soup.new_tag('div',attrs={'class':'tablewrap'}))
    for row in table_node.select('tbody tr'):
        method=row.find('td').get_text()
        if method==names['lora']:row['class']='focus'
        if method==names['ldm']:row['class']='ref'
for i,h in enumerate(soup.find_all('h2'),1):h['id']='s'+str(i)
soup.find('p',string='[GALLERY]').replace_with(BeautifulSoup(gallery,'html.parser'))
nav='<nav>'+''.join(f'<a href="#{k}">{label}</a>' for k,label in [('s1','主实验'),('s2','生成质量'),('gallery','逐图检查'),('s3','小缺陷'),('s4','补充实验'),('s5','LDM 审查'),('s6','复核与下载'),('s7','下一轮')])+'</nav>'
page=f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ZJU · Qwen-Image-2.1 与 LDM 实测</title><style>{css}</style><main>{nav}{soup}</main><script>{js}</script></html>'
(a/'REPORT.html').write_text(page)
print('reports',len(page),'cases',len(data),'tables',len(soup.find_all('table')))
gallery_page=f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ZJU · 原始图像对照</title><style>{css}main{{margin:10px auto;padding:10px 20px}}#gallery{{margin-top:8px}}</style><main><a href="REPORT.html">返回完整实验报告</a>{gallery}</main><script>{js}</script></html>'
(a/'GALLERY.html').write_text(gallery_page)
