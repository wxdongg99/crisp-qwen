"""Build a local, read-only report from the pilot and the paired long run."""
from pathlib import Path
import json
import os
import re
from statistics import mean, stdev
import pandas as pd
import numpy as np
import markdown
from bs4 import BeautifulSoup

root=Path(__file__).resolve().parent
old=root.parent/'zju_pilot_20261215'
def read(p):
    return json.loads(p.read_text())
def put(name,s):
    p=root/name
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(s)
    tmp.replace(p)
def table(cols,rows):
    line=lambda r:'| '+' | '.join(map(str,r))+' |'
    return '\n'.join([line(cols),line(['---']+['---:']*(len(cols)-1))]+[line(r) for r in rows])
def prefix(a):
    return 'LFP' if a=='lfp' else '全图'
def pm(values,n=2):
    return f'{100*mean(values):.{n}f} ± {100*stdev(values):.{n}f}'
def pct(v):
    return f'{v*100:.2f}'
def metric(obj,k):
    return f"{obj[k]['mean']*100:.2f} ± {obj[k]['sd']*100:.2f}"

steps=[0,120]+list(range(1000,8001,1000))
arms=['global','lfp']
valid={}
for arm in arms:
    for step in steps:
        folder=root/arm
        path=folder/'base.json' if step==0 else folder/f'step-{step:05}/validation.json'
        if path.is_file():valid[arm,step]=read(path) if step==0 else read(path)['metrics']
common=[step for step in steps if all((arm,step) in valid for arm in arms)]
last=common[-1]
def val(arm,step,k):
    return valid[arm,step]['mean'][k]
def diff(step,k):
    return 100*(val('lfp',step,k)/val('global',step,k)-1)
def change(arm,k):
    return 100*(val(arm,last,k)/val(arm,120,k)-1)
def gain_text(v):
    return ('下降' if v<0 else '上升')+f' {abs(v):.2f}%'
def validation_table():
    fields=['foreground','background','global']
    header=['步数','前景 · 全图组','前景 · LFP','背景 · 全图组','背景 · LFP','全图 · 全图组','全图 · LFP']
    rows=[[str(s)]+[f'{val(a,s,k):.5f}' for k in fields for a in arms] for s in common]
    return table(header,rows)
def curve(k,label):
    seq=common[1:]
    values=[val(a,s,k) for a in arms for s in seq]
    low,high=min(values),max(values)
    pad=max(1e-6,(high-low)*.12)
    low-=pad;high+=pad
    x=lambda s:66+390*(s-120)/max(1,(last-120))
    y=lambda v:22+142*(high-v)/(high-low)
    parts=[f'<figure><figcaption>{label} ↓</figcaption><svg viewBox="0 0 480 215" role="img" aria-label="{label}">']
    for v in np.linspace(low,high,4):
        parts.append(f'<line x1="66" x2="456" y1="{y(v)}" y2="{y(v)}" stroke="#e4ebef"/><text x="3" y="{y(v)+5}">{v:.4f}</text>')
    for s in seq:
        if s in (120,1000) or s%2000==0 or s==last:
            txt='120' if s==120 else f'{s//1000}k'
            parts.append(f'<text text-anchor="middle" x="{x(s)}" y="191">{txt}</text>')
    for a,c in zip(arms,['#245796','#00775f']):
        coords=' '.join(f'{x(s)},{y(val(a,s,k))}' for s in seq)
        parts.append(f'<polyline stroke="{c}" stroke-width="2.8" fill="none" points="{coords}"/>')
        for s in seq:
            v=val(a,s,k)
            parts.append(f'<circle cx="{x(s)}" cy="{y(v)}" r="4" fill="{c}"><title>{prefix(a)} · {s} 步 · {v:.6f}</title></circle>')
    return ''.join(parts)+'</svg></figure>'
def per_class():
    pair=[]
    for a in arms:
        temp=pd.DataFrame(valid[a,last]['records'])
        temp=temp.groupby('key')[['foreground','background','global']].mean()
        pair.append(temp)
    allrows=[]
    for label in ['pattern16','pattern17','pattern18','pattern19','全部']:
        v=[df if label=='全部' else df[df.index.str.startswith(label)] for df in pair]
        allrows.append([label]+[f"{df[k].mean():.5f}" for k in ['foreground','background'] for df in v]+[str((v[1].foreground<v[0].foreground).sum())+' / '+str(len(v[0]))])
    return table(['布种','前景 · 全图组','前景 · LFP','背景 · 全图组','背景 · LFP','LFP 前景误差更低'],allrows)

def by_timestep():
    rows=[]
    pieces=[]
    for arm in arms:
        for s in common:
            df=pd.DataFrame(valid[arm,s]['records']).assign(arm=arm,step=s)
            pieces.append(df)
            if s not in (120,2000,4000,last):continue
            vals=df.groupby('index').foreground.mean()
            rows.append([prefix(arm),s]+[f'{f:.5f}' for f in vals])
    pd.concat(pieces,ignore_index=True).to_csv(root/'validation_per_image.csv',index=False)
    return table(['组别','步数','σ≈0.875','σ≈0.625','σ≈0.375','σ≈0.125'],rows)


def fit_table():
    if not (root/'fit_check.csv').exists():return ''
    fit=pd.read_csv(root/'fit_check.csv')
    assert len(fit)==16
    rows=[]
    for a in arms:
        for s in (120,2000,4000,8000):
            subset=fit[(fit.arm==a)&(fit.step==s)].set_index('split')
            rows.append([prefix(a),s]+[f"{subset.loc[part,k]:.5f}" for k in ('foreground','background') for part in ('train','val')])
    return f"""### 补充复核 · 是否过拟合

{table(['组别','步数','前景 · 训练原图','前景 · 验证','背景 · 训练原图','背景 · 验证'],rows)}

看到中期验证曲线后补做。重新加载保存的 FP32 训练参数，在 24 张未增强训练原图与 12 张验证图上使用官方前向。每图 4 个固定噪声条件，各检查点共享输入。验证记录最大复算误差 {fit.max_validation_delta.max():.3g}。在 2k 到 8k 之间，两组训练图的前景误差继续下降，而验证图的前景误差上升，出现过拟合迹象。这两个集合的布种比例相同，掩膜形状和面积分布不同，优先比较各列随步数的变化。[明细](fit_per_image.csv) · [分组表](fit_check.csv)
"""

def validation_summary():
    return f"""## 固定噪声验证

两组最新共同检查点为 **{last:,} 步**。LFP 相对全图组的前景误差{gain_text(diff(last,'foreground'))}，背景误差{gain_text(diff(last,'background'))}。从 120 步到 {last:,} 步，LFP 自身的前景误差{gain_text(change('lfp','foreground'))}，全图组的前景误差{gain_text(change('global','foreground'))}。

[CURVES]

{validation_table()}

每次使用 12 张原始验证图，每图 4 个固定调度器下标和固定噪声，共 48 次前向。验证用官方 DiT，所有值越低越好。两组使用完全相同的 LFP 支持区域统计前景和背景。全图均值与分区均值的简单平均不同。两组实际优化目标不同，直接比较各自的训练 loss 会误导。

### 不同噪声水平的前景误差

{by_timestep()}

每列使用相同的 12 张验证图。σ 是注入目标 latent 的噪声系数。每列每图使用一个固定噪声样本。[各步、各图、各噪声条件的记录](validation_per_image.csv)

{fit_table()}

### 按布种复核最近共同检查点

{per_class()}

每种布 3 张图，先对每张的 4 个噪声条件求平均。“更低”按图统计。验证误差只检验带噪目标的速度预测，与定位器 AP-P 分开判断。
"""

def protocol():
    return """## 掩膜、增强与训练条件

- 沿用 ZJU pattern16–19。每种布 001–006 训练、007–009 验证、010–018 仅供训练后诊断和真实测试。故障样本与旧先导实验相同，按图像隔离，不能视为全新独立布卷。
- 24 个原始样本各有 24 个版本。原图、上下翻转、左右翻转、180° 翻转，加 20 个同步裁剪、翻转和亮度扰动。裁剪保留整个缺陷框，先对齐图像和二值标注，再覆盖洋红色引导区。576 个训练版本中有 569 个不同的 RGB 结果。每张原图被训练抽取 333 或 334 次，每个固定版本出现 13 或 14 次。7 份重复均在同一源图内部。增强后像素和掩膜与验证及测试均无完全相同的哈希。
- CRISP 使用 Stage-A Normal 20k 中冻结的四通道 VAE，调用原始 tbf 分支投影到 32 × 32。大于 20% 的 48 个训练版本沿用双线性回退。再把 2 × 2 覆盖率平均到 Qwen 的 16 × 16 潜空间。LFP 只用于训练损失与分区统计，推理保持原有图文编辑接口。
- 直接双线性缩到 16 × 16 再按 0.5 二值化，在 576 个训练版本中有 177 个空掩膜。CRISP 路径为空的有 0 个。标注像素落入非零网格的逐图平均比例从 42.71% 升至 99.81%。非零格数也由平均 12.0 个扩大到 42.2 个，可能覆盖正常背景。对照组训练始终使用全图损失，直接双线性只用于诊断。
- 两组均从 Qwen-Image-2.1 基座新建 rank 8、alpha 8 的同一份 LoRA 初值，更新 32 个 DiT 块的注意力 Q、K、V、输出投影。每组 8,388,608 个参数，batch 1，BF16，FP32 适配器训练参数，AdamW，固定学习率 1e-4，seed 23，共用 576 份缓存、逐步样本顺序、时间步与噪声。LFP 组分别归一化前景、背景的速度均方误差，各取一半。全图组均匀平均。设计保留了背景约束，与原 LDM 的纯掩膜目标有区别。
- 预处理时 VAE 与图文编码器分在两卡，训练阶段一张 4090 跑一组。固定布局 CUDA Graph 与官方前向做启动校验，确定性模式下首步梯度最大绝对差为 0。8 步连续更新与中途第 4 步恢复，逐步记录、参数和 AdamW 状态一致。恒定学习率，随机噪声由种子和全局步数确定。两组训练的峰值张量分配量均为 17.93 GiB。包含启动和验证，LFP 组用时约 25 分钟，全图组约 27 分钟。两张卡的显示负载有差异。
- 本轮验证 8k 下 LFP 加权对比全图均值，也比较增强条件下 120 与 8000 步的差异。没有 8k 无增强组或其他区域加权方式，无法单独分离增强效果和 LFP 投影算法自身的收益。各生成器只训练了一个随机种子。

[查看每个掩膜及其增强版本](LFP.html) · [掩膜覆盖数据](mask_coverage.csv) · [训练协议](protocol.json) · [时长对照](comparison.json) · [增强清单](inputs/views.json) · [复现指南](../../docs/ZJU_LFP.md) · [全图训练记录](global.log) · [LFP 训练记录](lfp.log)
""".replace('各取一半。全图组','各取一半。全图组')

def localization():
    ref=read(old/'localization.json')
    psize=pd.read_csv(old/'localization_size.csv')
    names={'ldm':'LDM Normal 20k','lora':'旧 LoRA 120 · 无增强','real':'直接使用真实训练图'}
    loaded={}
    loc_rows=[];class_rows=[];seed_rows=[]
    data=pd.read_csv(old/'localization.csv')
    for key in ['real','ldm','lora','global-120','lfp-120','global-8000','lfp-8000']:
        if key in names:
            idx=data[data['mode']==key].sort_values('seed')
            metrics=ref[key]
            subset=psize[psize['mode']==key]
            small,large=[pm(list(subset[subset['size']==sz].ap_p),3) for sz in ['le20','gt20']]
        else:
            path=root/'eval'/key/'localization.json'
            if not path.exists():continue
            name,st=key.split('-')
            names[key]=prefix(name)+' · '+st+' 步'
            result=read(path)
            metrics=result['metrics']
            idx=pd.DataFrame(result['results']).sort_values('seed')
            small,large=[pm(list(idx[sz]),3) for sz in ['le20','gt20']]
        loaded[key]=idx
        loc_rows.append([names[key]]+[metric(metrics,k) for k in ['ap_p','auroc_p','f1_p','pro','auroc_i']])
        class_rows.append([names[key],small,large]+[pct(metrics['pattern'+str(i)]['mean']) for i in range(16,20)])
        seed_rows.append([names[key]]+[pct(s) for s in idx.ap_p])
    detail=''
    if 'global-8000' in loaded and 'lfp-8000' in loaded:
        g,l=loaded['global-8000'],loaded['lfp-8000']
        delta=(l.ap_p.to_numpy()-g.ap_p.to_numpy())*100
        detail=f"8k 时 LFP 相对全图组的真实定位 AP-P 差值为 **{mean(delta):+.2f} 个百分点**。逐种子差值为 {', '.join(f'{v:+.2f}' for v in delta)} 个百分点。"
        if len(loaded)==7:
            for k in ['global','lfp']:
                change=(loaded[k+'-8000'].ap_p.mean()-loaded[k+'-120'].ap_p.mean())*100
                detail+=f" {prefix(k)}组从 120 步延长至 8k 后，AP-P 变化 {change:+.2f} 个百分点。"
        combined=pd.concat([df.assign(experiment=key) for key,df in loaded.items()],ignore_index=True)
        combined.to_csv(root/'detectors.csv',index=False)
    return f"""## 真实定位

{detail}

{table(['训练正例','AP-P ↑','AUROC-P ↑','F1-P ↑','PRO ↑','AUROC-I ↑'],loc_rows)}

主指标 AP-P 先汇总同一次训练的全部测试像素，再按 3 个定位器种子报告均值 ± 样本标准差，单位为百分数。每组用 24 个训练掩膜，配独立同布种正常图各渲染两次。定位器每批 4 正 4 负，固定训练 240 步，取最终权重。测试为 36 张真实异常与 36 张独立正常。历史参考行采用相同定位协议。旧 LoRA 与本轮的增强、采样和训练执行路径不同，优先看本轮两组的配对差异。

### 按面积与布种拆分

{table(['训练正例','≤20%','>20%','布 16','布 17','布 18','布 19'],class_rows)}

两列面积子集分别包含 31 张和 5 张异常，均加入全部 36 张正常图。大区域仅 5 张但占约 75% 异常像素，分组 AP-P 不应直接平均还原总分。每种布的 AP-P 使用同类 9 张异常与 9 张正常，显示三种子均值。

### 每个定位器种子的 AP-P

{table(['训练正例','种子 0','种子 7','种子 42'],seed_rows)}
"""

def edit_data():
    pilot=pd.read_csv(old/'edits.csv')
    data=[]
    for name,select in [('LDM Normal 20k','ldm'),('旧 LoRA 120','lora')]:
        data.append((name,pilot[pilot['mode']==select]))
    for arm in arms:
        path=root/'eval'/f'{arm}-8000'/'edits.csv'
        if not path.exists():return ''
        data.append((prefix(arm)+' 8k',pd.read_csv(path)))
    rows=[]
    for name,df in data:
        q=df[df.split=='holdout']
        v=df[df.split=='val']
        assert len(q)==72 and len(v)==24
        rows.append([name,pct(q.edit_ap.mean()),pct(q[q.area<=.2].edit_ap.mean()),pct(q[q.area>.2].edit_ap.mean()),
                     f'{q.far.mean():.2f}',f'{q.far.median():.2f}',str((q.far>10).sum())+'/72',f'{v.target_mae.mean():.2f}'])
    return f"""## 编辑质量与背景保持

{table(['生成器','改动 AP','≤20%','>20%','远处 MAE','远处中位数','MAE >10','遮挡 MAE'],rows)}

36 张同布种新正常底图配 36 张真实掩膜，各渲染 2 次。改动 AP 是输出与底图灰度差的绝对值对给定掩膜的逐图 AP 均值，单位为百分数。数值高仅说明改动集中。远处 MAE 在掩膜扩展 8 像素以外计算，单位为 0–255 灰度。最后一列使用 12 张验证图的掩膜内重建误差，不参与挑选评测权重。同一批图使用线性插值的掩膜内 MAE 为 4.11。

两次渲染先按掩膜取均值。LFP 在 31 个较小掩膜中有 9 个改动 AP 更高，在 5 个大掩膜中有 3 个更高。面积分组是沿用 LDM 的 20% 规则，按布种统计并不独立。两组都没有再出现先导实验的 3 次远处 MAE 超过 10 的情况。掩膜内两次渲染的平均 RGB 差异在全图组为 2.70、LFP 组为 2.50，先导版为 6.96。输出对种子的敏感性下降，仍需留意缺陷多样性。

[逐张切换两组 8k 与原始对照](GALLERY.html) · [全图逐图记录](eval/global-8000/edits.csv) · [LFP 逐图记录](eval/lfp-8000/edits.csv)
"""
css="""*{box-sizing:border-box}body{margin:0;background:#edf2f4;color:#183246;font:16px/1.82 system-ui,'Noto Sans CJK SC',sans-serif}main{margin:26px auto;border-radius:16px;max-width:1320px;padding:40px clamp(16px,4vw,58px);background:white}
h1{font-size:clamp(25px,3.4vw,41px);line-height:1.3;margin:0 0 10px;letter-spacing:-.03em}h1+p,small{color:#50667a}
h2{margin-top:40px;border-top:1px solid #d8e3ea;padding-top:28px;font-size:26px}a,strong{color:#00695e}a{text-underline-offset:4px}
li{margin-bottom:10px}nav{display:flex;flex-wrap:wrap;gap:9px;margin:0 0 28px}nav a,button,select{font-size:14px;text-decoration:none;padding:.5em 1em;border-radius:8px;color:#194559;border:1px solid #bbd3d4;background:white;cursor:pointer}
button:hover,nav a:hover{background:#e4f4ef}
.wrap{overflow-x:auto;margin:22px 0}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;line-height:1.55;font-variant-numeric:tabular-nums}
th,td{padding:11px 14px}thead{background:#1b354a;color:white}tr{background:inherit}tbody tr:nth-child(even){background:#f3f6f8}tr.filter{background:#ddf4ec!important;color:#075c49;font-weight:650}tr.ctrl{background:#e3ecfb!important;color:#184576}th:first-child,td:first-child{position:sticky;left:0;background:inherit;text-align:left}
.figures{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0;padding:12px;border:1px solid #d7e6e9;border-radius:8px}figcaption{font-weight:650}svg{width:100%;font:15px system-ui;fill:#536c7e}
#shots{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:13px}#shots img{display:block;width:100%;aspect-ratio:1;border-radius:5px}
#shots b,#shots small{display:block}#shots a{text-decoration:none}#shots small{font-size:12px}.legend{margin:18px 0;font-weight:650}.legend b{color:#245796}.legend span{color:#00775f}
@media(max-width:850px){main{margin:0}#shots{grid-template-columns:repeat(2,minmax(0,1fr))}.figures{grid-template-columns:1fr}h2{font-size:22px}body{font-size:15px}}
@media print{main{margin:0;padding:0}nav{display:none}table{font-size:10px}th,td{padding:4px}table,figure{break-inside:avoid}}
"""
def html(content,title,script=''):
    return f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{css}</style></head><body><main>{content}</main>{script}</body></html>'

def gallery():
    records=[]
    for row in sorted((r for r in read(old/'data/manifest.json') if r['split']!='train'),key=lambda r:(r['split']=='val',r['key'])):
        val=row['split']=='val'
        key=row['key']
        folder=old/'data/pairs'/key
        for seed in [42,43]:
            files=[('插值底图' if val else '正常底图',folder/('proxy.png' if val else 'base.png')),
                   ('Qwen 输入',folder/('guide.png' if val else 'base_guide.png')),('GT 掩膜',folder/'mask.png'),
                   ('真实目标' if val else 'Qwen 原版',folder/'target.png' if val else old/f'qwen_control/qwen/{seed}/{key}.png'),
                   ('LDM Normal 20k',old/f'ldm_control/ldm/{seed}/{key}.png'),
                   ('旧 LoRA 120',old/f'qwen_control/lora/{seed}/{key}.png'),
                   ('全图 8k',root/f'eval/global-8000/qwen_control/lora/{seed}/{key}.png'),
                   ('LFP 8k',root/f'eval/lfp-8000/qwen_control/lora/{seed}/{key}.png')]
            for name,f in files:assert f.is_file(),f
            records.append(dict(key=key,seed=seed,area=round(row['area']*100/65536,3),
                                name=('验证' if val else '迁移')+'　'+key,
                                images=[(name,os.path.relpath(f,root)) for name,f in files]))
    assert len(records)==96
    body="""<nav><a href="REPORT.html">实验报告</a><a href="LFP.html">掩膜投影</a></nav><h1>同底图、同掩膜的生成结果</h1>
<p>迁移组与真实异常使用不同的底图。验证组的真实目标只用于重建对照。点击图片可打开原始 PNG。</p>
<nav><button id="prev">上一张</button><select id="pick" aria-label="切换样本"></select><button id="next">下一张</button>
<select id="seed" aria-label="渲染种子"><option value="0">种子 42</option><option value="1">种子 43</option></select>
<button onclick="go(3,0)">大面积</button><button onclick="go(19,0)">细线</button><button onclick="go(31,1)">近黑底图</button><button onclick="go(36,0)">验证图</button></nav>
<p id="info"></p><div id="shots"></div>"""
    script="""<script>const data=DATA;
const id=k=>document.getElementById(k),pick=id('pick'),seed=id('seed');
data.filter(x=>x.seed===42).forEach((r,i)=>pick.add(new Option(r.name,i)));
function go(i,j){i=(i+48)%48;pick.value=i;seed.value=j;const row=data[i*2+j];id('info').textContent=row.name+'　·　标注面积 '+row.area+'%　·　种子 '+row.seed;
id('shots').replaceChildren();
for(const [name,path] of row.images){const a=document.createElement('a'),img=new Image(),b=document.createElement('b');a.href=path;a.target='_blank';a.rel='noopener';
img.src=path;img.alt=name;b.textContent=name;a.append(img,b);id('shots').append(a);}}
pick.onchange=seed.onchange=()=>go(+pick.value,+seed.value);id('prev').onclick=()=>go(+pick.value-1,+seed.value);id('next').onclick=()=>go(+pick.value+1,+seed.value);go(3,0);</script>"""
    put('GALLERY.html',html(body,'8k 编辑对比',script.replace('DATA',json.dumps(records,ensure_ascii=False))))

def render():
    allcomplete=all((root/f'eval/{a}-{s}/localization.json').is_file() for a in arms for s in (120,8000))
    edits=edit_data()
    if edits:gallery()
    final=allcomplete and edits and (root/'audit-8000.json').exists()
    title='Qwen-Image-2.1 · LFP 与全图训练对照'
    heading=f'# {title}\n\nZJU-Leaper · 2026 年 12 月 15 日 · 256 × 256 · 两张 RTX 4090 · 共同检查点 {last:,} 步\n\n'
    if final:
        heading+=(root/'conclusion.md').read_text()+'\n\n' if (root/'conclusion.md').exists() else ''
    else:heading+='**阶段记录**　只列出两组均已保存的检查点。最终评价使用 8,000 步。\n\n'
    body=heading
    if allcomplete:body+=localization()+'\n'
    body+=validation_summary()+'\n'+edits+'\n'+protocol()
    if final:
        body+="""
## 复核与下载

两组共 18 份训练断点通过 SHA-256、优化器步数、FP32 训练参数与 BF16 导出权重对应检查。重新加载两组 8k 权重各 256 个张量。下游共 12 次训练，检查所有图像和预测文件指纹，并使用独立计算的 AP-P 复核结果。

[核验记录](completed.json) · [验证损失表](validation-8000.csv) · [训练审计](audit-8000.json) · [导出回读](loaded-8000.json) · [下游结果](detectors.csv) · [LFP 8k 权重](lfp/step-08000/pytorch_lora_weights.safetensors) · [全图 8k 权重](global/step-08000/pytorch_lora_weights.safetensors) · [代码版本](code_revision.txt)
"""
    put('REPORT.md',body.replace('[CURVES]','[查看损失曲线](REPORT.html)'))
    soup=BeautifulSoup(markdown.markdown(body,extensions=['tables']),'html.parser')
    for t in soup.find_all('table'):
        t.wrap(soup.new_tag('div',attrs={'class':'wrap'}))
        for tr in t.select('tbody tr'):
            value=tr.select_one('td').get_text()
            if value in ('LFP · 8000 步','LFP 8k',str(last)):tr['class']='filter'
            if value in ('全图 · 8000 步','全图 8k'):tr['class']='ctrl'
    charts='<div class="legend"><b>● 全图组</b>　<span>● LFP 组</span>　<small>从 120 步起绘制。悬停查看精确值。</small></div><div class="figures">'+''.join(curve(k,label) for k,label in [('foreground','前景误差'),('background','背景误差'),('global','全图误差')])+'</div>'
    soup.find('p',string='[CURVES]').replace_with(BeautifulSoup(charts,'html.parser'))
    nav='<nav>'
    for i,h in enumerate(soup.find_all('h2')):
        h['id']='s'+str(i)
        nav+=f'<a href="#s{i}">{h.get_text()}</a>'
    nav+='<a href="LFP.html">掩膜对照</a>'
    if edits:nav+='<a href="GALLERY.html">生成图对照</a>'
    nav+='</nav>'
    for link in soup.find_all('a'):
        ref=link['href']
        assert (root/ref).exists(),ref
    put('REPORT.html',html(nav+str(soup),title))
    print('latest',last,'final',bool(final),'foreground/bkg gap %',*[round(diff(last,k),3) for k in ['foreground','background']])

if __name__=='__main__':render()
