"""Build a read-only report from paired CSVs. Uses the local analysis environment."""
from pathlib import Path
import json
import markdown
from bs4 import BeautifulSoup
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
adam=root.parent/'zju_lfp8k_20261215'
latest=max(int(p.stem.split('-')[-1]) for p in root.glob('paired-[0-9]*.csv'))
read=lambda p:json.loads(p.read_text())
pairs=pd.read_csv(root/f'paired-{latest}.csv')
arms=['global','lfp']
names={'global':'全图','lfp':'LFP'}
methods=['adamw','muon']
labels={'adamw':'AdamW','muon':'Muon'}
steps=sorted(pairs.step.unique())
metric_labels={'objective':'训练目标','global':'全图','foreground':'前景','background':'背景'}
def table(header,rows):
    def line(row):return '| '+' | '.join(str(v) for v in row)+' |'
    return '\n'.join([line(header),line(['---']+['---:']*(len(header)-1))]+[line(row) for row in rows])
def select(df,a,metric='objective'):
    return df[(df.arm==a)&(df.metric==metric)].sort_values('step').set_index('step')
def pair(row):
    return [f'{row.adamw:.6f}',f'{row.muon:.6f}',f'{row.relative_pct:+.2f}%',str(int(row.wins))+'/12']
def val_table(df,keys):
    rows=[]
    for s in keys:
        rows.append([s]+sum((pair(select(df,a).loc[s]) for a in arms),[]))
    return table(['步数','全图 AdamW','全图 Muon','变化','Muon 较低','LFP AdamW','LFP Muon','变化','Muon 较低'],rows)
def metrics_table(data,steps):
    rows=[]
    for a in arms:
        for k in ['foreground','background','global']:
            if a=='global' and k=='global':continue
            d=select(data,a,k)
            for s in steps:
                rows.append([names[a],metric_labels[k],s]+pair(d.loc[s]))
    return table(['训练方式','误差区域','步数','AdamW','Muon','变化','Muon 更低'],rows)
def best():
    rows=[]
    for a in arms:
        frame=select(pairs[pairs.step>0],a)
        for k in methods:
            s=int(frame[k].idxmin())
            v=frame.loc[s,k]
            z=frame.loc[latest,k]
            base=root if k=='muon' else adam
            checkpoint=base/a/f'step-{s:05}'/'pytorch_lora_weights.safetensors'
            rel=checkpoint.relative_to(root) if base==root else Path('..')/adam.name/checkpoint.relative_to(adam)
            rows.append([names[a],labels[k],f'[{s}]({rel})',f'{v:.6f}',f'{z:.6f}',f'{(z/v-1)*100:+.2f}%'])
    return table(['训练方式','优化器','最低点步数','最低损失',f'{latest} 步损失','相对最低点'],rows)

def curve(a):
    series=select(pairs[pairs.step>0],a)
    values=series[methods].to_numpy().flatten()
    ymin,ymax=min(values),max(values)
    pad=max((ymax-ymin)*.12,0.00005)
    ymin-=pad;ymax+=pad
    x=lambda k:80+470*(k-120)/max(1,latest-120)
    y=lambda v:24+185*(ymax-v)/(ymax-ymin)
    lines=[f'<figure><figcaption>{names[a]} · 验证损失 ↓</figcaption><svg viewBox="0 0 578 250" aria-label="{names[a]}验证曲线" role="img">']
    for v in np.linspace(ymin,ymax,5):
        lines.append(f'<line x1="80" x2="550" y1="{y(v)}" y2="{y(v)}" stroke="#dee6eb"/><text x="3" y="{y(v)+5}">{v:.5f}</text>')
    for k in series.index:
        label=str(k) if k<1000 else str(k//1000)+'k'
        lines.append(f'<text x="{x(k)}" y="234" text-anchor="middle">{label}</text>')
    for k,color in [('adamw','#235696'),('muon','#00775b')]:
        coords=' '.join(f'{x(int(step))},{y(v)}' for step,v in series[k].items())
        lines.append(f'<polyline stroke="{color}" fill="none" stroke-width="2.6" points="{coords}"/>')
        for step,v in series[k].items():
            lines.append(f'<circle cx="{x(step)}" cy="{y(v)}" r="4" stroke="white" stroke-width="1" fill="{color}"><title>{labels[k]} · {step} 步 · {v:.7f}</title></circle>')
    return ''.join(lines)+'</svg></figure>'
def breakdown():
    raw=[]
    for a in arms:
        for name,d in [('adamw',adam),('muon',root)]:
            for s in steps:
                data=read(d/a/f'step-{s:05}/validation.json')['metrics'] if s else read(d/a/'base.json')
                raw.extend(dict(arm=a,optimizer=name,step=s,**r) for r in data['records'])
    f=pd.DataFrame(raw)
    f.to_csv(root/'fixed_per_sample.csv',index=False)
    assert len(f)==2*2*len(steps)*48
    f['label']=f.key.str.split('_').str[0]
    rows=[]
    for group,part in f[f.step==latest].groupby('label'):
        row=[group]
        for a in arms:
            z=part[part.arm==a].groupby('optimizer').objective.mean()
            row.extend([f'{z.adamw:.6f}',f'{z.muon:.6f}',f'{100*(z.muon/z.adamw-1):+.2f}%'])
        rows.append(row)
    return table(['布种','全图 AdamW','全图 Muon','变化','LFP AdamW','LFP Muon','变化'],rows)
def diagnostic():
    path=root/'paired-intervals.csv'
    if not path.exists():return ''
    df=pd.read_csv(path)
    rows=[]
    for x in df[df.noise=='fresh'].itertuples():
        rows.append([names[x.arm],x.step,f'{x.change_pct:+.2f}%',f'[{x.ci_lo:+.2f}%, {x.ci_hi:+.2f}%]'])
    return table(['训练方式','步数','换噪声后相对变化','按图重采样的 95% 区间'],rows)+'''

用同图上的 Muon 与 AdamW 作配对，先对每张图的所有噪声求平均，再按布种各自有放回地抽取 3 张图，重复 10,000 次。区间只描述这 12 张验证图内部的波动，不包含更换训练种子的影响。[重采样明细](paired-intervals.csv)'''


def repeated():
    if not all((root/f'replay-summary-{a}.csv').exists() for a in arms):return ''
    summary=pd.concat([pd.read_csv(root/f'replay-summary-{a}.csv') for a in arms],ignore_index=True)
    details=pd.concat([pd.read_csv(root/f'replay-{a}.csv') for a in arms],ignore_index=True)
    assert len(details)==2688 and not details.duplicated(['arm','step','optimizer','key','index','seed']).any()
    hold=summary[summary.split=='fresh']
    train=summary[(summary.split=='train')&(summary.metric=='objective')]
    original=summary[summary.split=='original']
    pivot=details[details.split=='fresh'].groupby(['arm','step','key','optimizer']).objective.mean().unstack('optimizer')
    pivot['difference']=pivot.Muon-pivot.AdamW
    pivot.to_csv(root/'additional_noise_by_image.csv')
    nrows=[]
    for a in arms:
        for step in [2000,8000]:
            tr=select(train,a).loc[step]
            fixed=select(original,a).loc[step]
            fresh=select(hold,a).loc[step]
            assert fixed.n_draws==48 and fresh.n_draws==192 and tr.n_draws==96
            assert abs(fixed.adamw-select(pairs,a).loc[step].adamw)<1e-6
            assert abs(fixed.muon-select(pairs,a).loc[step].muon)<1e-6
            nrows.append([names[a],step,f'{tr.adamw:.6f}',f'{tr.muon:.6f}',f'{fixed.relative_pct:+.2f}%',f'{fresh.relative_pct:+.2f}%'])
    return f"""## 新噪声复核

{val_table(hold,[2000,8000])}

同一批 12 张未增强验证图，每张在 4 个噪声水平上各换 4 个新噪声，合计 192 项。先按图等权汇总，再按图判断谁的验证值更低。此处使用相同的目标图 VAE 采样，仅更换流匹配噪声。这次复核没有增加独立图像数量。

{diagnostic()}

### 训练和验证的变化

{table(['训练方式','步数','训练 AdamW','训练 Muon','验证 · 原噪声差异','验证 · 新噪声差异'],nrows)}

训练列来自 24 张未增强训练原图，每张使用 4 个固定噪声条件。两列相对差异均以同一训练方式、同一检查点的 AdamW 验证损失为分母。这里比较的是模型拟合的变化，不能据此推断真实定位效果。

[逐图对照](additional_noise_by_image.csv) · [全图复算明细](replay-global.csv) · [LFP 复算明细](replay-lfp.csv)
"""

def norms():
    if not (root/'weight_norms.csv').is_file():return ''
    z=pd.read_csv(root/'weight_norms.csv')
    if max(z.step)<latest:return ''
    rows=[]
    for arm in arms:
        for step in sorted(set([120,2000,latest])):
            values=z[(z.arm==arm)&(z.step==step)].set_index('optimizer').combined_norm
            rows.append([names[arm],step,f'{values.AdamW:.2f}',f'{values.Muon:.2f}',f'{100*(values.Muon/values.AdamW-1):+.1f}%'])
    return f"""## LoRA 权重变化量

{table(['训练方式','步数','AdamW','Muon','差异'],rows)}

对 128 个投影层实际叠加的低秩矩阵 BA 求合并 Frobenius 范数。此次 alpha 与 rank 相同，缩放系数为 1。各检查点的数值衡量相对初始基座的偏移量，不能直接说明某一步梯度多大，也不能单独解释验证误差差异。这是补充检查，未用于调整学习率。[完整数值](weight_norms.csv)
"""


def heading():
    title='# Muon 能否降低 Qwen LoRA 的验证损失？\n\nZJU · Qwen-Image-2.1 · rank 8 · 2026 年 12 月 15 日\n\n'
    if (root/'conclusion.md').is_file():return title+(root/'conclusion.md').read_text()
    return title+f'**阶段记录**　两组已完成 {latest:,} 步的对照。正式终点为 8,000 步，另用新噪声复算 2k 和 8k。\n'
def render():
    data=heading()+f"""
## 相同步数下的验证损失

[CHART]

{val_table(pairs,steps)}

全图组报告目标 latent 的速度预测均方误差。LFP 组将前景、背景分别归一化，各占一半。只在同一目标中比较优化器。变化 = (Muon − AdamW) / AdamW。负值代表 Muon 更低。每个检查点 12 张图 × 4 个固定噪声条件。“Muon 较低”是 Muon 损失较低的图像数。

## 各自最低点

{best()}

最低点只在实际保存的训练步数中比较，不包含初始模型。最低点和 8k 的结论可能不同，最低点不等于下游最优检查点。点击步数可打开当时的推理权重。

{repeated()}

## 前景与背景拆分

{metrics_table(pairs,sorted(set([min(2000,latest),latest])))}

两个优化器都使用完全相同的 LFP 覆盖率统计分区损失。在全图组中，LFP 只用于诊断。表内“LFP 训练方式 / 全图误差”指 LFP 权重在相同全图指标上的结果。

### {latest:,} 步按布种复核

{breakdown()}

每种布有 3 张验证图。每张图先对 4 个噪声条件求均值，每种布再对图像求均值。

{norms()}

## 可复现性与限制

- 对照来自上一轮同一基座的 AdamW 训练。Muon 两组都从同一份初值重新训练。校验缓存、样本顺序、采样下标、初始 LoRA、第一步损失和梯度范数以及全部初始验证记录。训练区域来自 24 张图的 576 个固定增强版本。验证图为每种布的 007–009。
- 仅优化原有 LoRA 的 256 个矩阵。batch 1，BF16 前向，FP32 训练参数，裁剪阈值 1，基础学习率 1e-4，解耦权重衰减 1e-4。参考 [PyTorch Muon 更新公式](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/optim/_muon.py)实现批量更新。使用 0.95 动量、Nesterov、5 轮 Newton–Schulz 和 match_rms_adamw 缩放。两种矩阵的方向乘数均为 0.00128。两种优化器的实际步幅不保证相同。
- 作为校验，使用 256 个和本实验尺寸相同的矩阵，对照独立逐矩阵实现。连续 4 步对照中的参数和动量完全一致。连续训练 8 步与运行 4 步后恢复再训练 4 步，训练记录、权重及动量均一致。
- 同一个生成器训练种子 23，仅检验一种 Muon 设置。新噪声复算仍使用同一验证集。未在本轮评测生成质量和真实定位。

[配对比较表](paired-{latest}.csv) · [逐图损失](fixed_per_sample.csv) · [协议](protocol.json) · [核对优化器](opt_compare.log) · [断点恢复测试](smoke_summary.log) · [实验指南](../../docs/ZJU_MUON.md) · [代码版本](code_version.txt) · [上轮对照](../zju_lfp8k_20261215/REPORT.html)
"""
    if latest==8000:
        data+='\n[Muon 全图 8k](global/step-08000/pytorch_lora_weights.safetensors) · [Muon LFP 8k](lfp/step-08000/pytorch_lora_weights.safetensors)\n'
    if (root/'audit-8000.json').exists(): data+='\n[训练核验](audit-8000.json)\n'
    if (root/'loaded-8000.json').exists():data+='\n[权重加载检查](loaded-8000.json)\n'
    if (root/'verified.json').exists():data+='\n[复算与配对核验](verified.json)\n'
    (root/'REPORT.md').write_text(data.replace('[CHART]','[两条验证曲线](REPORT.html)'))
    page=BeautifulSoup(markdown.markdown(data,extensions=['tables']),'html.parser')
    charts='<div class="legend"><b>● AdamW</b>　<span>● Muon</span>　<small>从 120 步开始，悬停查看数值。两图纵轴独立。</small></div><div class="figures">'+''.join(curve(a) for a in arms)+'</div>'
    page.find('p',string='[CHART]').replace_with(BeautifulSoup(charts,'html.parser'))
    nav='<nav>'
    for i,h in enumerate(page.find_all('h2')):
        h['id']='s'+str(i)
        nav+=f'<a href="#s{i}">{h.get_text()}</a>'
    nav+='</nav>'
    for item in page.find_all('table'):
        item.wrap(page.new_tag('div',attrs={'class':'wrap'}))
        for tr in item.select('tbody tr'):
            tds=tr.find_all('td')
            assert all('##' not in td.get_text() for td in tds)
            if tds[0].get_text()==str(latest):tr['class']='ctrl'
            if tds[0].get_text()=='2000':tr['class']='mark'
            for td in tds:
                txt=td.get_text()
                if txt.endswith('%') and txt[0] in '-+':
                    td['class']='good' if txt.startswith('-') else 'bad'
    for link in page.find_all('a'):
        if not link['href'].startswith('https:'):assert (root/link['href']).is_file(),link['href']
    css=BeautifulSoup((adam/'REPORT.html').read_text(),'html.parser').find('style').string
    css+=""".figures{grid-template-columns:repeat(2,minmax(0,1fr))}.good{color:#006353;font-weight:650}.bad{color:#af4b1c;font-weight:650}.mark{background:#e1f5ee!important}
    @media(max-width:810px){.figures{grid-template-columns:1fr}}"""
    (root/'REPORT.html').write_text(f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ZJU · Muon 与 AdamW</title><style>{css}</style></head><body><main>{nav}{page}</main></body></html>')
    print('report through',latest,'tables',len(page.find_all('table')))
if __name__=='__main__':render()
