"""Build ZJU run notes and tables from final receipts. No best-epoch selection."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import markdown
from bs4 import BeautifulSoup
p=Path(__file__).resolve().parent
read=lambda path:json.loads(path.read_text())
scales=[3,4,5]
patterns=[f'pattern{i}' for i in range(16,20)]
full=(p/'verified.json').is_file() and (p/'LOCALIZATION.html').is_file()
edits=pd.read_csv(p/'edits.csv')
summary=pd.read_csv(p/'edits_summary.csv')
assert len(edits)==6000 and not edits.duplicated(['cfg','key']).any()
assert len(edits.key.unique())==2000
header='Qwen 2k · 全量生成与真实缺陷定位'
def table(fields,rows):
    line=lambda r:'| '+' | '.join(map(str,r))+' |'
    return '\n'.join([line(fields),line(['---']+['---:']*(len(fields)-1))]+[line(x) for x in rows])
def pm(values,digits=2):
    x=np.array(values)*100
    assert x.size==3
    return f'{x.mean():.{digits}f} ± {x.std(ddof=1):.{digits}f}'
def pct(x):return f'{100*x:.2f}'
def file(name,txt):
    tmp=p/(name+'.tmp')
    tmp.write_text(txt)
    tmp.replace(p/name)
def generation():
    rows=[]
    for k in scales:
        z=summary[(summary.cfg==k)&(summary.label=='all')].iloc[0]
        rows.append([f'CFG {k}',int(z.n),pct(z.edit_ap),f'{z.inside:.3f}',f'{z.far:.3f}',int(z.far_above_10),int(z.any_magenta)])
    cat=[]
    for label in patterns:
        q=summary[summary.label==label].sort_values('cfg')
        cat.append([label,500,pct(q.area.iloc[0])]+[pct(v) for v in q.edit_ap])
    before=edits.pivot(index='key',columns='cfg',values='edit_ap')
    inside=edits.pivot(index='key',columns='cfg',values='inside')
    far=edits.pivot(index='key',columns='cfg',values='far')
    wins=int((before[5]>before[3]).sum())
    return f"""## 生成图上发生了什么

{table(['档位','图数','改动 AP ↑','区内变化','远处变化','远处 MAE >10','区内洋红残留'],rows)}

改动 AP 用每个像素相对原底图的绝对灰度差预测输入掩膜，再对各图 AP 取平均。区内和远处变化以 0–255 灰度单位计，远处为掩膜向外扩 8 像素以外。洋红残留指掩膜内至少有一个像素的红、蓝两通道均比绿色通道高出 25 以上。未做背景融合或事后清理。

从 CFG 3 提到 5，{int((inside[5]>inside[3]).sum()):,} / 2,000 组的区内变化增加，{wins:,} / 2,000 组的改动 AP 上升。远处变化同时在 {int((far[5]>far[3]).sum()):,} 组增加，平均增加 {(far[5]-far[3]).mean():.3f}。改动更集中只说明位置控制较好，无法直接推断真实感或训练价值。

{table(['布种','每档图数','平均掩膜面积 %','CFG 3 改动 AP','CFG 4 改动 AP','CFG 5 改动 AP'],cat)}

布 16 的改动 AP 基本不变，增幅主要出现在其余三种布。布 18 的改动 AP 在三档都最低。面积比例和底纹差异都会影响跨布种的比较。

[浏览 2,000 组原始结果](GALLERY.html) · [内嵌 32 组预检图](PREVIEW.html) · [6,000 张逐图测量](edits.csv) · [分布种汇总](edits_summary.csv) · [生成校验](sets/verified.json)
"""
def localization():
    results=pd.read_csv(p/'localization.csv').sort_values(['cfg','seed'])
    assert len(results)==9 and sorted(results.seed.unique())==[0,7,42]
    scores={s:results[results.cfg==s].set_index('seed') for s in scales}
    metric_cols=['ap_p','auroc_p','f1_p','pro','auroc_i']
    overall=[[f'CFG {s}']+[pm(scores[s][k]) for k in metric_cols] for s in scales]
    seedrows=[[f'CFG {s}']+[pct(x) for x in scores[s].ap_p] for s in scales]
    for a,b in [(4,3),(5,3),(5,4)]:
        delta=(scores[a].ap_p-scores[b].ap_p)*100
        seedrows.append([f'{a} − {b}（百分点）']+[f'{x:+.2f}' for x in delta])
    category=[[f'CFG {s}']+[pm(scores[s][label]) for label in patterns]+[pm(scores[s][patterns].mean(1))] for s in scales]
    size=[[f'CFG {s}',pm(scores[s].small_ap,3),pm(scores[s].large_ap,3)] for s in scales]
    receipts=read(p/'verified.json')
    blobs=receipts['per_fabric']
    denoms=[[label,blobs[label]['anomalous'],blobs[label]['normal'],f"{blobs[label]['pixels']:,}"] for label in patterns]
    return f"""## 真实测试图的定位表现

{table(['训练正例','AP-P ↑','AUROC-P ↑','F1-P ↑','PRO ↑','AUROC-I ↑'],overall)}

单位为百分数，报告三个定位器种子的均值 ± 样本标准差。主指标 AP-P 将同一次评估的全部测试像素合并再计算。每次只用训练结束的第 20 轮权重。F1-P 取 0.05 间隔的阈值网格最大值，PRO 积分上限为假阳性率 0.3，AUROC-I 使用 21 × 21 平均池化后的最高异常分数。

### 相同种子下的 AP-P

{table(['档位或配对差值','种子 0','种子 7','种子 42'],seedrows)}

每个定位器种子在不同 CFG 下使用相同的全部模型初值、样本与配对顺序。只有三个种子，某一档的均值最高并不能证明它稳定优于另外两档。

### 布种和面积

{table(['档位','布 16','布 17','布 18','布 19','等权宏平均'],category)}

布种列对该种布的 9 张异常、9 张正常单独汇总像素。宏平均先在每个种子内等权平均四种布，再计算种子间均值和样本标准差。各布的正例像素数差异很大，宏平均与全量 AP-P 的含义不同。

{table(['档位','≤20% · 31 异常 + 36 正常','>20% · 5 异常 + 36 正常'],size)}

面积按真实标注占比拆分。5 张大区域图贡献约 75% 的异常像素，两个子集都加入全部 36 张正常图。两列 AP-P 不能加权还原全量 AP-P。

{table(['布种','真实异常图','独立正常图','缺陷像素数'],denoms)}

[逐张看定位器预测](LOCALIZATION.html) · [9 次定位器结果](localization.csv) · [均值与标准差](localization_summary.csv) · [最终复算](verified.json)

### 结果核验

9 个最终模型逐一重放，概率的最大绝对差为 {receipts['max_prediction_delta']:.3g}。保存的概率经单独实现的并列分数组积分重新计算 AP-P，最大差为 {receipts['max_ap_delta']:.3g}。逐项检查训练更新数、三段学习率、模型和优化器、测试集和训练清单哈希。未对中途检查点作真实测试评分。
"""
def methods():
    return """## 实验条件与边界

- **合成数据**　AdamW 全图 2,000 步 LoRA，rank 8，BF16。ZJU 生成掩膜按四种布各取 0–499 号，2,000 个编号对应 1,869 种二值图案。保留重复形状，底图为 16 张同布种正常图，每张在每档使用 125 次。三档各有 2,000 张不同的 RGB 输出。
- **生成对照**　同一编号使用同一底图、洋红引导图、正向描述、空负向文本、随机种子和 40 个推理步。每批都核对了正负分支的 40 次调用。32 个预检样本纳入全量，CFG 3 与旧预览逐字节一致。切勿将 32 组的结果额外相加。
- **定位训练**　每档训练 3 个 CRISP DiscriminativeSubNetwork。每轮打乱全部 2,000 个编号，每次更新用 4 张生成图与对应的 4 张底图，输入为 RGB。FP32、Adam、FocalLoss。每轮 500 步，20 轮共 10,000 步。第 1–16、17–18、19–20 轮学习率依次为 1e-4、2e-5、4e-6。使用同一套确定性双线性插值反向，原始网络前向保持一致。
- **修正记录**　首批两个进程在第 3 轮和第 2 轮发现调度器计数未推进，当时尚未触发首次降学习率。保留原始记录，修复后从头重跑。正式统计仅包含修复后的结果。两次运行中重叠的早期损失逐步相同。
- **数据边界**　生成器每种布训练异常图 001–006，验证 007–009。真实测试为 010–018 和独立的 normal.test。检查训练底图、合成图与真实测试 RGB 交集及训练掩膜与测试异常标注的完全相同哈希。不能据此证明布卷独立或历史掩膜生成器从未接触过同源数据。
- **解释范围**　只比较这三档 CFG。每个编号一个渲染种子，训练生成器一次。使用了先前研究过的测试集。此处合成样本、正常底图和训练预算都与先导实验不同，不能把两次分数差全归因于 CFG。

[定位协议](protocol.json) · [全量输入索引](sets/manifest.json) · [运行说明](../../docs/ZJU_CFG345.md) · [生成版本](generator_revision.txt) · [定位版本](formal_detector_revision.txt) · [单元测试](tests_complete.log)
"""
def report():
    body=f'# {header}\n\nZJU-Leaper · 2026 年 12 月 15 日 · CFG 3 / 4 / 5 · 256 × 256 · 两张 RTX 4090\n\n'
    if full:
        if (p/'findings.md').is_file():body+=(p/'findings.md').read_text()+'\n\n'
        body+=localization()+'\n'
    else:
        body+='**生成阶段已完成，实际定位尚未完成。** 下方为合成图本身的测量。\n\n'
        if not (p/'LOCALIZATION.html').is_file():
            file('LOCALIZATION.html','<!doctype html><meta charset="utf-8"><h1>定位训练进行中</h1><a href="REPORT.html">查看生成结果</a>')
    body+=generation()+'\n'+methods()
    file('REPORT.md',body)
    soup=BeautifulSoup(markdown.markdown(body,extensions=['tables']),'html.parser')
    nav='<nav><a class="on" href="GALLERY.html">查看全部生成图</a>'
    if full:nav+='<a href="LOCALIZATION.html">查看真实预测</a>'
    for i,h in enumerate(soup.select('h2')):
        h['id']=f's{i}'
        nav+=f'<a href="#s{i}">{h.get_text()}</a>'
    nav+='</nav>'
    for t in soup.select('table'):
        t.wrap(soup.new_tag('div',attrs={'class':'wrap'}))
        assert not any('##' in td.get_text() for td in t.select('td'))
    if full:
        top=int(pd.read_csv(p/'localization.csv').groupby('cfg').ap_p.mean().idxmax())
        soup.select('table')[0].select('tbody tr')[top-3]['class']='focus'
    for link in soup.find_all('a'):
        assert (p/link['href']).is_file(),link
    css=(p/'review/style.css').read_text()
    file('REPORT.html',f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{header}</title><style>{css}</style><main>{nav}{soup}</main></html>')
    print('report',full,'tables',len(soup.select('table')))
if __name__=='__main__':report()
