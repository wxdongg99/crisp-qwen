"""Local report from verified final models only."""
from pathlib import Path
import base64
import io
import json
import numpy as np
import pandas as pd
import markdown
from PIL import Image
from bs4 import BeautifulSoup

r=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
cfg=read(r/'protocol.json')
audit=read(r/'verified.json')
assert audit['runs']==20 and audit['steps']==1000000
seeds=cfg['seeds']
methods=cfg['methods']
classes=cfg['classes']
names={'cfg-3':'CFG 3','cfg-4':'CFG 4','cfg-5':'CFG 5','base':'仅正常底图'}
all_scores=pd.read_csv(r/'per_seed.csv')
pred=pd.read_csv(r/'predictions.csv',dtype={'image':str})
loc=pd.read_csv(r.parent/'localization_summary.csv')
cm=pd.read_csv(r/'confusion.csv')
assert len(all_scores)==80 and len(pred)==2400 and len(cm)==320
all_scores['method']=all_scores.method.astype(str)
assert all_scores.groupby(['method','group']).size().eq(5).all()
cs=(r.parent/'review/style.css').read_text()+"""
nav a{font-size:15px}h1{font-size:clamp(26px,3.4vw,39px)}main{max-width:1190px}h3{font-size:18px}p{margin:12px 0}table{font-size:15px}thead tr{background:#17364e}
#compare{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start}
#compare figure{width:min(100%,300px)}#compare img{width:100%;display:block;border-radius:8px}
#compare figcaption{font-size:15px;color:#496077}.tag{color:#a84914}.right{font-weight:700;color:#006358}
.cluster{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.matrix{padding:12px 14px;border:1px solid #d0e2e6;border-radius:10px}.matrix table{font-size:14px;margin-top:6px}.matrix h3{margin:4px 0}
#choices button{min-width:52px}
@media(max-width:780px){.cluster{grid-template-columns:1fr}td,th{padding:6px 7px}#compare figure{width:46%}.matrix{overflow:auto}}"""
def frame(title,content,script=''):
    return f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{cs}</style></head><body><main>{content}</main>{script}</body></html>'
def table(fields,rows):
    line=lambda v:'| '+' | '.join(str(w) for w in v)+' |'
    return '\n'.join([line(fields),line(['---']+['---:']*(len(fields)-1))]+[line(v) for v in rows])
def subset(m,section='primary'):
    return all_scores[(all_scores.method==m)&(all_scores.group==section)].set_index('seed').loc[seeds]
def pm(x):
    return f'{100*x.mean():.2f} ± {100*x.std(ddof=1):.2f}'
def stat(m,key,section='primary'):
    return pm(subset(m,section)[key])
def other(m,key):
    row=loc[(loc.cfg==int(m[-1]))&(loc.metric==key)].iloc[0]
    return f'{row["mean"]*100:.2f} ± {row.sample_sd*100:.2f}'
def compare_table():
    return table(['生成数据','四分类准确率','分类 Macro-F1','定位 AP-P','定位 PRO','图像 AUROC'],
        [[names[m],stat(m,'accuracy'),stat(m,'macro_f1'),other(m,'ap_p'),other(m,'pro'),other(m,'auroc_i')] for m in methods[:3]])
def recall_table():
    return table(['分类器训练图','布 16','布 17','布 18','布 19'],
        [[names[m]]+[stat(m,k) for k in classes] for m in methods])
def individual():
    rows=[]
    for m in methods:
        x=subset(m)
        rows.append([names[m]]+[str(v)+'/36' for v in x.correct]+[stat(m,'accuracy'),stat(m,'macro_f1')])
    return table(['训练图','种子 0','种子 1','种子 7','种子 19','种子 42','准确率','Macro-F1'],rows)
def deltas():
    rows=[]
    for a,b in [('cfg-4','cfg-3'),('cfg-5','cfg-3'),('cfg-5','cfg-4'),('cfg-3','base'),('cfg-4','base'),('cfg-5','base')]:
        diff=subset(a).accuracy-subset(b).accuracy
        rows.append([names[a]+' − '+names[b],('0.00' if abs(diff.mean())<1e-10 else f'{100*diff.mean():+.2f}'),int((diff>0).sum()),int((diff==0).sum()),int((diff<0).sum())])
    return table(['相同种子配对','平均准确率差（百分点）','前者更高','相同','前者更低'],rows)
def controls():
    return table(['训练图','真实异常 36','插值后 36','预测类别未变','正常图 36','旧分母 48'],
       [[names[m],stat(m,'accuracy'),stat(m,'accuracy','filled'),stat(m,'unchanged_after_fill'),
         stat(m,'accuracy','normal'),stat(m,'accuracy','legacy')] for m in methods])
def cm_table(html):
    result=[]
    for m in methods:
        data=cm[(cm.method==m)&(cm.group=='primary')].groupby('truth')[classes].sum().loc[classes].to_numpy()
        assert all(data.sum(1)==45)
        if html:
            head='<th>真值 ↓</th>'+''.join(f'<th>预测 {k[-2:]}</th>' for k in classes)
            tr=[]
            for i,row in enumerate(data):
                def cell(j,value):
                    col='12,140,116' if j==i else '214,102,43'
                    return f'<td style="background:rgba({col},{value/45*.57:.3f})" title="{value/45*100:.1f}%">{value}</td>'
                tr.append(f'<tr><td>布 {classes[i][-2:]}</td>'+''.join(cell(j,int(v)) for j,v in enumerate(row))+'</tr>')
            result.append(f'<div class="matrix"><h3>{names[m]}</h3><table><thead><tr>{head}</tr></thead><tbody>'+''.join(tr)+'</tbody></table></div>')
        else:
            result.append('### '+names[m]+'\n\n'+table(['真值 ↓']+['预测 '+k[-2:] for k in classes],[[classes[i]]+list(row) for i,row in enumerate(data)]))
    return '<div class="cluster">'+''.join(result)+'</div>' if html else '\n\n'.join(result)
def write_review():
    inputs=read(r/'inputs/test_rows.json')
    x=np.load(r/'inputs/test.npy')
    assert len(inputs)==len(x)==120
    cases=[]
    for i,row in enumerate(inputs):
        if row['split']=='filled':continue
        def sample(j):
            e=inputs[j]
            b=io.BytesIO()
            Image.fromarray(x[j]).save(b,format='PNG')
            selected=pred[(pred.image==e['key'])&(pred.group==e['split'])]
            assert len(selected)==20
            return dict(source='data:image/png;base64,'+base64.b64encode(b.getvalue()).decode(),
                        predictions={m:selected[selected.method==m].set_index('seed').loc[seeds].prediction.tolist() for m in methods})
        case=dict(key=row['key'],label=row['label'],group=row['split'],raw=sample(i))
        if row['split']=='holdout':
            match=next(j for j,z in enumerate(inputs) if z['key']==row['key'] and z['split']=='filled')
            case['filled']=sample(match)
        cases.append(case)
    assert len(cases)==84
    html="""<div class="kicker">ZJU-LEAPER　/　四类布纹</div><h1>同一张真实图，分类器给出了什么结果？</h1>
<nav><a href="REPORT.html">实验报告</a><button id="holdout">主评测 36 张</button><button id="normal">独立正常图 36 张</button><button id="val">仅旧口径 12 张</button></nav>
<nav><button id="prev">上一张</button><select id="pick" aria-label="图像编号"></select><button id="next">下一张</button></nav>
<div class="callout" id="info"></div><p>主评测同时展示掩膜内插值版本，方便判断去除标注区域后预测和原图是否相同。标注区域以外可能有残留线索。</p>
<div id="compare"></div><div id="tables"></div><p>绿色是预测正确，橙色是预测错误。每行显示 5 个独立训练的分类器输出，未进行投票选模。</p>"""
    script="""<script>const data=EVIDENCE;
const el=k=>document.getElementById(k),pick=el('pick');
let list=[];
function section(s){
 for(const item of ['holdout','normal','val'])el(item).className=item===s?'on':'';
 list=data.filter(z=>z.group===s);pick.replaceChildren();
 list.forEach((row,i)=>pick.add(new Option(row.label+' · '+row.key,i)));show(0)
}
function show(index){
 pick.value=(index+list.length)%list.length;const item=list[+pick.value];
 el('compare').replaceChildren();el('tables').replaceChildren();
 el('info').textContent='真值 '+item.label+'　/　图像 '+item.key;
 for(const part of ['raw','filled']){
  const v=item[part];if(!v)continue;
  const label=part==='raw'?'原图':'缺陷区域插值后';
  const fig=document.createElement('figure'),caption=document.createElement('figcaption'),img=new Image();img.src=v.source;img.alt=label;caption.textContent=label;fig.append(img,caption);el('compare').append(fig);
  const wrap=document.createElement('div');wrap.className='wrap';
  const t=document.createElement('table');t.innerHTML='<thead><tr><th>'+label+'</th><th>种子 0</th><th>种子 1</th><th>种子 7</th><th>种子 19</th><th>种子 42</th><th>正确次数</th></tr></thead>';
  const body=t.createTBody();
  for(const m of ['cfg-3','cfg-4','cfg-5','base']){
   const row=body.insertRow();row.insertCell().textContent=m==='base'?'仅正常底图':m.toUpperCase();
   let hits=0;
   for(const p of v.predictions[m]){
     const cell=row.insertCell();cell.textContent=p;cell.className=p===item.label?'right':'tag';hits+=p===item.label?1:0;
   }
   row.insertCell().textContent=hits+'/5';
  }
  wrap.append(t);el('tables').append(wrap);
 }
}
for(const k of ['holdout','val','normal'])el(k).onclick=()=>section(k);
el('prev').onclick=()=>show(+pick.value-1);el('next').onclick=()=>show(+pick.value+1);pick.onchange=()=>show(+pick.value);section('holdout');</script>"""
    (r/'CASES.html').write_text(frame('ZJU 四分类逐图复核',html,script.replace('EVIDENCE',json.dumps(cases,separators=(',',':')))))

def report():
    title="Qwen 生成图的下游四分类"
    remarks=(r/'conclusion.md').read_text() if (r/'conclusion.md').is_file() else ''
    text=f"""# {title}

ZJU-Leaper · 全图 AdamW 2k · CFG 3 / 4 / 5 · 5 个分类器种子 · 固定 40 轮

{remarks}

## 分类与定位一起看

{compare_table()}

单位为百分数，展示均值 ± 样本标准差。分类用 5 个种子，定位用 3 个种子。分类只使用 36 张真实异常图，定位还包括 36 张真实正常图。图像 AUROC 来自定位器分数，和四分类准确率定义不同。

[检查每张图的分类结果](CASES.html) · [全量生成图](../GALLERY.html) · [定位报告](../REPORT.html) · [定位预测](../LOCALIZATION.html)

## 主结果和种子稳定性

{individual()}

每个种子的分母为 36，四类各 9 张。每错 1 张，单个种子的准确率变化 2.78 个百分点。类数平衡，整体准确率等于四类召回率的算术平均。Macro-F1 在每次训练内先计算四类 F1 的平均值，再汇总五个种子。

{deltas()}

三档与底图对照在相同种子下共用预训练模型、四分类头的初值和训练样本顺序。图像得分取最终检查点，未按真实测试集表现挑选训练轮次。

## 每种布的分类召回率

{recall_table()}

### 混淆矩阵

行是真实类别，列是预测类别。每行汇总 9 张图 × 5 个种子的 45 次预测。测试样本只有 36 张，五次重复训练不会增加独立图像数量。

[CONFUSION]

## 底图和缺陷区域的影响

{controls()}

- **仅正常底图**　把每个训练位置的合成图换回它使用的正常底图，保留布种标签、抽样顺序和总训练步数。2,000 个位置只对应 16 张不同的底图，每种布 4 张。此对照衡量在相同训练预算下，底图本身提供了多少分类信号。
- **插值后**　在 36 张真实异常图的标注区域内，仅用可见邻域填充。预测类别未变的比例按同一张图、同一模型配对计算。插值图仍可能含有异常边缘或插值痕迹，结果只能用于诊断。
- **正常图**　36 张额外的官方 normal.test 样本，每种布 9 张。它们与 16 张训练底图的编号和 RGB 哈希没有交集。这里仍以布种为标签，正常图也能被判为四类中的一类。
- **旧分母**　007–018 每类 12 张共 48 张，包含生成器验证时用过的 12 张。此列使用同一末轮权重，仅为口径参考。旧 Stage-A 报告中的测试峰值来自逐轮看测试集后的选择，不能直接用于比较。

## 训练与核验

- 每档复用已有的 2,000 张生成图，每种布 500 张，直接读取 PNG。分类器不读标注掩膜，RGB 除以 255，无额外图像增强或 ImageNet 归一化。每轮每张出现 5 次，每批 8 张，共 1,250 次更新。每次训练 40 轮、50,000 步。
- ImageNet 预训练 ResNet-34，全参数训练。FP32、Adam、交叉熵，前 32 轮学习率为 1e-4，随后 4 轮 2e-5，最后 4 轮 4e-6。利用缓存和 CUDA Graph 加速，预检中跨学习率切换的参数与缓冲区、断点恢复后的更新均与直接执行一致。
- 逐张对过本地旧加载器的 6,000 张生成图和 48 张测试图。五种子的模型初值和前两轮顺序与旧加载器核对，全部训练轮次在四个实验组之间配对。010–018 作为主测试，排除 001–006 训练图与 007–009 生成器验证图。这里是对既有数据的研究比较，不能说明布卷或拍摄批次完全隔离。
- 共 {audit['runs']} 份末轮检查点。重新加载后 GPU 预测类别差异 {audit['gpu_label_differences']}，最大 logit 绝对差 {audit['gpu_logit_max_delta']:.3g}。CPU 复算在全部 2,400 次预测中有 {audit['cpu_label_differences']} 次类别差异。主结果取 GPU 末轮预测。所有混淆矩阵和 Macro-F1 均独立核验。
- 训练和原始 GPU 评测使用 FP32 张量，保留 cuDNN 默认的 TF32 卷积。关闭 TF32 后重新推理，20 个模型的 2,400 个类别预测与 CPU 完全相同。原 GPU 与 CPU 的差异中，只有 CFG 3 种子 7 的 pattern17_012 影响主评测，原预测为 18，严格 FP32 为正确的 17。按严格 FP32 回放，CFG 3 准确率从 67.22% 变为 67.78%，三档排序不变。另一项是 CFG 5 种子 7 的插值样本 pattern19_010。
- 每个编号只有一次生成。五种子波动只反映分类器训练。不同布种的底纹差异、生成区域形状和亮度都可能成为类别线索。本实验没有单独标注跨布种的缺陷类型。

[精度对照](precision_check.csv) · [两个边界样本](precision_changes.csv) · [逐种子指标](per_seed.csv) · [逐图预测](predictions.csv) · [均值及标准差](summary.csv) · [混淆矩阵](confusion.csv) · [重放检查](replay.csv) · [验证摘要](verified.json) · [协议](protocol.json) · [复现说明](../../../docs/ZJU_CLASSIFICATION.md)
"""
    (r/'REPORT.md').write_text(text.replace('[CONFUSION]',cm_table(False)))
    page=BeautifulSoup(markdown.markdown(text,extensions=['tables']),'html.parser')
    for t in page.select('table'):
        t.wrap(page.new_tag('div',attrs={'class':'wrap'}))
        assert not any('##' in td.get_text() for td in t.select('td'))
    page.select('table')[0].select('tbody tr')[0]['class']='focus'
    page.find('p',string='[CONFUSION]').replace_with(BeautifulSoup(cm_table(True),'html.parser'))
    nav='<nav><a href="CASES.html">查看逐图预测</a>'
    for i,title_el in enumerate(page.select('h2')):
        title_el['id']='s'+str(i)
        nav+=f'<a href="#s{i}">{title_el.get_text()}</a>'
    nav+='</nav>'
    for node in page.find_all('a'):
        assert (r/node['href']).is_file(),node
    (r/'REPORT.html').write_text(frame(title,nav+str(page)))
    print('classification report tables',len(page.select('table')))
write_review()
report()
