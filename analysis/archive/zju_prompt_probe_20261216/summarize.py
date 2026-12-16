from pathlib import Path
import numpy as np,pandas as pd
p=Path(__file__).resolve().parent
x=pd.read_csv(p/'repeat.csv',keep_default_na=False)
initial=pd.read_csv(p/'results.csv')
assert len(x)==960 and x.key.nunique()==12 and not x.duplicated(['key','seed','prompt']).any()
assert x.groupby(['key','t_index','prompt']).size().eq(5).all()
base=x[x.seed<900000]
test=x[x.seed>=900000]
for arm in ('sks','original'):
 a=base[base.prompt==arm].reset_index(drop=True)
 b=initial[initial.prompt==arm].reset_index(drop=True)
 assert (a==b).all().all()
names={'original':'原长指令，含布种','sks':'a photo of <sks>','fabric':'a photo of fabric','empty':'空文本（管线转为空格）'}
out=[]
for label,z in [('original_noise',base),('fresh',test),('combined',x)]:
 print(label,len(z))
 means=z.groupby(['prompt','key'])[['mse','fg','bg']].mean()
 ref=means.loc['original']
 rng=np.random.default_rng(23)
 idx=np.concatenate([rng.choice(np.flatnonzero(ref.index.str.startswith(f'pattern{i}')),size=(10000,3)) for i in range(16,20)],axis=1)
 for arm in names:
  v=means.loc[arm]
  delta=(v-ref).mse.to_numpy()
  b=ref.mse.to_numpy()
  ci=np.percentile(100*delta[idx].mean(1)/b[idx].mean(1),[2.5,97.5])
  out.append({'split':label,'method':arm,'images':12,'n':len(z)//4,**v.mean().to_dict(),'relative_pct':100*delta.mean()/b.mean(),'wins':int((delta<0).sum()),'lower':ci[0],'upper':ci[1]})
res=pd.DataFrame(out);print(res.round(7).to_string(index=False))
res.to_csv(p/'paired.csv',index=False)
print('per level',x.groupby(['t_index','prompt']).mse.mean().unstack())
print('per texture',x.assign(label=x.key.str[:9]).groupby(['label','prompt']).mse.mean().unstack())
def table(df):
 items=['| 提示词 | 全图 MSE | 前景 MSE | 背景 MSE | 相对原长指令 | 全图误差更低的图数 |','|---|---:|---:|---:|---:|---:|']
 for row in df.itertuples():
  name=names[row.method]
  if row.method in ('sks','fabric'):name=chr(96)+name+chr(96)
  items.append(f'| {name} | {row.mse:.6f} | {row.fg:.6f} | {row.bg:.6f} | {row.relative_pct:+.2f}% | '+('—' if row.method=='original' else f'{row.wins}/12')+' |')
 return '\n'.join(items)
sks=res[(res.split=='combined')&(res.method=='sks')].iloc[0]
report=f"""# Qwen 2.1 · 固定提示词的敏感性

2026 年 12 月 16 日 · ZJU · AdamW 全图 2k LoRA · 冻结全部权重

只替换文本，保持同一图像的洋红遮挡条件、目标 latent、噪声与时间步配对。未更新模型或训练词向量。此处是条件速度预测的验证损失，未运行带 CFG 的完整采样，也未训练下游模型。结果只衡量这份现有权重对提示词的敏感性。

## 合并五组噪声

每个提示词 12 张未增强的验证图，每图 4 个固定噪声水平 × 5 次噪声，共 240 次前向。先按图取均值，再对 12 张等权平均。前景和背景使用相同的 LFP 权重统计。

{table(res[res.split=='combined'])}

sks 短句相对长指令的全图 MSE 变化为 {sks.relative_pct:+.2f}%。在每种布内成对重采样 3 张图，重复 10,000 次，相对变化的 95% 自助法区间为 [{sks.lower:+.2f}%, {sks.upper:+.2f}%]。只有 12 张独立图像，不能把噪声次数当成额外样本。

## 原验证记录的 48 项

{table(res[res.split=='original_noise'])}

## 新噪声的 192 项

{table(res[res.split=='fresh'])}

## 解释范围

- 本地分词器对整句的编码是 [64, 6548, 315, 366, 82, 2787, 29]。原始词表没有单独的 sks 占位符。若需要可学习概念向量，需要注册词元或显式替换输入 embedding。
- 全部变体仍然通过 Qwen3-VL 编码条件图。空文本保留图像和系统模板。所有实验使用原版 DiT 前向，按新文本长度重建图像 token 掩膜。
- 原长指令逐项与原 2k 记录核对。五组噪声的实验也复现了第一轮试验中长指令与 sks 短句的所有逐项结果。未使用 010–018 的下游测试图。
- [逐项测量](repeat.csv) · [汇总](paired.csv) · [第一轮另含短编辑指令和去布种提示词](results.csv) · [复算代码](repeat.py)
"""
(p/'REPORT.md').write_text(report)
