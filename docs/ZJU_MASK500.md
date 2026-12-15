# ZJU 生成掩膜预览与 CFG 对照

本页用于检查合成图质量。首次先导实验及随后的训练对照使用了固定的真实标注掩膜。这里重新从本机 Stage-A 所使用的生成掩膜库读取输入，旧图片与指标保持原样。生成器训练仍使用真实异常与真实标注的配对。

## 掩膜和样本

按 `fabric/pattern{16,17,18,19}/{0..499}.jpg` 读取 2,000 个 256 × 256 的掩膜，跳过备份目录及编号 500 以后的文件。灰度 128 以上含 128 为前景。检查了每个源文件和二值结果的哈希，四种布分别有 459、440、497、473 种不同的二值形状。按官方 normal.train 列表筛选小样本库中的 16 张正常图，按布种分成 4 组。每个编号按除以 4 的余数循环匹配同布种底图。

预览在渲染前固定。每种布按掩膜面积排序，从最小到最大设置 8 个等间距的排名目标。每次选取与当前底图匹配、排名最近且尚未采用的形状。32 个样本中每张底图使用两次。一个样本的所有 Qwen 版本共用洋红引导图、提示词和种子。为保留原生输出，不进行背景融合、对比度增强或失败样本剔除。

## 复现

沿用 [8k 指南](ZJU_LFP.md)中的 Qwen 仓库根路径 `Q`、原始 ZJU 路径 `RAW`、小样本所在运行目录 `Z`、CRISP 仓库 `L`、taming 路径 `TAMING` 和两个环境的解释器 `PY`、`LPY`。`B` 与 `C` 分别指向 AdamW 和 Muon 的 8k 运行目录。`MASKS` 指向历史生成工作目录下的 `generated_mask`，其下应有 `fabric`。从 Qwen 仓库根目录执行。

```bash
export G="$Q/outputs/zju-mask500-new"
"$PY" scripts/zju_maskbank.py --masks "$MASKS" --small "$Z/data" --raw "$RAW" --out "$G/data"
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/zju_cfg.py --data "$G/data" --adapter "$B/global/step-08000" --dest "$G/adam" --scales 1 2 1.5 3
CUDA_VISIBLE_DEVICES=1 "$PY" scripts/zju_cfg.py --data "$G/data" --adapter "$C/global/step-08000" --dest "$G/muon" --scales 1 2 1.5 3
"$LPY" scripts/zju_cfg_gallery.py --root "$G" --masks "$MASKS" --small "$Z/data" --raw "$RAW" --cfg-only
```

结果为离线 `GALLERY.html`、`measures.csv`、`summary.csv` 和 `audit.json`。在生成脚本中添加 `--resume` 可校验并跳过已有记录。默认仅使用 `preview.json`。要跑完整 2,000 个条件，在新目录使用 `--full --scales 3`，可用 `--shards 2 --shard 0` 与 `--shards 2 --shard 1` 分给两张卡，各写自己的目录。画廊仅汇总预览。

## 额外训练版本与 LDM

在同一批条件下，另外生成全图 2k、LFP 8k 和 LDM Normal 20k 参考。Qwen 版本横向对照使用 CFG 2，2k 额外补齐 CFG 1、1.5、3。LDM 使用其原生 DDIM 200 步和 CFG 3。LDM 与 Qwen 的噪声不同。

```bash
for method in adam muon; do
  run="$B"
  if [ "$method" = muon ]; then run="$C"; fi
  "$PY" scripts/zju_cfg.py --data "$G/data" --adapter "$run/global/step-02000" --dest "$G/${method}_2k" --scales 2
  "$PY" scripts/zju_cfg.py --data "$G/data" --adapter "$run/global/step-02000" --dest "$G/${method}_2k_sweep" --scales 3 1 1.5
  "$PY" scripts/zju_cfg.py --data "$G/data" --adapter "$run/lfp/step-08000" --dest "$G/${method}_lfp" --scales 2
done
mkdir "$G/ldm_inputs"
ln -s ../data/pairs "$G/ldm_inputs/pairs"
"$PY" - <<'PY'
import json, os
from pathlib import Path
g = Path(os.environ["G"])
rows = json.loads((g / "data/preview.json").read_text())
(g / "ldm_inputs/manifest.json").write_text(json.dumps([dict(r, split="support") for r in rows]))
PY
(
  cd "$Z" || exit 1
  PYTHONPATH="$L:$Z:$TAMING" "$LPY" "$Q/scripts/ldm_control.py" --data "$G/ldm_inputs" --dest "$G/ldm_control" \
    --config "$Z/continuation_b359e11/normal-project.yaml" --checkpoint "$Z/snapshots/stageA_normal_20k/last.ckpt" --seeds 42
)
"$LPY" scripts/zju_cfg_gallery.py --root "$G" --masks "$MASKS" --small "$Z/data" --raw "$RAW" --early-sweep
```

## CFG 实测

CFG 1 保持原来的单支推理。高于 1 时，显式传入空的负向文本，与正向分支共用引导图。正负提示分别缓存各自的图像 token 位置，每批四张独立条件。每个样本在 CFG 1 时走 40 次 DiT 前向，CFG 1.5、2、3 各走两支 × 40 次。用原始管线对批次第一张和第四张做单图交叉检查，最大 RGBA 差值分别为 1 和 4，范围为 0–255。

| 全图 LoRA | CFG | 区内灰度变化 | 远处灰度变化 | 改动 AP |
|---|---:|---:|---:|---:|
| AdamW 2k | 1 | 3.73 | 0.96 | 45.89% |
| AdamW 2k | 1.5 | 4.06 | 0.96 | 49.27% |
| AdamW 2k | 2 | 4.34 | 0.96 | 51.24% |
| AdamW 2k | 3 | 4.84 | 0.97 | 54.32% |
| Muon 2k | 1 | 3.58 | 0.93 | 45.38% |
| Muon 2k | 1.5 | 3.93 | 0.93 | 48.56% |
| Muon 2k | 2 | 4.25 | 0.93 | 51.06% |
| Muon 2k | 3 | 4.79 | 0.93 | 54.02% |
| AdamW 8k | 1 | 3.09 | 0.94 | 39.78% |
| AdamW 8k | 1.5 | 3.23 | 0.94 | 41.22% |
| AdamW 8k | 2 | 3.38 | 0.94 | 42.34% |
| AdamW 8k | 3 | 3.64 | 0.95 | 43.86% |
| Muon 8k | 1 | 3.06 | 0.96 | 38.07% |
| Muon 8k | 1.5 | 3.22 | 0.96 | 39.63% |
| Muon 8k | 2 | 3.39 | 0.97 | 41.11% |
| Muon 8k | 3 | 3.72 | 0.99 | 43.28% |

以 CFG 3 比较，AdamW 的 2k 改动 AP 在 28/32 组高于 8k，Muon 为 26/32。2k 的 CFG 补充实验是在查看 CFG 2 后追加的。预览共 32 组，每组 18 张 Qwen 和 1 张 LDM，合计 608 张渲染结果。全部 2,000 个二值掩膜已与历史 Stage-A Normal 20k 的同编号掩膜逐像素核对。预览没有重跑全部 2,000 张图。

这些是 32 组预览的逐图均值。远处指掩膜外扩 8 像素以外。改动 AP 用输出相对底图的绝对灰度差对掩膜计算，不能替代人工真实感审核或下游定位 AP-P。当前预览可优先观察 CFG 3，同时保留 CFG 2 检查较弱的缺陷。单图入口 `scripts/run_zju.py` 支持 `--true-cfg-scale 3` 和可选的 `--negative-prompt`。
