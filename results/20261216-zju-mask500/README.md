# ZJU 生成掩膜预览与 CFG 对照

> 这是实验当时的记录。原命令与依赖保存在 [historical-20261222](../../historical/README.md)。复算时先切换到该版本。

本页用于检查合成图质量。首次先导实验及随后的训练对照使用了固定的真实标注掩膜。这里重新从本机 Stage-A 所使用的生成掩膜库读取输入，旧图片与指标保持原样。生成器训练仍使用真实异常与真实标注的配对。

## 掩膜和样本

按 `fabric/pattern{16,17,18,19}/{0..499}.jpg` 读取 2,000 个 256 × 256 的掩膜，跳过备份目录及编号 500 以后的文件。灰度 128 以上含 128 为前景。检查了每个源文件和二值结果的哈希，四种布分别有 459、440、497、473 种不同的二值形状。

### 底图规则

默认 `--base-mode mixed` 对齐 CRISP 的 `base_image_mode=rotate`。从 `fabric/train/good/all` 取 16 张正常图，按数字文件名排序。每个目标类别独立从头轮换，第 i 号掩膜使用第 `i % 16` 张底图，编号从 0 开始。先确定全局编号的配对，再抽预览或分片。四个目标的同一编号使用相同底图。每个目标下，前 4 张各出现 32 次，后 12 张各出现 31 次。按底图所属布种统计，每个目标分别使用布 16、17、18、19 的底图 128、124、124、124 次。

`label`、提示词中的 pattern、掩膜及输出目录始终对应目标类别，`base_pattern` 标记底图来源，`base_mode` 标记配对规则。官方 normal.train 用于核对来源。`normal_pool.json` 保存轮换顺序。要复现 2026-12-15 的同布种实验，显式添加 `--base-mode matched`，每类只循环本类 4 张图。旧清单没有模式字段，按历史同布种协议读取。

切换时重新指定空的输出目录并构建清单。`zju_cfg.py` 使用已保存的引导图，不会在读取旧清单时重新配对。单图入口保留用户指定的底图。先导实验另选独立正常图的划分以及生成器训练对保持原样。

预览在渲染前固定。每种布按掩膜面积排序，从最小到最大设置 8 个等间距的排名目标。为支持同编号对比，保留原先的掩膜编号取模分组与面积排序，再按清单的底图规则配对。32 张预览只用于检查，底图平衡按完整 2,000 条计算。一个样本的所有 Qwen 版本共用洋红引导图、提示词和种子。为保留原生输出，不进行背景融合、对比度增强或失败样本剔除。

## 复现

沿用 [8k 指南](../20261215-zju-lfp/README.md)中的 Qwen 仓库根路径 `QWEN_REPO`、原始 ZJU 路径 `ZJU_RAW`、小样本所在运行目录 `CRISP_RUN`、CRISP 仓库 `CRISP_REPO`、taming 路径 `TAMING_REPO` 和两个环境的解释器 `QWEN_PYTHON`、`CRISP_PYTHON`。`LFP_RUN` 与 `MUON_RUN` 分别指向 AdamW 和 Muon 的 8k 运行目录。`ZJU_MASKS` 指向历史生成工作目录下的 `generated_mask`，其下应有 `fabric`。从 Qwen 仓库根目录执行。

路径变量见 [paths.env.example](../../configs/paths.env.example)。从仓库根目录载入编辑后的本地副本。

```bash
source configs/paths.env
"$QWEN_PYTHON" scripts/zju_maskbank.py --masks "$ZJU_MASKS" --small "$CRISP_RUN/data" --raw "$ZJU_RAW" --out "$MASK_RUN/data"
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/zju_cfg.py --data "$MASK_RUN/data" --adapter "$LFP_RUN/global/step-08000" --dest "$MASK_RUN/adam" --scales 1 2 1.5 3
CUDA_VISIBLE_DEVICES=1 "$QWEN_PYTHON" scripts/zju_cfg.py --data "$MASK_RUN/data" --adapter "$MUON_RUN/global/step-08000" --dest "$MASK_RUN/muon" --scales 1 2 1.5 3
"$CRISP_PYTHON" scripts/zju_cfg_gallery.py --root "$MASK_RUN" --masks "$ZJU_MASKS" --small "$CRISP_RUN/data" --raw "$ZJU_RAW" --cfg-only
```

结果为离线 `GALLERY.html`、`measures.csv`、`summary.csv` 和 `audit.json`。在生成脚本中添加 `--resume` 可校验并跳过已有记录。默认仅使用 `preview.json`。要跑完整 2,000 个条件，在新目录使用 `--full --scales 3`，可用 `--shards 2 --shard 0` 与 `--shards 2 --shard 1` 分给两张卡，各写自己的目录。画廊仅汇总预览。

## 额外训练版本与 LDM

在同一批条件下，另外生成全图 2k、LFP 8k 和 LDM Normal 20k 参考。Qwen 版本横向对照使用 CFG 2，2k 额外补齐 CFG 1、1.5、3。LDM 使用其原生 DDIM 200 步和 CFG 3。LDM 与 Qwen 的噪声不同。

```bash
for method in adam muon; do
  run="$LFP_RUN"
  if [ "$method" = muon ]; then run="$MUON_RUN"; fi
  "$QWEN_PYTHON" scripts/zju_cfg.py --data "$MASK_RUN/data" --adapter "$run/global/step-02000" --dest "$MASK_RUN/${method}_2k" --scales 2
  "$QWEN_PYTHON" scripts/zju_cfg.py --data "$MASK_RUN/data" --adapter "$run/global/step-02000" --dest "$MASK_RUN/${method}_2k_sweep" --scales 3 1 1.5
  "$QWEN_PYTHON" scripts/zju_cfg.py --data "$MASK_RUN/data" --adapter "$run/lfp/step-08000" --dest "$MASK_RUN/${method}_lfp" --scales 2
done
mkdir "$MASK_RUN/ldm_inputs"
ln -s ../data/pairs "$MASK_RUN/ldm_inputs/pairs"
"$QWEN_PYTHON" - <<'PY'
import json, os
from pathlib import Path
g = Path(os.environ["MASK_RUN"])
rows = json.loads((g / "data/preview.json").read_text())
(g / "ldm_inputs/manifest.json").write_text(json.dumps([dict(r, split="support") for r in rows]))
PY
(
  cd "$CRISP_RUN" || exit 1
  PYTHONPATH="$CRISP_REPO:$CRISP_RUN:$TAMING_REPO" "$CRISP_PYTHON" "$QWEN_REPO/scripts/ldm_control.py" --data "$MASK_RUN/ldm_inputs" --dest "$MASK_RUN/ldm_control" \
    --config "$CRISP_RUN/continuation_b359e11/normal-project.yaml" --checkpoint "$CRISP_RUN/snapshots/stageA_normal_20k/last.ckpt" --seeds 42
)
"$CRISP_PYTHON" scripts/zju_cfg_gallery.py --root "$MASK_RUN" --masks "$ZJU_MASKS" --small "$CRISP_RUN/data" --raw "$ZJU_RAW" --early-sweep
```

## 2026-12-16 混用核验

按 JPEG 字节指纹回查本机 LDM Normal 20k 的 2,000 份 ori。新清单每个底图编号都与历史 LDM 对应。与同布种清单相比，1,500 条换了底图，500 条底图相同。用 AdamW 全图 2k 检查原 32 个预览编号，CFG 3、4、5 共 96 张。底图未变的 8 个编号对应 24 张结果逐字节相同。此检查不包含新的下游训练。

## 2026-12-15 同布种 CFG 实测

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
