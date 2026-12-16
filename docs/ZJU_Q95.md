# ZJU 正常底图和三组对照

## 256 像素的标准底图

从 `zju_leaper_native512/fabric/train/good/all` 读取 16 张原生 512 灰度图。逐张用 Pillow Lanczos 缩到 256 × 256，只编码一次灰度 JPEG，质量 95。保留原编号。核验要求逐字节复现，同时比对尺寸、颜色模式和亮度量化表。Q95 描述最后一次 JPEG 编码，不能消除原生图片已有的压缩损失。

2026-12-16 本机重建前，14 张可用双线性缩放和 Q75 逐字节复现，079666、079708 两张可用 Lanczos 和 Q95 复现。后两张本次不需要写入。未改变 72 张真实缺陷、72 张标注和排除目录中的 16 个文件。真实缺陷仍保留原 Q75 编码，这一点在分析图像级分布差异时需要考虑。训练正常底图和定位用的 36 张独立测试正常图用途不同，测试集不参与重建。

```bash
source configs/paths.env
# 默认只核验
"$QWEN_PYTHON" scripts/rebuild_zju_normals.py --native "$ZJU_NATIVE" --small "$ZJU_SMALL"
# 第一次迁移旧库时另行执行，备份必须是全新目录，且在两套数据之外
"$QWEN_PYTHON" scripts/rebuild_zju_normals.py --native "$ZJU_NATIVE" --small "$ZJU_SMALL" \
  --apply-with-backup "$NORMAL_BACKUP"
```

备份中的 `before/fabric/train/good/all` 保存全部原文件，`manifest.json` 逐张保存输入、替换前后 SHA-256、缩放方式和库版本。写入阶段失败会尝试恢复已替换的图片。每个文件独立原子替换，重建期间不应同时启动读取这 16 张图片的工作。

## 固定输入

每个布种按同样顺序轮换全部 16 张正常图，使用各自的 500 个掩膜编号。四类合计 2,000 组，共 1,869 个不同二值掩膜。首四张图各出现 128 次，其余各出现 124 次。相对旧库，1,752 组的底图和引导图变化，248 组相同，掩膜、底图 ID、目标类别及 Qwen 种子均保持一致。

旧 LDM 导出的 JPEG 原图在 248/2,000 组出现像素变化，全部来自 079666、079708 两张图，各 124 组。新一轮从同一套 Q95 重新生成三份完整数据，LDM 在独立运行目录把输出扩展名从 jpg 改为 png，采样代码保持原样。所有方法都先检查实际生成时的底图，再从清单的无损 base.png 取负样本。

```bash
source configs/paths.env
mkdir -p "$MIXED_RUN/checks"
"$QWEN_PYTHON" scripts/zju_maskbank.py --raw "$ZJU_RAW" --small "$ZJU_SMALL" \
  --masks "$ZJU_MASKS" --base-mode mixed --out "$MIXED_RUN/data"
"$QWEN_PYTHON" scripts/check_zju_cohort.py --native "$ZJU_NATIVE" --small "$ZJU_SMALL" \
  --data "$MIXED_RUN/data" --output "$MIXED_RUN/checks/bank.json"
```

本轮清单 SHA-256 为 `a0f4b887eb4dfc875c8b7c50fbb1dd59360e85b0847b75fb43fb90365030fe1f`。LFP 用 Stage-A Normal 20k 的 VAE 和 tbf 重新投影，2,000 × 256 个覆盖率与旧掩膜库逐元素相同。投影文件仍须绑定新清单。

## 生成和评测协议

|方法|推理权重|生成设置|
|---|---|---|
|ldm|Stage-A Normal 20k，PSP 和 embedding|DDIM 200 步，CFG 3，tbf，rotate，种子 42|
|lora|共享长提示词 AdamW LoRA 2k|40 步，全局 CFG 3|
|patterns|每布种独立短提示词 DiT tail 2k|40 步，LFP，掩膜内外 CFG 3/3|

两组 Qwen 都加载完整 Texture-Fix VAE。现有生成器权重训练于原版 VAE，复用这些权重并重新生成，未重训生成器。LDM 与 Qwen 噪声流不同。原生 LDM 导出可在运行目录使用下列命令准备，工作目录需按 CRISP 约定链接好 models、configs、ldm、bert-base-uncased、generated_mask 等资产。

```bash
sed 's/f"{index}.jpg"/f"{index}.png"/' "$CRISP_REPO/generate_with_mask.py" > generate_with_mask.py
for pattern in pattern16 pattern17 pattern18 pattern19; do
  "$CRISP_PYTHON" -B generate_with_mask.py --data_root "$ZJU_SMALL" --sample_name fabric \
    --anomaly_name "$pattern" --stage_a_root "$CRISP_RUN/snapshots/stageA_normal_20k" \
    --cfg_a 3 --downsample_method tbf --base_image_mode rotate --num_images 500 --batch_size 4 --seed 42
done
```

回到 Qwen 仓库后用 [统一入口](ZJU_PIPELINE.md) 导入。新 LDM 直接读取 PNG，不用旧 JPEG 索引。设置名为 ldm、lora、patterns。导入后逐套执行以下核验，底图对照的分类数组生成后再给 ldm 加 `--control "$MIXED_RUN/eval/ldm/cls/inputs/base.npy"`。

```bash
for method in ldm lora patterns; do
  "$QWEN_PYTHON" scripts/check_zju_cohort.py --native "$ZJU_NATIVE" --small "$ZJU_SMALL" \
    --data "$MIXED_RUN/data" --set "$MIXED_RUN/sets/$method" --output "$MIXED_RUN/checks/$method.json"
done
```

下游采用种子 0、7、42。每种方法仅生成一套图像。定位训练 20 轮，主指标是 36 张真实缺陷图加 36 张独立正常图上的像素 AP。分类训练 40 轮，主指标是 36 张真实缺陷图上的 Top-1。两者固定末轮，按种子给出算术均值和样本标准差。分类是四布种分类，仅用生成图训练，另训练一次共享的未编辑底图对照，每个种子一份。定位同一批次包含对应的标准正常负样本。分类与定位均验证权重回放，跨方法核对初始化、顺序和测试数据。

完整结果按 `eval/<方法>/loc` 和 `eval/<方法>/cls` 存放。所有回放通过后执行 `"$QWEN_PYTHON" scripts/summarize_zju_mixed.py --root "$MIXED_RUN"` 生成 REPORT.md、paired_seeds.csv、paired_summary.json。未经核验的部分进度不计作实验结果。

## 查看原图和伪影

三套数据和定位协议就绪后，从仓库根目录运行。以下命令把编辑诊断和模型核验输出分开存放。

```bash
source configs/paths.env
for method in ldm lora patterns; do
    PYTHONPATH=scripts "$CRISP_PYTHON" - "$MIXED_RUN" "$method" <<'PY'
from pathlib import Path
import sys
from zju_sets import bind_detector
root, method = Path(sys.argv[1]), sys.argv[2]
bind_detector(root / "edits" / method, root / "sets" / method, root / "protocols/loc.json")
PY
    CUDA_VISIBLE_DEVICES="" "$CRISP_PYTHON" scripts/verify_zju_full.py edits --root "$MIXED_RUN/edits/$method"
done
PYTHONPATH=scripts "$CRISP_PYTHON" -m analysis.mixed --root "$MIXED_RUN"
```

用浏览器打开 `GALLERY.html`。页面按需读取本地 PNG，请和 data、sets、edits 保留在同一目录。筛选条件可以重叠。洋红色判据为掩膜内至少一个像素的红绿、蓝绿差均大于 25，低 alpha 为任一像素的 alpha 小于 128。远景指排除掩膜及其 17 × 17 最大值滤波邻域的区域。阈值仅用于浏览和诊断，不过滤训练样本。浏览器显示原始透明度，评测读取 RGB。
