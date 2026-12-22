# ZJU 正常底图和三组对照

> 这是实验当时的记录。原命令与依赖保存在 [historical-20261222](../../historical/README.md)。复算时先切换到该版本。

本页使用历史实验根目录 `MIXED_RUN`，对应[快速上手](../../docs/QUICKSTART.md)中的 `RUN`。真实对、正常测试图、生成条件、命名导出、下游评测依次放在 `pilot/data`、`pilot/probe`、`data`、`sets/<方法>` 和 `eval/<方法>/{cls,loc}`。复算历史结果时直接读取其原清单。

后续补充了[独立 LoRA 2k 四组对照结果](../20261218-zju-pattern-lora/README.md)，下方保留最初三组的实验记录。

[三组结果及 36 和 48 张口径对照](../20261216-zju-q95-results/README.md)

下文记录 2026-12-16 的历史 Q95 方案。目前新实验默认使用[固定末轮与 36 张留出图](../20261218-zju-classification/README.md)。历史 48 张成绩作为附表保留。

## PNG 数据与历史 Q95 缓存

新建数据优先使用从官方原图解码生成的 PNG。使用 CRISP 的 `tools/rebuild_zju_png.py` 分别重建 512 和 256 两套数据，再用下方命令核验同名正常底图。PNG 以解码像素为准，JPEG 历史库仍执行 Q95 字节和量化表检查。两类清单不可混用。新旧文件不要用相同编号放进同一个目录。真实输入变化后，需要重新准备训练对、掩膜库和特征，原报告与旧清单保持不变。

## 缺陷图分母

每布种 18 张真实缺陷图。001–006 共 24 张用于训练生成器，007–018 共 48 张构成完整的后 2/3 验证集。其中 007–009 共 12 张用于生成器验证，010–018 共 36 张为额外留出集。36 和 48 是嵌套样本，不能相加。

主表用 36 张，另报 48 张验证结果。分类分别对 48 或 36 张真实缺陷计算四布种 Top-1，存档字段分别为 legacy 和 primary。定位的正常对照保持 36 张独立 normal/test，因此完整验证共 84 张，原评测共 72 张。旧版 CRISP 的部分脚本在没有 test/good 时会读 16 张训练底图作为测试正常图，此处从未把这些训练底图作为测试正常图。

先完成下文的定位和分类训练及回放。然后运行以下命令，在新目录用现有权重重算完整验证。程序复核分类的逐图 logits 和真实标签，加载所有定位器的 final.pt，对 84 张图重新推理，逐元素比对原有 72 张的分数并在完整队列上计算 AP。不能把两个分组的 AP 直接加权平均。

```bash
source configs/paths.env
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="scripts:$CRISP_REPO:$TAMING_REPO" "$CRISP_PYTHON" -m analysis.validation \
  --root "$MIXED_RUN" --pilot "$PILOT_RUN" --dest "$MIXED_RUN/validation48"
```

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
for pattern in pattern16 pattern17 pattern18 pattern19; do
  "$CRISP_PYTHON" -B "$CRISP_REPO/generate_with_mask.py" --image_format png --data_root "$ZJU_SMALL" --sample_name fabric \
    --anomaly_name "$pattern" --stage_a_root "$CRISP_RUN/snapshots/stageA_normal_20k" \
    --cfg_a 3 --downsample_method tbf --base_image_mode rotate --num_images 500 --batch_size 4 --seed 42
done
```

回到 Qwen 仓库后用 [统一入口](../../docs/ZJU_PIPELINE.md) 导入。新 LDM 直接读取 PNG，不用旧 JPEG 索引。设置名为 ldm、lora、patterns。导入后逐套执行以下核验，底图对照的分类数组生成后再给 ldm 加 `--control "$MIXED_RUN/eval/ldm/cls/inputs/base.npy"`。

```bash
for method in ldm lora patterns; do
  "$QWEN_PYTHON" scripts/check_zju_cohort.py --native "$ZJU_NATIVE" --small "$ZJU_SMALL" \
    --data "$MIXED_RUN/data" --set "$MIXED_RUN/sets/$method" --output "$MIXED_RUN/checks/$method.json"
done
```

历史三组在准备分类输入时只为 ldm 保留未编辑底图对照。lora、patterns 及后加的 pattern_lora 请传 `--no-base`，旧模板中的 `include_base: false` 仍有效。新目录的定位命令可传 `--match-classifier "$MIXED_RUN/eval/$method/cls"` 配对，沿用历史协议时保留当时的种子和先导实验。

下游采用种子 0、7、42。每种方法仅生成一套图像。定位训练 20 轮，在 36 张真实缺陷图加 36 张独立正常图上报告布种平均 AP、小缺陷 AP 和 PRO，另列原有总体像素 AP。分类训练 40 轮，主指标是 36 张真实缺陷图上的 Top-1。两者固定末轮，按种子给出算术均值和样本标准差。分类是四布种分类，仅用生成图训练，另训练一次共享的未编辑底图对照，每个种子一份。定位同一批次包含对应的标准正常负样本。分类与定位均验证权重回放，跨方法核对初始化、顺序和测试数据。

完整结果按 `eval/<方法>/loc` 和 `eval/<方法>/cls` 存放。所有回放通过后执行 `"$QWEN_PYTHON" scripts/summarize_zju_mixed.py --root "$MIXED_RUN"` 生成 REPORT.md、paired_seeds.csv、paired_summary.json。默认枚举 `eval/` 下所有非隐藏方法，未完成核验会中止。只汇总旧三组时加 `--methods ldm lora patterns`。

## 查看原图和伪影

三套数据和定位协议就绪后，从仓库根目录运行。以下命令把编辑诊断和模型核验输出分开存放。

```bash
source configs/paths.env
for method in ldm lora patterns; do
    PYTHONPATH=src:. "$CRISP_PYTHON" - "$MIXED_RUN" "$method" <<'PY'
from pathlib import Path
import sys
from zju_sets import bind_detector
root, method = Path(sys.argv[1]), sys.argv[2]
bind_detector(root / "edits" / method, root / "sets" / method, root / "protocols/loc.json")
PY
    CUDA_VISIBLE_DEVICES="" "$CRISP_PYTHON" scripts/verify_zju_full.py edits --root "$MIXED_RUN/edits/$method"
done
PYTHONPATH=src:. "$CRISP_PYTHON" -m analysis.mixed --root "$MIXED_RUN"
```

用浏览器打开 `GALLERY.html`。页面按需读取本地 PNG，请和 data、sets、edits 保留在同一目录。筛选条件可以重叠。洋红色判据为掩膜内至少一个像素的红绿、蓝绿差均大于 25，低 alpha 为任一像素的 alpha 小于 128。远景指排除掩膜及其 17 × 17 最大值滤波邻域的区域。阈值仅用于浏览和诊断，不过滤训练样本。浏览器显示原始透明度，评测读取 RGB。
