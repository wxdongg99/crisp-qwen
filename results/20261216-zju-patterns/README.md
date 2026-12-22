# 四个布种独立微调 Qwen-Image-2.1

> 这是实验当时的记录。原命令与依赖保存在 [historical-20261222](../../historical/README.md)。复算时先切换到该版本。

## 2026-12-16 配对结果

对照组为[原来四类共享的 DiT](../20261216-zju-dit/README.md)训练 8,000 步，实验组每类独立训练 2,000 步。均用固定短提示词、末两块和显式 LFP 投影、AdamW 5e-6、5% 正文噪声、全图流匹配损失和 seed 23。共享组各类实际分配 2,000、1,998、2,002、2,000 步。分开后 7,998 次更新与原始序列的视图、时间步及噪声种子对齐。独立组对 pattern17 多取两步，对 pattern18 少取两步。

下表每类含 3 张验证原图 × 4 个固定时间点，平均行按 48 项等权汇总。误差越低越好。完整数据见[三个训练预算的逐类 CSV](ZJU_PATTERNS.csv)。

|目标|共享全图|独立全图|共享前景|独立前景|共享背景|独立背景|
|---|---:|---:|---:|---:|---:|---:|
|pattern16|0.10270|0.09833|0.27851|0.26233|0.04600|0.04546|
|pattern17|0.03936|0.04061|0.16461|0.16576|0.02262|0.02389|
|pattern18|0.04792|0.04804|0.17703|0.16611|0.03437|0.03564|
|pattern19|0.02801|0.02914|0.14395|0.14577|0.02024|0.02169|
|平均|0.05449|0.05403|0.19102|0.18499|0.03081|0.03167|

同样 8k 总预算下，独立组前景误差下降 3.16%，全图下降 0.85%，背景上升 2.79%。其中仅 pattern16 全图改善，前景在 pattern16、18 改善。共享组 4k 的前景误差为 0.17937，低于每类 2k 的 0.18499。每类只有 3 张验证图，不能从一次训练断定分开一定更好。

### 32 组同输入生成

每类沿用原定的 8 个预览编号，共 32 组，24 组跨布种使用正常底图。三个方法共享底图、掩膜和种子，40 步，全局 CFG 3。共享模型复用已有输出。独立模型按目标类分批，四个分支的等比例 CFG 均与 Diffusers 的两步参考逐元素一致。独立组每张图的生成记录都带目标类别和实际加载的权重哈希。

|方法|掩膜内变化|掩膜外变化|变化 AP|
|---|---:|---:|---:|
|原长文本 LoRA 2k|4.59|0.94|53.99%|
|共享 DiT 8k|4.84|1.78|42.90%|
|独立 DiT 每类 2k|9.37|5.54|38.78%|

灰度变化是相对于正常底图的绝对差，范围为 0–255。变化 AP 描述按改动强度预测指定掩膜的效果，每张图独立算 AP 再平均。这批结果没有下游分类或真实定位 AP-P。独立模型前景验证误差的改善未转化成更好的整体背景保持。pattern16_273 可看到暗色轮廓和背景亮度变化。

|目标|共享变化 AP|独立变化 AP|共享掩膜外变化|独立掩膜外变化|
|---|---:|---:|---:|---:|
|pattern16|76.28%|57.57%|2.15|7.19|
|pattern17|46.46%|37.45%|1.72|4.28|
|pattern18|31.46%|33.20%|1.97|7.04|
|pattern19|17.39%|26.91%|1.30|3.64|

每类只有 8 个预览，掩膜内外改动幅度不能直接体现缺陷真实性。共享和独立训练的总更新量相同，单模型经历的总优化步数不同。结论仅针对本次预算和混用正常底图的设置。

### 推理包与续训状态

|对象|实测体积|
|---|---:|
|四份 2k 推理增量合计|1.171 GiB|
|全部 16 份推理增量合计|4.003 GiB|
|四类最新的 FP32 续训文件合计|19.500 GiB|
|本次保留的模型及训练状态|23.504 GiB|
|按旧格式每节点大小推算 16 份|78.001 GiB|

推理包相对四份 FP32 末两块权重节省约 82.0%，含全部检查点和最新续训状态的方案节省 69.9%。统计按二进制容量、权重与训练状态文件计算，排除共享基座、共享输入、日志及合成图，同一 inode 仅计一次。旧实验目录保持原样。最终四份增量回放的 48 项验证值均精确一致。pattern16 的 120 步断点在轮换掉续训状态后，仍可仅用增量复现它的 12 个验证值。

## 如何分开训练

每个训练进程从相同原始基座初始化，独立更新 DiT 的第 30、31 块和零初始化 LFP 投影。模型之间不传递参数、梯度或 AdamW 状态。VAE、Qwen3-VL、其余网络和输入缓存共用。[训练入口](../../scripts/train_zju_lfp.py)现在默认使用[独立 LoRA](../../docs/ZJU_IMG2IMG_FLOW.md)。复现本页的末两块训练时，显式传入 `--tune tail --pattern 布种名`，默认使用紧凑存档和同名输出目录。

每类仅使用本类的 001–006 六张原图，24 个视图合计 144 行。验证限于本类 007–009 三张原图，每张四个固定时间点。010–018 全程留出。视图索引和种子均沿用共享训练的全局编号。[样本顺序](../../src/crisp_qwen/generation/qwen/batches.py) 从原有混合序列中筛选，取满每类的步数。最后一轮不整除时，少数样本的暴露次数会不同，逐步记录 `source_step` 便于核验。

推理按清单的目标 `label` 选择权重，`base_pattern` 只说明正常底图来自哪种布料。不同目标继续共用 LDM 的 16 张正常底图。[推理入口](../../src/crisp_qwen/generation/qwen/cfg.py) 按目标分批，加载一次基座，切换时从原始基座还原对应增量。正负分支各自新建 KV 缓存。导出、采样和画廊核验都检查类别、步数、配置和权重指纹。

## 存档与恢复

|文件|保留范围|用途|
|---|---|---|
|`tail_delta.safetensors`|每个记录步|依赖原始基座的 BF16 推理权重|
|`resume.pt`|每类最新一步|FP32 可训练权重、AdamW 状态、CPU 和 CUDA 随机状态、步数和配置|
|`validation.json`、`train.jsonl`|每个记录步|哈希、验证明细、训练输入和历史|
|`inference/bundle.json`|选定的同一步|四类增量索引、模型标识、文件大小和哈希|

[增量格式](../../src/crisp_qwen/generation/adapters/compact.py) 只对 BF16 自动混合精度实际使用的 14 个线性层矩阵编码。按 BF16 位模式计算相对初始矩阵的 16 位模差，用 ZigZag 编码小的有符号变化，分离高低字节后用 zlib 压缩。写入前逐位核对解码结果。归一化层和掩膜投影原样保留 FP32。加载时校验初始可训练层的 SHA-256，仍然需要同版本的完整冻结基座。此文件需要本仓库的加载器，通用 LoRA 加载器无法读取。

推理包精确保存当前 BF16 前向所用的参数精度，无法还原线性层的 FP32 主权重及 AdamW 动量。精确续训请从原训练目录使用与启动时一致的配置和 `--resume`。新检查点写完并发布 `latest` 后，才轮换同一运行中上一个 `resume.pt`。写入时需为前后两个续训文件同时存在留出空间。要从每个历史节点精确续训，可在新训练时选 `--storage full`。旧实验不会自动迁移或清理。

## 复现

使用[短提示词 DiT 实验](../20261216-zju-dit/README.md)的 Qwen 和 CRISP 两个环境。在仓库根目录运行，先确认 `TAIL_RUN` 包含共享训练缓存和 `bank.npz`，`PATTERN_RUN` 指向新目录。

路径变量见 [paths.env.example](../../configs/paths.env.example)。从仓库根目录载入编辑后的本地副本。

```bash
source configs/paths.env
set -eu
mkdir "$PATTERN_RUN"
for part in inputs features.safetensors bank.npz; do ln -s "$TAIL_RUN/$part" "$PATTERN_RUN/$part"; done
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
for label in pattern16 pattern17 pattern18 pattern19; do
  "$QWEN_PYTHON" -u scripts/train_zju_lfp.py --root "$PATTERN_RUN" --tune tail --pattern "$label" \
    --steps 2000 --objective global --lr 5e-6 --text-noise 0.05
done
```

上面单卡顺序运行。双卡可以分别运行 pattern16、18 和 pattern17、19。实测 pattern16 首次设置 `--stop-after 120`，再移除该选项并加 `--resume`。恢复时使用同样的总步数。每张卡同一时间只运行一个训练进程。

```bash
"$QWEN_PYTHON" scripts/verify_lfp_training.py --root "$PATTERN_RUN" --pilot "$PILOT_RUN" \
  --tail-runs pattern16 pattern17 pattern18 pattern19
for label in pattern16 pattern17 pattern18 pattern19; do
  "$QWEN_PYTHON" scripts/verify_zju_tail.py --checkpoint "$PATTERN_RUN/$label/step-02000" \
    --output "$PATTERN_RUN/replay_$label.json"
done
"$QWEN_PYTHON" scripts/compare_zju_patterns.py --root "$PATTERN_RUN" --shared "$TAIL_RUN/spatial_noise/step-08000" --step 2000
"$QWEN_PYTHON" scripts/export_zju_patterns.py --root "$PATTERN_RUN" --step 2000 --dest "$PATTERN_RUN/inference"
"$QWEN_PYTHON" scripts/render_zju_tail.py --pattern-root "$PATTERN_RUN/inference" --data "$MIXED_RUN/data" \
  --bank "$PATTERN_RUN/bank.npz" --dest "$PATTERN_RUN/preview2k" --cfg 3/3 --steps 40 --batch 4
"$CRISP_PYTHON" scripts/review_zju_tail.py --mixed "$MIXED_RUN" --reference "$MIXED_RUN/adam_2k_sweep" --renders "$TAIL_RUN/preview8k" "$PATTERN_RUN/preview2k" --out "$PATTERN_RUN/review"
```

导出时若文件系统支持硬链接，源训练目录与推理包共享相同的增量文件。请保持文件只读使用。跨文件系统导出时只复制推理所需文件。单类渲染可改用 `--checkpoint "$PATTERN_RUN/pattern16/step-02000"`，只生成匹配该类的编号。完整掩膜库模式需要显式增加 `--full`。
