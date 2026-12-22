# 在 ZJU 上直接微调 Qwen-Image-2.1 的最后两个块

> 这是实验当时的记录。原命令与依赖保存在 [historical-20261222](../../historical/README.md)。复算时先切换到该版本。

本实验从原始 Qwen 权重开始，输入 256 × 256、每步一张图。当前默认流程是[按布种独立训练 LoRA](../../docs/ZJU_IMG2IMG_FLOW.md)，复现本页实验请显式使用 `--tune tail`。推理默认复用 LDM 的 16 张正常底图轮换，四个 pattern 各 500 个生成掩膜。完整掩膜库和 32 组预览分别计数。

## 2026-12-16 实验

**建议暂时保留原 2k LoRA 作为基线。** 新的短提示词与末两块微调组合在生成预览上有较大的背景变化。分区 CFG 能降低这类变化。提高新投影的学习率能增强信号，但验证收益很小。结论限于本次 seed 23 的训练和配对预览。原 LoRA 使用不同的文本、可训练参数、学习率和前向路径，这个比较不能单独说明短提示词或最后两块的因果效果。

### 固定噪声验证

每个单元格是 12 张图 × 4 组噪声的等权平均，误差越低越好。原 LoRA 和本次训练逐元素共享 VAE 目标、条件潜变量及 LFP 覆盖率，使用相同的训练顺序和噪声种子。[各检查点精确均值](ZJU_DIT_VALIDATION.csv) 和[各布种验证结果](ZJU_DIT_PATTERNS.csv) 包含用于比较的 LoRA 基线。各布种结果每行 3 张图、12 项观测。

|训练设置|步数|全图 MSE|前景 MSE|背景 MSE|
|---|---:|---:|---:|---:|
|原长文本 LoRA|2000|0.037877|0.155682|0.017019|
|原长文本 LoRA|8000|0.041317|0.173622|0.018396|
|短文本，投影零初始化|0|0.076552|0.195877|0.055309|
|短文本，无文本噪声|2000|0.054894|0.180792|0.032950|
|短文本，5% 噪声|2000|0.054908|0.180820|0.032966|
|短文本，5% 噪声|4000|0.052987|0.179371|0.030972|
|短文本，5% 噪声|6000|0.052982|0.183315|0.030411|
|短文本，5% 噪声|8000|0.054494|0.191022|0.030808|
|短文本，5% 噪声，投影学习率 5e-4|2000|0.054869|0.180722|0.032944|

1. 训练集中正文 token 的 RMS 中位数为 11.80。5% 噪声对应的标准差中位数约 0.59。2k 时加噪只在 3/12 张验证图上减小全图误差，总均值上升 0.000015。没有观察到稳定收益。
2. 主实验前景 MSE 在 4k 最低，全图 MSE 在 6k 最低，两者的全图差距仅 0.0000055。8k 前景误差回升，固定遮挡任务的验证 MSE 和生成时背景保真需要分别考察。
3. 全部三个训练组的初值、样本与时间步序列相同。两组对照分别仅关掉文本噪声、仅将 4,096 个投影参数的学习率调到 5e-4。后者在 10/12 张图上减小全图验证误差，均值只降低 0.000039。两组均在 2k 停止，没有外推为 8k 结果。

### 掩膜是否真的进入网络

加载检查点，精确复现每组 48 个验证值，然后将投影权重临时清零，保持其余参数、条件图和统计掩膜不变。下表的变化比例为支持域内因加上投影而改变数值的隐藏特征元素占比。所有组在第 30 块入口的平均 RMS 均为 6.838。最后一列是启用投影减去清零投影的前景 MSE，负值表示启用后误差更低。

|方案|投影权重 RMS|变化比例|前景 MSE 差|
|---|---:|---:|---:|
|2k 同学习率|0.000562|3.12%|−0.0000030|
|8k 同学习率|0.001710|9.09%|+0.0000197|
|2k 仅提高投影学习率|0.052504|77.75%|−0.0004432|

### 配对生成

从本机 4 × 500 张生成掩膜中取之前固定的 32 个编号，每个 pattern 8 个。整库使用 16 张正常底图，预览覆盖其中 15 张，24/32 组使用其他 pattern 的底图。各组保持原始掩膜、底图、种子和 40 个采样步相同。每个新采样任务均通过两步全局 CFG 3 的原版对照，最大潜变量绝对差为零。

|模型 · 内外 CFG|掩膜内变化|掩膜外变化|远离掩膜变化|变化 AP|
|---|---:|---:|---:|---:|
|LoRA 2k · 3/3|4.59|0.94|0.90|53.99%|
|DiT 2k · 3/3|7.94|4.57|4.52|37.47%|
|DiT 2k · 3/1|6.82|3.09|3.05|38.99%|
|DiT 2k · 5/1|7.24|3.39|3.34|40.81%|
|DiT 2k 加强投影 · 3/3|7.96|4.64|4.59|37.00%|
|DiT 4k · 3/3|6.60|3.30|3.25|37.45%|
|DiT 8k · 3/3|4.84|1.78|1.73|42.90%|

变化量是与原底图的灰度绝对差，灰度范围 0–255。变化 AP 是按灰度差预测指定掩膜的像素平均精度，先逐图计算再按 32 张图取均值。背景越稳定越好，但掩膜内改动大也可能来自整体亮度漂移或生硬的轮廓。没有用这批预览训练下游分类器或定位器，变化 AP 不能当作真实数据的 AP-P。

- 2k 将外部 CFG 从 3 降到 1 时，25/32 张的掩膜外变化下降，均值减少 32.3%。外部固定为 1，再将内部提高至 5，变化 AP 提高约 1.82 个百分点，但背景变化略有回升。
- 4k 是按前景验证误差补测的检查点。2k、4k、8k 在 3/3 下的掩膜外变化逐步下降。8k 在本次 DiT 预览中背景最稳，变化 AP 最高，仍落后于原 LoRA。提高投影学习率后，2k 的掩膜外变化和变化 AP 均略有退化。
- 典型失败样本为 `pattern16_273`。2k 全局 CFG 3 产生可见的暗色掩膜轮廓，整图亮度也变化，掩膜外差为 30.68。改为 3/1 后降至 11.53。8k 全局 CFG 3 为 7.24，原 LoRA 为 0.54。
- 对新方案更有区分力的下一项对照是固定长文本和底图，再切换 LoRA 与末两块微调。若固定短文本、共享模型和跨布种底图同时使用，缺陷类别只能依赖图像与掩膜等条件，需另测类别可控性。

共新生成 192 张图，复用 32 张 LoRA 对照。训练共 12,000 次优化更新。主实验 120 步重启后从 121 步继续，单卡峰值张量分配约 19.18 GiB。三组共 15 份检查点。代码见提交 [7cc7ad7](https://github.com/wxdongg99/crisp-qwen/commit/7cc7ad7) 及本次校验更新，模型与图像留在本机。

## 设计

- [缓存](https://github.com/wxdongg99/crisp-qwen/blob/historical-20261222/scripts/cache_zju_short.py) 逐项核验旧视图，原样复用 Qwen VAE 的目标潜变量、洋红遮挡条件潜变量、LFP 覆盖率。对每张遮挡图重新执行冻结的 Qwen3-VL，文本固定为 `a photo of sks defect`。同一句话配不同图，图文特征不能跨图复用。未添加或学习新 token。
- [训练](../../scripts/train_zju_lfp.py) 中 DiT 的第 30、31 块从 0 开始编号，共 436,208,128 个参数，另有 4,096 个投影参数。只有这些参数进 AdamW。冻结部分 BF16，可训练参数 FP32，前向采用 BF16 autocast。学习率 5e-6，权重衰减 1e-4，梯度范数上限 1，seed 23。显式投影采用原生 Diffusers 前向。已有 LoRA 的 CUDA Graph 路径保留。
- [条件注入](../../src/crisp_qwen/generation/adapters/tail.py) 在第 30 块入口给最后 256 个目标 token 加上无偏置的线性投影。权重初始为零。预填充时保留全部前缀，KV 缓存解码时只处理目标，正负分支使用同一张掩膜。注册的 hook 在作用域结束时释放。这里不启用梯度重计算。Qwen 的 `img_mask` 仍只标识图像位置。
- 用真实 tokenizer 找出正文的 6 个位置，只在训练时加入独立高斯噪声。各 token 的标准差为该 token 在 4096 维上的 RMS 乘以 `--text-noise`。不扰动图像占位、角色、分隔符或验证样本。文本噪声按步使用单独的生成器，切换噪声不改变流匹配噪声。
- [训练和推理共用的 LFP](../../scripts/zju_lfp.py) 用 CRISP Stage-A normal 20k 的冻结 VAE 和 TBF 得到 32 × 32 二值结果，按 2 × 2 平均池化成 16 × 16 的覆盖率。训练仍用全图速度 MSE。前景和背景按覆盖率分别统计。投影与损失加权是两个独立选项。
- [分区引导](../../src/crisp_qwen/generation/qwen/regional.py) 对每个目标 token 取 `g = outside + coverage × (inside − outside)`，预测 `v_neg + g × (v_pos − v_neg)`。正负分支各自缓存，负文本为空，保留相同底图。每次启动用首批数据做两步等比例引导对照，确认预填充和缓存解码与原版 Diffusers 的最终潜变量完全一致。只测生成器原始输出，未做背景贴回。

## 复现

使用[既有环境](../../docs/TRAINING_ENV.md)和[增强缓存](../20261215-zju-lfp/README.md)。从本仓库根目录执行，以下变量使用绝对路径。`MIXED_RUN` 使用[混合底图规程](../20261216-zju-mask500/README.md)建立，`TAIL_RUN` 为新的实验目录。请仅加载来源可信的 CRISP 断点。

路径变量见 [paths.env.example](../../configs/paths.env.example)。从仓库根目录载入编辑后的本地副本。

```bash
source configs/paths.env
mkdir "$TAIL_RUN"
ln -s "$LFP_RUN/inputs" "$TAIL_RUN/inputs"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
"$QWEN_PYTHON" scripts/cache_zju_short.py --source "$LFP_RUN" --output "$TAIL_RUN/features.safetensors"
(
  cd "$CRISP_RUN" || exit 1
  PYTHONPATH="$CRISP_REPO:$CRISP_RUN:$TAMING_REPO" "$CRISP_PYTHON" "$QWEN_REPO/scripts/cache_zju_bank_lfp.py" \
    --data "$MIXED_RUN/data" --views "$TAIL_RUN/inputs/views.json" --output "$TAIL_RUN/bank.npz" \
    --config "$CRISP_RUN/continuation_b359e11/normal-project.yaml" \
    --checkpoint "$CRISP_RUN/snapshots/stageA_normal_20k/last.ckpt"
)
```

以下命令可顺序用一张 24 GiB 卡执行。每个训练组使用同一份 8k 样本序列，通过 `--stop-after` 控制实际停止步数。若只做 2k 对照，每个组都在 2k 停止即可。每个包含末两块和优化器的检查点约 4.88 GiB。15 份断点共需约 73.13 GiB，建议把 R 设在容量足够的数据盘上。

```bash
train=( "$QWEN_PYTHON" -u scripts/train_zju_lfp.py --root "$TAIL_RUN" --tune tail --objective global --lr 5e-6 --steps 8000 )
"${train[@]}" --name spatial_noise --text-noise 0.05 --stop-after 120
"${train[@]}" --name spatial_noise --text-noise 0.05 --resume
"${train[@]}" --name spatial_clean --text-noise 0 --stop-after 2000
"${train[@]}" --name spatial_fast --text-noise 0.05 --projection-lr 5e-4 --stop-after 2000
```

- 使用 `--no-spatial` 可以单独去掉投影。使用相同短文本缓存和 `--tune lora` 可以运行短文本 LoRA 对照。保持默认学习率时 LoRA 使用 1e-4。
- 各步目录中，`dit_tail.safetensors` 保存完整 FP32 末两块及投影，`state.pt` 保存优化器、随机状态、配置和步数。两者共同构成断点。权重和状态的 SHA-256、验证记录、投影 RMS 见 `validation.json`。写完目录才原子更新 `latest`。恢复时沿用原始参数，追加 `--resume`。局部权重依赖相同的原始 Qwen 模型。
- 固定 pattern16–19 的 001–006 作训练，每类 6 张，每张 24 个增强版本。007–009 用于验证，每张使用同一组 4 个时间索引和固定噪声，48 项等权平均。010–018 不参与训练或验证。[验证回放](https://github.com/wxdongg99/crisp-qwen/blob/historical-20261222/scripts/verify_zju_tail.py) 先检查 48 项记录精确一致，再仅清零内存中的投影，保留原始前景统计掩膜。这个干预只检验已训练权重对投影的依赖。

```bash
CUDA_VISIBLE_DEVICES="" "$QWEN_PYTHON" scripts/verify_lfp_training.py --root "$TAIL_RUN" --pilot "$PILOT_RUN" \
  --tail-runs spatial_noise spatial_clean spatial_fast
ckpt="$TAIL_RUN/spatial_noise/step-02000"
"$QWEN_PYTHON" scripts/verify_zju_tail.py --checkpoint "$ckpt" --output "$TAIL_RUN/replay2k.json"
"$QWEN_PYTHON" scripts/render_zju_tail.py --checkpoint "$ckpt" --data "$MIXED_RUN/data" \
  --bank "$TAIL_RUN/bank.npz" --dest "$TAIL_RUN/preview2k" --cfg 3/3 3/1 5/1 --steps 40 --batch 4
for item in spatial_noise/step-04000:preview4k spatial_noise/step-08000:preview8k spatial_fast/step-02000:preview_fast; do
  "$QWEN_PYTHON" scripts/render_zju_tail.py --checkpoint "$TAIL_RUN/${item%:*}" --data "$MIXED_RUN/data" \
    --bank "$TAIL_RUN/bank.npz" --dest "$TAIL_RUN/${item#*:}" --cfg 3/3 --steps 40 --batch 4
done
"$CRISP_PYTHON" scripts/review_zju_tail.py --mixed "$MIXED_RUN" --reference "$MIXED_RUN/adam_2k_sweep" --out "$TAIL_RUN" \
  --renders "$TAIL_RUN/preview2k" "$TAIL_RUN/preview_fast" "$TAIL_RUN/preview4k" "$TAIL_RUN/preview8k"
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src:. "$QWEN_PYTHON" -m unittest discover -s tests
```

渲染器默认读取 `preview.json`，传 `--full` 使用全部 2,000 个输入。支持 `--shards N --shard I` 并要求每个分片使用独立目录。已写入的结果有逐图 SHA-256，续跑加 `--resume`。画廊脚本只比较完整的 32 组预览，需要 MX 中已有 LoRA 2k 的 `adam_2k_sweep` 全局 CFG 3 参考，`--renders` 可接多个目录。画廊和逐图指标分别写入 `GALLERY.html`、`preview_metrics.csv`。


审计输出为 `audit-tail.json` 和 `validation-tail.csv`。只传入已经训练的同初始化、同采样计划的组。校验包括还原全部训练增强，排除和未见目标重复的图像与掩膜，检查各步的样本、时间索引、历史前缀、验证明细、参数张量和 AdamW 状态。旧 LoRA 审计仍用原命令。
