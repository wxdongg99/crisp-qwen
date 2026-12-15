# Qwen-Image-2.1 的 ZJU 8k 对照

在[首轮 ZJU 实验](ZJU_PILOT.md)的 24 张支持图上，从相同的预训练模型和相同的 rank 8 LoRA 初始化出发，比较两种 Flow Matching 损失。共享 576 个增强版本、样本顺序、时间步和每步噪声。两组均单卡运行，互相独立。[实验协议](../configs/zju_lfp_8k.json)记录预先选定的主评估点。

## LFP 如何接入

1. 按前一轮清单固定 pattern16–19 的 001–006。每张生成原图、上下翻转、左右翻转、180° 翻转，以及 20 个翻转、保留完整缺陷框的方形裁剪和亮度扰动的组合。裁剪边长取 206 至 254 之间的整数，并放大到至少容纳缺陷框。图像用双三次插值，标注用最近邻。像素乘以 0.92–1.08 的系数，加上 −4 至 4 的偏置并截断。几何变换后再覆盖实心洋红标记，避免颜色插值污染掩膜。训练增强是固定版本库，低纹理图出现少量重复。每 24 次更新每个原图恰好出现一次，每 576 次遍历一轮全部版本。
2. 从可信的 CRISP Stage-A Normal 20k 完整断点中严格加载冻结的 first_stage_model。对每个变换后的掩膜调用 CRISP 自身的 `LatentDiffusion._resize_mask_to_latent`，指定 `tbf`、32 × 32 和 `force_lfp_mask=False`。小掩膜按原来的四通道 VAE、逐通道 Otsu、并集、去边、合并双线性和填洞流程处理。大于 20% 的掩膜沿用 CRISP 的双线性回退。
3. 对 32 × 32 的二值结果做 2 × 2 平均池化，得到 Qwen 16 × 16 网格上的覆盖率 $m_i$。每个位置的权重为 0、0.25、0.5、0.75 或 1。池化保持平均面积。LFP 仅进入训练损失和分区误差统计。推理仍使用既有图像与指令，无需加载 CRISP VAE。Qwen 的 `img_mask` 保留原义，用于标识多模态 token。
4. 缓存 Qwen 条件图 VAE 众数、目标图 VAE 一次采样、图文编码以及 LFP 权重。每步重新抽噪声和时间步，使用 $z_t=(1-\sigma)z_0+\sigma\epsilon$。记 $e_i$ 为目标位置 $i$ 的速度预测相对 $\epsilon-z_0$ 在 64 个通道上的均方误差。全图对照组使用 $\mathrm{mean}(e)$，LFP 组使用

$$
L=\frac{1}{2}\frac{\sum_i m_i e_i}{\sum_i m_i}
  +\frac{1}{2}\frac{\sum_i(1-m_i)e_i}{\sum_i(1-m_i)} .
$$

空区域的分项退回全图均值。构建缓存时另行检查掩膜必须与实际缺陷有交集。选用各半权重是本实验的设计。CRISP 原 Stage-A 把预测与目标各乘二值掩膜后做全图均值，新目标保留对背景的监督。

## 训练和验证

- Qwen 输入 256 × 256，BF16，batch 1。冻结基座、VAE 和 Qwen3-VL。32 个 DiT block 的 Q、K、V、输出投影注入 LoRA，rank 和 alpha 均为 8，8,388,608 个 FP32 训练参数。使用 AdamW，学习率固定 1e-4，权重衰减 1e-4，梯度裁剪 1，seed 23。
- 预计算固定 prompt 的序列位置，在 CUDA Graph 中重放前向和反向。每次启动都对照原始 Diffusers 前向验证损失和梯度。使用 `--eager` 可在新实验中直接走官方前向。训练依赖[固定版本的训练环境](TRAINING_ENV.md)。验证始终走官方模型前向。
- 验证只使用 007–009 共 12 张未增强图像。每图 4 次固定噪声，调度器下标为 125、375、625 和 875。对 48 项等权平均。比较相同的 global、foreground、background 列，两组自身的 objective 定义不同。010–018 不进入训练或验证缓存。
- 步数 120、1000 至 8000（间隔 1000）保存推理用 BF16 权重、训练用 FP32 参数、优化器、随机状态、配置、逐步记录与验证明细。先写临时目录，再整体改名，最后原子更新 `latest`。样本与噪声通过当前步数和已锁定种子重建。
- 主评测使用固定的 8000 步。另在 120 步选取同样的支持图训练定位器，用于对比训练时长。每份权重生成 24 个训练掩膜 × 2 个种子的合成图，定位器训练 240 次更新，3 个种子，测试 36 张真实异常和 36 张正常图。8000 步另做 12 张遮挡验证与 36 张同布种迁移，各 2 个种子。测试集沿用前轮，结论属于探索性对照。没有 8k 无增强组，无法单独估算增强收益。

## 命令

沿用首轮指南中的 `PY`、`LPY`、`L`、`Z`、`TAMING`、`Q`。`A` 指向完成过首轮 LoRA 定位的目录。`B` 为新的输出目录。所有路径使用绝对路径，命令从 Qwen 仓库根目录开始。LDM 所在环境需能导入与实验匹配的 CRISP 代码。

```bash
export B="$Q/outputs/lfp-new"
mkdir -p "$B"
cp configs/zju_lfp_8k.json "$B/protocol.json"
(
  cd "$Z" || exit 1
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$L:$Z:$TAMING" "$LPY" "$Q/scripts/zju_lfp.py" \
    --data "$A/data" --out "$B/inputs" \
    --config "$Z/continuation_b359e11/normal-project.yaml" \
    --checkpoint "$Z/snapshots/stageA_normal_20k/last.ckpt"
)
CUDA_VISIBLE_DEVICES=0,1 "$PY" scripts/cache_zju_lfp.py --inputs "$B/inputs" --output "$B/features.safetensors"
```

缓存完成后可并行运行两条训练。使用同样的命令追加 `--resume` 从对应目录最近已提交的断点继续。

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
CUDA_VISIBLE_DEVICES=0 "$PY" -u scripts/train_zju_lfp.py --root "$B" --name lfp --objective lfp --steps 8000 &
first_pid=$!
CUDA_VISIBLE_DEVICES=1 "$PY" -u scripts/train_zju_lfp.py --root "$B" --name global --objective global --steps 8000 &
second_pid=$!
wait "$first_pid" && wait "$second_pid"
CUDA_VISIBLE_DEVICES='' "$PY" scripts/verify_lfp_training.py --root "$B" --pilot "$A"
PYTHONPATH=scripts "$PY" -m unittest discover -s tests -v
```

下面按组评测，`--qwen-python` 指定的子进程只负责图像生成。每个新实验目录都复制首轮输入，复用已有定位器的初始化、训练顺序和测试图像指纹作为校验。可直接加载每个检查点下的 `pytorch_lora_weights.safetensors`。

```bash
for arm in lfp global; do
  for step in 8000 120; do
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$L" "$LPY" scripts/eval_zju_lfp.py \
      --root "$B" --pilot "$A" --arm "$arm" --step "$step" --qwen-python "$PY"
  done
done
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/run_zju.py --image "$A/data/pairs/pattern18_011/base.png" \
  --mask "$A/data/pairs/pattern18_011/mask.png" --label pattern18 \
  --adapter "$B/lfp/step-08000" --output-resolution 256 --steps 40 --cpu-offload --output "$B/example.png"
```

`validation-8000.csv` 为同口径验证损失，`audit-8000.json` 记录断点和数据检查结果。`eval/{arm}-{step}/localization.json` 中的定位指标和 `eval/{arm}-8000/edits.csv` 的改动 AP 均以 0–1 存储。改动 AP 衡量输出相对输入的灰度差与给定掩膜的空间重合程度，和真实图像上的定位 AP-P 分开报告。
