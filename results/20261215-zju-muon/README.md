# ZJU 的 Muon 与 AdamW 对照

> 这是实验当时的记录。原命令与依赖保存在 [historical-20261222](../../historical/README.md)。复算时先切换到该版本。

本实验只比较验证损失。在[上一轮全图与 LFP 实验](../20261215-zju-lfp/README.md)上更换优化器，保留原始 AdamW 的训练与验证记录。两份 Muon 训练均从同一预训练基座重新初始化，保持 LoRA、增强版本、顺序、时间步、噪声和裁剪一致。每个优化器的全图目标和 LFP 目标分开比较。[实验协议](../../configs/zju_muon_8k.json)指定 8k 作为终点，2k 是固定的早期参考。

## 2026-12-15 实测

相同噪声下，Muon 仅在 1k 时对两个目标都有轻微改善。从 2k 到 8k 的每个保存点，两个目标的 Muon 验证损失均较高。下表以各训练目标自身的损失比较，越低越好。

| 目标 | 步数 | AdamW | Muon | 相对变化 | 更换噪声后的相对变化 |
|---|---:|---:|---:|---:|---:|
| 全图 | 2k | 0.037877 | 0.038110 | +0.62% | +0.31% |
| 全图 | 8k | 0.041317 | 0.044389 | +7.44% | +7.11% |
| LFP | 2k | 0.086721 | 0.087934 | +1.40% | +1.19% |
| LFP | 8k | 0.101824 | 0.106078 | +4.18% | +3.53% |

- 全图组在 2k 时换噪声后仅差 0.31%。LFP 组 Muon 在 1k 时的最低值为 0.086911，AdamW 在 2k 时为 0.086721。
- 换噪声后，8k 的全图和 LFP 两组中，Muon 分别仅在 1/12 和 2/12 张验证图上误差更低。相同条件下复算未增强训练原图，Muon 损失分别低 6.10% 和 4.00%。在这一设置下，Muon 没有缓解过拟合。
- 复核 18 份 Muon 断点与 18 份历史对照。2k 和 8k 的原噪声复算共 384 次，重新抽噪声的验证共 1,536 次，训练原图复算共 768 次。重复抽噪声不能增加验证图像数。
- 若按本次验证损失选择，优先保留 AdamW 2k。该结论没有比较其他学习率，也不涉及下游定位分数。实验代码版本为 8ba59c5。

## 优化器

当前训练环境使用 PyTorch 2.6。`scripts/zju_muon.py` 实现了适用于这 256 个 FP32 二维 LoRA 矩阵的 Muon，使用 [PyTorch 2.10 的 Muon 更新规则和形状缩放](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/optim/_muon.py)。原始 DiT、VAE 和 Qwen3-VL 均冻结。每个 LoRA 因子分别保存自己的动量、计算范数和正交化。按形状批处理。对高窄矩阵的首轮 Gram 乘积保留逐矩阵运算，以匹配 4090 上 BF16 的舍入路径。

- 使用 0.95 动量和 Nesterov，5 轮 BF16 Newton–Schulz，系数为 3.4445、−4.775 和 2.0315。全局梯度裁剪阈值为 1。
- 基础学习率恒定 1e-4，解耦权重衰减为 1e-4。Muon 采用 `match_rms_adamw`。8 × 4096 与 4096 × 8 两种形状，正交化方向的乘数均为 `1e-4 × 0.2 × √4096 = 0.00128`。这不保证与 AdamW 的实际参数位移相同。本次没有搜索最优学习率。
- 全图目标是目标图 latent 的速度均方误差。LFP 目标是前景、背景分别归一化后的均方误差各占 50%。两者数值尺度不同。

## 复现

从 Qwen 仓库根目录运行。`QWEN_PYTHON` 指向 Qwen 训练环境，`PILOT_RUN` 指向原始 ZJU pilot，`LFP_RUN` 指向已经完成的 AdamW 8k 目录。`MUON_RUN` 为新的独立输出目录。路径使用绝对路径。两张卡可用时可并行运行全图和 LFP 两条命令。

路径变量见 [paths.env.example](../../configs/paths.env.example)。从仓库根目录载入编辑后的本地副本。

```bash
source configs/paths.env
mkdir "$MUON_RUN"
ln -s "$LFP_RUN/inputs" "$MUON_RUN/inputs"
ln -s "$LFP_RUN/features.safetensors" "$MUON_RUN/features.safetensors"
cp configs/zju_muon_8k.json "$MUON_RUN/protocol.json"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" -u scripts/train_zju_lfp.py --root "$MUON_RUN" --name lfp --objective lfp --optimizer muon --steps 8000 &
lfp_pid=$!
CUDA_VISIBLE_DEVICES=1 "$QWEN_PYTHON" -u scripts/train_zju_lfp.py --root "$MUON_RUN" --name global --objective global --optimizer muon --steps 8000 &
global_pid=$!
wait "$lfp_pid" && wait "$global_pid"
```

原训练命令默认仍为 AdamW。需要恢复时在匹配的 Muon 命令末尾追加 `--resume`，恢复完整精度的 LoRA、动量、随机状态和已更新步数。每个目录下的 `state.pt` 用于恢复，`pytorch_lora_weights.safetensors` 用于推理。缓存和图像布局与上一轮保持一致。

```bash
CUDA_VISIBLE_DEVICES="" "$QWEN_PYTHON" scripts/verify_lfp_training.py --pilot "$PILOT_RUN" --root "$MUON_RUN"
CUDA_VISIBLE_DEVICES="" "$QWEN_PYTHON" scripts/compare_zju_muon.py --adamw "$LFP_RUN" --muon "$MUON_RUN"
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/compare_zju_muon.py --adamw "$LFP_RUN" --muon "$MUON_RUN" --replay lfp
CUDA_VISIBLE_DEVICES=1 "$QWEN_PYTHON" scripts/compare_zju_muon.py --adamw "$LFP_RUN" --muon "$MUON_RUN" --replay global
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src:. "$QWEN_PYTHON" -m unittest discover -s tests
```

`paired-8000.csv` 保存各检查点的配对结果。每个检查点使用 12 张未增强的验证图，每图 4 个固定的调度器下标和噪声。`relative_pct` 为 100 × (Muon − AdamW) / AdamW，负值表示 Muon 误差更小。`wins` 按图计数，先对一张图的全部噪声条件求平均。使用 `--through 2000` 可对比到 2k。

`--replay` 加载 2k 和 8k 保存的 FP32 参数，用官方 DiT 前向核对原 48 项结果，再用相同 12 张图、4 个噪声水平、每水平 4 次新的噪声计算 192 项结果。同时在 24 张未增强训练图上复算 96 项，观察泛化差距。逐图明细和汇总保存在 `replay-*.csv`。新噪声只检验结论对噪声抽样的敏感性，共用同一批图与缓存的 VAE 采样。每个配置的生成器训练种子只有一个。不能由验证损失直接推断定位 AP-P 或生成质量。
