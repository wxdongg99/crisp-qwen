# ZJU 的 Muon 与 AdamW 对照

本实验只比较验证损失。在[上一轮全图与 LFP 实验](ZJU_LFP.md)上更换优化器，保留原始 AdamW 的训练与验证记录。两份 Muon 训练均从同一预训练基座重新初始化，保持 LoRA、增强版本、顺序、时间步、噪声和裁剪一致。每个优化器的全图目标和 LFP 目标分开比较。[实验协议](../configs/zju_muon_8k.json)指定 8k 作为终点，2k 是固定的早期参考。

## 优化器

当前训练环境使用 PyTorch 2.6。`scripts/zju_muon.py` 实现了适用于这 256 个 FP32 二维 LoRA 矩阵的 Muon，使用 [PyTorch 2.10 的 Muon 更新规则和形状缩放](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/optim/_muon.py)。原始 DiT、VAE 和 Qwen3-VL 均冻结。每个 LoRA 因子分别保存自己的动量、计算范数和正交化。按形状批处理。对高窄矩阵的首轮 Gram 乘积保留逐矩阵运算，以匹配 4090 上 BF16 的舍入路径。

- 使用 0.95 动量和 Nesterov，5 轮 BF16 Newton–Schulz，系数为 3.4445、−4.775 和 2.0315。全局梯度裁剪阈值为 1。
- 基础学习率恒定 1e-4，解耦权重衰减为 1e-4。Muon 采用 `match_rms_adamw`。8 × 4096 与 4096 × 8 两种形状，正交化方向的乘数均为 `1e-4 × 0.2 × √4096 = 0.00128`。这不保证与 AdamW 的实际参数位移相同。本次没有搜索最优学习率。
- 全图目标是目标图 latent 的速度均方误差。LFP 目标是前景、背景分别归一化后的均方误差各占 50%。两者数值尺度不同。

## 复现

从 Qwen 仓库根目录运行。`PY` 指向 Qwen 训练环境，`A` 指向原始 ZJU pilot，`B` 指向已经完成的 AdamW 8k 目录。`C` 为新的独立输出目录。路径使用绝对路径。两张卡可用时可并行运行全图和 LFP 两条命令。

```bash
export C="$PWD/outputs/zju-muon-new"
mkdir "$C"
ln -s "$B/inputs" "$C/inputs"
ln -s "$B/features.safetensors" "$C/features.safetensors"
cp configs/zju_muon_8k.json "$C/protocol.json"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
CUDA_VISIBLE_DEVICES=0 "$PY" -u scripts/train_zju_lfp.py --root "$C" --name lfp --objective lfp --optimizer muon --steps 8000 &
lfp_pid=$!
CUDA_VISIBLE_DEVICES=1 "$PY" -u scripts/train_zju_lfp.py --root "$C" --name global --objective global --optimizer muon --steps 8000 &
global_pid=$!
wait "$lfp_pid" && wait "$global_pid"
```

原训练命令默认仍为 AdamW。需要恢复时在匹配的 Muon 命令末尾追加 `--resume`，恢复完整精度的 LoRA、动量、随机状态和已更新步数。每个目录下的 `state.pt` 用于恢复，`pytorch_lora_weights.safetensors` 用于推理。缓存和图像布局与上一轮保持一致。

```bash
CUDA_VISIBLE_DEVICES="" "$PY" scripts/verify_lfp_training.py --pilot "$A" --root "$C"
CUDA_VISIBLE_DEVICES="" "$PY" scripts/compare_zju_muon.py --adamw "$B" --muon "$C"
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/compare_zju_muon.py --adamw "$B" --muon "$C" --replay lfp
CUDA_VISIBLE_DEVICES=1 "$PY" scripts/compare_zju_muon.py --adamw "$B" --muon "$C" --replay global
PYTHONPATH=scripts "$PY" -m unittest discover -s tests -v
```

`paired-8000.csv` 保存各检查点的配对结果。每个检查点使用 12 张未增强的验证图，每图 4 个固定的调度器下标和噪声。`relative_pct` 为 100 × (Muon − AdamW) / AdamW，负值表示 Muon 误差更小。`wins` 按图计数，先对一张图的全部噪声条件求平均。使用 `--through 2000` 可对比到 2k。

`--replay` 加载 2k 和 8k 保存的 FP32 参数，用官方 DiT 前向核对原 48 项结果，再用相同 12 张图、4 个噪声水平、每水平 4 次新的噪声计算 192 项结果。同时在 24 张未增强训练图上复算 96 项，观察泛化差距。逐图明细和汇总保存在 `replay-*.csv`。新噪声只检验结论对噪声抽样的敏感性，共用同一批图与缓存的 VAE 采样。每个配置的生成器训练种子只有一个。不能由验证损失直接推断定位 AP-P 或生成质量。
