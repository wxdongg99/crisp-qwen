# 可靠参照与缺陷残差实验

本目录记录可选研究路径。默认的按产品共享 EMA 50N 掩膜模型、按缺陷独立的图像编辑器和旧实验回放规则保持原样。三条路径的输入条件不同，比较时须单独列出。

| 路径 | 推理输入 | 有无掩膜 | 应报告什么 |
|---|---|---|---|
| 直接文生图 | 正向文本和随机种子 | 无 | 真实留出图分类、与训练图的距离、纹理结构 |
| 全生成级联 | 产品文本、形状文本和种子 | 文本生成的空间意图 | 同上，并检验真实图定位 |
| 正常照片条件编辑 | 另外给出一张真实正常图 | 同上 | 标注对齐、相对底图的变化、真实图分类与定位 |

[Motion2Motion](https://doi.org/10.1016/j.patcog.2026.113607) 研究视频姿态估计。这里借鉴对可疑观测的判断、邻域替代和多阶误差约束。工业图像上的空间差分没有人体运动的物理单位，扩散轨迹各步的误差也不能视为独立。反事实条件图已有 [ObjectDrop](https://arxiv.org/abs/2403.18818) 和 [OmniPaint](https://arxiv.org/abs/2503.08677) 等先例。

## 用三份适配器复核完整级联

[生成入口](../research/m2m/generate.py)只读取本地基座模型、所选适配器和文本配置。配置中的三个角色分别生成正常表面、生成二值形状和写入缺陷。默认按阶段卸载模型。选择下列命令中的 `--periodic adaptive` 时，仅对**空白底图**运行周期恢复。无充分的周期证据时直接保留候选。

```bash
source configs/paths.env
export PYTHONPATH=src:.
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" -m research.m2m.generate \
  --profile "$PROFILE" --out "$RUN/fresh" --background-seed 93601000 \
  --mask-seed 710001 --edit-seed 842069 --attempts 4 --periodic adaptive
```

本地配置是一个 JSON 对象。`schema` 为 `m2m-text-v1`，`background`、`shape`、`edit` 各含 `file`、`sha256` 和 `text`。文件名相对于该 JSON 所在目录解析。三个角色的 safetensors 权重必须不同，载入前逐份核验。需要的三个文本分别为正常产品描述、纯黑白形状描述、移除洋红标记并保留外部的编辑指令。额外的产品和缺陷字段原样记入回执。

这个研究入口默认按半强度阈值接受前景，`--threshold 0.9` 用于旧阈值消融。`--cfg` 只控制编辑器，掩膜和正常底图均为 CFG 1。默认只测试一个掩膜噪声，示例明确允许最多四个连续种子，按顺序取首个有效掩膜。如全部失败，完整保留失败记录并停止。输出目录含 `background.png`、所有 `shape-*.png`、`mask.png`、`guide.png`、`image.png` 和 `record.json`。有周期处理的结果在 `restored/` 中。此流程不自动进行解码后补偿。

## 在一张图上复核

从仓库根目录运行。预先设置 `RUN` 为新的输出根目录，`RGB_ADAPTER` 为 256 像素直接文生图 LoRA 的 safetensors 文件。用匹配的训练提示词和种子可复核单张效果。小批量和不同显卡可能带来数值差异。

```bash
source configs/paths.env
export PYTHONPATH=src:.
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" -m research.m2m text \
  --weights "$RGB_ADAPTER" --prompt "$PROMPT" --seed 31416000 --out "$RUN/text"
```

如果生成的是**尚未加入缺陷的正常底图**，可以检查周期结构恢复。输出的 `record.json` 记录两个主频方向、相位误差和是否启用修复。缺乏双向周期证据时直接保留输入像素。真实弯折、断裂和异物也可能被当作不规则位置，请在写入缺陷前使用。

```bash
"$CRISP_PYTHON" -m research.m2m normal --image "$RUN/text/image.png" --out "$RUN/blank"
```

对配有正常底图的编辑结果，可单独测量 VAE 重建误差补偿。`BASE` 与生成时的底图须为同一文件，`IMAGE` 为原始编辑输出，`MASK` 为对应二值掩膜，三者均为 256×256。每个子命令创建新目录并拒绝覆盖。可复用同一底图的重建结果。

```bash
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" -m research.m2m reference \
  --base "$BASE" --out "$RUN/ref"
"$CRISP_PYTHON" -m research.m2m compensate \
  --base "$BASE" --reference "$RUN/ref" --image "$IMAGE" --mask "$MASK" \
  --policy unit --out "$RUN/compensated"
```

`unit` 扣除底图的 VAE 自重建误差，`scalar` 拟合单一系数，`multiscale` 在掩膜外 16 像素以远拟合三组系数。所有版本均在外侧 6 像素过渡，输出 PNG 内的原掩膜像素保持不变。若后续做 JPEG 转码，需要另查压缩边界。此步骤属于解码后处理，评价时保留原始输出。

## 训练与采样接口

- [paired.py](../research/m2m/paired.py) 接受形状为 `[B,256,64]` 的缺陷潜变量、配准的正常参照与同一噪声，另传 `[B]` 的噪声系数。两次前向各自只读本分支文本和带噪潜变量。真实缺陷图始终是正分支目标。
- [references.py](../research/m2m/references.py) 接受四张已配准的盲修复图。先用正常训练图校准，再冻结每个产品的三个阈值。对掩膜内的输入先做遮挡再滤波，避免滤波把核心异常带到掩膜之外。每次增强对真实图、参照和标注应用同一几何变换。
- [lattice.py](../research/m2m/lattice.py) 在双向周期证据充足的空白底图上，融合相反方向的邻居与远处同相位观测。`local`、`value`、`first`、`adaptive` 分别用于局部恢复以及逐步加入空间一阶、二阶能量的消融。后面三个版本保持同一可靠性判断，只改变能量拟合项。
- [anchor.py](../research/m2m/anchor.py) 按实际噪声系数对相邻三次干净图估计插值。每批初始化独立状态，依次输入更新前的潜变量、速度和原始 Euler 候选。不要跨样本批复用历史。此项用于研究时间一致性，未接入默认采样器。
- [texture.py](../research/m2m/texture.py) 实现上述 VAE 误差补偿。

同噪声配对在最优监督目标下满足 `v_normal - v_defect = z_defect - z_normal`。用预测误差的差值直接监督这项位移。无额外推理分支，也无需把两份完整速度相加。以下是单次训练更新所用的损失组合，`predict` 表示固定主干和可训练 LoRA 的文本条件前向。

```python
from research.m2m.paired import footprint, paired_inputs, residual_loss, velocity_losses

a, b = paired_inputs(defect, normal, noise, sigma)
v_a = predict(a, defect_text, time)
v_b = predict(b, normal_text, time)
flow, displacement_error = velocity_losses(v_a, v_b, defect, normal, noise)
weight = footprint(binary_mask, side=16, border=0.25)
loss = flow + 0.25 * residual_loss(displacement_error, weight, order=2)
```

按每次更新四个样本计，单独文生图看到四张缺陷图，配对流程看到两组正负对。比较多阶损失时，主要对照是同样的两组正负对只保留 `flow`，以及同样的权重下设 `order=0`。错位对照将权重在两个空间方向各平移八格。三种干预均不改变网络参数量。

## 复现边界

命令行复核单张样本和独立组件。多机批量训练的批次、增强顺序、初始噪声和权重必须与各自的运行快照一同保留。单张重放不能替代原始批量运行回执。训练样本、个人论文、检查点、原图、批量结果与机器配置不随代码发布。
