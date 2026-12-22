# ZJU 的两像素棋盘格与 VAE 重建

> 这是实验当时的记录。原命令与依赖保存在 [historical-20261222](../../historical/README.md)。复算时先切换到该版本。

2026-12-16 · 单帧 · 只推理，没有训练或替换生产模型

**当前 Qwen-Image-2.1 的 VAE 解码确实会引入稳定的两像素周期。** 在相同 DiT 输出上，仅切换解码器就能显著减弱这个分量。256 下值得把修复版作为可选解码对照。512 下感知距离变小，但小缺陷像素绝对误差没有稳定改善。尚无下游指标证明定位或分类会受益。

## 当前四类独立模型

用原来 32 组混合底图、LFP、全局 CFG 3、40 步和同一套按布种加载的 2k 参数重放。原版 PNG 与历史记录 32/32 逐字节相同。每次采样只跑一次 DiT，最终潜变量交给两个解码器。成品图没有真实异常目标，差值参照同一张正常底图。

|解码器|平均棋盘幅度|平均棋盘能量|掩膜内灰度变化|掩膜外灰度变化|
|---|---:|---:|---:|---:|
|原版|0.37406|0.15982|9.368|5.538|
|Texture-Fix|0.01111|0.000227|9.388|5.549|

32 张幅度全部下降，幅度均值减少 97.03%，平均能量减少 99.86%。按图配对 bootstrap 的幅度差 95% 区间为 [−0.412, −0.318] 灰阶。两种结果在背景偏移上的差异极小，修复棋盘格不会自动解决此前的背景漂移。旧的 LoRA 2k 和共享 DiT 8k 各 32 张渲染也都有同相位信号，平均幅度分别为 0.29743、0.31955。

## 真实缺陷图重建

4 个 pattern 各 18 张，共 72 张。对 256 版本逐张核实 RGB 和掩膜指纹。另遍历原生照片的同布种标注，按 512 掩膜最近邻缩小后的 SHA-256 唯一匹配，72/72 命中。缩略图像距离独立检索得到的原图 ID 和掩膜法完全一致。512 使用其原生图像和原生 GT。256 版本包含缩小和压缩的影响，两种尺寸的绝对 PSNR 不宜直接作分辨率优劣排序。

输入保持灰度内容，扩展为 RGB，Qwen 另加不透明 alpha。四款 VAE 均按原本的单帧方式编码，取后验众数，直接解码。BF16，batch 4，禁用 TF32，使用确定性算法。像素评价使用解码 RGB 裁到有效范围后的浮点值，灰度取通道均值。Wan 2.2 的 clip_output 配置项在当前 diffusers 中被忽略，统一按可显示像素计分。

|尺寸|VAE|棋盘幅度 ↓|棋盘能量 ↓|内 / 外 PSNR ↑|内 / 外空间 LPIPS ↓|小缺陷 MAE ↓|
|---|---|---:|---:|---:|---:|---:|
|256|Qwen 原版|0.30364|0.098092|46.17 / 48.20|0.01079 / 0.00899|1.135|
|256|Texture-Fix|0.00412|0.000030|46.60 / 48.75|0.01007 / 0.00824|1.093|
|256|Wan 2.1|0.00337|0.000015|44.51 / 46.22|0.02091 / 0.01720|1.328|
|256|Wan 2.2|0.04210|0.002270|45.20 / 47.46|0.01901 / 0.01530|1.301|
|512|Qwen 原版|0.41805|0.204455|36.55 / 38.03|0.04680 / 0.05550|2.925|
|512|Texture-Fix|0.02344|0.001328|36.56 / 38.16|0.03928 / 0.04171|2.980|
|512|Wan 2.1|0.02770|0.001577|34.71 / 36.13|0.07501 / 0.07914|3.354|
|512|Wan 2.2|0.05684|0.004726|35.09 / 36.62|0.05586 / 0.06279|3.227|

- 以每张灰度残差图 R 的像素坐标 x、y 计算 C = mean(R × (−1)^(x+y))。幅度取 |C|，能量取 C²，再按图平均。等价于按像素数归一的二维 FFT 双轴 Nyquist 频点，单位分别为灰阶和灰阶平方。独立统计横纵条纹频点，未把条纹能量算入棋盘能量。邻域参考为频点周围 9×9 中剔除中心的 80 个频点。另按非重叠 32×32 方块取棋盘系数的均方根。
- 两种尺寸的原版残差均 72/72 为正相位，频点能量相对于邻域均值的中位倍数为 3,064 和 1,729。原图自身平均幅度仅 0.00088、0.00236。Texture-Fix 在两个尺寸的全部样本上都降低了全图幅度和局部均方根。它仍有微弱周期残留。
- 原版棋盘分量占每张灰度残差均方的比例，平均为 10.87%、2.59%。切换修复版后分别为 0.005%、0.014%。平均能量下降 99.97%、99.35%，该比例只针对一个频点，不能解读为总重建误差下降同样多。FP32 对照原版幅度为 0.30134、0.42065，修复版为 0.00396、0.02275。
- 每张图分别按 GT 内外 RGB 均方误差求 PSNR，空间 LPIPS 使用 AlexNet v0.1 的全图距离图再按区域平均。特征感受野会覆盖邻近背景，极小瑕疵不能只看这个数。所有汇总按照片等权。小缺陷取 256 GT 面积最小的 15 张，20% 向上取整，范围 3–703 像素，两个分辨率沿用同一名单。
- 小缺陷内 MAE 在 256 下有 10/15 张降低，512 下有 7/15 张降低。修复版减原版的均值差 95% 区间分别为 [−0.102, +0.014] 和 [−0.062, +0.221]，都跨零。小缺陷空间 LPIPS 在 512 下有 14/15 张降低，平均从 0.03823 降至 0.02765。使用图片为配对单位重采样 10,000 次。此处是特定数据集的探索性统计。
- [分辨率、布种、留出组及精度汇总](ZJU_VAE_METRICS.csv) 和 [配对差值及区间](ZJU_VAE_PAIRED.csv) 提供完整数字。72 张含训练、验证和留出样本，P0 只诊断冻结 VAE。

## 兼容性边界

[作者模型卡](https://huggingface.co/madebyollin/texture-fix-vae-for-qwen-image-2.1) 将训练损失问题表述为作者推测，并说明 10 月更新含权重重缩放。模型卡标注 Qwen Research 许可。[ComfyUI Wiki](https://comfyui-wiki.com/en/news/2026-09-24-texture-fix-vae-qwen-image-2-1) 正文提到织物，展示的两处放大图来自野花草地风景。

这次加载的是作者的 Diffusers 版本。两份 config.json 哈希相同。对 encoder 和 quant_conv 的 104 个张量逐个核验，52 个原样，8 个乘 1/2，6 个乘 1/4，38 个乘 1/8。没有对输出潜变量手工补偿。72 张 × 两种分辨率 × BF16、FP32 中，后验均值、对数方差的最大绝对差均为零。原版编码送入修复解码器与修复版整套重建的最大差也为零。初测未统一张量布局时交叉解码出现差异，正式复测固定为连续张量并启用确定性计算。不能从这里推广到透明输入、视频、多帧或其他权重版本。

## 复现

在仓库根目录载入 [路径模板](../../configs/paths.env.example) 的本机副本。额外将 VAE_ROOT 指向三款独立 VAE 的共同父目录，每个子目录以仓库短名称命名，包含 config.json 和 diffusion_pytorch_model.safetensors。Wan 只需各仓库的 vae 子目录内容。准确版本和 SHA-256 见 [weights.json](../../analysis/vae/weights.json)。Qwen 原版权重 SHA-256 为 `a07a1b7c4ee2966a1b3bdc37de9b4f983d56937e46619f709a80b6e490675417`。指标环境需 lpips、torchvision、AlexNet 权重、Matplotlib 和中文字体。

```bash
source configs/paths.env
export PYTHONPATH=src:. CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0
RESULT="$OUTPUT_ROOT/vae-new"
"$QWEN_PYTHON" -m analysis.vae.reconstruct --root "$RESULT" --weights "$VAE_ROOT" \
  --pilot "$PILOT_RUN/data" --raw "$ZJU_RAW" prepare qwen fix wan21 wan22
"$QWEN_PYTHON" -m analysis.vae.reconstruct --root "$RESULT" --weights "$VAE_ROOT" --precision fp32 qwen fix
"$CRISP_PYTHON" -m analysis.vae.metrics --root "$RESULT" --mixed "$MIXED_RUN" \
  --shared "$TAIL_RUN" --patterns "$PATTERN_RUN"
"$CRISP_PYTHON" -m analysis.vae.metrics --root "$RESULT" --models qwen-fp32 fix-fp32 --tag fp32
"$QWEN_PYTHON" -m analysis.vae.replay --root "$RESULT" --patterns "$PATTERN_RUN" \
  --mixed "$MIXED_RUN" --fix "$VAE_ROOT/texture-fix-vae-for-qwen-image-2.1"
"$QWEN_PYTHON" -m analysis.vae.report --root "$RESULT" --gallery
"$CRISP_PYTHON" -m analysis.vae.plot --root "$RESULT"
```

重放生成图需要原先 32 组预览的记录和权重。单独进行 72 张的 P0 测试时，第一次运行 metrics 只传 `--root`，跳过 replay。保留 GALLERY.html 旁边的 images 目录才能在离线页面逐像素查看残差。
