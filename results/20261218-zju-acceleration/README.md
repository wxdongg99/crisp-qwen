# ZJU 独立 LoRA 的数据增强和缓存加速

> 这是实验当时的记录。原命令与依赖保存在 [historical-20261222](../../historical/README.md)。复算时先切换到该版本。

2026-12-18 在单张 RTX 4090 24 GB 上对照 [dd6bfac](https://github.com/wxdongg99/crisp-qwen/tree/dd6bfac)。**1,644 行的训练准备从 177.34 秒降至 104.40 秒，缩短 41.1%。** 缓存建好后的单步训练时间基本持平。已完成的训练沿用原缓存即可。

## 时间花在哪里

[每步增强计划](../../docs/ZJU_IMG2IMG_FLOW.md)按种子预排。每个启用增强的训练步独占一个候选，只有未增强的步复用原图。几何变换和冻结编码在优化器启动前全部完成。训练时仍然从主机读取特征，重新生成本步噪声。这样可以在 24 GB 显存中训练，无需同时驻留 Qwen3-VL、VAE、DiT 和整个缓存。

| 训练前的工作 | 旧版 | 新版 | 计时范围 |
|---|---:|---:|---|
| 变换、LFP 投影和视图落盘 | 22.93 s | 20.49 s | 完整 `zju_lfp.py` 进程 |
| VAE、Qwen3-VL 和特征落盘 | 154.41 s | 83.91 s | 完整 `cache_zju_lfp.py` 进程 |
| 合计 | 177.34 s | 104.40 s | 两个阶段的实测时间相加，含模型加载和写盘 |
| 编码进程峰值主机内存 | 9.47 GiB | 6.08 GiB | GNU time 的最大 RSS |

使用统一 ZJU PNG、PSP Lite 12k 的 LFP 配置和权重、完整 Texture-Fix VAE、长指令、种子 23。每类准备 400 步，候选概率 1。为保留源图洗牌周期，计划补齐到 1,608 个候选，再加 24 张训练原图和 12 张验证原图。两个阶段分别用 CRISP 环境的 PyTorch 2.4.1、Triton 3.0 和 Qwen 环境的 PyTorch 2.6、Triton 3.2。表中是一次配对实测。没有计入多轮训练、推理或分类。

单独用每类 4k 的真实清单重建 **16,044 行**（16,008 个候选加 36 张原图）。CPU 用时 42.717 秒，首次 CUDA 15.183 秒，热身后 13.247 秒，分别为 2.81 倍和 3.22 倍吞吐。该计时包含读图、变换计划、像素运算、传输与去重，排除 LFP、写盘和事后的逐行比对。GPU 路径的 PyTorch 峰值分配约 86 MiB。小样本可能受编译开销影响，420 行含 LFP 的独立进程实测 CPU 9.79 秒、CUDA 10.66 秒。

## 哪些操作在 GPU 上

1. [生成视图](../../scripts/zju_lfp.py)默认 `--augment-device auto`。crisp-v2 在可用的 CUDA 和 Triton 环境中以 64 张为一批运行[仿射核](../../src/crisp_qwen/generation/qwen/warp.py)。RGB 和掩膜覆盖率共用一次双线性采样，同步处理细小缺陷保留和亮度截断。坐标和插值使用双精度并关闭融合乘加，以匹配 Pillow 的整数取值。CPU 仍负责抽参数、求安全边界、准备薄缺陷的源像素、哈希去重和冲突重抽。图像超出边界时，用去掉缺陷后插值的布纹镜像扩边，扩展区掩膜为零。边界仍可能出现纹理接缝。
2. [冻结编码](../../scripts/cache_zju_lfp.py)默认 `--prompt-encoder auto`。[单图 CUDA Graph](../../src/crisp_qwen/generation/qwen/prompt_graph.py)复用固定布局和执行过程，每次写入当前提示词和当前引导图并重算图文特征。VAE 仍按原顺序每批四张。实测直接把 Qwen3-VL 改成一批八张时，32 张引导图的特征相对 L2 误差约 18.5%，因此保留单图语义。主机直接写入最终特征张量，分块检查非有限值。
3. [训练输入](../../src/crisp_qwen/generation/qwen/flow.py)将 condition、target、prompt 和 mask 直接复制进预分配的显存。时间步、噪声、优化器和验证样本保持原协议。梯度裁剪后一次读取损失和梯度范数，[训练器](../../scripts/train_zju_lfp.py)先拒绝非有限值，再更新参数。

## 对训练更新的影响

用 pattern16 旧版 50% 增强的 4k 缓存做同进程交替计时，重复旧、新、新、旧，每段前后同步 CUDA。准备输入测 8 段，每段 500 次。完整更新预热 32 步后测 20 段，每段 18 步，含前后向、梯度裁剪、读数和 AdamW，排除验证和写盘。

| 各段每步耗时的中位数 | 旧版 | 新版 |
|---|---:|---:|
| 输入复制、时间步和噪声 | 0.228 ms | 0.112 ms |
| 完整更新 | 160.42 ms | 159.80 ms |

完整更新差约 0.4%，可能落在计时波动内。单独启动两个 200 步进程，训练器含中途验证和存档的均值分别为 169.5 和 179.5 ms。新策略 80% 的 120 步对照则为 154.9 和 154.8 ms，峰值显存 18,286 和 18,285 MiB。不能据此推断整轮训练有稳定提速或明显节省显存。

## 正确性和复测

- 对照原有 16,044 行，逐行 RGB、二值掩膜和变换参数一致。1,644 行的 `views.json` 和 `views.npz` 也分别逐字节一致。合成用例包含全部 360 个整数角度、彩色图、三像素贴边缺陷、亮度截断和不足一批的尾部。
- 单卡 1,644 行和双卡 420 行分别对照原实现，五类缓存张量的形状、类型、数值及元数据一致。Safetensors 元数据键顺序可能改变文件 SHA。续训必须保留原缓存，不能绕过已有哈希检查。
- pattern16 独立 LoRA、AdamW、学习率 1e-4。分别用旧版和新版从头准备的候选，以 80% 概率训练前 120 步。训练记录、逐项验证指标、导出 LoRA、FP32 参数、优化器和 CPU/CUDA 随机状态一致。缓存 SHA 引起配置与状态文件摘要不同。另用旧 50% 缓存核对前 200 步，从旧版第 200 步用新版续到 220 步，逐步记录与原 4k 轨迹前缀一致。
- 每张源图的首个增强候选对照 Pillow，每种指令首次编码对照原始 Diffusers。若数值发生偏差则停止，避免写出混合缓存。没有 Triton 时自动走 CPU 几何路径，旧 `crisp` 和 `legacy` 保持原处理。图文编码器缺少所需接口时自动回退。要强制检查可用性，分别指定 `--augment-device cuda` 和 `--prompt-encoder graph`。要恢复参考实现，分别指定 `--augment-device cpu` 和 `--prompt-encoder eager`。CPU 开关仅影响几何增强，LFP 和模型编码仍需要 GPU。

在仓库根目录，令 `INPUTS` 指向已生成的 crisp-v2 视图目录，`DATA` 指向源数据清单所在目录。下面的基准只读已有数据，计时和核对范围见[基准代码](../../analysis/benchmark_augmentation.py)。完整建库的参数见[训练命令](../../docs/ZJU_IMG2IMG_FLOW.md)，每次复测使用新输出路径。

```bash
source configs/paths.env
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:. "$CRISP_PYTHON" analysis/benchmark_augmentation.py \
  --inputs "$INPUTS" --data "$DATA"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:. "$QWEN_PYTHON" -m unittest tests.test_zju_acceleration
```
