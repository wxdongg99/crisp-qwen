# Qwen-Image-2.1 在 ZJU 上怎样训练 Img2Img

**默认按目标布种独立训练四份 LoRA。** 四份模型使用同一个冻结的 Qwen-Image-2.1 基座，分别学习 pattern16、17、18、19 的编辑任务。每次给模型一张带洋红色遮挡的图、一句编辑指令和带噪的目标图潜变量，让它预测目标图在当前噪声水平下的速度。训练目标是潜空间流匹配（Flow Matching）。

如果只想了解切片，直接看[为什么取最后 256 个 token](#为什么取最后-256-个-token)。如果要复现以前的短提示词、最后两个 DiT 块和 LFP 投影，见[原来的两块微调实验](#原来的两块微调实验)。下面的张量形状对应仓库使用的 256 × 256 分辨率。

## 一张图怎样变成训练样本

以 `pattern18_003` 为例。目标是一张真实缺陷图，GT 掩膜指出瑕疵区域。对图和掩膜做同一次几何变换，再用不透明洋红色覆盖图中掩膜为真的像素。这样，模型可以参考周围的布纹和缺陷轮廓，条件图里看不到原缺陷的颜色与细节。

```text
真实缺陷图 + GT 掩膜
    │
    ├─ 同步增强后的完整图 ── 冻结的 Texture-Fix VAE 编码 ── x（干净目标）
    │                                                      └─ 加噪得到 zσ
    ├─ 增强后再遮挡的引导图 ── 同一 VAE 编码 ─────────────── c（条件图）
    │                  └─ 配上含 pattern18 的指令 ── 冻结的 Qwen3-VL ── 图文特征
    └─ 增强后的二值掩膜 ── 面积池化或 LFP/TBF 投影 ── m（16 × 16 覆盖率）

       c、zσ、图文特征、时间步 ── DiT + pattern18 LoRA ── 目标图速度预测
                                                   └─ 与 ε − x 比较，更新本类 LoRA
```

[数据划分](../src/crisp_qwen/data/zju/protocol.py)对每个布种单独按编号执行。[布种配置](../src/crisp_qwen/data/zju/cohort_ids.py)中的 `prompt_for` 构造含目标布种名的长编辑指令，`mark` 把掩膜内 RGB 写为 `(255, 0, 255)`。默认长指令要求按给定形状填入织造缺陷、去掉洋红并保持周边布纹、光照与构图。

| 编号 | 每类 | 四类合计 | 用途 |
|---|---:|---:|---|
| 001–006 | 6 | 24 | 训练生成器 |
| 007–009 | 3 | 12 | 监测生成器损失，不更新参数 |
| 010–018 | 9 | 36 | 生成器留出集，不进入训练缓存 |

### 每次增强怎样保持多样性

新清单默认使用 `--augmentation crisp-v2`。每步以指定概率做一次独立变换，未触发的步使用原图。默认概率仍为 0.5。训练 batch 为 1。验证始终使用原图。

1. [配对变换](../src/crisp_qwen/generation/qwen/augment.py)独立决定上下、左右翻转，从 0–359° 的整数中均匀抽取角度。先投影全部缺陷像素中心和像素边界，再限制缩放、平移。横纵使用同一缩放倍数。优先放大 1–1.20 倍，跨边界的长缺陷可缩小到完整放入 256 画布的程度，四边至少留 1 像素。
2. 图像和掩膜使用同一个仿射逆变换，双线性重采样一次。对于超出原图的采样位置，先用可见背景插值填补缺陷再镜像扩边，避免灰色三角区域和镜像复制的无标注缺陷。扩边纹理来自插值，仍可能有接缝。掩膜外的原图像素保留原样参与重采样。
3. 将重采样覆盖率按 0.5 二值化。若原缺陷像素中心投影到的目标像素覆盖率不足，则同步保留该处原缺陷颜色与标签。然后对图像三个通道统一加减 1–6 个灰度级并截断至 0–255，最后才绘制洋红引导。每个原 GT 像素中心必须落在有效画布和输出掩膜内。多个中心可落在同一像素。这个几何保证无法证明每个微小缺陷经过 VAE 后依然肉眼可见。
4. 转回 8 位 RGB 后检查像素哈希。出现重复、空掩膜或全图掩膜会重抽，最多尝试 32 次。每个增强步有专属缓存行，只有未增强的步复用原图。若增强行的 LFP 投影完全错过缺陷才用最大池化回退并记录。换种子或增加预算时需在新目录准备新清单。

**先按步准备，训练时按行读取。** 每步的变换由种子和访问序号预先确定。建库时默认尝试用 GPU 同步变换图像与掩膜，用单图 CUDA Graph 编码每张引导图。优化器更新时，训练器将对应的四个特征切片直接写入 GPU 缓冲区，再生成本步噪声。实现、计时和回退开关见 [GPU 加速与一致性核验](../results/20261218-zju-acceleration/README.md)。

#### 两个概率怎样做严格配对

用 `zju_lfp.py --augmentation crisp-v2 --augment-probability 1 --steps-per-pattern 4000` 生成所有候选，再编码一次。让两个独立训练目录只读引用同一份 `inputs` 和 `features.safetensors`。训练入口的 `--augment-probability` 可降低候选使用概率。示例假定 `RUN/master` 已包含这些文件。

```bash
for probability in 0.8 1.0
do
  arm="$RUN/probability-$probability"
  mkdir "$arm" || exit 1
  ln -s ../master/inputs ../master/features.safetensors "$arm/"
  CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/train_zju_lfp.py \
    --root "$arm" --steps 4000 --augment-probability "$probability"
done
```

两个概率组共享原图顺序、流匹配时间步、噪声种子和每步的候选。低概率组在部分步切换到原图，双方都增强时使用同一张图、同一个 VAE 后验采样和图文条件。一个模型内不会跨步复用增强行。实际概率写入训练配置，续训和核验沿用它。若只需一个概率，准备时直接传该值，可少存未使用的候选。

运行训练审计后可用 `PYTHONPATH=src:. "$QWEN_PYTHON" analysis/augmentation.py --near "$RUN/probability-0.8" "$RUN/probability-1.0"` 计算实际访问的重复率、整图相关系数和最接近原图的样本。参见[每类 4k 分类与增强实测](../results/20261218-zju-full-rotation/README.md)。

#### 历史策略

`--augmentation crisp` 对应 new_crisp 的[训练开关](https://github.com/wxdongg99/crisp/blob/0ae8fc3a072db09d4ddab4dca36e0b1c4416ba23/ldm/models/diffusion/ddpm.py#L923-L935)和[配对变换](https://github.com/wxdongg99/crisp/blob/0ae8fc3a072db09d4ddab4dca36e0b1c4416ba23/utils.py#L16-L72)，使用 0–20° 旋转及随机矩形裁剪，不扰动亮度。旧画布可能裁掉部分边缘缺陷。未显式记录概率的 `crisp` 清单按 0.5 重放。此策略和 `legacy` 的旧记录保留原有语义。

训练日志的 `view` 是缓存行号。查 `inputs/views.json` 的 `rows[行号].view`，0 表示原图，正数表示该增强图专属的 `source_step`。核验程序从原始 PNG 重做几何变换并对照每次更新。`--views 24` 在新模式中只控制兼容旧顺序的洗牌周期。[历史对照](../results/20261218-zju-pattern-lora/README.md)用 `--augmentation legacy` 循环每图 24 个固定版本，未标记策略的旧清单仍按此读取。

**训练和批量生成的条件图来源不同。** 训练时用真实异常图遮挡后作为条件，未遮挡版本提供配对真值。推理时才在正常底图上画生成掩膜，目标图从噪声开始，不需要真实缺陷图。

## 冻结特征与每步变化的量

[特征缓存](../scripts/cache_zju_lfp.py)在无梯度模式下执行。完整 [Texture-Fix VAE](MODEL.md) 负责图像编码和最终解码，Qwen3-VL 同时读取编辑指令和遮挡图。两者的参数都不更新。标准化使用 VAE 自己的 `latents_mean` 和 `latents_std`。

| 缓存键 | 独立 LoRA 长指令的实测形状 | 含义 |
|---|---|---|
| `target` | `[N, 256, 64]` | 完整图的 VAE 后验采样值，建缓存时采一次 |
| `condition` | `[N, 256, 64]` | 遮挡图的 VAE 后验众数，不加流匹配噪声 |
| `prompt` | `[N, 125, 4096]` | 图文上下文，含条件图占位。换图后即使文字相同也需重新计算 |
| `img_mask` | `[1, 189]` | 每个位置是图像槽还是非图像位置，同一缓存共用布局 |
| `mask` | `[N, 256]` | 每个目标位置的缺陷覆盖率，范围 0–1 |

这里 N 为清单总行数，旧固定增强实验为 588。提示长度会随指令和模板变化。新 PNG 实验需要重新构建配对、视图和特征，旧 JPEG 缓存不能代表新 PNG 输入。切换 VAE 也要重建特征。

可选的 `--clean-reference 旧训练目录` 仅用于配对消融。完整核对已审计的特征文件、模型标识、VAE、清单、图像和掩膜后，按编号、划分、指令对齐原图及验证图的 VAE 目标和条件。这样可以消除后验采样顺序和尾批大小对干净样本的影响。该选项不复制增强行。独立新实验可以省略。

[训练调度](../src/crisp_qwen/generation/qwen/batches.py)先生成统一的原图、视图和时间步序列，再按目标类别筛选，保留原序列中的位置。每份 LoRA 独立初始化参数和优化器。默认种子相同，历史运行的四份初始参数哈希相同，后续更新互不传递。训练日志中的 `source_step` 从 1 开始，流匹配噪声的种子是 `10_000_000 × seed + source_step − 1`。

## 一步流匹配在预测什么

在 [FlowInputs 和 FlowStep.compute](../src/crisp_qwen/generation/qwen/flow.py) 中，一次取一个目标潜变量 $x$、条件潜变量 $c$、图文特征和覆盖率。训练从调度器的 1,000 个索引中抽取一个索引，取出对应的时间步 $t$ 与噪声系数 $\sigma$，再采样与 $x$ 同形状的高斯噪声 $\varepsilon$。送入时间嵌入的量是调度器时间步除以 1,000，插值系数取自调度器的 `sigmas`。再次取到未增强的同一原图时，干净目标与条件不变，每步按调度序列重新取时间步并生成噪声。

$$
z_\sigma=(1-\sigma)x+\sigma\varepsilon,
\qquad
v^*=\frac{\partial z_\sigma}{\partial\sigma}=\varepsilon-x.
$$

这里的“速度”指潜变量沿这条插值路径对 $\sigma$ 的变化率。$\sigma=0$ 时是干净目标，$\sigma=1$ 时是纯噪声。生成时调度器从高噪声往低噪声走，因此使用同一方向定义的速度配合负的步长。训练每次只监督抽到的一个时刻，不需要执行整个生成循环。

下面省略了精度转换和条件参数。代码中的 `noise - x` 只针对完整目标图，和 `condition` 没有做减法。

```python
noisy = (1 - sigma) * x + sigma * noise
images = torch.cat([condition, noisy], dim=1)
v = transformer(images, prompt, t, ...)  # 示意，包含联合序列的输出
target_v = v[:, -TARGET_TOKENS:, :]
sq = (target_v.float() - (noise - x).float()).square()
loss = sq.mean()  # 默认 global，batch 1
```

## 为什么取最后 256 个 token

**目标网格决定切片长度，拼接顺序决定切片位置，速度标签决定监督范围。**

1. **数量。** 当前 VAE 的空间下采样倍数为 16。每张 256 × 256 图编码为 `[B, 64, 1, 16, 16]`，经 [pack_latents](../src/crisp_qwen/generation/qwen/compat.py) 展平为 `[B, 256, 64]`。每个位置含 64 个潜变量通道。代码从 `GRID × GRID` 得到 `TARGET_TOKENS`。256 个位置涵盖整张目标图，包括前景和背景。
2. **位置。** DiT 图像输入先拼条件图，再拼带噪目标图，得到 `[B, 512, 64]`。图文模板里的每个图像槽展开为 4 个潜变量位置。条件图占用原有的 64 个槽，另在序列末尾追加 64 个目标图槽。文本与条件图组成前缀，末尾连续的 256 个位置才与目标图一一对应。
3. **监督。** 只有 $x$ 被插值成 $z_\sigma$，所以只定义了 256 个目标位置的速度标签。直接拿整个联合输出去减 `noise - x` 会维度不符。给前缀补零并计入 MSE 则额外要求模型把前缀输出压向零，还会改变目标项权重。

以实测长指令缓存为例，125 个图文位置已经包含 64 个条件图槽，再追加 64 个目标图槽。`img_mask` 在展开前有 189 个位置，展开后有 573 个位置。区间用 Python 的左闭右开写法。

```text
                文本等    条件图     文本等      目标图
展开前            8        64        53          64
展开后            8       256        53         256
联合序列        [0:8]   [8:264]   [264:317]   [317:573]
                                                └─ v[:, -256:, :]
```

例如对 `pattern18_003`，目标网格左上角的位置对应联合序列中的第 317 号位置（从 0 开始），右下角对应第 572 号位置。即使只看图像输入，前 256 个是条件，后 256 个才是目标。历史短指令缓存的排列为 `8 + 256 + 12 + 256 = 532`，目标起点改成 276，仍可用同一段尾部切片。

**前缀仍参与学习。** 当前模型启用 `causal_condition`。前缀使用零时间步调制，不读取未来的目标图。目标位置读取前缀，也能读取目标图内的其他位置。目标误差可通过注意力反传到参与条件计算的 LoRA 参数。冻结的 VAE 和 Qwen3-VL 保持不动。带 KV 缓存推理时首步建立前缀缓存，后续可以只处理目标位置。

[两层 CPU 模型测试](../tests/test_qwen_contracts.py)验证了这一区别。让前缀预测故意出错、目标预测完全正确，全图损失仍为 0。若只把最后一个位置的 64 个通道都增加 1，损失为 $1/256$。真实两层模型的目标损失对条件潜变量有非零梯度。

改变分辨率或在目标图后追加文本时，应先核对 `build_token_metadata` 返回的目标位置。当前 [FlowStep](../src/crisp_qwen/generation/qwen/flow.py) 在创建 CUDA Graph 前检查目标图是否确实占据最后一段。不能把这个切片直接套到任意多图布局上。

## 参数更新与三种容易混淆的掩膜

默认 LoRA 使用 [LoRA 适配器](../src/crisp_qwen/generation/adapters/registry.py) 和 [configure_lora](../src/crisp_qwen/generation/qwen/flow.py)。32 个 DiT 块的注意力 `to_q`、`to_k`、`to_v`、`to_out.0` 各增加一对低秩矩阵。基座权重冻结，rank 8、alpha 8、dropout 0。每类有 256 个可训练张量，合计 8,388,608 个参数。这里的 256 个张量与目标图的 256 个位置只是数值巧合。

使用 BF16 基座和自动混合精度，LoRA 训练参数为 FP32。默认 AdamW、学习率 1e-4、权重衰减 1e-4、梯度范数上限 1、batch 1、种子 23。每步清梯度、计算损失、反向、裁剪，再执行一次更新。

| 对象 | 作用 | 默认独立 LoRA 怎么用 |
|---|---|---|
| 像素 GT 或生成掩膜 | 确定图中要改的区域 | 构造不透明洋红引导图 |
| `img_mask` 与 `is_target` | 标出序列中的图像槽和目标位置 | 决定 token 排列、注意力和时间调制，不标识瑕疵 |
| 掩膜覆盖率 `mask` | 给每个目标位置提供前景权重 | 全图损失下只计算前景、背景诊断值 |

[分阶段入口](QUICKSTART.md)默认用原始增强掩膜的面积池化作为诊断。该配置只支持全图 LoRA。用 `--projection lfp` 选择原始投影时，下面的流程保持不变。

[LFP 预处理](../scripts/zju_lfp.py)调用 CRISP 的冻结第一阶段 VAE 与 TBF，产生 32 × 32 二值支持区。原掩膜面积超过 20% 时使用双线性回退，再将 2 × 2 邻域平均成 16 × 16 覆盖率。这里的 CRISP VAE 只负责掩膜投影，图像潜变量由 Qwen 的 VAE 生成。

默认 `--objective global` 对所有目标位置和通道取平均。可选 `--objective lfp` 分别用 $m$ 和 $1-m$ 对各位置误差加权，各自除以权重和，再按 1:1 合并。某区域权重和为零时该项回退为全图均值。两种目标的速度标签与切片相同。

## 共享 LoRA 与布种专用的小 LoRA

[Q95 三组对照](../results/20261220-zju-routed/README.md)包含同一批底图和掩膜上的三种子分类、定位及关闭和错配小分支的实验。

`--name routed --tune lora_routed` 训练一份共享权重和四份专用权重。默认共享 rank 8，每个布种 rank 2。用 `--private-rank N` 选择一个大于零且低于共享 rank 的整数。每个分支的 alpha 取自身 rank，dropout 为零。

每个 DiT 注意力的 Q、K、V 和输出投影同时计算两项增量。若当前训练样本的目标布种为 $c$，则

$$
y = W_0 x + B_s A_s x + B_c A_c x.
$$

- 共享权重的初始化和普通共享 LoRA 一致。所有小分支由同一组随机 A 和全零 B 分别复制，各自持有独立参数和优化器状态。每次 AdamW 更新共享权重及当前布种的小分支。其他布种梯度为 `None`，不会推进动量、衰减权重或增加更新计数。
- [训练实现](../src/crisp_qwen/generation/adapters/private.py)在图捕获期间只放置一个活动小分支。每步将目标布种的参数复制到这个固定位置，反向后将梯度交还该布种的参数，再做联合梯度裁剪。连续两步来自同一布种也重新读取更新后的权重。每个样本的参数更新次序与验证用标签都来自固定清单。
- [推理入口](../scripts/zju_cfg.py)按目标布种分批，激活共享权重和目标布种的权重。即使使用另一布种的正常底图，也由生成任务的目标布种决定分支。提示词、CFG、冻结的完整 VAE 和图文编码器均沿用共享模型设置。
- 快照顶层是共享 LoRA。`pattern16` 至 `pattern19` 子目录各含一份标准 PEFT 格式的小 LoRA，五个文件均名为 `pytorch_lora_weights.safetensors`。部署时保留父级 `config.json`、本步 `validation.json` 和完整五份导出。传入单个 `--checkpoint` 即可，`--pattern-root` 用于完全独立训练的四份模型。恢复训练还需要原始的 `state.pt`、历史记录和输入缓存。

在仓库根目录配置两个环境，以及 `BANK`、`OUT`、`EDIT_DATA`。其中 BANK 为已核对的完整输入与特征目录，OUT 是全新的输出目录，EDIT_DATA 是配对生成库。下面使用与共享模型相同的 8,000 次总更新。

```bash
source configs/paths.env
mkdir -p "$OUT/train"
ln -s "$(realpath "$BANK/inputs")" "$(realpath "$BANK/features.safetensors")" "$OUT/train/"
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$QWEN_PYTHON" scripts/train_zju_lfp.py --root "$OUT/train" --name routed \
  --tune lora_routed --private-rank 2 --steps 8000 --lr 1e-4 --optimizer adamw \
  --objective global --seed 23 --vae texture-fix
CUDA_VISIBLE_DEVICES="" "$QWEN_PYTHON" scripts/verify_lfp_training.py \
  --root "$OUT/train" --pilot "$PILOT_RUN" --runs routed --through 8000
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/zju_cfg.py --checkpoint "$OUT/train/routed/step-08000" \
  --data "$EDIT_DATA" --dest "$OUT/render" --full --scales 3 --steps 40 --batch 4 --vae texture-fix
```

恢复时复用原命令并追加 `--resume`。可通过 [private_validation.py](../analysis/private_validation.py) 让五份权重同时驻留，用标准 PEFT 切换逐项重算验证结果，再关闭专用分支或循环错配布种。该对照中的共享权重来自同一份联合训练快照，与普通共享 8k 的单独训练权重不同。

## 共享 LoRA 加每布种一个可训练 token

[Q95 联合训练结果](../results/20261218-zju-shared-token/README.md)给出 2,000 张生成图的三种子评测、验证轨迹以及换回原词和换错布种向量的对照。

`--tune lora_tokens --name joint` 在四类共享的注意力 LoRA 上联合做文本反推。用于隔离条件的作用，原编辑指令和数字保持不变。以 `pattern18` 为例，分词中的 `pattern` 位置在 Qwen3-VL 查表后、上下文化前换成 pattern18 对应的向量，后面的数字照常编码。不改词表、不追加序列位置。推理按**目标布种**选择向量，即使混用了其他布种的正常底图。负向 CFG 分支不替换。

- 四个向量均从原始 `pattern` 初始化，每个 4,096 维，合计 16,384 个 FP32 参数。共享 LoRA 为 8,388,608 个参数，合计 8,404,992。VAE、Qwen3-VL 原参数、DiT 基座全部冻结。
- 每步重用目标图和引导图的 VAE 特征与 LFP 覆盖率。[动态文本条件](../src/crisp_qwen/generation/adapters/joint.py)重建该行的图文输入，按本步向量实时计算 Qwen3-VL 特征。旧缓存中的文本特征用于验证初始值。图像槽和文本长度保持不变。
- 训练时第一张卡计算 DiT，第二张卡运行冻结的图文模型并回传输入向量梯度。可见设备只有一张时，两个模型需要同时驻留该卡。两张 24 GB 卡可用下方命令。CUDA Graph 复用静态输入地址，单独的暂存向量接收当前布种的值，其他布种的参数不被覆盖。
- 两种参数共同最小化全图速度 MSE。AdamW 使用统一学习率、权重衰减和梯度裁剪。每个向量是独立的参数，非当前布种梯度为 `None`，该步跳过其动量更新和权重衰减。优化器核验按访问次数分别检查四个计数器。验证过程对 007–009 同样执行实时编码。
- 每个快照的 `pytorch_lora_weights.safetensors` 和 `tokens.safetensors` 分别为 LoRA 和四个向量。`validation.json` 记录两份摘要，`state.pt` 保留 FP32 参数、优化器与随机状态。部署时保持目录结构和父目录 `config.json`，传 `--checkpoint`，单独传 `--tokens` 只会启用历史的纯文本反推。

在仓库根目录设置 `BANK`（已有 `inputs` 和 `features.safetensors` 的完整缓存）、`EDIT_DATA`（混合底图与生成掩膜目录）和新的 `OUT`。本实验使用[旧 Q95](../results/20261218-zju-equal-budget/README.md)对应的固定视图及 Texture-Fix 缓存。共享 8k 为总更新次数。对照时核对 `lora_initial`、`schedule_sha` 和所有视图的实际张量。

```bash
source configs/paths.env
mkdir -p "$OUT/train"
ln -s "$(realpath "$BANK/inputs")" "$(realpath "$BANK/features.safetensors")" "$OUT/train/"
CUDA_VISIBLE_DEVICES=0,1 "$QWEN_PYTHON" scripts/train_zju_lfp.py \
  --root "$OUT/train" --name joint --tune lora_tokens --objective global \
  --steps 8000 --lr 1e-4 --optimizer adamw --seed 23 --vae texture-fix
CUDA_VISIBLE_DEVICES="" "$QWEN_PYTHON" scripts/verify_lfp_training.py \
  --root "$OUT/train" --pilot "$PILOT_RUN" --runs joint --through 8000
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/zju_cfg.py \
  --checkpoint "$OUT/train/joint/step-08000" --data "$EDIT_DATA" --dest "$OUT/render" \
  --full --scales 3 --batch 4 --steps 40 --vae texture-fix
```

恢复时给训练命令加 `--resume`。在相同的硬件和模型环境下，可用 [joint_tokens.py](../analysis/joint_tokens.py) 对齐轨迹并生成离线曲线，用 [token_validation.py](../analysis/token_validation.py) 固定 LoRA，依次喂入正确、原词及循环错配的向量。错配保留原提示中的数字，用来检查向量本身的贡献。

```bash
export PYTHONPATH=src:.
CUDA_VISIBLE_DEVICES="" "$QWEN_PYTHON" analysis/joint_tokens.py \
  --shared "$LFP_RUN/global" --joint "$OUT/train/joint" --out "$OUT/curves" --plot
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 "$QWEN_PYTHON" analysis/token_validation.py \
  --folder "$OUT/train/joint/step-08000" --out "$OUT/checks"
```

## 原来的两块微调实验

此前的 8k 短指令实验和现在的独立 LoRA 都是 Img2Img 流匹配。下面区分两者，避免把旧实验超参数带入新默认值。

| 项目 | 现在的独立 LoRA | 历史 DiT tail 主实验 |
|---|---|---|
| 提示词 | 含目标布种名的长编辑指令 | `a photo of sks defect` |
| 可训练参数 | 仅注意力 LoRA，每类约 839 万 | 第 30、31 块的原参数及 4,096 个投影参数，合计 436,212,224 |
| LFP 显式空间注入 | 无 | 第 30 块入口将覆盖率经零初始化的无偏置线性层投影后加到目标位置 |
| 文本噪声 | 无 | 训练时只对用户正文的 6 个 token 加噪，标准差为各 token 的 RMS × 0.05 |
| 学习率与预算 | 1e-4，每类 2,000 步 | 5e-6，四类共享 8,000 步 |

短指令实验用 [cache_zju_short.py](https://github.com/wxdongg99/crisp-qwen/blob/historical-20261222/scripts/cache_zju_short.py) 重算图文特征，空间注入与文本扰动见 [zju_tail.py](../src/crisp_qwen/generation/adapters/tail.py)。它仍使用全图速度 MSE。验证时关闭文本噪声。历史的[共享 tail](../results/20261216-zju-dit/README.md)和[独立 tail](../results/20261216-zju-patterns/README.md)有单独的复现命令。

## 训练、恢复与推理

[四类顺序训练的实测](../results/20261218-zju-sequential-lora/README.md)包含逐类显存、首个快照前中断恢复和每类 120 步的权重对照。

推荐从[快速上手](QUICKSTART.md)启动。下面展示同一目录结构下的底层命令，供逐步调试。采用面积池化时不加载 CRISP 检查点。

```bash
set -e
source configs/paths.env
RUN="$OUTPUT_ROOT/zju-png-independent-lora"
mkdir -p "$RUN/train" "$RUN/pilot"
"$QWEN_PYTHON" scripts/zju_pairs.py --small "$ZJU_SMALL" --raw "$ZJU_RAW" --dest "$RUN/pilot/data"
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/zju_lfp.py \
  --projection area --augmentation crisp-v2 --steps-per-pattern 2000 --seed 23 \
  --data "$RUN/pilot/data" --out "$RUN/train/inputs"
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/cache_zju_lfp.py \
  --inputs "$RUN/train/inputs" --output "$RUN/train/features.safetensors"
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/train_zju_lfp.py --root "$RUN/train"
CUDA_VISIBLE_DEVICES="" "$QWEN_PYTHON" scripts/verify_lfp_training.py \
  --root "$RUN/train" --pilot "$RUN/pilot"
```

[训练入口](../scripts/train_zju_lfp.py)使用[训练计划](../configs/zju_lfp_8k.json)中的总预算。省略 `--name` 和 `--pattern` 时依次训练四类 LoRA，当前默认每类 2,000 步。显式 `--steps N` 指每个模型的步数。四类都跑 `--steps 8000` 会执行 32,000 次更新，须提前用 `--steps-per-pattern 8000` 准备增强。

- 单独跑一类用 `--pattern pattern18`。双卡可以把四类分成两组，每卡顺序执行两次单类命令，不要同时启动两个全量命令。
- 仅传 `--name global` 会按历史接口训练四类共享模型。复现两块微调用 `--tune tail` 并使用短指令缓存。旧的 [train_zju_lora.py](https://github.com/wxdongg99/crisp-qwen/blob/historical-20261222/scripts/train_zju_lora.py) 是上游训练器的先导实验封装，和本页的默认入口分开。
- 以相同参数重新执行训练命令并加 `--resume`。已有类别按 `latest` 恢复，尚未创建的类别从头开始。首次存档前中断，若目录为空、只有训练锁或只剩可核验的配置和基线记录，程序在锁内复查，按原种子重跑尚未存档的更新。已提交的其他布种按各自进度恢复。孤立的权重、损坏的指针、符号链接和未知文件会触发报错并原样保留。每类先验证未更新的基座，之后在 120、1,000、2,000 步验证并保存。每次用本类 3 张验证图 × 4 个固定时间步索引和噪声，共 12 次前向。
- [快照](../src/crisp_qwen/core/records.py)分目录保存。以 `train/pattern18/step-02000/` 为例，`pytorch_lora_weights.safetensors` 是 BF16 推理权重，`state.pt` 保存 FP32 训练参数、优化器与随机状态，`validation.json` 和 `train.jsonl` 记录指标与样本来源。

生成时默认采用[混合底图](../scripts/zju_maskbank.py)。按编号轮转同一批 16 张正常图，每类 500 个掩膜，共 2,000 组。下面显式选用全局 CFG 3 和 40 个推理步。

```bash
"$QWEN_PYTHON" scripts/zju_maskbank.py --masks "$ZJU_MASKS" --small "$ZJU_SMALL" \
  --raw "$ZJU_RAW" --out "$RUN/data" --base-mode mixed
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/zju_cfg.py \
  --pattern-root "$RUN/train" --pattern-step 2000 --data "$RUN/data" \
  --dest "$RUN/render/gpu0" --full --scales 3 --steps 40 --batch 4
```

例如底图来自 pattern16，生成目标是 pattern18，[权重路由](../src/crisp_qwen/generation/qwen/routes.py)和[批量渲染](../src/crisp_qwen/generation/qwen/render.py)仍使用 pattern18 的 LoRA 和提示词。选择依据为 `label`，`base_pattern` 只标记底图来源。分区 CFG 是可选的另一种推理方式，见 [zju_regional.py](../src/crisp_qwen/generation/qwen/regional.py)。下游分类和定位另用[统一评测流程](ZJU_PIPELINE.md)。

## 代码依据与检查方法

- [仓库内固定版本的官方 Img2Img 训练器](../third_party/diffusers/examples/dreambooth/train_dreambooth_lora_qwenimage21_img2img.py)中搜索 `packed_noisy_model_input`。可核对条件在前、目标在后、截取目标预测和 `noise - model_input`。本地训练另有独立布种采样与可选的 LFP 损失。
- [固定版本的 Transformer 实现](https://github.com/huggingface/diffusers/blob/94af227f2421bd8547ad8a3c52f33e1b170a078a/src/diffusers/models/transformers/transformer_qwenimage21.py#L826-L1032)中的 `build_token_metadata` 和 `forward` 定义图像槽展开、目标掩码及前缀缓存。[同版推理实现](https://github.com/huggingface/diffusers/blob/94af227f2421bd8547ad8a3c52f33e1b170a078a/src/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py#L749-L812)也按目标长度切片。版本来源见 [UPSTREAM.md](../third_party/diffusers/UPSTREAM.md) 和 [requirements.txt](../requirements.txt)。
- 本地默认 LoRA 用静态前向和 CUDA Graph。首次更新前会与 Diffusers 原生前向逐项比对损失和梯度。用 `--eager` 可选用原生前向。运行下列 CPU 检查无需下载模型。

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src:. "$QWEN_PYTHON" -m unittest \
  tests.test_crisp_augmentation tests.test_qwen_contracts tests.test_zju_pattern_defaults tests.test_zju_pattern
```
