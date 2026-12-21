# 用 Qwen-Image-2.1 文生图 LoRA 生成缺陷掩膜

**最新结果见[十类独立 LoRA 500、1k、2k 对照](MVTEC_T2I_INDEPENDENT.md)。** 新一轮用相同形状词和每类 64 个固定种子比较两种训练方式。原 CRISP 掩膜库继续保留。

以下为首轮先导实验。这里的共享 LoRA 使用形状描述和重复原始标注。 在 Grid 和 Leather 的十种缺陷上，每类固定 16 个种子。该模型的 160 张输出都通过了非空和边界检查，160 份二值像素图互不相同。它仍有类别混淆与面积偏小的问题。原 CRISP 掩膜库和 Img2Img 默认训练流程保持不变。

[逐方案统计](MVTEC_T2I_MASK_SCORES.csv) · [各缺陷诊断](MVTEC_T2I_MASK_CLASSES.csv) · [训练回执摘要](MVTEC_T2I_MASK_TRAINING.csv) · [提示词](../configs/mvtec_mask_prompts.json)

## 1. 数据流和复现

使用 Hugging Face Diffusers 的 [Qwen-Image-2.1 T2I DreamBooth LoRA 脚本](https://github.com/huggingface/diffusers/blob/94af227f2421bd8547ad8a3c52f33e1b170a078a/examples/dreambooth/train_dreambooth_lora_qwenimage21.py)。[仓库副本](../third_party/diffusers/examples/dreambooth/train_dreambooth_lora_qwenimage21.py)未修改。核对的 Git blob 为 `129e1bd3c1d65162bb8aff38972794b0fa7d7fcd`。本次直接运行上游脚本。[训练入口](../scripts/train_t2i_mask.py)负责检查训练数据、组合本地模型目录并以子进程调用该脚本。

1. 从真实标注生成白色前景、黑色背景的 256 × 256 PNG，训练数据只有目标图和文字。按每种缺陷的文件编号排序，取前三分之一向下取整，共 46 张，Grid 17 张、Leather 29 张。沿用[上一轮 Img2Img 对照](MVTEC_GRID_LEATHER_2K.md)的源样本。其余 103 张真实掩膜仅用于诊断。训练器没有接收真实缺陷照片、正常底图、编辑引导或历史生成掩膜。
2. 使用冻结的 Qwen3-VL 编码文字，完整 Texture-Fix VAE 编码掩膜目标并缓存采样潜变量。上游脚本在潜空间对干净目标 `z` 与高斯噪声 `ε` 线性插值，预测流速度 `ε − z`。损失为全目标均方误差。只更新 32 个 DiT 块的注意力 Q、K、V 和输出投影上的 LoRA，每份有 4,194,304 个可训练参数。
3. 采样只提供文字与随机噪声。冻结文本编码器可在预编码后移回 CPU，之后再加载去噪器到 GPU。最终 RGB 的均值按 0–255 尺度大于 229.5 取白色。这个规则对应在解码图的 −1 至 1 尺度上大于 0.8。只保留非空、非全白、每条边的前景不超过边长三分之一的掩膜。输出使用无损 PNG，灰度值为 0 或 255。
4. 生成缺陷照片时，才将二值掩膜和正常图送入上一轮的 Img2Img。两个 LoRA 分开加载。

### 快速运行

先按[路径模板](../configs/paths.env.example)配置 Qwen、CRISP 环境与 MVTec 数据目录。训练使用新的输出目录。以下命令从仓库根目录运行。

```bash
source configs/paths.env
RUN="$OUTPUT_ROOT/t2i-grid-leather"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$QWEN_PYTHON" scripts/t2i_mask_data.py --root "$MVTEC_ROOT" \
  --categories grid leather --per-class 60 --descriptions configs/mvtec_mask_prompts.json \
  --out "$RUN/inputs"
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/train_t2i_mask.py \
  --panel "$RUN/inputs" --arm repeat --out "$RUN/lora" --steps 500
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/t2i_mask_render.py \
  --manifest "$RUN/inputs/manifest.json" --lora "$RUN/lora" --out "$RUN/render" \
  --count 16 --seed 17001 --steps 40 --cfg 1
CUDA_VISIBLE_DEVICES="" PYTHONPATH=scripts "$CRISP_PYTHON" analysis/t2i_masks.py \
  --panel "$RUN/inputs" --source "$RUN/render" --dest "$RUN/audit" --arm repeat
```

- 训练在实验室 L20X 上完成。本机 RTX 4090 验证了推理。原版训练器在准备阶段同时将多个大模块置于显存，观察到单卡占用约 33 GiB。未验证 24 GiB 单卡直接训练。模型全部来自已存在的本地缓存。
- 已有导出时只需[生成入口](../scripts/t2i_mask_render.py)。便携包的 `prompts.json` 可替代上面的生成清单。可用 `--labels grid/broken leather/cut` 指定子集。变更 `--seed` 可生成新候选。省略权重为底模对照。
- 普通提示词省略 `--descriptions`，几何增强用 `--arm augment`。独立方案在训练时用 `--independent --steps 50`，推理时用 `--lora-root` 替代 `--lora`。首轮实验的单类预算为 50 步。新实验使用 `--steps 2000 --checkpoint-steps 500 --export-steps 500 1000 2000`。
- [数据准备](../scripts/t2i_mask_data.py)要求每类条数是原图数的公倍数，训练时每类条数还须能被 4 整除。重复组按固定顺序轮转原图。增强组保留每张原图的第一次出现，对其余访问做直角旋转、镜像和整数平移，保证前景像素数不变。二者每类 60 条、总计 600 条。含真实非训练标注的 `reference.npy` 只用于检查，训练路径仅指向目标子目录。
- `render/raw` 保留所有原始输出，`render/mask` 保留全部二值化结果。[诊断程序](../analysis/t2i_masks.py)将通过检查、没有复制训练像素且在类内未重复的掩膜导出到 `audit/bank/<品类>/<缺陷>/`。检查实际数量后可作为 [tools/experiment](QUICKSTART.md) 的 `--masks`。该轮每类仅 16 个候选，不能当作每类已有 500 个有效样本。便携提示词只够生成，完整诊断需要原始实验输入清单。

## 2. 实验条件

共享模型使用 rank 4、alpha 4、BF16、AdamW、学习率 1e-4、权重衰减 1e-4、固定学习率、批大小 4、优化器 500 步、种子 23。训练只进行一次。每个方案采样 40 步，噪声种子 17001–17016 在十种缺陷之间复用。默认 CFG 1，另在形状描述增强组上测试 CFG 2。独立模型用同样的普通提示词和原图重复策略，每类总计 200 个训练样本访问。十份权重合计 500 步，与一份共享 LoRA 更新步数匹配。

下表的“面积”先计算各类 16 次采样的前景占比中位数，再平均十类，包括空结果。真实评测掩膜按相同方式计算为 0.896%。面积误差为各类中位数与真实参考的绝对差再平均，单位为百分点。

|方案|推理设备|有效数 / 160|类内不同|面积|面积误差|形状匹配率|
|---|---|---:|---:|---:|---:|---:|
|普通词，底模|4090|155|155|1.206%|0.991|16.25%|
|普通词，共享重复|4090|160|160|0.369%|0.557|22.50%|
|普通词，共享增强|4090|136|136|0.052%|0.844|15.63%|
|普通词，独立 10 × 50 步|4090|154|154|0.288%|0.664|20.00%|
|形状词，底模|L20X|128|128|3.628%|3.562|22.50%|
|**形状词，共享重复**|**L20X**|**160**|**160**|**0.394%**|**0.575**|**30.63%**|
|形状词，共享增强|L20X|117|117|0.097%|0.799|16.88%|
|形状词，共享增强，CFG 2|L20X|97|97|0.093%|0.803|11.88%|
|历史 CRISP 掩膜|既有档案|160|159|1.020%|0.622|56.25%|

历史 CRISP 取上轮正式生成时每类的前 16 个掩膜槽位，已经过历史筛选，不能据此推断原始生成通过率。它和 Qwen 没有逐噪声种子的对应关系。全部 CSV 另外保留两组跨设备复算。形状词底模在 4090 上为 128 张有效、23.13% 匹配，普通词增强在 L20X 上为 134 张有效、15.00% 匹配。硬件差异和方案差异应分开看。

### 形状如何检查

将每张掩膜和同品类所有训练标注按整数平移、90 度旋转和镜像对齐，计算最佳 IoU。最接近的训练标注所属类别与提示词一致时计 1 分，跨类并列等分，未通过基础检查记 0 分。先求各类平均再平均十类。**这是几何诊断，不能等同于下游分类精度。** 真实非训练掩膜也只有 50.35%，尤其是稀疏多片缺陷容易因位置不同而匹配失败。IoU 也会偏好与训练模板重复的结果。

- 形状词重复组的 160 张二值图互不相同，均没有逐像素复制训练图。其中 6 张与对应训练类的对齐 IoU 至少为 0.8。接近训练形状需要人工检查，不能单凭这一阈值判定记忆。
- 形状词重复组的 Grid `thread` 面积中位数为 0.391%，真实参考为 2.090%。Leather `fold` 为 0.420%，真实参考为 2.657%。两类都明显偏小。
- 几何增强扩大了位置覆盖，也出现了较多过小或空白结果。普通词增强从 90% 的二值化阈值放宽至 50% 后仍只有 136 个有效样本。形状词增强从 117 个变为 119 个。这次不推荐直接用同一增强策略替换原有掩膜库。
- 每类 50 步不足以评价独立 LoRA 的更长预算。此处只检验相同总步数。

## 3. 接入 Img2Img

对普通词重复、形状词重复和独立 LoRA 各取每种缺陷最先通过检查的 2 张掩膜，配同两张正常底图。沿用上轮十份独立 Img2Img LoRA 2k，CFG 3、40 步。60 张全部完成并通过文件与条件配对核验，未检出满足既定 RGB 判据的洋红像素。形状词重复组相对底图的掩膜内外平均绝对变化为 28.50 与 3.67，使用 0–255 通道值。

这次没有用新掩膜库重跑下游分类和定位。上一轮的正式分数使用 CRISP 原掩膜，不能归给本次 T2I 权重。
