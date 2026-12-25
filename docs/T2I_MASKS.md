# 用 Qwen-Image-2.1 文生图 LoRA 生成缺陷掩膜

**未匹配预设的新产品，默认使用一份共享 LoRA 训练 500 步。** 每个产品单独准备训练面板，同一产品内的缺陷类用不同提示词区分。与[既有训练标注和设置](../configs/mvtec_mask_schedule.json)匹配的 Grid、Leather 仍按[原预设](../results/20261221-mvtec-mask-sweep/README.md)逐类训练。具体条件见[预算选择代码](../research/t2i/t2i_policy.py)。

[六产品共享 LoRA 的 EMA 与训练步数实验](../results/20261225-t2i-shared-ema/README.md)对比了同次训练的原始 500 步、EMA 500 步以及两者在 100N 步的损失。N 只计该产品训练集里不同的原始掩膜。实验不改动默认生成器。新的[产品分类报告](PRODUCT_BENCHMARK.md)以第 21–30 轮平均宏召回为主，旧实验保留原先的评价规则。

[共享 EMA 50N 的三组实测](../results/20261225-t2i-shared-50n/README.md)使用同样的六产品、29 类缺陷和两个掩膜种子。50N 的平均宏召回最高，配对区间仍跨零。100N 在同类最近真实形状 IoU 上最高。新产品的默认训练预算保持不变。

后续 T2I 下游分类正式对照至少使用三个预先固定的分类器种子。沿用六产品实验时选 0、1、7，各方法在同一套图上使用相同的种子。主表按分类器种子报告均值 ± 样本标准差，另列固定图集后的合并标准差。区分掩膜种子与分类器种子，保留逐种子分数和配对区间。[计算方法与分组结果](../results/20261225-t2i-shared-50n/README.md#分类器种子的影响)

另见[500、1k、2k 对照](../results/20261221-mvtec-t2i-independent/README.md)。原 CRISP 掩膜库继续保留。

以下为首轮先导实验。这里的共享 LoRA 使用形状描述和重复原始标注。 在 Grid 和 Leather 的十种缺陷上，每类固定 16 个种子。该模型的 160 张输出都通过了非空和边界检查，160 份二值像素图互不相同。它仍有类别混淆与面积偏小的问题。原 CRISP 掩膜库和 Img2Img 默认训练流程保持不变。

[逐方案统计](../results/20261221-mvtec-t2i-independent/MVTEC_T2I_MASK_SCORES.csv) · [各缺陷诊断](../results/20261221-mvtec-t2i-independent/MVTEC_T2I_MASK_CLASSES.csv) · [训练回执摘要](../results/20261221-mvtec-t2i-independent/MVTEC_T2I_MASK_TRAINING.csv) · [提示词](../configs/mvtec_mask_prompts.json)

## 1. 数据流和复现

使用 Hugging Face Diffusers 的 [Qwen-Image-2.1 T2I DreamBooth LoRA 脚本](https://github.com/huggingface/diffusers/blob/94af227f2421bd8547ad8a3c52f33e1b170a078a/examples/dreambooth/train_dreambooth_lora_qwenimage21.py)。[仓库副本](../third_party/diffusers/examples/dreambooth/train_dreambooth_lora_qwenimage21.py)未修改。核对的 Git blob 为 `129e1bd3c1d65162bb8aff38972794b0fa7d7fcd`。本次直接运行上游脚本。[训练入口](../scripts/train_t2i_mask.py)负责检查训练数据、组合本地模型目录并以子进程调用该脚本。

1. 从真实标注生成白色前景、黑色背景的 256 × 256 PNG，训练数据只有目标图和文字。按每种缺陷的文件编号排序，取前三分之一向下取整，共 46 张，Grid 17 张、Leather 29 张。沿用[上一轮 Img2Img 对照](../results/20261221-mvtec-grid-leather-2k/README.md)的源样本。其余 103 张真实掩膜仅用于诊断。训练器没有接收真实缺陷照片、正常底图、编辑引导或历史生成掩膜。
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
  --panel "$RUN/inputs" --arm repeat --out "$RUN/lora" --shared --steps 500
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/t2i_mask_render.py \
  --manifest "$RUN/inputs/manifest.json" --lora "$RUN/lora" --out "$RUN/render" \
  --count 16 --seed 17001 --steps 40 --cfg 1
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src:. "$CRISP_PYTHON" research/t2i/t2i_masks.py \
  --panel "$RUN/inputs" --source "$RUN/render" --dest "$RUN/audit" --arm repeat
```

- 训练在实验室 L20X 上完成。本机 RTX 4090 验证了推理。原版训练器在准备阶段同时将多个大模块置于显存，观察到单卡占用约 33 GiB。未验证 24 GiB 单卡直接训练。模型全部来自已存在的本地缓存。
- 已有导出时只需[生成入口](../scripts/t2i_mask_render.py)。便携包的 `prompts.json` 可替代上面的生成清单。可用 `--labels grid/broken leather/cut` 指定子集。变更 `--seed` 可生成新候选。省略权重为底模对照。
- 普通提示词使用 `--plain-prompts`，几何增强用 `--arm augment`。独立方案在训练时用 `--independent --steps 50`，推理时用 `--lora-root` 替代 `--lora`。首轮实验的单类预算为 50 步。上一轮对照使用 `--independent --steps 2000 --checkpoint-steps 500 --export-steps 500 1000 2000`。
- [数据准备](../scripts/t2i_mask_data.py)要求每类条数是原图数的公倍数，训练时每类条数还须能被 4 整除。重复组按固定顺序轮转原图。增强组保留每张原图的第一次出现，对其余访问做直角旋转、镜像和整数平移，保证前景像素数不变。二者每类 60 条、总计 600 条。含真实非训练标注的 `reference.npy` 只用于检查，训练路径仅指向目标子目录。
- 生成时可用 `--min-mask-area N` 限制二值前景至少有 N 个像素，默认 1。边界等其他检查仍生效。低于阈值的候选保留为失败记录，不补抽种子。
- `render/raw` 保留所有原始输出，`render/mask` 保留全部二值化结果。[诊断程序](../research/t2i/t2i_masks.py)将通过检查、没有复制训练像素且在类内未重复的掩膜导出到 `audit/bank/<品类>/<缺陷>/`。检查实际数量后可作为 [tools/experiment](QUICKSTART.md) 的 `--masks`。该轮每类仅 16 个候选，不能当作每类已有 500 个有效样本。便携提示词只够生成，完整诊断需要原始实验输入清单。

## 中断后继续训练

使用[训练入口](../scripts/train_t2i_mask.py)创建的新实验，默认在每个完整的 `checkpoint-N/` 中写入 `shuffle.bin`。共享 LoRA、每缺陷独立 LoRA、关闭验证和关闭特征探针均适用。继续原计划只需原输出目录。

```bash
source configs/paths.env
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/train_t2i_mask.py --out "$RUN/lora" --resume
```

- 保留原始训练输入、模型和训练输出目录。入口从 `training.json` 读取预算和路径并检查数据。已完成的缺陷核对权重后跳过。未完成的从各自最后一个完整存档恢复，首个存档前中断的缺陷会从头开始。没有修改目标步数的功能。
- 继续训练需要完整的训练存档。仅含 LoRA 的推理快照仍可独立分发。权重、优化器、学习率调度器、全局随机状态、洗牌状态或相关日志前缀缺失或损坏时会报错。只加载可信的自有存档。
- [独立洗牌状态](../research/t2i/t2i_resume.py)记录当前轮开始时的 Python Random 状态和已完成的批次数。整轮结束时写下一轮起点。恢复时最多重建一轮顺序，不重放历史轮次，也不按预取数量推进。缓存扫描与训练各有自己的采样器。该协议限当前固定的单设备、0 个加载工作进程、每批一次更新的官方训练入口。
- [监控程序](../scripts/t2i_monitor.py)在当前步的 CSV 写完后原子发布存档。中断时超出存档的 CSV 尾部记录会在继续记录时重算。TensorBoard 可能保留中断前写出的事件，复算用 CSV。特征探针关闭或恰好在保存步采样时无需额外特征文件。错开时使用 `previous.pt` 保留上一个变化向量，避免相关性断档。希望省空间时可让 `--checkpoint-steps` 为 `--alignment-steps` 的整数倍。
- 历史普通实验没有记录独立洗牌状态，入口不会猜测其恢复点。已核验的 [600 步专项重放](../results/20261221-t2i-dense/README.md)保留历史顺序重建路径，新的完整存档使用相同的紧凑状态。原实验文件不改写。

### 真实中断测试

在 L20X 上用 Grid/glue 的 12 个训练条目，每批 4 张，中断后从第 2、3、4 步分别续跑，覆盖轮内、轮末及下一轮。6 个可重叠更新的样本编号、时间步、噪声、缓存潜变量、提示词、加噪输入、学习率及优化器与调度器步数均一致。三组恢复的首步损失相同，后续 BF16 更新可能出现数值差异。此功能不保证 GPU 权重逐位复现。

本轮每份 `shuffle.bin` 为 3,183–3,442 字节，其中随机状态本体固定为 2,500 字节。错开探针的单类实验另有 17,569 字节的 `previous.pt`，大小随前景位置数量变化。恢复仍需加载模型和重新准备临时缓存。加速范围是恢复采样顺序。

## 训练期间的验证损失

[训练入口](../scripts/train_t2i_mask.py)默认在首次更新前、每 100 个优化步、保存检查点时以及最后一步记录全图速度 MSE。同一步只评一次。用 `--validation-steps 50` 加密采样，或用 `--validation-steps 0` 关闭。验证不会自动选轮、提前停止或改写最终权重。每个进程训练一个模型，独立训练时仅验证当前缺陷。

**查看曲线**。每个模型目录下有实时更新的 `validation.csv`。独立模型全部完成后，输出根目录还会汇总各类曲线。用 `tensorboard --logdir "$RUN/lora"` 查看 `loss`、`val_loss`、`macro_val_loss` 和 `validation/<品类>/<缺陷>`。独立训练的 TensorBoard 记录按模型分开。

|字段|含义|
|---|---|
|`step`|当前模型已完成的优化器更新数。第 0 步为初始状态。|
|`train_loss`|上一次验证以来训练批次的平均损失。独立汇总时取模型均值。第 0 步留空。|
|`val_loss`|固定噪声验证的全图速度 MSE，按掩膜数加权。|
|`macro_val_loss`|每个缺陷类别等权的验证 MSE。|
|`images`、`draws`|验证掩膜数和预测数。后续各列给出相应类别的验证 MSE。|

**数据划分**。从 [MVTec 配置](../configs/datasets/mvtec.json)读取 `train_divisor` 和 `validation_limit`。每类按编号排序，前 1/3 向下取整用于训练，紧接着至多 3 张用于验证。Grid 与 Leather 合计 46 张训练、30 张验证，剩余 73 张不参与训练期间的监控。历史全量诊断已用过所有 103 张非训练标注，因此这 73 张也不能视为从未看过的盲测集。索引、采样时刻和随机种子记录在 `training.json` 的 `validation` 中。

**计算过程**。[固定验证输入](../research/t2i/t2i_validation.py)沿用清单全局编号。每张验证掩膜从 VAE 后验采样一次，种子为 150000 加编号。以 600000 加编号生成四组噪声，对应训练调度器索引 125、375、625、875。损失比较预测速度与 `ε − z`，不加区域权重。冻结文本特征及带噪潜变量仅在一次启动时准备，临时缓存供各独立子进程共用。每次验证复用当前 DiT，切至评估模式并关闭梯度，结束后恢复训练模式和 PyTorch 随机状态。验证只用于记录，训练目标、训练批次与权重保存方式不变。

[训练连接代码](../scripts/t2i_monitor.py)在单独的训练进程内给固定版本的 DreamBooth 脚本传入 Accelerate 子类。它在训练器调用 `prepare_model`、`init_trackers` 和 `log` 时接入验证。仓库内的上游源码保留原有校验和。关闭验证直接使用原脚本。

### 离线核对

已有权重可独立复算。按上文设置 `RUN`，下列命令使用独立 LoRA 的 1k 导出目录。共享权重用 `--lora "$RUN/lora"`，训练前基线用 `--base`，两者均替换 `--lora-root` 参数。输出目录需为新目录。

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src:. "$QWEN_PYTHON" research/t2i/t2i_velocity.py \
  --panel "$RUN/inputs" --lora-root "$RUN/lora/snapshots/1000" \
  --split validation --out "$RUN/verify-1000"
```

`receipt.json` 的 `summary` 记录均值，`velocity.csv` 记录逐张、逐时刻的误差。`--split validation` 采用训练器的 BF16 精度，包含时间步频率缓冲区。省略该选项会沿用历史 `evaluation` 模式，用全部非训练样本和推理管线的原精度。两者的样本和精度都不同，不能直接拼成一条曲线。

### Grid 和 Leather 旧权重回算

[逐类 CSV](../results/20261221-mvtec-t2i-independent/MVTEC_T2I_VALIDATION.csv) 使用原始训练日志和五个可复算状态。十份独立 LoRA 每个测量点共 30 张掩膜、120 次预测。训练损失每 500 步取一次区间均值，验证损失对应区间终点。

|每类步数|训练均值|验证 MSE|Grid 验证|Leather 验证|
|---:|---:|---:|---:|---:|
|0|—|0.04884|0.05541|0.04226|
|500|0.03873|0.02718|0.03654|0.01783|
|1,000|0.03470|0.03117|0.04398|0.01837|
|1,500|0.03090|0.03562|0.05081|0.02043|
|2,000|0.02683|0.03866|0.05322|0.02410|

八类最低点在 500 步，Leather 的 `glue` 和 `poke` 在 1k。500 到 2k 的平均验证损失上升 42.2%，同期训练均值下降，提示存在过拟合。历史测量点之间的真实最低点未知。每类仅 3 张验证图，且训练与验证采样的时间分布不同。上轮[面积分布和形状比较](../results/20261221-mvtec-t2i-independent/README.md)仍支持优先试 1k 的掩膜候选，单凭此曲线不足以选定生成模型。

在 L20X 上用 Grid 的 `bent` 和 `broken` 做了 5 步短跑。固定验证间隔为 2、检查点间隔为 3，实际记录第 0、2、3、4、5 步。共享与独立模型重新加载后，验证均值和训练日志一致。开启 PyTorch 确定性计算后，共享模型有无验证的逐步训练损失相同，检查点和最终 LoRA 的 256 个张量均逐元素相同。常规 GPU 训练存在小幅重复运行差异。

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
