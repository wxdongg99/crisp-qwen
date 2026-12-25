# 从一个实验目录开始

[总入口](../tools/experiment)负责切换两套 Python 环境、按 GPU 分配工作、记录检查结果和串联各阶段。默认训练独立 LoRA。现有命令和历史实验仍可单独使用。

## ZJU

在仓库根目录运行。首次配置时复制[路径模板](../configs/paths.env.example)为 `configs/paths.env`，按[环境矩阵](ENVIRONMENT.md)设置本机解释器、数据、模型及评测仓库的位置。已有本地配置时只补缺少的变量。下面的命令使用同一个新目录，第一条只打印计划。

```bash
source configs/paths.env
RUN="$OUTPUT_ROOT/zju-independent-01"
tools/experiment --run "$RUN" --gpus 0,1 --dry-run
tools/experiment --run "$RUN" --gpus 0,1
```

默认方法名为 `qwen_lora`。默认使用 256 × 256 画布、完整 Texture-Fix VAE、全图速度损失、crisp-v2 增强、每类 2,000 步。16 张正常底图跨布种轮转，四类各 500 组，CFG 3，40 个采样步。分类和定位配对使用分类模板的五个种子，核验末轮权重后出表。主表分类使用 36 张留出图，定位再加 36 张正常图。48 张补充分类含 12 张生成器验证图。

|阶段|操作|ZJU 的 RUN 下路径|
|---|---|---|
|data|训练对、测试正常图、生成条件及检查| `pilot/data`、`pilot/probe`、`data`、`checks/bank.json` |
|cache|增强、投影、冻结特征| `train/inputs`、`train/features.safetensors` |
|train|独立训练并逐类核验| `train/<布种>/step-*`、`train/audit-runs.json` |
|render|按 GPU 分片生成，核验后导入| `render/gpu*`、`sets/<方法>` |
|eval|底图对照、分类、定位及权重回放| `eval/<方法>/cls`、`eval/<方法>/loc`、`checks/<方法>.json` |
|report|生成汇总与逐种子表| `REPORT.md`、`paired_summary.json`、`paired_seeds.csv` |

### 分段与恢复

`prepare` 等于 `data,cache`。在新目录首次启动时指定所有影响结果的选项。只需 CPU 检查配对时运行 `--stages data`。下例先生成固定视图，再用两张卡训练和渲染。

```bash
RUN="$OUTPUT_ROOT/zju-fixed-01"
tools/experiment --run "$RUN" --gpus 0,1 --augmentation legacy --stages prepare
tools/experiment --run "$RUN" --gpus 0,1 --stages train,render
tools/experiment --run "$RUN" --gpus 0,1 --stages eval,report
# 中断后重新执行未完成的工作，保留首次确定的分片数
tools/experiment --run "$RUN" --gpus 0,1 --resume
```

- `experiment.json` 保存实验设置。日志和已完成任务的文件哈希位于 `workflow/`。可在续跑时更换可用卡号。发生错误会停止本组剩余子进程，已核验的输出继续保留。改变设置、缺少前置结果或已登记文件改变时会报错。
- 产品批次的汇总回执最后发布。用 `tools/experiment --run "$RUN" --verify-batch` 单独复核，部分汇总另加 `--allow-partial`。详见[批次核验](PRODUCT_BENCHMARK.md)。
- 新实验自动创建 `code` 快照。恢复时先核对快照和已完成任务的回执，运行时的代码变化需要显式使用 `--resume --refresh-code`。旧计划按创建时的规则处理。详见[快照、评测恢复与显存管理](REPO_LAYOUT.md)。
- 显存不足时默认停止。用 `--wait-for-gpu 15` 最多等待 15 分钟。外部程序仍可能在准入后占用显存，`--retry-oom` 仅给支持恢复的任务增加一次经过准入检查的重试。
- 新版 CRISP 原生评测按轮保存模型、优化器、学习率、随机状态和当前赢家。完整任务以 `result.json` 为准。没有种子信息的早期计划仍使用旧入口。
- 总入口默认 `--projection area`，直接统计每个 16 × 16 像素块的前景比例。仅用于全图 LoRA 的诊断，省去 CRISP 投影模型。前景和背景损失仅在同种投影下比较。用原始 LFP 诊断时首次运行加 `--projection lfp`，配置配套的 `LFP_CONFIG` 和 `LFP_CHECKPOINT`。直接调用 `zju_lfp.py` 仍默认 LFP。需要 LFP 区域加权目标或空间注入时，按[底层训练指南](ZJU_IMG2IMG_FLOW.md)操作。
- 独立汇总已核验的旧 ZJU 实验时可运行 `"$QWEN_PYTHON" scripts/summarize_zju_mixed.py --root "$RUN" --out "$RUN/review"`。默认发现 `eval/` 下所有非隐藏方法，任一不完整都会报错。也可指定 `--methods name1 name2`。总入口只汇总当前方法。

## MVTec 与 VisA

单品类用 `--category`，批量运行用 `--categories grid leather` 或 `--categories all`。准备 `MVTEC_ROOT` 与 `MVTEC_MASKS`，或转换成同一目录格式的 `VISA_ROOT` 与 `VISA_MASKS`。也可传 `--root` 和 `--masks`。先用小预算检查流程，以下示例仅测试两种缺陷，短跑得分不适合方法比较。

```bash
tools/experiment --run "$OUTPUT_ROOT/leather-smoke" --dataset mvtec --category leather \
  --labels color fold --gpus 0,1 --mask-policy valid --samples 4 --steps 2 --render-steps 2 --eval-epochs 1 --seeds 0
tools/experiment --run "$OUTPUT_ROOT/candle-smoke" --dataset visa --category candle \
  --labels damaged_corner_of_packaging different_colour_spot --gpus 0,1 \
  --mask-policy valid --samples 4 --steps 2 --render-steps 2 --eval-epochs 1 --seeds 0
```

省略 `--labels` 时，按配置列出的缺陷或实际 `test/` 子目录自动发现。省略短跑预算参数时，每种缺陷默认训练 2,000 步、生成 500 张。下游采用 new_crisp 的分类 30 轮、定位 200 轮协议。分类主指标为第 21–30 轮宏召回的平均值，另报原生选轮及末轮 Top-1。只需要生成数据时指定 `--stages prepare,train,render`。

|数据|目录或规则|
|---|---|
|真实异常|`ROOT/<品类>/test/<缺陷>/`。文件名纯数字时按数值排序，其余按名称排序。|
|真实标注|`ROOT/<品类>/ground_truth/<缺陷>/`。按文件主名配对，MVTec 后缀为 `_mask`，VisA 后缀为空。支持 0/1、0/255 和 0、1、2、4 等多标签 PNG。|
|正常样本|`train/good` 中选同品类底图，有 `all/` 时优先使用。`test/good` 只做评测。|
|生成掩膜|`MASKS/<品类>/<缺陷>/`。使用独立生成的掩膜库，避免引入真实评测标注。|
|独立缓存|`units/<缺陷>/` 分别保存 `pilot/data`、`data`、`train` 和 `render`。不同长度的提示词不会共享固定形状的文本缓存。|
|导出|`sets/<方法>/<品类>/<缺陷>/{image,mask,ori}/` 三个目录均为按编号对齐的 PNG。|
|原生评测|`units/mvtec-input` 引用原图并提供统一命名、0/255 的原尺寸标注，兼容 new_crisp 的路径与掩膜约定。分数见 `native.json`、`REPORT.md`。|

真实标注和生成掩膜都在缩放前按 new_crisp 规则二值化。存在亮度 ≥127.5 的像素时只保留这些像素，避免把 JPEG 边缘噪声当作缺陷。否则保留所有正值，包括整数标签 1、2、4。调色板 PNG 读取类别索引。全零文件仍然没有缺陷。

前景最小面积 `--min-mask-area` 默认为 1 个像素，按缩放至 256 × 256 后的二值掩膜计算。掩膜默认 `strict`，发现空掩膜或全图掩膜就停止。显式选择 `valid` 会按顺序跳过无效掩膜，有效文件不足会停止。只有 `cycle` 会在不足时按顺序重复有效文件。三种模式均在 `units/cohort.json` 记录跳过的文件、不同掩膜像素图数量和复用次数。有效文件不同也可能有相同像素。

### 配对评测与多机运行

默认用 0、1、7、19、42 五个种子，按 new_crisp 规则选轮，加载选中权重回放，并列报告选中轮和末轮。分类按最后一个批次准确率选轮，表中报告该轮所有真实缺陷的准确率。定位按 AUROC-I、AUROC-P、AP-P、PRO 之和选轮。评测数据参与了选轮。生成器使用每种缺陷的前 1/3，余下全部进入下游评测，包括生成器诊断样本。单缺陷品类仅评定位。默认每类最多评 500 张生成图。

- 指定 `--conditions-from` 可从 CRISP 存档逐张恢复底图和掩膜，在同一卡上做配对比较。普通运行只评 Qwen。
- VisA 可读取 `visa_<品类>` 格式的生成库。缺陷样本不足 3 张时默认报错，可显式传 `--skip-unsupported` 并查看排除清单。首个数据阶段失败、尚未产生数据或成功回执时，允许加 `--resume` 在原目录改设置重试。
- 使用 `--export-workers` 拆分品类，在各机器用 `--plan` 和 `--worker` 执行。取回结果后用 `--collect` 生成多品类报告。详见[建库、严格配对与多机示例](PRODUCT_BENCHMARK.md)。

## 新增同类数据集

复制 [mvtec.json](../configs/datasets/mvtec.json) 或 [visa.json](../configs/datasets/visa.json)，通过 `--dataset /path/to/custom.json` 指定。可设置根目录环境变量、`labels` 名单、掩膜后缀、划分、提示词模板、背景来源和缩放。模板变量为 `{category}` 与 `{label}`。矩形源图可以 `stretch` 拉伸或 `pad` 等比缩放补边，图像用 Lanczos，掩膜用最近邻。Qwen 当前只支持 256 × 256 训练画布。该尺寸由模型和缓存布局约束，其他尺寸会提前报错。非三分之一划分可训练、导出，需配套其他评测器。

[ZJU 配置](../configs/datasets/zju.json)保留固定编号和混合布种协议。不同存储格式应在[数据适配层](../src/crisp_qwen/data/adapters)提供读写转换，并在[组件注册表](../src/crisp_qwen/workflow/registry.py)登记，模型与训练调度只依赖显式的[训练和验证编号](../src/crisp_qwen/data/spec.py)。
