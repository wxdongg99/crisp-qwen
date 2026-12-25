# MVTec 与 VisA · 数据准备、配对评测和多机批量运行

从 [快速入口](QUICKSTART.md) 配置两套解释器。本文使用 `tools/experiment`。从其他目录调用包装脚本时，命令行中的相对路径以调用者当前目录为准。每台机器的 `configs/paths.env` 提供本机路径。

## 单品类与数据检查

```bash
source configs/paths.env
RUN="$OUTPUT_ROOT/visa-candle"
tools/experiment --run "$RUN" --dataset visa --category candle --stages data
tools/experiment --run "$RUN" --stages cache,train,render --gpus 0,1
tools/experiment --run "$RUN" --stages eval,report --gpus 0,1
```

- 不指定阶段时运行全部阶段。命令加 `--dry-run` 可查看计划。计划固定每种缺陷的独立 LoRA、训练预算、种子和条件来源。改变 GPU 号不影响分片身份。
- 每种缺陷按文件编号排序，前 1/3 向下取整用于生成器训练。原生下游测评使用剩余缺陷图，包含生成器诊断样本。定位还使用全部正常测试图。测试用正常图不会进入负样本训练池。
- 生成掩膜默认从 `<库>/<品类>/<缺陷>` 读取。VisA 也识别 `<库>/visa_<品类>/<缺陷>`。两种目录同时存在时优先使用前者。自定义配置可指定 `"mask_directories": ["{category}", "visa_{category}"]`。
- 先二值化再按最近邻缩放。在 256 × 256 画布上，`--min-mask-area N` 设置最小白色像素数，含等号。默认 1，仍拒绝全黑和全白。自定义数据集可写入 `min_mask_area`。T2I 候选生成时也可给 [渲染入口](../scripts/t2i_mask_render.py) 传该参数，仍会记录失败尝试且不补抽。
- 默认 `--mask-policy strict` 遇到无效项即报错。选择 `valid` 时跳过无效文件，选择 `cycle` 时允许按顺序循环使用不足的有效文件。仅针对少数缺陷时可写 `--label-policy broken=cycle glue=cycle thread=valid`。跳过、不同文件、不同二值图、复用次数、实际阈值和生成掩膜与训练掩膜面积分布见 `units/cohort.json`。固定阈值时面积只作诊断。
- `--skip-unsupported` 排除不足 3 张、无法获得训练图的缺陷并记录名称及数量。默认严格报错。转换后的 VisA single 中受影响的是 macaroni2 的 breakage_down_the_middle 和 pcb4 的 burnt、scratch、wrong_place。单缺陷品类只做定位。
- 数据准备失败且只留下计划和工作流日志时，可在同目录加 `--resume` 改设置重试。例如旧 Grid 库可用 `--resume --label-policy broken=cycle glue=cycle thread=valid`。已有成功回执或数据目录时会保护原计划。未知文件也会阻止重新规划。
- 正常中止优先使用 Ctrl-C。调度器收到 SIGINT、SIGTERM、SIGHUP 时清理当前子进程组，必要时强制回收。Linux 上另有独立进程监看控制器，控制器遭 SIGKILL 时由内核通知它清理整组。通过独立会话逃离任务组的外部服务不在此范围。缓存、原生拟合任务各有输出锁。重启用 `--resume`。实验计划包含 Qwen 和配置的 CRISP 仓库的 Git 提交、工作区状态与关键源码哈希。没有 Git 元数据的快照保留源码摘要，提交号为空。

### 自适应面积下限

`tools/experiment` 和 `scripts/build_mask_bank.py` 接受 `--min-mask-area auto`。规则 `train-median-tenth-v1` 对每个缺陷单独计算，取 256 像素画布上训练掩膜面积中位数的十分之一，向上取整，最低为 1。验证图和留出图不会进入计算。默认仍是 1 像素。使用 auto 时应先查看库存，`cycle` 可能增加大量重复。[VisA 库存检查](../results/20261222-architecture/README.md)

## 用已有生成掩膜建库

[建库程序](../scripts/build_mask_bank.py)从生成掩膜库取样。默认只从真实数据目录读取类别与数量，选择 auto 时额外读取训练段标注。建库命令保留原有默认 valid，实验入口沿用 strict，比较时请显式使用相同策略。它不会运行训练。使用新目录写出结果，数量不足时整库不发布。保留每张掩膜的来源、文件哈希、二值像素哈希和面积。补充 ZIP 只按文件读取，不解压其路径。补入的掩膜要与本类已选像素不同。原库已有的重复仍如实计入清单。

```bash
"$QWEN_PYTHON" scripts/build_mask_bank.py --dataset visa --root "$VISA_ROOT" \
  --masks "$VISA_GENERATED" --skip-unsupported --out "$OUTPUT_ROOT/visa-bank"
"$QWEN_PYTHON" scripts/build_mask_bank.py --dataset mvtec --root "$MVTEC_ROOT" \
  --masks "$MVTEC_GENERATED" --preferred "$MVTEC_ORIGINAL_FOUR" \
  --supplement-zip "$MASK_ZIP" --out "$OUTPUT_ROOT/mvtec-bank"
```

`VISA_GENERATED` 可指向含 visa_candle 等目录的生成库。`MVTEC_GENERATED` 应含全部品类。`--preferred` 可选，有对应品类时优先使用该目录。`MASK_ZIP` 可选，结构为 `generated_mask/<品类>/<缺陷>/<数字>.<扩展名>`。每类默认 500 张，可传 `--samples` 与 `--min-mask-area`。普通生成可用 `--masks` 选择新库。原始库和严格对照应单独保存。

## 严格复用 CRISP 条件

```bash
tools/experiment --run "$OUTPUT_ROOT/paired-grid" --dataset mvtec --category grid \
  --labels thread metal_contamination glue bent broken \
  --conditions-from "$CRISP_ARCHIVE" --masks "$MVTEC_ORIGINAL_FOUR" \
  --seeds 0 1 7 19 42 --gpus 0,1
```

1. `--conditions-from` 接收包含品类的生成存档根目录。允许额外一层同名品类和带运行后缀的缺陷目录。每类需要唯一匹配的 `sample_meta/0.json`，以及连续编号的 `image`、`mask`、`ori`。仅有导出图、没有来源清单时，无法保证还原压缩前的正常底图。
2. [重放器](../src/crisp_qwen/data/masks/archive.py)读取 `normal_path` 和 `source_mask_path`，从指定真实训练池以双三次插值恢复底图。按本轮 CRISP 存档的 JPEG 编码校验 ori 或对无损图核对像素，再逐张比对二值掩膜。缺失、错位、歧义、面积不足或编码不一致均停止。该路径不允许循环、跳号或换掩膜。原 CRISP 库和整理库的文件名与内容可能不同。省略 `--masks` 时优先使用 `MVTEC_MASKS_ARCHIVE` 或 `VISA_MASKS_ARCHIVE`，未设置时回退到普通路径。
3. Qwen 原始 PNG 仍位于 `sets/<方法>`。评测时只对副本匹配存档 JPEG 的量化表、色度采样和输入尺寸，共用归档掩膜和 ori。两套真实评测面板、训练掩膜、正常训练图和逐张条件须一致。新实验按显式标签次序或已排序的发现次序建立类别映射。复现历史映射可查看 [Grid、Leather 记录](../analysis/mvtec_transfer/README.md)。

### 评测与报告

默认执行 [带种子评测](../src/crisp_qwen/evaluation/native/workflow.py)。不传存档时只测 Qwen。传入存档后，每个种子和任务的 Qwen、CRISP 两次训练依次在同一卡上运行。核对初始模型状态、采样序列、评测输入和条件摘要。原生模型与数据集来自本机 new_crisp。需提前缓存 `resnet34-b627a593.pth`。分类 30 轮、定位 200 轮，原批量 8、Adam 学习率 1e-4。分类每轮遍历生成集五次，定位每轮 500 个采样位置，按原逻辑随机混合正常图。默认种子 0、1、7、19、42。只做接线测试可用 `--eval-epochs 1 --seeds 0`。

- **分类主指标为第 21–30 轮的平均宏召回。** 每轮用全部真实缺陷图分别计算每个缺陷类的召回率，再对类别、这十轮和品类等权平均，随后对分类器种子取均值与样本标准差。无需额外训练，也不做预测投票。少于 30 轮的短跑没有这项指标，超过 30 轮仍用固定窗口。单缺陷品类只参与定位。逐种子 CSV 字段为 `primary_macro_recall_21_30`，JSON 存在 `primary.macro_recall_21_30`。历史存档仍按原方案解释。
- 分类的原生存档继续按最后一个批次准确率选轮，补充报告该轮对全体真实缺陷图的 Top-1。超过 100 张时这可能与全样本最佳轮不同，故保留 `best_global_epoch`、`best_global_accuracy` 与 `selected_last_batch`。
- 定位按 AUROC-I、AUROC-P、AP-P、PRO 之和选轮，AP-I 只展示。相同分数取最早轮。加载最佳权重回放预测并检查结果。测试集参与选轮，分数属于选轮集成绩。
- 每个品类的 `REPORT.md`、`native.json` 和 `native-seeds.csv` 同时报告选中轮和末轮。配对时另列 Qwen 减 CRISP 的百分点差。逐轮指标、最佳权重和选中轮预测位于 `eval/<方法>/<cls或loc>/<种子>/<来源>`。旧计划没有种子字段时仍走兼容入口，不会把旧末轮日志包装成五种子结果。

## 自定义目录和掩膜来源

复制 [MVTec 配置](../configs/datasets/mvtec.json)，保留完整必填字段。相同格式只需一个 JSON。以下是可替换或增加的字段，目录都相对每个品类，不允许绝对路径或 `..`。适用于原始数据准备和建库时的训练段统计。

```json
{
  "folders": {
    "normal": "train/ok",
    "test_normal": "inspect/ok",
    "defects": "inspect",
    "truth": "masks"
  },
  "label_names": {"ko": "surface scratch"},
  "generator": "independent",
  "evaluator": "native",
  "executor": "local",
  "mask_source": "bank"
}
```

`folders` 仅填写有变化的路径。默认分别为 `train/good`、`test/good`、`test`、`ground_truth`。发现缺陷时排除正常测试目录。`label_names` 只改变提示词中的显示名，配对时仍按原目录名和文件编号匹配。掩膜目录别名用 `mask_directories`。生成掩膜库存须另行准备。若打算在库和 CRISP 存档之间切换，省略 `mask_source`，这样 `--conditions-from` 自动选择 `archive`。显式指定时必须与参数一致。

多机调度时只在导出端使用 `--dataset /path/to/custom.json`。工作机使用 `--plan`，从经过核验的代码包读取这份 JSON，按本机路径提供数据。未注册的字段、组件或不相容的组合会在任务启动前报错。ZJU 的固定配置和路由模型保持原协议。

## 先检查数据，再提交多卡任务

```bash
source configs/paths.env
RUN="$OUTPUT_ROOT/mvtec-suite"
tools/experiment --run "$RUN" --dataset mvtec --categories all --stages data --keep-going
tools/experiment --run "$RUN" --resume --gpus 0,1 --wait-for-gpu 60 --retry-oom --keep-going
```

把样本数、训练步数、掩膜策略等身份设置写在首条命令中。VisA 全库在首条加 `--skip-unsupported`。使用旧的短缺掩膜库时，可按需要显式选 `--mask-policy cycle`。数据准备只用 CPU。检查失败清单后再开始 GPU 任务。GPU 等待单位为分钟，默认不等待。选中的卡都达不到门槛时，控制器暂停本次执行并以 75 退出，`--keep-going` 也不会把未开始的其他品类全记为失败。空出 GPU 后可以重试。

### 恢复和更换代码

```bash
# 单独恢复某一类
tools/experiment --run "$RUN/grid" --resume --gpus 0,1 --wait-for-gpu 60
# 从源码仓库显式升级未完成的单类，或把路径换成整个本机批次
tools/experiment --run "$RUN/grid" --resume --refresh-code --gpus 0,1 --wait-for-gpu 60
# 回到整批，核验所有回执，继续尚未完成的任务
tools/experiment --run "$RUN" --resume --gpus 0,1 --wait-for-gpu 60 --keep-going
```

新批次自动恢复原有成员和本机显式设置。分片保留原来的 `--worker` 和 `--plan`。已经签发的分片不接受升级。已完成品类只核验，不重训、不换快照。已完成的独立运行不能刷新。旧 v3 批次缺少子目录的 code 链接时，可以从新源码直接恢复该品类，入口按照计划中的快照 ID 查找父批次的 code_versions。既有批次仍由其冻结的历史入口接管，若要迁移到新逻辑，须从源码显式升级。不要在同一批次同时启动两次代码刷新。

默认按完整快照和各阶段使用记录比较。确认只想比较不同生成实现时，可在批次发布和收集时显式传 `--allow-mixed-generation`。生成实现以外的代码、配置、协议和预算必须一致。汇总的 `SUMMARY.md` 和 `summary.json` 列出每个品类、阶段及实际使用的快照。旧结果缺少快照证明时不能跨版本放宽。此开关不能把不同评估器或不同数据集拼在一起。

新任务的回执以运行目录为基准保存文件位置。移动时保留整批目录和相对软链接，数据根目录、模型、外部软链接的目标路径仍须有效。旧绝对路径回执在原位置兼容。旧任务已经写入文件内部的外部引用不会被自动重写。

## 多品类和多机

```bash
# 本机多卡，一次运行所有可训练品类
tools/experiment --run "$OUTPUT_ROOT/visa-all" --dataset visa --categories all \
  --skip-unsupported --gpus 0,1 --wait-for-gpu 60

# 调度端生成分片任务。将 dispatch.json 和 dispatch-code.zip 一起复制到各工作机
tools/experiment --run "$OUTPUT_ROOT/dispatch" --dataset mvtec \
  --categories grid leather capsule screw --export-workers 2

# 两台工作机分别执行对应的一条。数据在各自主机上按本机路径配置
tools/experiment --run "$OUTPUT_ROOT/node0" --plan "$PLAN" --worker 0/2 --gpus 0,1 --wait-for-gpu 60
tools/experiment --run "$OUTPUT_ROOT/node1" --plan "$PLAN" --worker 1/2 --gpus 0,1 --wait-for-gpu 60

# 取回每个 worker-N.json，在汇总端合并
tools/experiment --run "$OUTPUT_ROOT/comparison" --collect "$NODE0_RESULT" "$NODE1_RESULT"
```

分片按品类轮转，不要求共享存储。工作机从可信的 `dispatch-code.zip` 导入代码，并核对分片计划声明的快照 ID。无需检出相同提交。两个文件必须放在一起，工作机仍须配好对应版本的依赖与数据。任务清单保留种子、预算和标签，主机路径、卡号和运行阶段由各机设置。配对计划的工作机也需传 `--conditions-from` 指定本地存档。可共享磁盘时也可各自指定相同的 `--categories` 和不同的 `--worker`，不需要先导出。无调度后台服务，入口不会主动登录或上传数据。只执行部分阶段时，完成 report 才会生成结果包。

汇总核对每个分片的清单校验和、分配范围、协议、种子和覆盖率，拒绝重复、缺失和混用。结果保存为 `SUMMARY.md`、`summary.json` 和 `summary-seeds.csv`。先按种子计算各品类的等权均值，再报告跨种子均值和样本标准差。单缺陷品类只从分类分母中剔除。结果包用于检测意外改动，不能替代生产端保存的完整权重和预测。


### 完成状态和只读复核

```bash
# 完整汇总或部分汇总，均不调度任务
tools/experiment --run "$RUN" --verify-batch
tools/experiment --run "$RUN" --verify-batch --allow-partial

# 重新提供原 worker 包，额外比对产生汇总的分片内容
tools/experiment --run "$RUN" --collect "$NODE0_RESULT" "$NODE1_RESULT"
```

- 单品类和批次成员共用一条核验路径。先验证 `workflow/report.json` 绑定的当前计划、快照、阶段和完整报告输出，再验证实验设置和全部历史任务。即使只指定 `--stages data`，已完成结果也不跳过回执。文件缺失、损坏或哈希不符时，先保留现场，根据报错恢复对应回执或产物，避免把未核验的报告当作完成标志。
- 已完成运行收到 `--resume --refresh-code` 会明确打印跳过刷新，保留原计划和快照。混合进度的批次中只刷新未完成品类。核验使用该运行的冻结代码身份，当前工作树的无关提交不会使历史结果失效。旧快照从新入口恢复时，会先检查已发布报告，再将执行交还冻结版本。
- 完整汇总在表格、Markdown、JSON 写完后发布 `batch-receipt.json`，部分结果单独发布 `partial-batch-receipt.json` 并列出缺失品类。回执绑定输入分片摘要、品类报告、汇总文件及存在的本地批次设置。接收旧格式分片时可核对的信息以原包内容为限。提交回执使用校验和检测意外修改，不能证明不可信来源的真实性。
- `--verify-batch` 适合汇总端，只检查回执及本地绑定文件，不要求原训练目录。重新 `--collect` 会再核对传入的原始 worker 包。已有汇总仅在重新生成的内容完全一致时补回执，发现变化则拒绝覆盖。需要重新汇总不同进度时使用新目录。要在生产机检查中间权重、缓存和各任务输出，对本机批次或单品类使用 `--resume`。

### 失败和部分汇总

`--keep-going` 在某品类失败后继续其他品类。命令最终仍返回失败。单机失败清单位于 `batch-failures.json`，分片各自写 `batch-failures-编号.json`。修复后按原分片加 `--resume`。

`--collect` 拒绝遗漏。显式增加 `--allow-partial` 才可汇总已有完整品类，结果为 `partial-SUMMARY.md`、`partial-summary.json` 和 `partial-summary-seeds.csv`，缺失品类列入清单。重复分片、校验失败、混合协议或品类内缺种子仍会报错。建议不同进度的部分结果使用不同的新目录。
