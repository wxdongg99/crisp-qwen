# ZJU 训练、渲染和统一评测

[一键入口与分段命令](QUICKSTART.md)适用于新的独立 LoRA 实验。下文为底层命令，已有完整工作流回执时无需重复运行。先在仓库根目录复制 [路径模板](../configs/paths.env.example) 到 `configs/paths.env`，按机器填写两个 Python 环境、原始数据和输出位置。这个本地文件已被 Git 忽略。训练和采样使用固定版本的 Qwen 环境，分类和定位使用 CRISP 环境。

新实验使用统一的 ZJU PNG 数据集，按目标布种独立训练 LoRA。先读[Img2Img 训练与数据流](ZJU_IMG2IMG_FLOW.md)，其中包含从原图配对到按类别切换权重的命令。[Q95 对照](../results/20261216-zju-q95/README.md)沿用历史清单和对应 VAE，复现时请另建目录。

## 接入一个新实验

|需求|改动位置|应保持的约束|
|---|---|---|
|新增流匹配训练方式|[zju_adapters.py](../src/crisp_qwen/generation/adapters/registry.py) 的 ADAPTERS，必要时提供新的权重读写|样本顺序、验证时间点、裁剪、恢复和回执仍由公共训练入口管理|
|新增图像生成策略|[zju_render.py](../src/crisp_qwen/generation/qwen/render.py) 的采样函数及批次描述，旧 CLI 只负责准备参数和记录|相同种子与批次，分支数或缓存回放检查，固定目标类别|
|新增其他生成器|[zju_sets.py](../scripts/zju_sets.py) 中产生有序的行、图像和原底图的迭代器|完整四类编号、每个掩膜和底图对应关系、原始来源、图像哈希以及测试集排重|
|调整分类或定位预算|[运行配置说明](ZJU_MAINTENANCE.md) 中列出的模板|在准备新目录前修改。不要对已完成的实验就地修改协议|

[训练入口](../scripts/train_zju_lfp.py) 只处理共同的更新步骤，LoRA 和 DiT tail 各自负责参数、默认学习率、缓存约束及前向准备。紧凑增量是存储选项，按布种路由是样本与权重选择逻辑。文本向量训练直接更新编码器输入，有单独的训练入口，批量推理复用同一个渲染循环。Qwen 原生任意分辨率、CPU offload 单图示例保留原接口。

[zju_cfg.py](../scripts/zju_cfg.py) 支持共享权重、tokens 和独立布种权重。旧命令 render_zju_tail.py 仍可用。适配器负责选择提示词、文本钩子和载入权重，RenderSpec 保存采样设置。新渲染使用 v2 run.json，显式记录 adapter、guidance、vae，每张记录写入 setting。只有兼容历史数据时才根据旧字段推断。新增权重若需要新的序列化或特有的统计校验，还需添加相应的读写和核验方法。

## 从渲染结果构建数据集

新入口要求完整编号。普通预览不能冒充完整训练集。默认独立 LoRA 完成全量生成后，沿用[训练指南](ZJU_IMG2IMG_FLOW.md)的 `RUN`。在同一目录准备评测所需的正常图，并将生成图导入命名数据集。若已有对应的 `probe` 目录，可跳过 `zju_probe_data.py`。

```bash
PILOT_RUN="$RUN/pilot"
"$QWEN_PYTHON" scripts/check_zju_cohort.py --native "$ZJU_NATIVE" --small "$ZJU_SMALL" \
  --data "$RUN/data" --output "$RUN/checks/bank.json"
"$QWEN_PYTHON" scripts/zju_probe_data.py --data "$RUN/pilot/data" --small "$ZJU_SMALL" \
  --raw "$ZJU_RAW" --dest "$RUN/pilot/probe"
"$CRISP_PYTHON" scripts/zju_sets.py --data "$RUN/data" \
  --render "$RUN"/render/gpu* --setting cfg-3 --dest "$RUN/sets/qwen_lora"
```

下面是 **tail 对照**，假设已按[布种模型说明](../results/20261216-zju-patterns/README.md)导出四组参数，并已准备[混合正常底图](../results/20261216-zju-mask500/README.md)。只有生成全量数据时才执行第一条渲染命令。若已经有完整输出，可直接执行导入。分片运行可在 `--render` 后列出全部分片目录。

```bash
source configs/paths.env
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/zju_cfg.py \
  --pattern-root "$PATTERN_RUN/inference" --data "$RUN/data" --bank "$PATTERN_RUN/bank.npz" \
  --dest "$PATTERN_RUN/full" --cfg 3/1 --full

"$CRISP_PYTHON" scripts/zju_sets.py --data "$RUN/data" \
  --render "$PATTERN_RUN/full" --setting cfg-3-1 --dest "$RUN/sets/routed-tail"
```

对 LoRA、文本反推及全局 CFG 使用同一导入命令，设置名为实际文件夹名，例如 `cfg-3`。已经组装过的 CFG 3/4/5 数据可以继续用原 [full-bank 协议](../results/20261215-zju-cfg345/README.md)。协议中的 `reference` 指定历史参考、训练条件和字节比对要求。移除该字段可建立没有指定参考的新实验。对于旧协议，[冻结的渲染参数](../configs/legacy_render.json) 保留原比对标准。

LDM 输入目录需含 `fabric/<布种>/{image,mask,ori}/<编号>.jpg` 或 PNG。掩膜先按原来的二值化规则比较。默认要求底图解码像素相同。如果原脚本对 JPEG 底图做过重编码，先用原始正常图生成配对证明，再提供 `--ori-index`。程序校验文件 SHA-256、底图 ID 和布种，将原始指纹记录在清单中，默认使用标准底图作负样本。只有复算历史实验才使用 `--base-policy source`。核验文件分别报告导入前后的像素差异组数。没有可靠采样种子时写入 JSON null。

```bash
source configs/paths.env
"$CRISP_PYTHON" scripts/audit_zju_backgrounds.py --small "$CRISP_RUN/data" --raw "$ZJU_RAW" \
  --generated "$LDM_DATASET" --output "$OUTPUT_ROOT/ldm-ori.csv"
"$CRISP_PYTHON" scripts/zju_sets.py --data "$RUN/data" --ldm "$LDM_DATASET" \
  --ori-index "$OUTPUT_ROOT/ldm-ori.csv" --dest "$RUN/sets/ldm-normal"
```

每个独立目录都有 `manifest.json`、`verified.json` 和 `fabric/`。清单保存逐图编号、类别、种子、像素和文件哈希。核验文件负责版本、来源、采样档位及原始清单哈希。导入在临时目录完成，全部校验通过后才发布。命名数据集与旧多档目录共用 GeneratedSet 读入口，评测不再检查生成器优化器和权重步数。

## 使用同一份数据做分类和定位

**主表固定末轮。** 分类只用 010–018 共 36 张缺陷图。定位另配 36 张独立正常图，主指标为四布种等权平均 AP、小缺陷 AP 和 PRO。小缺陷指原图面积占比不超过 20%，面积分组共用全部 36 张正常图。总体 AP-P、AUROC-P、F1-P 和图像 AUROC 同时保留。完整的 48 张分类和 48+36 定位放在补充报告中。详见[分类口径和最高轮差值](../results/20261218-zju-classification/README.md)。

新配对使用 Lanczos 缩放独立正常图，与标准 PNG 一致。对照旧数据时，在 `zju_pairs.py` 上显式加 `--normal-resample bicubic`。后续准备 `probe` 自动沿用配对清单的设置。没有缩放字段的历史清单按双三次处理。

对同一套混合底图跑多个方法，第一组保留底图对照，其余方法在分类准备命令用 `--no-base` 替换 `--include-base`，并省略对应的 `--control`。`--match-classifier` 从同一套生成数据已经冻结的分类输入读取种子及留出图、正常图哈希。这样两个任务共享种子，无需先导 LoRA 结果。定位仍记录完整初始化哈希，跨方法汇总会核对。复现旧定位协议时省略该参数，仍需原先导实验的初始化记录。

下例以独立 LoRA 为例，使用上文设置的 `PILOT_RUN="$RUN/pilot"`。比较其它数据集时，把 `DATASET` 改为相应的目录，并指定对应的 `PILOT_RUN`，输出路径要保持独立。也可分别传入 `--protocol` 指定分类或定位模板。修改掩膜总量时，预处理、投影、渲染和导入使用同一份自定义协议。

```bash
export CUDA_VISIBLE_DEVICES=0
PILOT_RUN="$RUN/pilot"
DATASET="$RUN/sets/qwen_lora"
EVALUATION="$RUN/eval/$(basename "$DATASET")"

"$CRISP_PYTHON" scripts/zju_classification.py --set "$DATASET" --pilot "$PILOT_RUN" --out "$EVALUATION/cls" --include-base
"$QWEN_PYTHON" scripts/check_zju_cohort.py --native "$ZJU_NATIVE" --small "$ZJU_SMALL" \
  --data "$RUN/data" --set "$DATASET" --control "$EVALUATION/cls/inputs/base.npy" \
  --output "$RUN/checks/$(basename "$DATASET").json"
"$CRISP_PYTHON" scripts/train_zju_classifier.py --root "$EVALUATION/cls" --worker 0
"$CRISP_PYTHON" scripts/verify_zju_classifier.py --root "$EVALUATION/cls" --pilot "$PILOT_RUN" --also-cpu

PYTHONPATH="$CRISP_REPO" "$CRISP_PYTHON" scripts/zju_full_detector.py \
  --set "$DATASET" --root "$EVALUATION/loc" --pilot "$PILOT_RUN" --worker 0 \
  --match-classifier "$EVALUATION/cls"
PYTHONPATH="$CRISP_REPO" "$CRISP_PYTHON" scripts/verify_zju_full.py localization \
  --root "$EVALUATION/loc" --pilot "$PILOT_RUN" --replay
"$QWEN_PYTHON" scripts/summarize_zju_mixed.py --root "$RUN" --methods "$(basename "$DATASET")"
```

在同一实验根目录下按[配对协议](../results/20261216-zju-q95/README.md)保存检查文件、各方法的 `eval/<方法>/cls` 和 `eval/<方法>/loc` 后，可以用 `summarize_zju_mixed.py --out 新目录` 重新生成汇总，保留历史文件。上面的单组示例直接查看各自的 `summary.csv` 与 `localization_summary.csv` 即可。

## 恢复和兼容

新运行使用 [zju_run.py](../src/crisp_qwen/core/records.py) 记录版本、身份和代码提交。渲染仍兼容 `launch.json` 及原来的三种记录。训练保留 `latest` 与整目录快照，分类和定位共用任务锁队列。格式不同的状态各自验证，旧文件无需批量改写。

- 只用相同设置加 `--resume`。已登记图像的哈希或条件不匹配会拒绝续跑。
- PNG 已落盘但尚未入账时，旧图保留为 `.orphan-*`，按原批次重新生成。未写完的 JSONL 尾行保留为 `.partial-*`，中间坏行不会跳过。完整结果的记录哈希受保护。
- 先导定位、尺寸分析和原始评分逻辑放在 [legacy](../scripts/legacy)，旧入口与历史脚本的导入名保留。先导定位器和全量定位器的上采样反向有差异，保持分开。两个画廊共用记录核验及原子写入。版本对照面板与类别路由面板保留不同模板，后者可用 `--reference` 选择对照，也可以省略。

历史回放和这轮的验证范围集中记录在[维护说明](ZJU_MAINTENANCE.md)。三组正式评测按 [Q95 协议](../results/20261216-zju-q95/README.md) 单独记录。


### 按种子分配到不同机器

`train_zju_classifier.py` 和 `zju_full_detector.py` 可把原命令的 `--worker 0` 换成 `--seed 42`。这会执行冻结协议中属于种子 42 的所有方法。未登记的种子和已被占用的任务会报错。多个定位进程可以同时传入相同的 `--set` 和 `--match-classifier`。绑定协议时等待锁，随后核对已绑定的输入。两个工作进程共享同一套任务锁时继续使用 `--worker 0` 与 `--worker 1`，闲置时可以领取另一半的任务。跨主机复制同一份输入、测试样本和协议，收齐每个种子的结果后再核验。分类器通过命令行入口在单独的 CUDA 流中捕获训练图。
