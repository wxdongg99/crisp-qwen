# ZJU 训练、渲染和统一评测

先在仓库根目录复制 [路径模板](../configs/paths.env.example) 到 `configs/paths.env`，按机器填写两个 Python 环境、原始数据和输出位置。这个本地文件已被 Git 忽略。训练和采样使用固定版本的 Qwen 环境，分类和定位使用 CRISP 环境。

新实验使用 [Q95 标准正常底图](ZJU_Q95.md)。历史重放使用当时的清单和对应 VAE，不要覆盖旧目录。

## 接入一个新实验

|需求|改动位置|应保持的约束|
|---|---|---|
|新增流匹配训练方式|[zju_adapters.py](../scripts/zju_adapters.py) 的 ADAPTERS，必要时提供新的权重读写|样本顺序、验证时间点、裁剪、恢复和回执仍由公共训练入口管理|
|新增图像生成策略|[zju_render.py](../scripts/zju_render.py) 的采样函数及批次描述，旧 CLI 只负责准备参数和记录|相同种子与批次，分支数或缓存回放检查，固定目标类别|
|新增其他生成器|[zju_sets.py](../scripts/zju_sets.py) 中产生有序的行、图像和原底图的迭代器|完整四类编号、每个掩膜和底图对应关系、原始来源、图像哈希以及测试集排重|
|调整分类或定位预算|[运行配置说明](ZJU_MAINTENANCE.md) 中列出的模板|在准备新目录前修改。不要对已完成的实验就地修改协议|

[训练入口](../scripts/train_zju_lfp.py) 只处理共同的更新步骤，LoRA 和 DiT tail 各自负责参数、默认学习率、缓存约束及前向准备。紧凑增量是存储选项，按布种路由是样本与权重选择逻辑。文本向量训练直接更新编码器输入，有单独的训练入口，批量推理复用同一个渲染循环。Qwen 原生任意分辨率、CPU offload 单图示例保留原接口。

[zju_cfg.py](../scripts/zju_cfg.py) 支持共享权重、tokens 和独立布种权重。旧命令 render_zju_tail.py 仍可用。适配器负责选择提示词、文本钩子和载入权重，RenderSpec 保存采样设置。新渲染使用 v2 run.json，显式记录 adapter、guidance、vae，每张记录写入 setting。只有兼容历史数据时才根据旧字段推断。新增权重若需要新的序列化或特有的统计校验，还需添加相应的读写和核验方法。

## 从渲染结果构建数据集

新入口要求完整编号。普通预览不能冒充完整训练集。示例假设已按[布种模型说明](ZJU_PATTERNS.md)导出四组参数，并已准备[混合正常底图](ZJU_MASK500.md)。只有生成全量数据时才执行第一条渲染命令。若已经有完整输出，可直接执行导入。分片运行可在 `--render` 后列出全部分片目录。

```bash
source configs/paths.env
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/zju_cfg.py \
  --pattern-root "$PATTERN_RUN/inference" --data "$MIXED_RUN/data" --bank "$PATTERN_RUN/bank.npz" \
  --dest "$PATTERN_RUN/full" --cfg 3/1 --full

"$CRISP_PYTHON" scripts/zju_sets.py --data "$MIXED_RUN/data" \
  --render "$PATTERN_RUN/full" --setting cfg-3-1 --dest "$OUTPUT_ROOT/sets/routed-tail"
```

对 LoRA、文本反推及全局 CFG 使用同一导入命令，设置名为实际文件夹名，例如 `cfg-3`。已经组装过的 CFG 3/4/5 数据可以继续用原 [full-bank 协议](ZJU_CFG345.md)。协议中的 `reference` 指定历史参考、训练条件和字节比对要求。移除该字段可建立没有指定参考的新实验。对于旧协议，[冻结的渲染参数](../configs/legacy_render.json) 保留原比对标准。

LDM 输入目录需含 `fabric/<布种>/{image,mask,ori}/<编号>.jpg` 或 PNG。掩膜先按原来的二值化规则比较。默认要求底图解码像素相同。如果原脚本对 JPEG 底图做过重编码，先用原始正常图生成配对证明，再提供 `--ori-index`。程序校验文件 SHA-256、底图 ID 和布种，将原始指纹记录在清单中，默认使用标准底图作负样本。只有复算历史实验才使用 `--base-policy source`。核验文件分别报告导入前后的像素差异组数。没有可靠采样种子时写入 JSON null。

```bash
source configs/paths.env
"$CRISP_PYTHON" scripts/audit_zju_backgrounds.py --small "$CRISP_RUN/data" --raw "$ZJU_RAW" \
  --generated "$LDM_DATASET" --output "$OUTPUT_ROOT/ldm-ori.csv"
"$CRISP_PYTHON" scripts/zju_sets.py --data "$MIXED_RUN/data" --ldm "$LDM_DATASET" \
  --ori-index "$OUTPUT_ROOT/ldm-ori.csv" --dest "$OUTPUT_ROOT/sets/ldm-normal"
```

每个独立目录都有 `manifest.json`、`verified.json` 和 `fabric/`。清单保存逐图编号、类别、种子、像素和文件哈希。核验文件负责版本、来源、采样档位及原始清单哈希。导入在临时目录完成，全部校验通过后才发布。命名数据集与旧多档目录共用 GeneratedSet 读入口，评测不再检查生成器优化器和权重步数。

## 使用同一份数据做分类和定位

把 `DATASET` 改为需要评测的目录，输出路径要保持独立。也可分别传入 `--protocol` 指定分类或定位模板。修改掩膜总量时，预处理、投影、渲染和导入使用同一份自定义协议。

```bash
source configs/paths.env
export CUDA_VISIBLE_DEVICES=0
DATASET="$OUTPUT_ROOT/sets/routed-tail"
EVALUATION="$OUTPUT_ROOT/eval/$(basename "$DATASET")"

"$CRISP_PYTHON" scripts/zju_classification.py --set "$DATASET" --pilot "$PILOT_RUN" --out "$EVALUATION/classification"
"$CRISP_PYTHON" scripts/train_zju_classifier.py --root "$EVALUATION/classification" --worker 0
"$CRISP_PYTHON" scripts/verify_zju_classifier.py --root "$EVALUATION/classification" --pilot "$PILOT_RUN" --also-cpu

PYTHONPATH="$CRISP_REPO" "$CRISP_PYTHON" scripts/zju_full_detector.py \
  --set "$DATASET" --root "$EVALUATION/detector" --pilot "$PILOT_RUN" --worker 0
PYTHONPATH="$CRISP_REPO" "$CRISP_PYTHON" scripts/verify_zju_full.py localization \
  --root "$EVALUATION/detector" --pilot "$PILOT_RUN" --replay
```

## 恢复和兼容

新运行使用 [zju_run.py](../scripts/zju_run.py) 记录版本、身份和代码提交。渲染仍兼容 `launch.json` 及原来的三种记录。训练保留 `latest` 与整目录快照，分类和定位共用任务锁队列。格式不同的状态各自验证，旧文件无需批量改写。

- 只用相同设置加 `--resume`。已登记图像的哈希或条件不匹配会拒绝续跑。
- PNG 已落盘但尚未入账时，旧图保留为 `.orphan-*`，按原批次重新生成。未写完的 JSONL 尾行保留为 `.partial-*`，中间坏行不会跳过。完整结果的记录哈希受保护。
- 先导定位、尺寸分析和原始评分逻辑放在 [legacy](../scripts/legacy/)，旧入口与历史脚本的导入名保留。先导定位器和全量定位器的上采样反向有差异，保持分开。两个画廊共用记录核验及原子写入。版本对照面板与类别路由面板保留不同模板，后者可用 `--reference` 选择对照，也可以省略。

## 2026-12-16 回归范围

以 `49e5ae2` 为工作基线。以下是代码等价性和接口测试，不能用作新的完整实验成绩。

- LoRA 和 tail 各重跑 120 步。训练日志、验证记录、FP32 参数、优化器和随机状态一致。tail 权重文件字节相同。LoRA 256 个张量一致，文件头中的 target_modules 排列不同，文件哈希不同。
- 同一批 32 个条件分别重生成 LoRA 和分布种 tail，64 张 PNG 均与历史字节相同。先导同一输入的原始模型、LoRA、tokens 各两张也完全一致。
- 重建旧 CFG 三档 6,000 张图片的清单，与原件相同。20 个分类器、9 个定位器回放产生的 9 个结果文件逐字节相同。36 个先导定位器的历史统计和路由画廊也通过复核。
- 用每类前 16 个掩膜共 64 个条件，区域 CFG 3/1、4 个采样步，实际完成按布种加载、生成、导入、分类、定位和回放。另对 LDM Normal 20k 全部 2,000 组完成导入，248 组底图有重编码差异，全部通过配对证明。两个新数据集均仅做单种子、单轮回归，GPU 最终回放差值均为 0。
