# 仓库结构与运行约定

[快速上手](QUICKSTART.md) · [产品评测](PRODUCT_BENCHMARK.md) · [回归记录](../results/20261222-architecture/README.md) · [历史命令](../historical/README.md)

## 从哪里开始改

| 任务 | 入口 | 约束 |
|---|---|---|
| 修改哈希、原子写入、图像操作、几何常量 | [core](../src/crisp_qwen/core) | 模块导入时不初始化深度学习环境。张量写入在调用时加载运行库 |
| 新增相同格式的数据集 | [configs/datasets](../configs/datasets) | 使用独立的 JSON 描述。新数据不应改动 ZJU 的固定划分 |
| 新增目录布局 | [data/adapters](../src/crisp_qwen/data/adapters) 与 [registry.py](../src/crisp_qwen/workflow/registry.py) | 每个布局提供 configure、units 和 jobs。多品类发现另提供 discover。若新增子进程入口，登记到相应组件的脚本清单，并提供独立准备、导出与核验 |
| 修改配对和入库 | [掩膜规则](../src/crisp_qwen/data/masks/policy.py) 与 [来源](../src/crisp_qwen/data/adapters/anomalydiffusion.py) | 在 MASK_SOURCES 显式登记。原 CRISP 存档保留槽位顺序，缺文件时报错 |
| 新增模型适配器 | [权重注册表](../src/crisp_qwen/generation/adapters/registry.py) | 用按需加载的模块和类登记。独立 LoRA 不会初始化 tail、联合 token、私有分支或 Muon |
| 修改生成任务或评测器 | [生成计划](../src/crisp_qwen/generation/spec.py) · [原生协议](../src/crisp_qwen/evaluation/native/spec.py) · [ZJU 协议](../src/crisp_qwen/evaluation/zju/spec.py) | 在轻量 spec 里声明任务和参数，训练与推理在独立进程里执行 |
| 修改执行方式 | [调度器](../src/crisp_qwen/workflow/executors/local.py) 与 [组件组合](../src/crisp_qwen/workflow/registry.py) | 执行器注册在 Components.executor，接收有依赖顺序的任务组，负责设备、日志、退出和回执 |
| 修改 T2I 掩膜研究或分析 | [research/t2i](../research/t2i) · [analysis](../analysis) | 研究可以依赖库，库不得反向导入研究。独立研究脚本不自动获得主工作流的运行保护 |

库位于 [src/crisp_qwen](../src/crisp_qwen)，命令行兼容入口位于 [scripts](../scripts)，版本化结果位于 [results](../results)。上游材料位于 [third_party](../third_party) 和 [official](../official)。从源码运行时，Python 库使用 `PYTHONPATH=src:.`，脚本入口会自动设置路径。旧脚本的平铺 Python 导入名随[历史版本](../historical/README.md)保留。

[依赖测试](../tests/test_architecture.py)同时检查模块级与函数内的静态导入、直接及间接环路、轻量入口和锁定的预演命令。动态注册项还需通过相应执行路径的运行测试。生产计划应通过 [tools/experiment](../tools/experiment) 启动。

## 决策 1 · 让运行绑定自己的代码

[快照实现](../src/crisp_qwen/workflow/snapshot.py)从注册的入口跟踪本地 Python 导入，包含包初始化文件、相关配置、启动器及 CRISP 原生依赖。首次执行先复制和验证，再重新进入快照。后续子进程从同一个目录读取脚本，启动前重新核对快照。批量任务共用一份，分片派发携带 `dispatch.json` 和 `dispatch-code.zip`。只运行来自可信调度端的代码包，哈希用于发现意外改动。

```text
run/
  code -> code_versions/<id>   当前快照及 manifest.json
  experiment.json             v3 运行身份与 code_history
  workflow/                   每个任务的日志、输出哈希和快照 ID
  units/                      产品数据、训练和渲染
  sets/                       成图、掩膜、底图和清单
  eval/                       分类与定位输入、权重和预测
```

快照 ID 来自按路径排序的文件哈希。Git 提交与工作区状态单独保留作溯源。模型、数据、Python 依赖和编译运行时仍是外部资源。配置 `QWEN_MODEL` 可指定外部模型路径，默认使用源仓库的 `models/Qwen-Image-2.1`。共享存储上 `.snapshots` 可能是保留名，故使用 `code_versions`。

- 普通续跑使用 `tools/experiment --run "$RUN" --resume`。若快照本身损坏，请从备份恢复。
- 未完成的本机 v3 单项或批次确需升级时，在源仓库运行 `tools/experiment --run "$RUN" --resume --refresh-code`。先核验已有输出与设置，再切换快照。旧回执仍对应原快照，计划记录新旧 ID、变化文件、时间及请求阶段。报告列出实际使用的版本。已完成的单品类和批次均只核验，明确提示忽略刷新。已派发计划仍禁止原地更换代码。
- 旧计划维持原有约束。没有逐种子信息的旧日志继续按旧规则解析。需要旧依赖时使用对应标签。不同计划无法仅凭目录同名合并。
- 数据格式参考 [v3 计划](../configs/schemas/experiment-v3.json)、[产品导出清单](../configs/schemas/export-v1.json)和[原生评测结果行](../configs/schemas/result-v1.json)。

## 决策 2 · 让胜出权重始终对应训练进度

[共享存档逻辑](../src/crisp_qwen/evaluation/common/checkpoint.py)提供时间与轮次触发条件、主机端权重副本和赢家状态。[原生引擎](../src/crisp_qwen/evaluation/native/engine.py)以第一个最高分为准，把胜出权重与预测和当前进度一起保存。分类每 10 轮、定位每 50 轮，或距上次保存达到 5 分钟时，在轮末写入。最后一轮也保存。成功回放后才提交 `result.json`。没有完成标记时，不以散落的 `best.pt` 作为恢复依据。

旧原生中间存档若缺失赢家权重和输出，即使旁边有导出文件也无法证明对应关系。引擎在检查其他控制字段一致后保留 `last.legacy.pt`，从第 1 轮重算这一种子。新格式按保存点续跑。ZJU 分类沿用已签名的终轮和赢家契约，ZJU 定位按原协议只发布末轮。两类协议的采样、选轮和 CUDA Graph 捕获范围不同，保留各自数值循环。

## 决策 3 · 显存与并发

调度器通过 `nvidia-smi` 查询显存，设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，不加载 torch。默认预算为生成、缓存和渲染 20 GiB，定位 8 GiB，分类 4 GiB。历史任务回执记录的更高峰值会抬升该运行同类任务的门槛。可传 `--wait-for-gpu 15` 等待 15 分钟，或 `--retry-oom` 对支持恢复的显存不足任务重试一次。重试前再做准入检查，保留上次日志。

同用户、同临时目录的控制器共享预留记录。外部作业不受预留约束，检查通过后仍可能有别的程序抢先分配显存。GPU 接口不可用时只允许 CPU 阶段或预演。

## 组件和批次扩展约定

[注册表](../src/crisp_qwen/workflow/registry.py)定义数据、生成、评测与本机执行器的四个接口。适配器必须声明非空 `UNIT_FORMAT`，生成器和评测器必须各自用 `unit_format` 显式声明同一格式。缺失、空白或不匹配都在组装任务前失败。注册表的 GENERATORS、EVALUATORS 和 EXECUTORS 可独立选择。生成与执行器提供 `scripts`，数据与评测模块提供 `SCRIPTS`。任务清单在启动前全部构造一次，未声明的脚本会中止计划。用绝对导入，动态模块还要提供明确入口和执行测试。生成器默认预算在 [generation.json](../configs/generation.json)。

- 新实验选项在 [settings.py](../src/crisp_qwen/workflow/settings.py) 的 PORTABLE、LOCAL 或 RUNTIME 里选一项。可移植设置随派发包走，本地地址和品类在机器上解析，运行控制不写进实验身份。任何未分类字段都会被拒绝。
- 新掩膜来源在 [MASK_SOURCES](../src/crisp_qwen/data/adapters/anomalydiffusion.py) 中登记，由 JSON 的 mask_source 选择。提供有序样本与库存信息，保留稳定的来源、编号和掩膜审计。导出中的 `verify_lora(job)` 负责 Qwen 权重关联，`export(..., verify=...)` 供其他生成器提供自己的核验实现。替换核验后仍会校验逐张条件与输出。
- 支持批量汇总的评测器须在品类目录发布 `native.json`、`native-seeds.csv` 和 `REPORT.md`，三个文件均列入 report 任务输出。JSON 含 category、protocol、rows、plan_sha、seeds_sha。protocol 记录方法、配对、种子、预算、数据配置和运行代码身份。rows 每个品类、方法、种子恰有一行，字段参见[结果约定](../configs/schemas/result-v1.json)。单缺陷品类不提交分类指标。
- 汇总先核对回执，再检查协议、分片、阶段身份和种子组合。[跨生成版本规则](../src/crisp_qwen/workflow/comparability.py)默认保护未识别的文件。新增生成组件若要跨版本比较，先评估可排除的最小范围。不可排除数据、评测、核心库或上游 CRISP 依赖。

[批次恢复、显存等待和迁移示例](PRODUCT_BENCHMARK.md)
