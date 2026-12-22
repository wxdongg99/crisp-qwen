# Grid 与 Leather 的五种子配对评测

这里保存 2026-12-21 的下游实验与复算程序，匹配 `new_crisp` 提交 `0ae8fc3`。两个品类各有 5 种缺陷，每种 500 张生成图。新实验请使用[五种子配对入口](../../docs/PRODUCT_BENCHMARK.md)。这里的历史命令继续可用。面板、训练和指标计算现与[通用评测模块](../../src/crisp_qwen/evaluation/native)共享实现。

## 从已有实验复算

从 Qwen 仓库根目录设置环境。`RUN` 指向含 `packed`、`results` 和 `checks` 的完整实验目录。汇总使用 CPU，输出位置须为新目录。程序复查选轮、权重与预测哈希、种子配对、类别次序、训练序列、评测图和逐图标注。

```bash
source configs/paths.env
export PYTHONPATH="$QWEN_REPO/src:$QWEN_REPO:$CRISP_REPO"
REVIEW="$QWEN_REPO/analysis/mvtec_transfer"
CUDA_VISIBLE_DEVICES="" "$CRISP_PYTHON" "$REVIEW/compare.py" \
  --root "$RUN" --out "$RUN/review"
```

`seeds.csv` 同时保留选中轮和末轮。`changes.csv` 逐种子计算 Qwen 减 CRISP 的百分点差和分类正误转换。`defects.csv` 中每个缺陷的定位 AP 使用该缺陷的真实图和同一品类全部正常评测图。`epochs.csv` 记录每轮损失、选轮分数和最终选择。两品类等权时先对每个种子求两个品类的算术平均，再对五个结果求样本标准差。

## 复现训练

需预先安装 CRISP 环境并缓存 ImageNet ResNet34 权重。以下目录位于独立工作目录中。

- `crisp/` 是上游代码快照，包含原版 `train-classification.py`、`train-localization.py`、`ldm/` 和 `unet_utils/`。
- `inputs/<品类>/mvtec-input/<品类>/` 是原图或等价的 MVTec 视图。正式实验按编号排序，缺陷前 1/3 向下取整给生成器训练，余下全部用于下游，测试正常图全部保留。
- `baseline/<品类>/<缺陷>/{image,mask,ori}` 和 `qwen/<品类>/<缺陷>/{image,mask,ori}` 使用相同的 500 个序号、掩膜和底图。前者来自 CRISP 存档，后者是 Qwen 对齐 JPEG 压缩条件的评测副本。原始无损图单独存放。
- `checks/classes.json` 保存共同标签次序，避免文件系统枚举顺序改变类别。实验使用 Grid 的 `thread, metal_contamination, glue, bent, broken` 和 Leather 的 `fold, glue, poke, color, cut`。

下例在准备好上述条件的新工作目录中执行一个分类与一个定位任务。对另一个品类、另一个生成器和其他种子重复相同命令。种子为 0、1、7、19、42，两个生成器须使用同一份代码、环境与设备类型。每次训练和独立回放只暴露一张显卡。

```bash
cd "$RUN"
export PYTHONPATH="$QWEN_REPO/src:$QWEN_REPO:$RUN/crisp"
export CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
"$CRISP_PYTHON" "$REVIEW/panel.py" grid baseline
"$CRISP_PYTHON" "$REVIEW/paired.py" cls grid baseline 0
"$CRISP_PYTHON" "$REVIEW/paired.py" loc grid baseline 0
"$CRISP_PYTHON" "$REVIEW/replay.py" cls-grid-baseline-0 loc-grid-baseline-0
```

## 计算与核验

- [panel.py](panel.py) 从原生加载器取得测试图，按冻结类别次序组织输入。分类每轮 12,500 张，定位每轮 500 张。后者复现原 DataLoader 的 16 个进程、按批轮转和每个进程的随机序列。每轮保留最后 4 张的小批次。
- [paired.py](paired.py) 用原脚本模型、初始化和普通 FP32 Adam。CUDA Graph 捕获前向和反向传播，优化器更新与学习率变化仍在图外执行。分类 30 轮，定位 200 轮，批大小 8，初始学习率 1e-4，在各自总轮数的 80% 和 90% 处乘 0.2。原 CUDA 算子的浮点累加不保证逐比特确定。
- [pixel_metrics.py](pixel_metrics.py) 用分数排序和同分计数求像素指标，按原脚本区分像素二值化与连通域定义。首轮和选中轮必须与 sklearn 及 CRISP 的 PRO 复算结果吻合。
- [replay.py](replay.py) 重新加载每份最佳权重，直接调用上游的 `test()`。分类以 Top-1 选轮，定位以 AUROC-I、AUROC-P、AP-P、PRO 四项之和选轮。并列保留较早轮次。评测数据参与了选轮，属于选轮集成绩。
- 正式实验的代码快照和原始回执保留在实验目录中。本目录是整理后的版本，去掉了远程调度逻辑。不要用整理后的脚本接续不同版本的断点。
