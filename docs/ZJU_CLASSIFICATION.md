# ZJU 全量合成数据的四分类

本实验复用 [全量 CFG 实验](ZJU_CFG345.md)中的 AdamW 全图 2k 权重输出，评估 CFG 3、4、5 三档。类别的固定顺序为 pattern16、pattern17、pattern18、pattern19。这是布种分类，得分不能替代异常与正常的二分类，也不能说明模型学会了跨布种区分缺陷类型。

## 数据与对照

- 每档 4 种布各 500 张，合计 2,000 张，原始 PNG 转 RGB。训练不读掩膜，图像为 256 × 256，像素除以 255，不额外做 ImageNet 标准化或增广。按本机旧分类器的方式，每轮将每张图重复 5 次再随机打乱。
- 本轮增加同预算的正常底图对照。将每个生成样本换回它对应的正常底图，保留原布种标签和抽样顺序。2,000 个训练位置只有 16 张独立正常图，每种布 4 张，每张对应 125 个编号。该对照检查底纹本身可提供多少分类信息。
- **主评测**使用真实异常图 010–018，每种布 9 张，合计 36 张。排除训练生成器的 001–006 和验证生成器的 007–009。与定位评测中的 36 张真实异常图相同。
- **旧口径**单独报告真实异常图 007–018，每类 12 张共 48 张。其中 12 张用于生成器验证。旧评测选取真实测试集准确率最高的轮次，本轮只使用固定的最终权重。不能直接对比旧测试峰值。
- **底纹诊断**把分类器应用于另选的 36 张独立 normal.test，按其真实布种打分。还对主评测的 36 张异常图按 GT 区域做可见邻域插值，检查分类预测是否改变。插值不会恢复真实无缺陷图，可能有边缘线索或插值伪影。两个诊断都不参与训练或模型选择。

## 训练口径

[预设协议](../configs/zju_classification.json)使用 ImageNet 预训练 ResNet-34，把最终线性层替换为 4 类并微调整个网络。Adam，交叉熵，无标签平滑与权重衰减。各跑种子 0、1、7、19、42。每轮 10,000 个样本位置，batch 8，共 1,250 次更新。第 1–32 轮学习率 1e-4，第 33–36 轮 2e-5，第 37–40 轮 4e-6，总共 50,000 次更新。训练结束后一次性进行所有测试。

训练使用 FP32、channels-last、确定性模式、融合 Adam 与 CUDA Graph。数据加载到 GPU 后按预先复现的 DataLoader 索引取样。使用原有五个分类器种子对齐初始化和样本顺序。分类器的运行实现不同于旧逐图加载、逐轮测试的脚本，因此固定测试分母和选轮依据要分开记录。五种子标准差只反映分类器波动。相同测试图反复使用，不是五份独立测试集。

## 复现

在 Qwen 仓库根目录运行。使用与定位相同的 PyTorch 2.4.1、torchvision 0.19.1、NumPy、Pillow 和 scikit-learn 环境。`LPY` 指向该环境的 Python，`A` 指向 ZJU pilot，`F` 指向含 `sets/manifest.json` 和完整 CFG 图像目录的全量运行。预训练权重从本地 Torch Hub 缓存的 `resnet34-b627a593.pth` 读取，完整哈希见协议。训练前核验权重和数据指纹。

```bash
set -e
export CL="$F/classification"
mkdir "$CL"
cp configs/zju_classification.json "$CL/protocol.json"
"$LPY" -B scripts/zju_classification.py --full "$F" --pilot "$A" --out "$CL"
for gpu in 0 1; do
  CUDA_VISIBLE_DEVICES="$gpu" "$LPY" -B -u scripts/train_zju_classifier.py --root "$CL" --worker "$gpu" &
  pids[$gpu]=$!
done
wait "${pids[0]}"
wait "${pids[1]}"
CUDA_VISIBLE_DEVICES=0 "$LPY" -B -u scripts/verify_zju_classifier.py --root "$CL" --pilot "$A" --also-cpu
```

单卡可仅启动 worker 0。各工作进程通过文件锁领取任务，重复运行同一条训练命令会检查已完成的结果并从最近完整断点继续未完成任务。结果存放在 `runs/{cfg-3,cfg-4,cfg-5,base}/{seed}/`。每份包含训练断点、最终模型、120 行预测 logits 和汇总结果。120 行对应 48 张旧口径异常图、36 张独立正常图及 36 张主评测图的插值版本，主评测复用前 48 行中的 36 行。

核验脚本检查学习率轨迹、更新次数、BatchNorm 计数、模型与优化器、缓存、图像标签、采样顺序、预测和混淆矩阵。使用独立的预测回放和 scikit-learn 复算 macro-F1。`summary.csv` 为五种子均值和样本标准差，`per_seed.csv` 为逐种子结果，`predictions.csv` 与 `confusion.csv` 为逐图和混淆矩阵明细。准确率、召回率及 F1 字段为 0–1。
