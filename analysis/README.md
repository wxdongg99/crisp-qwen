# ZJU 分析代码

[验证损失与分层 LAR](../results/20261222-t2i-loss-lar/README.md)记录了按产品留出选步、逐层筛查和重新取噪声的复核。复算程序在 [research/t2i](../research/t2i)。

[Grid 与 Leather 的掩膜选步实验](../results/20261222-mvtec-t2i-classification/README.md)包含[掩膜配对](../research/t2i/t2i_matched.py)、[缺陷图核验与五种子分类](../research/t2i/t2i_classify.py)、[独立复算](../research/t2i/t2i_ab_report.py)和[离线图对页面](../research/t2i/t2i_ab_view.py)。

[vae](vae) 是持续维护的重建与纹理诊断代码，包含重建、指标、绘图、报告和同潜变量解码回放。它参加正常的代码审查、CPU 契约测试和格式检查。SHA256SUMS 只冻结 archive 中的历史脚本。

[mixed.py](mixed.py) 用三份全量清单和逐图编辑指标构建[同条件对照页](../results/20261216-zju-q95/README.md)。图片保留原文件，页面按相对路径读取。它和 vae 目录一样属于现行分析代码。

[validation.py](validation.py) 用固定末轮权重复算各类 007–018 的完整 48 张缺陷图。它核对原 36 张留出图和 36 张独立正常图的预测，并在新的目录保存结果。两个口径不能混合聚合。

[augmentation.py](augmentation.py) 读取四类独立训练的最终记录，按实际访问次数统计同一原图对应的像素重复率。先运行 `verify_lfp_training.py`，再执行 `PYTHONPATH=src:. "$QWEN_PYTHON" analysis/augmentation.py "$RUN/train"`。可传入多个训练目录。加 `--near` 会对实际使用过的每个增强行与对应原图计算灰度相关系数，给出达到 0.95 的数量及最接近的一组。常量图的相关系数未定义，单独计数。整图相关性会受到背景影响。无需 GPU 或重新编码。

[benchmark_augmentation.py](benchmark_augmentation.py) 用已有的 crisp-v2 清单计时，逐行核对 CPU 和 GPU 重建的 RGB、掩膜和变换参数。命令、计时范围和显存见 [GPU 增强实测](../results/20261218-zju-acceleration/README.md)。

[classification_balance.py](classification_balance.py) 比对同一生成输入库的各类掩膜面积、混淆矩阵和每张留出图的末轮预测，支持只做分类的实验。见[统一 PNG 对照](../results/20261218-zju-png-augmentation/README.md)。

[audit_extension.py](audit_extension.py) 检查延长训练的历史和优化器，[replay_loss.py](replay_loss.py) 用同一块 GPU 复算 FP32 权重，[loss_curves.py](loss_curves.py) 和 [loss_panel.html](loss_panel.html) 生成可交互页面。命令见 [8k 续训说明](../results/20261218-zju-lora-8k/README.md)。

[lora_budget.py](lora_budget.py) 对比[共享 8k 和独立 4 × 2k](../results/20261218-zju-equal-budget/README.md)。按种子和真实图编号计算正误转换、分类和定位差值、填平后保持原判的次数和正常图对照。

[joint_tokens.py](joint_tokens.py) 逐步核对共享 LoRA 与联合文本反推或共享加小分支的输入和调度，输出验证与训练曲线。[token_validation.py](token_validation.py) 固定同一份 LoRA 比较正确、原始和错配的布种 token。运行方式见[训练指南](../docs/ZJU_IMG2IMG_FLOW.md)。

[private_validation.py](private_validation.py) 用全部常驻的 PEFT 权重复算目标小分支、关闭小分支和循环错配三种条件。[private_edits.py](private_edits.py) 对现有的完整生成批次做相同条件的成图检查。用 Qwen 环境运行 `render`，用含 SciPy 和 scikit-learn 的 CRISP 环境运行 `measure`。

[holdout.py](holdout.py) 通过像素哈希匹配末轮分类预测和真实图定位分数，生成可按种子、布种和缺陷面积浏览的离线页。[cudnn_replay.py](cudnn_replay.py) 在同一张显卡上固定模型和批次，核对允许和禁用 cuDNN TF32 时的留出分类。运行示例见[小分支对照](../results/20261220-zju-routed/README.md)。

[MVTec 五种子对照](mvtec_transfer/README.md)保存 Grid 和 Leather 的配对训练、上游测试函数重放和逐种子统计。它使用独立的 30 轮分类和 200 轮定位选轮规则。

[t2i_masks.py](../research/t2i/t2i_masks.py) 在合成掩膜上检查边界、重复、面积分布和刚性对齐 IoU，并导出可用于 Img2Img 的候选掩膜。[训练和复算说明](../docs/T2I_MASKS.md)记录了对照条件。

[趋势与联合拐点](../results/20261222-t2i-trends/README.md)复用已存的 256 像素掩膜距离矩阵。[趋势评估](../research/t2i/t2i_trends.py)先锁定预测，再接入验证损失。[重采样](../research/t2i/t2i_trend_checks.py)检查投票和拐点的稳定性，[离线页面](../research/t2i/t2i_trend_view.py)展示误报、漏报、前后趋势和同种子样本。

[形状多样性与提前预警](../results/20261222-t2i-warning/README.md)使用 [t2i_diversity](../research/t2i/t2i_diversity.py) 计算逐种子距离，[t2i_warning](../research/t2i/t2i_warning.py) 固定预测，[复核程序](../research/t2i/t2i_warning_audit.py) 关联验证损失，再做[稳定性检验](../research/t2i/t2i_warning_stability.py)。[原页面入口](../research/t2i/t2i_dense_view.py)加 `--warning` 就可构建带联动曲线和预警点的第 03 节。

[每 10 步的分层研究](../results/20261221-t2i-dense/README.md)复用原始 LoRA 和训练探针。分开记录完整重跑、从原 600 步续跑和原始端点替换。可从本机存档单独重算统计和交互页。

[LoRA 谱与噪声时刻](../results/20261221-t2i-lar/README.md)使用 [t2i_probe](../research/t2i/t2i_probe.py) 重放训练前向，[t2i_templates](../research/t2i/t2i_templates.py) 复查最近模板，[t2i_lar](../research/t2i/t2i_lar.py) 锁定决策和评估，再由 [t2i_lar_check](../research/t2i/t2i_lar_check.py)、[t2i_lar_score](../research/t2i/t2i_lar_score.py) 复核新种子。[t2i_lar_view](../research/t2i/t2i_lar_view.py) 将掩膜和曲线嵌入离线页面。

[跨品类训练信号实验](../results/20261221-t2i-transfer/README.md)使用 [t2i_transfer](../research/t2i/t2i_transfer.py) 分开锁定建议与事后评估，复算只需仓库内的 CSV。

[掩膜逐类选步](../results/20261221-mvtec-mask-sweep/README.md)的 [t2i_selection](../research/t2i/t2i_selection.py) 汇总全量候选，[t2i_stopping](../research/t2i/t2i_stopping.py) 复算训练特征触发点并按品类互换评估。

[独立 LoRA 分阶段比较](../results/20261221-mvtec-t2i-independent/README.md)用 [t2i_history](../research/t2i/t2i_history.py) 对照原库与历史配对，用 [t2i_compare](../research/t2i/t2i_compare.py) 验证各模型的采样设置并汇总结果。[t2i_velocity](../research/t2i/t2i_velocity.py) 在真实留出掩膜上按空间位置分解速度误差。


## 历史归档

[旧版复算说明](https://github.com/wxdongg99/crisp-qwen/blob/historical-20261222/historical/README.md)列出恢复 52 份历史分析程序及其依赖的方法。
