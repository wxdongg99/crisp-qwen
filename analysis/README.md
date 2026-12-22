# ZJU 分析代码

[Grid 与 Leather 的掩膜选步实验](../docs/MVTEC_T2I_CLASSIFICATION.md)包含[掩膜配对](t2i_matched.py)、[缺陷图核验与五种子分类](t2i_classify.py)、[独立复算](t2i_ab_report.py)和[离线图对页面](t2i_ab_view.py)。

[vae](vae) 是持续维护的重建与纹理诊断代码，包含重建、指标、绘图、报告和同潜变量解码回放。它参加正常的代码审查、CPU 契约测试和格式检查。SHA256SUMS 只冻结 archive 中的历史脚本。

[mixed.py](mixed.py) 用三份全量清单和逐图编辑指标构建[同条件对照页](../docs/ZJU_Q95.md)。图片保留原文件，页面按相对路径读取。它和 vae 目录一样属于现行分析代码。

[validation.py](validation.py) 用固定末轮权重复算各类 007–018 的完整 48 张缺陷图。它核对原 36 张留出图和 36 张独立正常图的预测，并在新的目录保存结果。两个口径不能混合聚合。

[augmentation.py](augmentation.py) 读取四类独立训练的最终记录，按实际访问次数统计同一原图对应的像素重复率。先运行 `verify_lfp_training.py`，再执行 `PYTHONPATH=scripts "$QWEN_PYTHON" analysis/augmentation.py "$RUN/train"`。可传入多个训练目录。加 `--near` 会对实际使用过的每个增强行与对应原图计算灰度相关系数，给出达到 0.95 的数量及最接近的一组。常量图的相关系数未定义，单独计数。整图相关性会受到背景影响。无需 GPU 或重新编码。

[benchmark_augmentation.py](benchmark_augmentation.py) 用已有的 crisp-v2 清单计时，逐行核对 CPU 和 GPU 重建的 RGB、掩膜和变换参数。命令、计时范围和显存见 [GPU 增强实测](../docs/ZJU_ACCELERATION.md)。

[classification_balance.py](classification_balance.py) 比对同一生成输入库的各类掩膜面积、混淆矩阵和每张留出图的末轮预测，支持只做分类的实验。见[统一 PNG 对照](../docs/ZJU_PNG_AUGMENTATION.md)。

[audit_extension.py](audit_extension.py) 检查延长训练的历史和优化器，[replay_loss.py](replay_loss.py) 用同一块 GPU 复算 FP32 权重，[loss_curves.py](loss_curves.py) 和 [loss_panel.html](loss_panel.html) 生成可交互页面。命令见 [8k 续训说明](../docs/ZJU_LORA_8K.md)。

[lora_budget.py](lora_budget.py) 对比[共享 8k 和独立 4 × 2k](../docs/ZJU_EQUAL_BUDGET.md)。按种子和真实图编号计算正误转换、分类和定位差值、填平后保持原判的次数和正常图对照。

[joint_tokens.py](joint_tokens.py) 逐步核对共享 LoRA 与联合文本反推或共享加小分支的输入和调度，输出验证与训练曲线。[token_validation.py](token_validation.py) 固定同一份 LoRA 比较正确、原始和错配的布种 token。运行方式见[训练指南](../docs/ZJU_IMG2IMG_FLOW.md)。

[private_validation.py](private_validation.py) 用全部常驻的 PEFT 权重复算目标小分支、关闭小分支和循环错配三种条件。[private_edits.py](private_edits.py) 对现有的完整生成批次做相同条件的成图检查。用 Qwen 环境运行 `render`，用含 SciPy 和 scikit-learn 的 CRISP 环境运行 `measure`。

[holdout.py](holdout.py) 通过像素哈希匹配末轮分类预测和真实图定位分数，生成可按种子、布种和缺陷面积浏览的离线页。[cudnn_replay.py](cudnn_replay.py) 在同一张显卡上固定模型和批次，核对允许和禁用 cuDNN TF32 时的留出分类。运行示例见[小分支对照](../docs/ZJU_ROUTED.md)。

[MVTec 五种子对照](mvtec_transfer/README.md)保存 Grid 和 Leather 的配对训练、上游测试函数重放和逐种子统计。它使用独立的 30 轮分类和 200 轮定位选轮规则。

[t2i_masks.py](t2i_masks.py) 在合成掩膜上检查边界、重复、面积分布和刚性对齐 IoU，并导出可用于 Img2Img 的候选掩膜。[训练和复算说明](../docs/T2I_MASKS.md)记录了对照条件。

[趋势与联合拐点](../docs/T2I_TRENDS.md)复用已存的 256 像素掩膜距离矩阵。[趋势评估](t2i_trends.py)先锁定预测，再接入验证损失。[重采样](t2i_trend_checks.py)检查投票和拐点的稳定性，[离线页面](t2i_trend_view.py)展示误报、漏报、前后趋势和同种子样本。

[形状多样性与提前预警](../docs/T2I_WARNING.md)使用 [t2i_diversity](t2i_diversity.py) 计算逐种子距离，[t2i_warning](t2i_warning.py) 固定预测，[复核程序](t2i_warning_audit.py) 关联验证损失，再做[稳定性检验](t2i_warning_stability.py)。[原页面入口](t2i_dense_view.py)加 `--warning` 就可构建带联动曲线和预警点的第 03 节。

[每 10 步的分层研究](../docs/T2I_DENSE.md)复用原始 LoRA 和训练探针。分开记录完整重跑、从原 600 步续跑和原始端点替换。可从本机存档单独重算统计和交互页。

[LoRA 谱与噪声时刻](../docs/T2I_LAR.md)使用 [t2i_probe](t2i_probe.py) 重放训练前向，[t2i_templates](t2i_templates.py) 复查最近模板，[t2i_lar](t2i_lar.py) 锁定决策和评估，再由 [t2i_lar_check](t2i_lar_check.py)、[t2i_lar_score](t2i_lar_score.py) 复核新种子。[t2i_lar_view](t2i_lar_view.py) 将掩膜和曲线嵌入离线页面。

[跨品类训练信号实验](../docs/T2I_TRANSFER.md)使用 [t2i_transfer](t2i_transfer.py) 分开锁定建议与事后评估，复算只需仓库内的 CSV。

[掩膜逐类选步](../docs/MVTEC_MASK_SWEEP.md)的 [t2i_selection](t2i_selection.py) 汇总全量候选，[t2i_stopping](t2i_stopping.py) 复算训练特征触发点并按品类互换评估。

[独立 LoRA 分阶段比较](../docs/MVTEC_T2I_INDEPENDENT.md)用 [t2i_history](t2i_history.py) 对照原库与历史配对，用 [t2i_compare](t2i_compare.py) 验证各模型的采样设置并汇总结果。[t2i_velocity](t2i_velocity.py) 在真实留出掩膜上按空间位置分解速度误差。

## 历史归档

本目录保存 2026-12-16 从本地实验输出中找回的 52 个 Python 源文件。原始相对路径和文件字节保存在 [archive](archive)，校验清单见 [SHA256SUMS](SHA256SUMS)。这些脚本记录各实验当时的分析口径，包括中间尝试和失败对照。日常维护、训练、复算优先使用 [scripts](../scripts) 及[实验说明](../docs/ZJU_MAINTENANCE.md)。

|实验|数量|主要用途|
|---|---:|---|
|[首轮 ZJU](archive/zju_pilot_20261215)|3|报告、历史对照、直接调用测试|
|[LFP 8k](archive/zju_lfp8k_20261215)|7|投影核验、拟合诊断、吞吐、报告|
|[Muon 8k](archive/zju_muon8k_20261215)|6|优化器对照、回放、训练轨迹|
|[500 掩膜](archive/zju_mask500_cfg_20261215)|3|可视化、界面检查|
|[全量 CFG 与分类](archive/zju_full_adam2k_cfg345_20261215)|20|定位、分类、报告和数值核验|
|[混合正常图](archive/zju_mixed_20261216)|3|配对检查、预览与校验|
|[短提示词](archive/zju_prompt_probe_20261216)|3|测量、重复试验和汇总|
|[DiT 显存](archive/zju_dit_24g_20261216)|7|单卡预处理、内存测试、更新顺序对照|

## 使用

在仓库根目录执行。第一条只校验源码，第二条检查给定输出树里是否有未归档或已改动的 Python 脚本，第三条还原对应路径。目标目录相当于原来的 `outputs/`。

```bash
python analysis/restore.py
python analysis/restore.py --audit outputs
python analysis/restore.py --to outputs
```

遇到字节不同的同名文件会在写入前停止。已存在的相同文件会跳过。只恢复源码，数据、模型、报告、HTML 模板和训练产物仍需另行保存。部分脚本使用相对路径、`__file__` 或环境变量定位原来的文件，部分会启动训练或覆盖结果。复算时先恢复到独立工作目录，并检查对应脚本的输入及输出。

例如 [分类断点测试](archive/zju_full_adam2k_cfg345_20261215/classification/bench.py) 使用 `CL` 指向包含 `protocol.json` 和 `inputs/` 的分类工作目录，写入 `CL/bench.pt`。使用 CRISP 环境并将仓库的 `scripts/` 加入 `PYTHONPATH`。若需同时恢复当时的导入实现，可参考归档前的 [50293e7](https://github.com/wxdongg99/crisp-qwen/tree/50293e7)。
