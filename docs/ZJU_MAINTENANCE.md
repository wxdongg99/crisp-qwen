# ZJU 实验配置和回归检查

[顺序训练的 GPU 核验](../results/20261218-zju-sequential-lora/README.md)记录了四次加载 DiT 的显存变化和首个快照前的恢复边界。

## 把分类训练改成 20 轮

在新实验的 [zju_classification.json](../configs/zju_classification.json) 中只改 `epochs`，然后按[分类步骤](../results/20261218-zju-classification/README.md)准备输入。也可以先把模板复制到一个新的分类目录，单独改该目录的 `protocol.json`。生成缓存后该协议的 SHA-256 会写入清单，修改旧实验的协议会导致断点和输入核验失败。分类器默认仍为 40 轮。

|输入行数|重复次数|批大小|轮数|每轮更新|总更新|完成多少轮后衰减|
|---:|---:|---:|---:|---:|---:|---|
|2,000|5|8|40|1,250|50,000|32、36|
|2,000|5|8|20|1,250|25,000|16、18|

- 分类训练的输入行数来自核验过的生成清单。每轮步数为行数乘以重复次数再除以批大小。每个方法必须使用相同的行数，类别连续且均衡。最后一轮一定存盘，支持不整除保存间隔的训练轮数。
- 定位训练的每个正样本与一张正常图组成一对，每轮步数为正样本数除以半个批大小。批大小需为偶数，两个任务都拒绝不能整除的批次。
- 新模板中的 `lr_drop_fractions` 乘以轮数后向下取整、去重并去掉 0。旧协议继续使用原来的绝对里程碑，旧文件中已保存的更新计数必须与推导值一致。模板改动不会重写旧协议。
- 训练、恢复和回放都依赖同一份协议。已有分类输入可在仓库根目录用下面的命令查看实际训练预算。

路径变量见 [paths.env.example](../configs/paths.env.example)。从仓库根目录载入编辑后的本地副本。

```bash
source configs/paths.env
PYTHONPATH=src:. "$CRISP_PYTHON" - "$CLASSIFIER_RUN" <<'PY'
import sys
from pathlib import Path
from zju_protocol import classifier_run
p = classifier_run(Path(sys.argv[1]))
print({k: p[k] for k in ("input_rows", "epochs", "steps_per_epoch", "steps", "milestones")})
PY
```

## 文件分工

|维护点|位置|
|---|---|
|读 JSON、流式 SHA-256、原子保存、CSV、确定性设置、像素 AP|[zju_common.py](../src/crisp_qwen/core/io.py)|
|真实样本编号、训练与验证划分、步数、学习率和定位采样|[zju_protocol.py](../src/crisp_qwen/data/zju/protocol.py)|
|分类输入、分组、标签、测试批次与指标|[zju_cls_data.py](../src/crisp_qwen/evaluation/zju/panels.py)|
|定位输入、网络初始化、真实测试图、定位指标|[zju_loc_data.py](../src/crisp_qwen/evaluation/zju/localization.py)|
|批量图像编辑、文本向量、变化指标|[zju_edit.py](../src/crisp_qwen/generation/qwen/edit.py)、[zju_tokens.py](../src/crisp_qwen/generation/adapters/tokens.py)、[zju_edit_metrics.py](../src/crisp_qwen/evaluation/zju/edits.py)|
|各布种掩膜数、生成参数、定位训练预算|[zju_cfg345.json](../configs/zju_cfg345.json)|
|早期定位对照的训练预算|[pilot protocol](../configs/zju_pilot/protocol.json)|
|LoRA 与 DiT 的保存节点、验证时间索引、Muon 回放节点|[zju_lfp_8k.json](../configs/zju_lfp_8k.json) 的 `schedule`|
|历史分析源码与恢复|[归档说明](../analysis/README.md)|

当前代码仍沿用 256 × 256 图像、四个布种和固定的真实样本划分。改动掩膜数或 CFG 需要重建对应输入和预览，复用同编号基准时要保留第一档 CFG 的同条件参考。为减少手抄参数，全量渲染可传 `--protocol "$FULL_RUN/protocol.json"`。定位协议的生成步数和训练轮数互相独立。

## 适配器和校验

渲染用适配器的 `checkpoint` 解析单份权重，按布种的清单由 [zju_routes.py](../src/crisp_qwen/generation/qwen/routes.py) 校验。`config["spatial"]` 只记录 tail 是否训练了 LFP 投影。`needs_coverage(config)` 表示采样是否必须提供覆盖率。`--no-spatial` 的 tail 默认可以全局引导，显式传 `--cfg` 和 `--bank` 可使用分区引导。带投影的 tail 仍需要覆盖率。v2 必须有 `run.json`、`result.json` 和图像账本才能导入，未完成时先用原命令加 `--resume` 续跑。


新增训练权重时，在 [zju_adapters.py](../src/crisp_qwen/generation/adapters/registry.py) 实现适配器并加入 ADAPTERS。训练入口读取其默认学习率、快照计划、前向准备和条件处理，渲染入口读取提示词、文本钩子和载入函数。适配器负责专属权重核验，协议、样本顺序、优化器步数和随机状态由共用代码检查。已有存储模型可以复用。新的序列化格式仍需对应的读写和完整性测试。按布种的 tail 继续保留压缩增量，降低常驻磁盘空间。

[默认训练](ZJU_IMG2IMG_FLOW.md)依次训练独立布种 LoRA。传 `--pattern pattern16` 选择单一布种的训练和验证子集，传 `--tune tail` 才切换到最后两块微调。每种布料单独建目录，`--pattern-root` 通过目标类别选权重，`--scales 3` 进行全局 CFG。每次只激活一个 LoRA。流训练核验器的 `--runs` 可比较同类权重的完整记录。旧 `--tail-runs` 保留短提示词 tail 限制。[独立 LoRA 2k 补充实验](../results/20261218-zju-pattern-lora/README.md)已通过四布种全量生成和三种子评测。

## 环境和校验

从仓库根目录运行 `source configs/paths.env` 和 `tools/check`。最小检查用 `tools/check --core`。两套 Python、依赖组和可跳过的测试见[环境矩阵](ENVIRONMENT.md)。所有训练与核验前置条件在 `python -O` 下仍生效。归档文件保持原字节，不参与格式化。


[requirements.txt](../requirements.txt) 将 diffusers 固定到与[第三方源码](../third_party/diffusers/UPSTREAM.md)匹配的提交。Qwen 训练环境用 Python 3.11。升级时先检查 [qwen_compat](../src/crisp_qwen/generation/qwen/compat.py) 和 [Qwen 契约测试](../tests/test_qwen_contracts.py)，同步核对固定版本和内置示例来源，重跑 [DiT 的等比例 CFG 对照](../results/20261216-zju-dit/README.md) 与训练前向校验。CRISP 的训练、分类和定位仍在独立环境中运行。

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src:. "$QWEN_PYTHON" -m unittest discover -s tests
python analysis/restore.py
```

2026-12-16 在本机做了以下回归。回放写到独立目录，原始实验文件保持不变。

|项目|核验结果|
|---|---|
|历史 40 轮分类，4 方法 × 5 种子|GPU logits 最大差值 0，CPU 与 GPU 的 2 处标签差异与原记录一致。5 份 CSV 与核验 JSON 逐字节一致|
|新 20 轮分类，CFG 3、seed 0|2,000 张输入，25,000 次更新，GPU logits 最大差值 0，CPU 和 GPU 标签一致。仅用于回归|
|全量定位，3 档 CFG × 3 种子|最终模型预测最大差值 0，汇总文件一致。6,000 张图的编辑诊断明细与汇总一致|
|早期定位、LFP 和 DiT|早期 36 个定位器的结果、LFP 两组 8k 验证表、DiT 画廊及明细与原件一致|
|历史分析|52 个文件在空目录恢复并逐个核验哈希。抽测分类基准，CUDA Graph 和 eager 参数差、续训差值均为 0|


### 补充回归

- 以 `49e5ae2` 为基线的首次回放包括 LoRA 和 tail 各 120 步，以及同一批条件的 64 张预览。原始 LoRA 导出在文件头中存在无序集合。当前导出规范化元数据，在两个不同 Python 哈希种子下用小模型验证字节一致。
- 历史 64 组试跑和 2,000 组 LDM 导入属于接口验证。旧 JPEG 的 248 组差异与新版处理见 [Q95 说明](../results/20261216-zju-q95/README.md)。
- 第二轮重构在 CPU 上复算历史 20 个分类器的 logits、9 个定位器的预测和两组 LoRA 8k、四个布种 tail 2k 的验证表。分类逐种子、混淆矩阵和汇总、定位汇总与训练验证 CSV 均与旧文件逐字节一致。此次复算不包含重新训练生成器。
