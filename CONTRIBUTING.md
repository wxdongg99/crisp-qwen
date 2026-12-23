# 提交前检查

**推送前在本机运行一次 `tools/check`。** 按[环境矩阵](docs/ENVIRONMENT.md)配置两套解释器和[本地路径](configs/paths.env.example)。在仓库根目录运行下面的命令。

```bash
source configs/paths.env
tools/check
```

测试命令以 [tools/check](tools/check) 为准。入口设置 `CUDA_VISIBLE_DEVICES=""`、`PYTHONPATH=src:scripts:.` 和离线模式。模型环境通过 unittest discover 自动包含 [test_cli](tests/test_cli.py)。若只排查某个入口，可运行 `CUDA_VISIBLE_DEVICES="" PYTHONPATH=src:scripts:. "$QWEN_PYTHON" -m unittest tests.test_cli`。

完整检查包括冻结的 Diffusers 接口、适配器、训练与渲染入口、分类选轮、定位分组和断点恢复。离线测试使用 CPU 与小模型，无需下载权重。检查输出应出现 Qwen 和 CRISP 两套测试结果。按环境设计跳过的测试请在另一套解释器验证。

[GitHub Actions](.github/workflows/check.yml) 在 Python 3.11 上运行 `tools/check --core`，另在 Python 3.8 编译全部源码。架构测试验证依赖方向、循环、无 torch 编排、稳定任务计划和产物结构。修改含 GPU 的路径时，另外记录真实回放或小规模试验的范围与限制。不要向仓库提交模型、实验图片、机器路径或本地配置。

变更[评测协议](results/20261218-zju-classification/README.md)时更新模板、读取逻辑、回放核验、报告和对应测试。不要重写历史运行的冻结协议。


新数据适配器必须声明非空的 `UNIT_FORMAT`，生成器和评测器必须各自声明匹配的 `unit_format`。注册时应测试不兼容或缺失格式的失败路径。无 Torch 的快速检查由 `tools/check --core` 运行，覆盖留出集图表、LoRA 预算校验和任务监护。需要 Torch 的完整入口测试留在模型环境。

架构提交请运行 `PYTHONPATH=src "$QWEN_PYTHON" tools/size.py`，列出库、产品路径、入口及全仓自有 Python 的行数与变化。新增数据格式或生成方法时，先读[架构决策与扩展契约](docs/REPO_LAYOUT.md)。历史实验使用[固定标签](historical/README.md)，不把旧依赖引回主分支。
