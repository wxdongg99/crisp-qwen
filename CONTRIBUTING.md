# 提交前检查

**推送前在本机运行一次 `tools/check`。** 按[环境矩阵](docs/ENVIRONMENT.md)配置两套解释器和[本地路径](configs/paths.env.example)。在仓库根目录运行下面的命令。

```bash
source configs/paths.env
tools/check
```

完整检查包括冻结的 Diffusers 接口、适配器、训练与渲染入口、分类选轮、定位分组和断点恢复。离线测试使用 CPU 与小模型，无需下载权重。检查输出应出现 Qwen 和 CRISP 两套测试结果。按环境设计跳过的测试请在另一套解释器验证。

[GitHub Actions](.github/workflows/check.yml) 仅运行 `tools/check --core`，覆盖轻量依赖能执行的协议、数据、文件完整性和报告测试。修改含 GPU 的路径时，另外记录真实回放或小规模试验的范围与限制。不要向仓库提交模型、实验图片、机器路径或本地配置。

变更[评测协议](docs/ZJU_CLASSIFICATION.md)时更新模板、读取逻辑、回放核验、报告和对应测试。不要重写历史运行的冻结协议。
