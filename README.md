# CRISP Qwen

用 Qwen-Image-2.1 为工业异常检测生成训练样本。支持 ZJU、MVTec 和转换后的 VisA，锁定每张底图与掩膜的配对，复用 CRISP 原生分类和定位评测。

[快速上手](docs/QUICKSTART.md) · [环境](docs/ENVIRONMENT.md) · [模型](docs/MODEL.md) · [训练与数据流](docs/ZJU_IMG2IMG_FLOW.md)

## 运行实验

从仓库根目录执行。复制[路径模板](configs/paths.env.example)到 `configs/paths.env`，按本机路径配置模型、数据和两个 Python 解释器。无需安装本仓库。

```bash
source configs/paths.env
tools/experiment --run "$OUTPUT_ROOT/grid-01" --dataset mvtec --category grid --mask-policy cycle --gpus 0,1 --dry-run
tools/experiment --run "$OUTPUT_ROOT/grid-01" --dataset mvtec --category grid --mask-policy cycle --gpus 0,1
tools/experiment --run "$OUTPUT_ROOT/grid-01" --resume --gpus 0,1
```

- 默认 ZJU 按布种独立训练。MVTec、VisA 按产品下的每种缺陷独立训练。用 `--stages data` 检查数据，使用 `--dry-run` 预览任务。
- [产品基准](docs/PRODUCT_BENCHMARK.md)说明多产品、工作机分片、原存档重放和五种子评测。
- [T2I 掩膜](docs/T2I_MASKS.md)介绍独立的文本生成掩膜研究线。
- [代码与复现约定](docs/REPO_LAYOUT.md)说明冻结快照、显存检查、评测恢复和组件边界。

## 开发与结果

```bash
source configs/paths.env
tools/check
```

[贡献说明](CONTRIBUTING.md) · [数据集描述](configs/datasets) · [研究结果](results/README.md) · [分析程序](analysis/README.md) · [历史入口与归档](historical/README.md)

自写代码采用 [Apache-2.0](LICENSE)。[Qwen](official/LICENSE) 和 [Diffusers](third_party/diffusers/LICENSE) 保留各自许可。模型权重和数据集另按来源许可使用。
