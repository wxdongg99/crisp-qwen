# 复现改造前的研究

[historical-20261222](https://github.com/wxdongg99/crisp-qwen/tree/historical-20261222) 固定在 `fefe443485be71f2e58ce1119e5187787a1731f5`，包含旧入口、旧库、配置、测试、当时的 README 和 52 份带校验和的分析脚本。它是改造前的完整代码。复现特定论文表格时，如报告注明了原始运行的提交号，应优先使用那个提交及对应数据、环境和权重。

用独立目录解包，保持当前工作区不变。

```bash
git fetch origin tag historical-20261222
old=$(mktemp -d)
git archive historical-20261222 | tar -x -C "$old"
cd "$old"
python3 analysis/restore.py
cp configs/paths.env.example configs/paths.env
# 在副本中设置本机路径，然后加载两套环境的配置
source configs/paths.env
export PYTHONPATH="$PWD/scripts:$PWD"
```

| 研究或操作 | 环境 | 原入口与操作说明 |
|---|---|---|
| 先导 LoRA、文本反推与回放 | Qwen | `scripts/train_zju_lora.py`、`train_zju_tokens.py`、`qwen_pilot.py`，见 `docs/ZJU_PILOT.md` |
| LFP、Muon、CFG 扫描 | Qwen 与 CRISP | `eval_zju_lfp.py`、`compare_zju_muon.py`、`zju_full_bank.py`、`zju_cfg_gallery.py`，见 `docs/ZJU_CFG345.md` |
| DiT、布种实验与压缩导出 | Qwen | `render_zju_tail.py`、`compare_zju_patterns.py`、`export_zju_patterns.py`，见 `docs/ZJU_DIT.md` 和 `docs/ZJU_PATTERNS.md` |
| 诊断、LDM 对照与旧验证脚本 | CRISP | `scripts/legacy/`、`audit_zju_backgrounds.py`、`ldm_control.py`，见原 README 和分析索引 |
| 历史输出目录分析 | 按原脚本 | `analysis/README.md` 与 `analysis/SHA256SUMS`。在新目录使用 `python3 analysis/restore.py --to "$old/recovered"` |

模型、数据和未跟踪的输出没有随 Git 标签发布。[研究结果索引](../results/README.md)保留主要表格。新实验使用[现行入口](../docs/QUICKSTART.md)。
