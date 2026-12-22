# ZJU 先导实验与复现

> 这是实验当时的记录。原命令与依赖保存在 [historical-20261222](../../historical/README.md)。复算时先切换到该版本。

本实验比较 Qwen-Image-2.1 原版、图像编辑 LoRA、输入词元反推和 CRISP Stage-A Normal 20k。第三方训练代码保持原样。数据、模型、每次训练的断点和预测保存在 Git 外。首次实测使用两张 RTX 4090。

## 结果与口径

同一套 24 张训练异常图，四种布每种 6 张。定位器在 36 张真实异常和 36 张独立正常图上测试。表中为 3 个定位器种子的像素平均精确率 AP-P，单位为百分数，误差为样本标准差。改动 AP 衡量同布种正常图上输出与输入的灰度差能否定位给定的掩膜。两列使用不同的输入和目标。

| 训练正例来源 | 下游 AP-P | 改动 AP |
|---|---:|---:|
| 原始真实异常 | 51.18 ± 5.39 | — |
| LDM Normal 20k | 39.24 ± 3.15 | 16.65 |
| Qwen 原版 | 15.99 ± 3.14 | 13.88 |
| Qwen 文本反推 | 16.62 ± 2.48 | 15.21 |
| Qwen LoRA | 29.75 ± 3.42 | 22.18 |
| LDM 与 LoRA 各半 | 32.66 ± 4.44 | — |

LoRA 改善了编辑控制。按 CRISP 的 20% 掩膜面积分界事后检查，31 个较小掩膜的改动 AP 为 LoRA 15.64、LDM 6.48。保留所有 36 张测试正常图、仅评估较小掩膜的真实异常时，两者的下游 AP-P 仅为 0.771、0.826。5 个大掩膜占 75% 异常像素。极暗底图上有 3 次 LoRA 整体亮度漂移，计入所有统计。

这项试验仅训练定位器，固定最后一轮打分。每个生成器只训练一次。生成器使用不同的条件接口和训练预算。复用过历史评测图像，按图像隔离，未证明布卷隔离。探索组看过当次结果。没有用这组数值与旧 8k 分类或选轮结果排名。

## 数据与依赖

从仓库根目录运行。Qwen 部分使用 [训练环境](../../docs/TRAINING_ENV.md)。对照与评估使用能导入 CRISP、taming、PyTorch 2.4、SciPy 和 scikit-learn 的独立 Python 环境。LDM 加载需要可信的完整 Lightning 断点、匹配的项目 YAML 和本地 BERT 词表。首轮使用 crisp-cvpr 的 cece859 进行推理，断点训练版本为 b359e11。两套环境的模块搜索路径保持独立。

路径变量见 [paths.env.example](../../configs/paths.env.example)。从仓库根目录载入编辑后的本地副本。

```bash
source configs/paths.env
mkdir -p "$PILOT_RUN"
"$QWEN_PYTHON" scripts/zju_pairs.py --small "$CRISP_RUN/data" --raw "$ZJU_RAW" --dest "$PILOT_RUN/data"
"$QWEN_PYTHON" scripts/zju_probe_data.py --data "$PILOT_RUN/data" --small "$CRISP_RUN/data" --raw "$ZJU_RAW" --dest "$PILOT_RUN/probe"
```

- 小样本目录包含 `fabric/test/patternXX/001.jpg` 到 `018.jpg`、同名的 `fabric/ground_truth/patternXX/*.png` 及 `fabric/train/good/all`。使用布种 16–19 的 256 像素样本。原始库提供 `Images` 和 `ImageSets/Patterns`。
- 每类 001–006 导出 6 条编辑训练对。真实异常图为目标，掩膜内像素全部替换成洋红色，遮挡图与提示词为条件。掩膜外仍可能保留线索。007–009 用同一方式验证遮挡重建，LDM 使用仅由可见邻域插值的底图。
- 010–018 的掩膜只用于编辑诊断，它们的真实图像只进入定位评估。诊断使用 36 张新的同布种正常底图。另保留 12 张未参与打分的底图。
- 定位训练只用 001–006 的掩膜与另选的 24 张同布种训练正常图。测试正常图取自官方 normal.test，共 36 张。脚本检查 ID 与 RGB 哈希，排除原 16 张正常底图。新目录可避免改写先前结果。

## 训练与生成

```bash
CUDA_VISIBLE_DEVICES=0,1 "$QWEN_PYTHON" scripts/train_zju_lora.py --pairs "$PILOT_RUN/data/train" --out "$PILOT_RUN/adapter" --text-device cuda:1 --steps 120 --rank 8 --lr 0.0001 --seed 23
CUDA_VISIBLE_DEVICES=0,1 "$QWEN_PYTHON" scripts/train_zju_tokens.py --data "$PILOT_RUN/data" --out "$PILOT_RUN/ti" --epochs 5 --lr 0.001 --seed 23
```

LoRA 包装器仅调整冻结编码器的设备放置。原版 img2img 训练器缓存图像相关的提示和 VAE 潜变量，使用 BF16、梯度检查点、batch 1、rank 和 alpha 均为 8。文本反推在 Qwen3-VL 词向量查表后、上下文化前替换提示词中唯一的 `pattern` 词元。四个布种分别学习 4096 维向量。标签、模板和模型必须与训练一致。两个训练器均以 256 × 256 输入做流匹配。

```bash
for part in data probe; do
    dest="$PILOT_RUN"
    if [ "$part" = probe ]; then dest="$PILOT_RUN/probe"; fi
    CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/qwen_pilot.py --data "$PILOT_RUN/$part" --dest "$dest/qwen_control" --adapter "$PILOT_RUN/adapter"
    CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/qwen_pilot.py --data "$PILOT_RUN/$part" --dest "$dest/ti_control" --tokens "$PILOT_RUN/ti/tokens.safetensors"
    (
        cd "$CRISP_RUN" || exit 1
        CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$CRISP_REPO:$CRISP_RUN:$TAMING_REPO" "$CRISP_PYTHON" "$QWEN_REPO/scripts/ldm_control.py" --data "$PILOT_RUN/$part" --dest "$dest/ldm_control" --config "$CRISP_RUN/continuation_b359e11/normal-project.yaml" --checkpoint "$CRISP_RUN/snapshots/stageA_normal_20k/last.ckpt"
    )
done
```

Qwen 比较脚本先缓存每个图像条件的视觉语言编码及图像位置掩膜，再移出编码器。每个条件同批两个种子，40 步，CFG 1。LDM 对照严格加载权重并运行 DDIM 200 步、CFG 3、tbf，同时保留仅重建结果。不同生成器共用正常底图与掩膜，噪声与提示实现不同。`--resume` 仅用于本版 Qwen 批处理脚本创建且每组两个种子都已写完的目录，检查配置、适配器、图像条件和输出指纹。旧目录缺少启动记录时使用新目录。

只试单图时可直接加载适配器。将 `--adapter "$PILOT_RUN/adapter"` 替换为 `--tokens "$PILOT_RUN/ti/tokens.safetensors"` 即可使用反推向量。单图与批量浮点数值允许有少量差异。

```bash
EXAMPLE_PAIR="$PILOT_RUN/data/pairs/pattern18_011"
CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/run_zju.py --image "$EXAMPLE_PAIR/base.png" --mask "$EXAMPLE_PAIR/mask.png" --label pattern18 --adapter "$PILOT_RUN/adapter" --cpu-offload --output-resolution 256 --steps 40 --output "$PILOT_RUN/example.png"
```

## 定位评估与复核

```bash
"$CRISP_PYTHON" scripts/score_zju_edits.py "$PILOT_RUN"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$CRISP_REPO" "$CRISP_PYTHON" scripts/zju_localization_probe.py "$PILOT_RUN" real ldm qwen lora tokens mix
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$CRISP_REPO" "$CRISP_PYTHON" scripts/zju_localization_probe.py "$PILOT_RUN" gate real_ldm real_lora local_ldm local_lora size_gate
PYTHONPATH="$CRISP_REPO" "$CRISP_PYTHON" scripts/verify_zju_pilot.py "$PILOT_RUN"
PYTHONPATH="$CRISP_REPO" "$CRISP_PYTHON" scripts/analyze_zju_sizes.py "$PILOT_RUN"
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src:. "$QWEN_PYTHON" -m unittest discover -s tests
```

[主协议](../../configs/zju_pilot/protocol.json)固定每个种子 240 次更新和最终检查点。每个训练掩膜对应两个正例与两个相同正常底图。真实基线重复真实正例，混合组按掩膜平衡两种来源。补充组检验底图亮度分流、真实样本混合、局部融合及面积分流。每组均用种子 0、7、42。分析文件为 `edits.csv`、`localization.csv`、`verified.json`、`localization_size.csv` 和 `edit_size.json`。验证脚本检查 720 张输出、36 个定位器断点和预测，以另一种算法从并列分数重新计算 AP-P。使用正常 Python 模式运行以保留断言。

可选的历史配对检查按 JPEG 重编码字节查找原始图。需要与生成历史文件时兼容的 Pillow 与 JPEG 编码器。无法匹配时会报错。

```bash
"$QWEN_PYTHON" scripts/audit_zju_backgrounds.py --small "$CRISP_RUN/data" --raw "$ZJU_RAW" --generated /path/to/stageA_gen_normal_20k/generated_dataset --output "$PILOT_RUN/backgrounds.csv"
```
