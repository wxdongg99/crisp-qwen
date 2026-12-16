# 在 ZJU 上直接微调 Qwen-Image-2.1 的最后两个块

本实验从原始 Qwen 权重开始，输入 256 × 256、每步一张图。训练代码保留原来的 LoRA 默认入口。推理默认复用 LDM 的 16 张正常底图轮换，四个 pattern 各 500 个生成掩膜。完整掩膜库和 32 组预览分别计数。

## 设计

- [缓存](../scripts/cache_zju_short.py) 逐项核验旧视图，原样复用 Qwen VAE 的目标潜变量、洋红遮挡条件潜变量、LFP 覆盖率。对每张遮挡图重新执行冻结的 Qwen3-VL，文本固定为 `a photo of sks defect`。同一句话配不同图，图文特征不能跨图复用。未添加或学习新 token。
- [训练](../scripts/train_zju_lfp.py) 中 DiT 的第 30、31 块从 0 开始编号，共 436,208,128 个参数，另有 4,096 个投影参数。只有这些参数进 AdamW。冻结部分 BF16，可训练参数 FP32，前向采用 BF16 autocast。学习率 5e-6，权重衰减 1e-4，梯度范数上限 1，seed 23。显式投影采用原生 Diffusers 前向。已有 LoRA 的 CUDA Graph 路径保留。
- [条件注入](../scripts/zju_tail.py) 在第 30 块入口给最后 256 个目标 token 加上无偏置的线性投影。权重初始为零。预填充时保留全部前缀，KV 缓存解码时只处理目标，正负分支使用同一张掩膜。注册的 hook 在作用域结束时释放。这里不启用梯度重计算。Qwen 的 `img_mask` 仍只标识图像位置。
- 用真实 tokenizer 找出正文的 6 个位置，只在训练时加入独立高斯噪声。各 token 的标准差为该 token 在 4096 维上的 RMS 乘以 `--text-noise`。不扰动图像占位、角色、分隔符或验证样本。文本噪声按步使用单独的生成器，切换噪声不改变流匹配噪声。
- [训练和推理共用的 LFP](../scripts/zju_lfp.py) 用 CRISP Stage-A normal 20k 的冻结 VAE 和 TBF 得到 32 × 32 二值结果，按 2 × 2 平均池化成 16 × 16 的覆盖率。训练仍用全图速度 MSE。前景和背景按覆盖率分别统计。投影与损失加权是两个独立选项。
- [分区引导](../scripts/zju_regional.py) 对每个目标 token 取 `g = outside + coverage × (inside − outside)`，预测 `v_neg + g × (v_pos − v_neg)`。正负分支各自缓存，负文本为空，保留相同底图。每次启动用首批数据做两步等比例引导对照，确认预填充和缓存解码与原版 Diffusers 的最终潜变量完全一致。只测生成器原始输出，未做背景贴回。

## 复现

使用[既有环境](TRAINING_ENV.md)和[增强缓存](ZJU_LFP.md)。从本仓库根目录执行，以下变量使用绝对路径。Q 为本仓库，B 为已有 LFP 训练目录，MX 为按[混合底图规程](ZJU_MASK500.md)建立的目录，R 是全新的实验输出目录。PY 为 Qwen Python，LPY 为 CRISP Python，L 为 CRISP 代码目录，Z 为加载 Stage-A 所需的运行目录，TAMING 为其依赖。请仅加载来源可信的 CRISP 断点。

```bash
export R="$Q/outputs/dit-new"
mkdir "$R"
ln -s "$B/inputs" "$R/inputs"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
"$PY" scripts/cache_zju_short.py --source "$B" --output "$R/features.safetensors"
(
  cd "$Z" || exit 1
  PYTHONPATH="$L:$Z:$TAMING" "$LPY" "$Q/scripts/cache_zju_bank_lfp.py" \
    --data "$MX/data" --views "$R/inputs/views.json" --output "$R/bank.npz" \
    --config "$Z/continuation_b359e11/normal-project.yaml" \
    --checkpoint "$Z/snapshots/stageA_normal_20k/last.ckpt"
)
```

以下命令可顺序用一张 24 GiB 卡执行。每个训练组使用同一份 8k 样本序列，通过 `--stop-after` 控制实际停止步数。若只做 2k 对照，每个组都在 2k 停止即可。每个完整 DiT 检查点约 4.88 GiB。

```bash
train=( "$PY" -u scripts/train_zju_lfp.py --root "$R" --tune tail --objective global --lr 5e-6 --steps 8000 )
"${train[@]}" --name spatial_noise --text-noise 0.05 --stop-after 120
"${train[@]}" --name spatial_noise --text-noise 0.05 --resume
"${train[@]}" --name spatial_clean --text-noise 0 --stop-after 2000
"${train[@]}" --name spatial_fast --text-noise 0.05 --projection-lr 5e-4 --stop-after 2000
```

- 使用 `--no-spatial` 可以单独去掉投影。使用相同短文本缓存和 `--tune lora` 可以运行短文本 LoRA 对照。保持默认学习率时 LoRA 使用 1e-4。
- 各步目录中，`dit_tail.safetensors` 保存完整 FP32 末两块及投影，`state.pt` 保存优化器、随机状态、配置和步数。两者共同构成断点。权重和状态的 SHA-256、验证记录、投影 RMS 见 `validation.json`。写完目录才原子更新 `latest`。恢复时沿用原始参数，追加 `--resume`。局部权重依赖相同的原始 Qwen 模型。
- 固定 pattern16–19 的 001–006 作训练，每类 6 张，每张 24 个增强版本。007–009 用于验证，每张使用同一组 4 个时间索引和固定噪声，48 项等权平均。010–018 不参与训练或验证。[验证回放](../scripts/verify_zju_tail.py) 先检查 48 项记录精确一致，再仅清零内存中的投影，保留原始前景统计掩膜。这个干预只检验已训练权重对投影的依赖。

```bash
ckpt="$R/spatial_noise/step-02000"
"$PY" scripts/verify_zju_tail.py --checkpoint "$ckpt" --output "$R/replay2k.json"
"$PY" scripts/render_zju_tail.py --checkpoint "$ckpt" --data "$MX/data" \
  --bank "$R/bank.npz" --dest "$R/preview2k" --cfg 3/3 3/1 5/1 --steps 40 --batch 4
"$LPY" scripts/review_zju_tail.py --mixed "$MX" --renders "$R/preview2k" --out "$R/review2k"
CUDA_VISIBLE_DEVICES="" PYTHONPATH=scripts "$PY" -m unittest discover -s tests
```

渲染器默认读取 `preview.json`，传 `--full` 使用全部 2,000 个输入。支持 `--shards N --shard I` 并要求每个分片使用独立目录。已写入的结果有逐图 SHA-256，续跑加 `--resume`。画廊脚本只比较完整的 32 组预览，需要 MX 中已有 LoRA 2k 的 `adam_2k_sweep` 全局 CFG 3 参考，`--renders` 可接多个目录。画廊和逐图指标分别写入 `GALLERY.html`、`preview_metrics.csv`。
