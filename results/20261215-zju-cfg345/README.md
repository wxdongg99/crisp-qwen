# AdamW 2k 的 ZJU 全量生成与定位对照

> 这是实验当时的记录。原命令与依赖保存在 [historical-20261222](../../historical/README.md)。复算时先切换到该版本。

使用 [8k 训练](../20261215-zju-lfp/README.md)中全图 AdamW 的第 2,000 步 LoRA。比较 true CFG 3、4 和 5。复用[生成掩膜库](../20261216-zju-mask500/README.md)的 4 种布，每种 0–499 共 500 个编号。新清单默认混用全部 16 张正常底图。下方 2026-12-15 的历史结果使用同布种底图。每档各生成 2,000 张原始 PNG。保留全部编号和重复形状，不根据缺陷强度、图像质量或定位成绩筛图。

## 2026-12-15 实测

6,000 张输出全部核验。下表为真实测试集结果，单位为百分数。AP-P 报告 3 个定位器种子的均值 ± 样本标准差，其他列为均值。

| CFG | AP-P | AUROC-P | F1-P | PRO | AUROC-I | 小区域 AP-P | 四种布宏平均 AP-P |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 | 26.08 ± 1.40 | 80.54 | 34.39 | 54.44 | 67.18 | 4.63 | 21.73 |
| 4 | 29.61 ± 3.23 | 84.21 | 36.44 | 57.83 | 70.34 | 5.32 | 22.90 |
| 5 | 29.73 ± 1.45 | 83.61 | 34.63 | 56.27 | 69.57 | 4.94 | 22.47 |

| CFG | 种子 0 AP-P | 种子 7 AP-P | 种子 42 AP-P | 生成图改动 AP | 区内变化 | 远处变化 |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 25.8649 | 27.5738 | 24.8065 | 53.51% | 5.07 | 0.975 |
| 4 | 32.8964 | 29.4824 | 26.4425 | 55.41% | 5.50 | 0.993 |
| 5 | 31.0415 | 29.9824 | 28.1649 | 56.62% | 5.84 | 1.015 |

按全量 AP-P，CFG 5 高于 CFG 4 约 0.12 个百分点，逐种子排序有变化。综合其余指标，建议下一轮优先验证 CFG 4。三档小区域定位均较弱。每个种子内先对布种等权平均，再对种子聚合。原始 CRISP 模型重放全部 9 份最终权重，预测与保存数组逐像素一致。独立重算 AP-P 的最大误差小于 1e-15。

正式实验前，两项训练在第 3 轮和第 2 轮发现调度器未推进。已归档这些未完成记录，在首次学习率变化前修复并从头启动。所有正式权重都核验了完整 20 轮学习率历史。生成版本 2e58e39，正式定位版本 5a63ec1，CRISP 网络版本 cece859。

## 比较口径

[实验协议](../../configs/zju_cfg345.json)指定三档共用每个编号的底图、掩膜、正向描述、空负向描述和随机种子。使用 256 × 256、BF16、40 步、batch 4。预览的 32 组也重新生成，纳入全量分母。检查每批两个条件分支分别调用 40 次，并验证 CFG 3 的预览输出与先前的 32 张 PNG 逐字节相同。

- 每个定位器使用 CRISP 的 DiscriminativeSubNetwork（3 通道输入、2 通道输出、64 起始通道）。FP32，Adam，学习率 1e-4，FocalLoss，学习率在第 16 和 18 轮后乘以 0.2。训练只读原始合成 RGB 和像素掩膜，不使用实际缺陷测试图。
- 启用 PyTorch 确定性模式。使用原始双线性前向，训练反向按两个方向分别应用插值矩阵的转置。五个分辨率的 GPU 校验显示，前向逐元素一致，最大梯度绝对差小于 1e-6。恢复预检中，保存 96 次更新的状态后重新加载，下一次更新的损失和参数均与连续执行相同。正式复算使用未改动的 CRISP 原始网络加载相同权重。
- 每次更新 4 张带缺陷的合成图与对应 4 张无缺陷底图，网络分别接收单图。每轮遍历全部 2,000 个正例，混用时每张正常底图共出现 128 次或 124 次，历史同布种模式为每张 125 次。20 轮 × 500 步共 10,000 次更新。每一轮原子保存最近训练状态。每档使用检测器种子 0、7、42。同种子跨 CFG 共享初始化和样本顺序。三档共 9 次完整训练。
- 主指标为第 20 轮权重在真实图上的像素 AP，先汇总全部测试像素计算，再对三次重复取均值与样本标准差。只评估最终轮，不用真实测试集选训练轮次。F1-P 为 0.05 间隔的阈值网格最大值。PRO 积分上限为 0.3。AUROC-I 来自像素概率图经 21 × 21 平均池化后的最大值。
- 使用先导实验中相同的 36 张异常（每种布 010–018）和 36 张 normal.test，每类各 9 张。复核 RGB 和二值掩膜的完全相同哈希。按 20% 面积分组时两个子集都包含 36 张正常图，分组 AP 不可加权还原整体 AP。
- 这是对固定测试图的重复研究。哈希检查无法证明布卷互斥，也不能确认历史掩膜模型的完整训练来源。每个掩膜只有一个渲染种子。标准差反映定位器波动。与 48 个合成正例、240 次更新的先导实验在样本量和训练预算上均有差异。改动 AP 衡量合成图相对底图的变化是否集中在掩膜内，与真实测试图的 AP-P 分开报告。

## 复现

在 Qwen 仓库根目录运行。使用 [ZJU 先导实验](../20261216-zju-pilot/README.md)中配置的 `QWEN_PYTHON`、`CRISP_PYTHON` 和 `CRISP_REPO`。`PILOT_RUN` 指向已完成的先导实验（含其真实测试图和定位记录），`LFP_RUN` 指向 AdamW 的 8k 训练根目录，`MASK_RUN` 指向当前底图规则的掩膜库目录，须含 32 张相同条件的 CFG 3 预览。路径使用绝对路径，`FULL_RUN` 为新的输出目录。分片保留原预览批次的输入顺序，每批每类 1 张。

路径变量见 [paths.env.example](../../configs/paths.env.example)。从仓库根目录载入编辑后的本地副本。

```bash
source configs/paths.env
set -e
# 若新 G 目录还没有该参考预览，先用同一权重生成。
if [ ! -d "$MASK_RUN/adam_2k_sweep" ]; then
  CUDA_VISIBLE_DEVICES=0 "$QWEN_PYTHON" scripts/zju_cfg.py --data "$MASK_RUN/data" --adapter "$LORA_REFERENCE" --dest "$MASK_RUN/adam_2k_sweep" --scales 3
fi
"$QWEN_PYTHON" scripts/zju_full_bank.py prepare --root "$FULL_RUN" --source "$MASK_RUN" --adapter "$LORA_REFERENCE"
for part in probe bank; do
  for gpu in 0 1; do
    CUDA_VISIBLE_DEVICES="$gpu" "$QWEN_PYTHON" -u scripts/zju_cfg.py \
      --data "$FULL_RUN/inputs/${part}${gpu}" --dest "$FULL_RUN/${part}${gpu}" --adapter "$LORA_REFERENCE" \
      --full --protocol "$FULL_RUN/protocol.json" &
    pids[$gpu]=$!
  done
  wait "${pids[0]}"
  wait "${pids[1]}"
  if [ "$part" = probe ]; then
    "$QWEN_PYTHON" scripts/zju_full_bank.py probe --root "$FULL_RUN" --source "$MASK_RUN" --adapter "$LORA_REFERENCE"
  fi
done
"$QWEN_PYTHON" scripts/zju_full_bank.py assemble --root "$FULL_RUN" --source "$MASK_RUN" --adapter "$LORA_REFERENCE"
```

若单个渲染进程被中断，仅对该分片使用相同参数追加 `--resume`，校验已有输出再补齐。组装时检查原始文件、分片清单和权重指纹，再写入独立的 `sets/cfg-{3,4,5}/fabric/patternXX/{image,mask,ori}/编号.png` 文件树。`sets/manifest.json` 含逐文件和 RGB 指纹。保留原分片。

```bash
for gpu in 0 1; do
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$CRISP_REPO" "$CRISP_PYTHON" -B -u scripts/zju_full_detector.py \
    --root "$FULL_RUN" --pilot "$PILOT_RUN" --worker "$gpu" &
  pids[$gpu]=$!
done
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$CRISP_REPO" "$CRISP_PYTHON" -B scripts/verify_zju_full.py edits --root "$FULL_RUN"
wait "${pids[0]}"
wait "${pids[1]}"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$CRISP_REPO" "$CRISP_PYTHON" -B scripts/verify_zju_full.py localization \
  --root "$FULL_RUN" --pilot "$PILOT_RUN" --replay
```

定位器进程按任务加互斥锁，重跑相同命令会从最近完整轮次恢复，并检查已完成的任务。`localization/cfg-*/种子/` 下保存训练状态、最终模型、72 张预测图的数组和指标。核验程序从最终模型重做预测，从保存的概率独立复算 AP-P，检查三档结果的训练顺序、初始化和真实测试集是否一致。`localization.csv` 是逐种子结果，`localization_summary.csv` 是均值和样本标准差。`edits.csv` 与 `edits_summary.csv` 是生成诊断。所有 AP 数值在 CSV 中为 0–1。
