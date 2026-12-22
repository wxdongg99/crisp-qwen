# Qwen-Image-2.1 defect generation and evaluation

[Quick start / 快速上手](docs/QUICKSTART.md) · [Dataset profiles](configs/datasets) · [Checks](CONTRIBUTING.md)

Configure the local paths in [configs/paths.env.example](configs/paths.env.example) and save them as `configs/paths.env`. Preview or launch an independent LoRA experiment from the repository root.

```bash
source configs/paths.env
tools/experiment --run "$OUTPUT_ROOT/zju-independent-01" --gpus 0,1 --dry-run
tools/experiment --run "$OUTPUT_ROOT/zju-independent-01" --gpus 0,1
```

ZJU keeps its fixed splits and shared background pool. For MVTec or converted VisA use `--dataset mvtec --category grid` or `--dataset visa --category candle`. Each defect gets an independent model, with AnomalyDiffusion exports and native CRISP evaluation. The [stage reference](docs/QUICKSTART.md) covers small trials, mask policies and recovery.

Interrupted T2I mask runs now [resume from the last complete checkpoint](docs/T2I_MASKS.md#中断后继续训练) with `scripts/train_t2i_mask.py --out "$RUN/lora" --resume`. The checkpoint includes the independent training sampler.

[Grid and Leather mask checkpoint comparison](docs/MVTEC_T2I_CLASSIFICATION.md) pairs 5,000 edits per policy with fixed backgrounds, mask seeds, editing seeds and classifiers. It reports five-seed Top-1 at the selected epoch, at epoch 30, and at epoch 30 after excluding generator validation images.

[10, 30 and 50-step trend comparisons](docs/T2I_TRENDS.md) separate advance warnings from retrospective loss and diversity reversals. Existing mask training budgets remain unchanged.

[Mask diversity and advance warnings](docs/T2I_WARNING.md) evaluates one-step alerts on four ten-step trajectories. The long edge defaults to the original mask canvas. The viewer links normalized matching, diversity, layer alignment and held-out loss.

[Ten-step mask diagnostics](docs/T2I_DENSE.md) separates size from shape, follows 32 blocks and compares original LoRA projections at 600 and 700 steps across four defects.

[LoRA spectra and four noise levels](docs/T2I_LAR.md) compares 280 checkpoints and 3,008 additional fixed-seed masks. It reports when a stop rule changes a decision and how sensitive its apparent gain is to one defect.

[Training-only stop signals](docs/T2I_TRANSFER.md) were tested on 18 additional MVTec and VisA defects with validation withheld until the decisions were locked. Neither signal is enabled as an automatic stop.

[Per-defect mask budgets](docs/MVTEC_MASK_SWEEP.md) are now the default for matching MVTec Grid and Leather training sets. The [text-to-mask pipeline](docs/T2I_MASKS.md) trains the unmodified Diffusers T2I LoRA example on binary masks and exports candidates for the Img2Img pipeline. The [independent LoRA study](docs/MVTEC_T2I_INDEPENDENT.md) compares 500, 1,000 and 2,000 steps per defect against the shared model and stored CRISP masks. [Training-time validation](docs/T2I_MASKS.md#训练期间的验证损失) records a fixed-noise loss curve for each defect in CSV and TensorBoard. Existing generation commands still use the supplied mask bank.

The [Grid and Leather five-seed study](docs/MVTEC_GRID_LEATHER_2K.md) compares 5,000 Qwen outputs against the matching CRISP Stage-A archive. See [paired evaluation and replay](analysis/mvtec_transfer/README.md) for the 30/200 protocol.

The [MVTec and VisA benchmark guide](docs/PRODUCT_BENCHMARK.md) covers mask preparation, exact CRISP condition replay, five-seed reporting, worker assignment and multi-category summaries.

Training and inference use the full local Texture-Fix VAE by default. Pass `--vae original` for stock ablations. See the [weight and cache rules](docs/MODEL.md) and [Q95 mixed-background protocol](docs/ZJU_Q95.md).

See the [independent LoRA comparison](docs/ZJU_PATTERN_LORA.md) and [original three-arm study](docs/ZJU_Q95_RESULTS.md) for the 48-image validation set and 36-image holdout.

## Sources

- Official code: https://github.com/QwenLM/Qwen-Image-2.1
- Official weights: https://modelscope.cn/models/Qwen/Qwen-Image-2.1
- The official image-editing example is preserved in `official/README.md`.

The local model is a symlink and is intentionally **not** committed:

```text
models/Qwen-Image-2.1 -> /path/to/weights/Qwen-Image-2.1
```

For missing model files use the [direct ModelScope downloader](docs/MODEL.md). Training and inference load local weights only.

## Environment

Use Python 3.11 for the training environment. `requirements.txt` pins the diffusers Git revision tested with Qwen-Image-2.1.

```bash
pip install -r requirements.txt
```

The model card requires a recent diffusers (QwenImage21Pipeline) and
transformers with Qwen3VL support.

ZJU method comparisons use fixed final checkpoints. Classification reports 36 holdout defects.
Localization uses those defects and 36 independent normals. Its main metrics are mean AP across
the four fabrics, small-defect AP and PRO. The 48-image scores and optional `best_test` selection
gap are diagnostics. See [evaluation rules](docs/ZJU_CLASSIFICATION.md) and
[the rescored Q95 comparison](docs/ZJU_PATTERN_LORA.md).

## Tests

Before pushing, run the full local checks in [CONTRIBUTING.md](CONTRIBUTING.md).
From the root, configure the two interpreters in a local copy of [paths.env.example](configs/paths.env.example). The runner hides GPUs, sets offline mode and checks the archive. No model weights are needed.

```bash
source configs/paths.env
tools/check
```

For the Qwen test suite alone use the following command.

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=scripts "$QWEN_PYTHON" -m unittest discover -s tests
```

[GitHub Actions](.github/workflows/check.yml) runs `tools/check --core` with `.[dev]` on pushes and pull requests. See the [test matrix](docs/ENVIRONMENT.md) for the additional local Qwen and CRISP checks.

## Image-to-image

```bash
python scripts/qwen_img2img.py \
  --model models/Qwen-Image-2.1 \
  --image path/to/input.png \
  --prompt "Change the fabric defect ..." \
  --output outputs/result.png
```

Useful flags: `--steps`, `--true-cfg-scale`, `--seed`, `--dtype`, `--cpu-offload`.

## VAE reconstruction diagnostics

The [ZJU VAE study](docs/ZJU_VAE_P0.md) compares two-pixel checkerboard energy, small-defect
reconstruction and masked perceptual error at 256 and native 512 pixels. It includes a
paired decoder-only test on the independent pattern models.

## Default ZJU training

Independent LoRAs are the provisional default for classification. See the [matched 8,000-update study](docs/ZJU_EQUAL_BUDGET.md) for per-seed classification and localization and the [single-process GPU checks](docs/ZJU_SEQUENTIAL_LORA.md) for memory and recovery.

For a shared LoRA plus one smaller LoRA per target fabric, use `--name routed --tune lora_routed --private-rank 2`. See the [training and inference guide](docs/ZJU_IMG2IMG_FLOW.md) for routing, checkpoint layout and branch controls. The [Q95 comparison](docs/ZJU_ROUTED.md) reports three downstream seeds against shared and independent LoRAs at equal total steps.

The [joint LoRA and fabric-token comparison](docs/ZJU_SHARED_TOKEN.md) reports the 8k Q95 classification, localization and token controls.

To train one shared LoRA and four learned Qwen3-VL input embeddings, use `--name joint --tune lora_tokens`. The [joint training guide](docs/ZJU_IMG2IMG_FLOW.md) describes paired exports, restore and the fixed-LoRA token check.

The [8k continuation and loss curves](docs/ZJU_LORA_8K.md) compare paired 80% and 100% runs on the original frozen validation features.

See the [4k per-fabric classification and augmentation study](docs/ZJU_FULL_ROTATION.md) for the 50%, 80% and 100% training runs.

The [PNG comparison](docs/ZJU_PNG_AUGMENTATION.md) reports five downstream seeds for independent LoRA augmentation and checks PSP Lite 12k vs. 20k classification.

The [Img2Img training and data flow guide](docs/ZJU_IMG2IMG_FLOW.md) traces a PNG pair through
the frozen VAE and Qwen3-VL, explains why only the last 256 tokens have velocity labels,
and includes the cache, training, validation and rendering commands.

New ZJU runs use `--augmentation crisp-v2` with probability 0.5. Paired transforms draw
0–359° rotations, keep the defect in the frame, use isotropic scaling and apply brightness
jitter before marking the guide. Prepare the budget with `--steps-per-pattern`. For a
paired probability comparison, prepare one bank at `--augment-probability 1` and give each
training run its own directory and sampling probability. See the [paired protocol](docs/ZJU_IMG2IMG_FLOW.md).
Earlier `crisp` (0–20°) and `legacy` (fixed views) runs remain replayable.

[GPU acceleration and parity checks](docs/ZJU_ACCELERATION.md) covers the default
CUDA warp and frozen Qwen3-VL encoding path. Use `--augment-device cpu` for the Pillow
reference and `--prompt-encoder eager` for the original prompt encoder.

After preparing `inputs/` and `features.safetensors`, run
`python scripts/train_zju_lfp.py --root TRAIN_DIR`. This trains four independent LoRAs
in sequence, one per target fabric (currently 2,000 updates each). Use `--pattern pattern18`
for a single fabric. Supplying only `--name` selects a shared run for historical comparisons.
The last-two-block ablation requires `--tune tail` and a short-prompt cache.

## ZJU experiment settings

Start with [the shared pipeline guide](docs/ZJU_PIPELINE.md) and [paths.env.example](configs/paths.env.example).
A named generated set can feed both classification and localization via `--set`. The same importer
accepts global CFG, regional and per-pattern DiT outputs, and existing LDM image/mask/base trees.


The [maintenance guide](docs/ZJU_MAINTENANCE.md) covers the editable protocol templates, derived budgets, legacy run replay and regression checks. For a new classifier run, change `epochs` in [zju_classification.json](configs/zju_classification.json) before preparing its inputs. The training and verification commands derive the step counts and LR drops from the same snapshot.

[Historical analysis scripts](analysis/README.md) are stored separately from generated outputs. Run `python analysis/restore.py --audit outputs` to detect scripts that only exist in local experiment folders.

## ZJU layout

The [ZJU pilot guide](docs/ZJU_PILOT.md) covers the six-shot split, training,
matched controls, results, and verification. `scripts/run_zju.py` uses an
opaque magenta guide when given a mask. Use `--label pattern18` for the
training prompt and either `--adapter` or `--tokens` for a trained edit.

The [8k LFP experiment](docs/ZJU_LFP.md) uses synchronized augmentation
and shared frozen features to compare regional and whole-image flow matching.
It includes resumable LoRA training and the matched real localization probe.

The [two-block DiT experiment](docs/ZJU_DIT.md) reuses the same frozen latents
with a short prompt, target-only LFP conditioning, token-scaled noise and
separate guidance inside and outside each mask.

The [independent pattern models](docs/ZJU_PATTERNS.md) use one Qwen base,
separate two-block updates for pattern16–19, compressed inference deltas and
one rolling FP32 optimizer checkpoint per pattern. Inference follows the
target label even when the normal image comes from a different fabric.

The [Muon comparison](docs/ZJU_MUON.md) reuses these inputs and replays
validation with both fixed noise and additional paired noise draws.

For the 500-mask bank, `scripts/zju_maskbank.py` defaults to `--base-mode mixed`.
Each target rotates over the same 16 normal images in the LDM order. Set
`--base-mode matched` to reproduce the original same-fabric results. Rebuild
the bank in a fresh directory to change modes.

The [ZJU 500-mask guide](docs/ZJU_MASK500.md) covers generated-mask
inference, matched CFG sweeps and the offline visual gallery.

The [full CFG 3/4/5 study](docs/ZJU_CFG345.md) uses 2,000 generated
images per scale and verifies matched, final-epoch real localization scores.

The [ZJU four-class evaluation](docs/ZJU_CLASSIFICATION.md) measures transfer to real
fabric patterns with five classifier seeds and a normal-base control.

## Scope

- Keep official model behavior unchanged.
- Keep all ZJU-specific preprocessing outside the official pipeline.
- Do not commit weights, generated images, or machine-specific paths.

## CPU 256 smoke test

Verified with `new_crisp_qwen` on one ZJU `256x256` fabric image:

```bash
CUDA_VISIBLE_DEVICES="" python scripts/qwen_img2img.py \
  --model models/Qwen-Image-2.1 \
  --image /path/to/zju_256.jpg \
  --prompt "Keep the fabric texture and add a subtle localized fabric defect." \
  --vae original --steps 40 --device cpu --output-resolution 256 --dtype bfloat16 \
  --output outputs/zju_cpu_256_40step.png
```

`output_resolution=256` controls the Qwen editing output; the input image
was `256x256`. The 40-step CPU run completed and saved a `256x256` RGBA
result.

## Repository status

See [repository layout](docs/REPO_LAYOUT.md) for the standalone project
and upstream attribution. The official diffusers img2img training code is
vendored verbatim in `third_party/diffusers/`. Local scripts supply image
pairs, route the frozen encoder, train a token bank and score real-image
localization. Experiment outputs stay in the ignored `outputs/` tree.

## License

Original code in this repository uses [Apache-2.0](LICENSE). The [Qwen materials](official/LICENSE) and [vendored diffusers examples](third_party/diffusers/LICENSE) retain their respective licenses. External datasets and model weights have separate terms.
