# Qwen-Image-2.1 ZJU experiments

Clean, minimal workspace for using the official **Qwen-Image-2.1** image-editing
pipeline on the ZJU fabric anomaly data.

## Sources

- Official code: https://github.com/QwenLM/Qwen-Image-2.1
- Official weights: https://modelscope.cn/models/Qwen/Qwen-Image-2.1
- The official image-editing example is preserved in `official/README.md`.

The local model is a symlink and is intentionally **not** committed:

```text
models/Qwen-Image-2.1 -> /media/cc/U2-Server/crisp-storage/models/Qwen-Image-2.1
```

## Environment

Official requirements are in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The model card requires a recent diffusers (QwenImage21Pipeline) and
transformers with Qwen3VL support.

## Image-to-image

```bash
python scripts/qwen_img2img.py \
  --model models/Qwen-Image-2.1 \
  --image path/to/input.png \
  --prompt "Change the fabric defect ..." \
  --output outputs/result.png
```

Useful flags: `--steps`, `--true-cfg-scale`, `--seed`, `--dtype`, `--cpu-offload`.

## ZJU layout

`scripts/run_zju.py` is the thin adapter for ZJU images/masks. The first
version only calls the official pipeline; it does not reimplement Qwen
model internals. See `docs/ZJU_EXPERIMENT.md`.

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
  --steps 40 --device cpu --output-resolution 256 --dtype bfloat16 \
  --output outputs/zju_cpu_256_40step.png
```

`output_resolution=256` controls the Qwen editing output; the input image
was `256x256`. The 40-step CPU run completed and saved a `256x256` RGBA
result.

## Repository status

See `docs/REPO_LAYOUT.md` for the standalone-repository recommendation and
the distinction between the current official **inference** implementation
and a future Qwen-specific fine-tuning implementation.

The official diffusers Qwen-Image-2.1 img2img LoRA training code is vendored
verbatim under `third_party/diffusers/`. There is not yet a ZJU-specific
dataset exporter or launch wrapper around it. The local `scripts/` code uses
the official `QwenImage21Pipeline` img2img path directly.

## Environments

- `new_crisp_qwen`: inference-only environment (Python 3.10, diffusers 0.41).
- `new_crisp_qwen_img2img`: official img2img LoRA training environment
  (Python 3.11, diffusers 0.44.0.dev0). See `docs/TRAINING_ENV.md`.

The official img2img LoRA trainer has been imported successfully in the
training environment.
