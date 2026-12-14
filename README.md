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
