# Repository handling and training status

## Why this is a separate exploration

Qwen-Image-2.1 uses a different model family, environment, license, and
inference backend from CRISP. It should not share CRISP's training branch
history or CRISP-specific Stage-0/Stage-A assumptions.

## Recommended GitHub layout

Preferred long-term form: a standalone repository, for example
`qwen-image-2.1-zju`.

The project now lives in its own repository:

```text
https://github.com/wxdongg99/crisp-qwen
```

It was migrated from an orphan branch, so it has its own root commit and
does not share commit history with CRISP's `crisp-cvpr` branch. The old
`qwen-image-2.1` branch in the CRISP repository is no longer the source of
truth.

## Layout

```text
official/          upstream README and license (attribution only)
scripts/           command-line entry points
src/qwen_zju/      future ZJU-specific code (data, prompt, pipeline adapter)
configs/           experiment configuration
docs/              model, environment, and experiment notes
outputs/           ignored; never committed
models/            ignored; local symlink to ModelScope weights
```

## Attribution

- Use `QwenImage21Pipeline` from diffusers as the official inference backend.
- Keep the official README/license under `official/`.
- Do not copy model weights or generated artifacts into Git.

## Current training status

The official diffusers Qwen-Image-2.1 LORA training code is now vendored
verbatim under:

```text
third_party/diffusers/examples/dreambooth/
  train_dreambooth_lora_qwenimage21_img2img.py
  train_dreambooth_lora_qwenimage21.py
  README_qwenimage21.md
  test_dreambooth_lora_qwenimage21_img2img.py
  requirements_flux.txt
```

Upstream commit is recorded in `third_party/diffusers/UPSTREAM.md`.

There is **no ZJU-specific Qwen training wrapper/config yet**. The official
img2img script requires a paired dataset with a condition-image column
(`--dataset_name --cond_image_column`) and a target-image column; it does
not yet read the CRISP/ZJU normal+mask layout directly.

The present local scripts implement official img2img inference only:

```text
scripts/qwen_img2img.py   single-image official pipeline call
scripts/run_zju.py        thin ZJU image/mask wrapper
```

The CRISP Stage-0/Stage-A and dual-LoRA code cannot be reused directly for
Qwen-Image-2.1 because the architectures differ.

## If fine-tuning is needed

Use the vendored official `train_dreambooth_lora_qwenimage21_img2img.py`
rather than reimplementing it. It:

1. Loads the official diffusers Qwen-Image-2.1 components.
2. Freezes the base model and injects PEFT LoRA into the transformer.
3. Trains on paired condition-image / target-image / instruction samples.
4. Uses the official Qwen-Image 2.1 flow-matching training objective.
5. Saves a LoRA adapter that can be loaded by the official pipeline.

The README notes that 256px is the smallest size that lines up for this
img2img trainer; 1024 is the practical training resolution. The remaining
work is a ZJU dataset exporter (normal image, defect target, mask-derived
prompt) plus a thin launch config. No such ZJU wrapper is written yet.
