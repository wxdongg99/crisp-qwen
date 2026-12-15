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

[The ZJU pilot](ZJU_PILOT.md) uses `scripts/zju_pairs.py` for paired
Parquet export. `scripts/train_zju_lora.py` invokes the official img2img
trainer with a separate device for the frozen text encoder. A second
experiment in `scripts/train_zju_tokens.py` learns four input token vectors
with the base model frozen. `scripts/qwen_pilot.py` compares raw generations.
CRISP supplies a separately loaded LDM control and the detector implementation
in its own environment. No CRISP model code or weights live here.
