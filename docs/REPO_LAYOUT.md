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

There is **no Qwen-Image-2.1 training code yet** in this branch. The present
scripts implement official img2img inference only:

```text
scripts/qwen_img2img.py   single-image official pipeline call
scripts/run_zju.py        thin ZJU image/mask wrapper
```

The CRISP Stage-0/Stage-A and dual-LoRA code cannot be reused directly for
Qwen-Image-2.1 because the architectures differ.

## If fine-tuning is needed

The clean first version is transformer-LoRA flow-matching fine-tuning:

1. Load the official diffusers Qwen-Image-2.1 components.
2. Freeze VAE, text encoder, and image processor.
3. Add LoRA to transformer attention projections only.
4. For each ZJU normal image + mask:
   - encode the condition image and prompt;
   - encode the target/defect image with the VAE;
   - sample noise and a flow-matching timestep;
   - run the transformer and compute the flow-matching velocity loss;
   - update only LoRA parameters.
5. Save a LoRA adapter and evaluate through the official pipeline.

This is a separate implementation and is not yet written. First decide whether
the baseline can use official img2img inference without any training; that
path already works on CPU at 256x256.
