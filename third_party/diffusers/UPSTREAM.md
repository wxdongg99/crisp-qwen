# Upstream diffusers snapshot

Source: https://github.com/huggingface/diffusers
Commit: `94af227f2421bd8547ad8a3c52f33e1b170a078a` (main, 2026-12-15)

These files are copied verbatim from the official diffusers repository so the
ZJU Qwen-Image-2.1 img2img LoRA experiment can be reviewed and reproduced.
They are not modified here. See `LICENSE` for the upstream Apache-2.0 license.

Official img2img LoRA entry points:

```text
examples/dreambooth/train_dreambooth_lora_qwenimage21_img2img.py
examples/dreambooth/README_qwenimage21.md
examples/dreambooth/test_dreambooth_lora_qwenimage21_img2img.py
```

The training dataset must provide paired condition images, target images, and
captions; see the README's "Image-to-image (editing)" section.
