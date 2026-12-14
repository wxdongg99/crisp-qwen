# ZJU Qwen-Image-2.1 experiment

## Goal

Use Qwen-Image-2.1 image editing as an external generative baseline/teacher on
ZJU fabric anomaly images.

## First experiment

For each `pattern16..19`:

1. Pick the normal base image.
2. Pick the paired GT mask.
3. Use the mask only to construct the editing prompt/region policy outside
   the official pipeline.
4. Run the official `QwenImage21Pipeline` img2img call.
5. Save generated image and metadata (pattern, source image, prompt, seed,
   steps, model id).

## Evaluation

Keep the generated dataset layout compatible with the existing CRISP
evaluators:

```text
generated_dataset/fabric/patternXX/image/
generated_dataset/fabric/patternXX/mask/
```

Then run the same 5-seed classification and localization protocols.
