# ZJU Qwen-Image-2.1 experiment

## Goal

Use Qwen-Image-2.1 image editing as an external generative baseline/teacher on
ZJU fabric anomaly images.

## Completed diagnostic study

See the [pilot protocol and results](../results/20261216-zju-pilot/README.md). It uses disjoint
image splits, a final-epoch localization probe with three detector seeds
and raw PNG diagnostics. The [five-seed classification study](../results/20261218-zju-classification/README.md) and [three-seed localization study](../results/20261215-zju-cfg345/README.md) are complete.

## Original plan

For each `pattern16..19`:

1. Pick the normal base image.
2. Pick the paired GT mask.
3. Use the mask only to construct the editing prompt/region policy outside
   the official pipeline.
4. Run the official `QwenImage21Pipeline` img2img call.
5. Save generated image and metadata (pattern, source image, prompt, seed,
   steps, model id).

## Full evaluation

Keep the generated dataset layout compatible with the existing CRISP
evaluators:

```text
generated_dataset/fabric/patternXX/image/
generated_dataset/fabric/patternXX/mask/
generated_dataset/fabric/patternXX/ori/
```

Use the [generated-set importer](ZJU_PIPELINE.md) for new generators. It requires image, mask and original normal image for each index.
