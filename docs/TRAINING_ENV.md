# Qwen-Image-2.1 img2img training environment

Use `new_crisp_qwen_img2img` for generation, training, checkpoint verification and VAE reconstruction. Classification, localization, LPIPS metrics and plotting run in the separate CRISP interpreter. See [the environment and test matrix](ENVIRONMENT.md).

```bash
source configs/paths.env
"$QWEN_PYTHON" -m pip install -r requirements.txt
tools/check
```

Run the [shared checks](../CONTRIBUTING.md) from the complete checkout. The wrapper supplies the source and script paths and runs CLI tests in the model interpreter. See the [environment matrix](ENVIRONMENT.md) for the optional CRISP commit check.

Verified versions

```text
Python        3.11
torch         2.6.0+cu124
torchvision   0.21.0
transformers  5.27.1
diffusers     0.44.0.dev0
peft          0.22.0
datasets      5.2.0
accelerate    1.16.0
tensorboard   2.22.0
modelscope    1.40.3
```

`diffusers` is installed from the official source commit:

```text
94af227f2421bd8547ad8a3c52f33e1b170a078a
```

The official trainer import check passes:

```bash
"$QWEN_PYTHON" third_party/diffusers/examples/dreambooth/\
train_dreambooth_lora_qwenimage21_img2img.py --help
```

[ZJU pilot instructions](../results/20261216-zju-pilot/README.md) cover the paired exporter, LoRA and
token training, inference, and the separate environment for CRISP evaluation.
