# Qwen-Image-2.1 img2img training environment

Environment name:

```text
new_crisp_qwen_img2img
```

Location:

```text
/home/cc/anaconda3/envs/new_crisp_qwen_img2img
```

Activate:

```bash
source /home/cc/anaconda3/etc/profile.d/conda.sh
conda activate new_crisp_qwen_img2img
```

Verified versions:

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
python third_party/diffusers/examples/dreambooth/\
train_dreambooth_lora_qwenimage21_img2img.py --help
```

Note: this environment prepares the official trainer; a ZJU paired
condition-image/target-image dataset exporter and launch wrapper are still
separate work.
