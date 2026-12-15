# Environment

Local conda environment:

```text
/home/cc/anaconda3/envs/new_crisp_qwen
```

Activate:

```bash
source /home/cc/anaconda3/etc/profile.d/conda.sh
conda activate new_crisp_qwen
```

Verified versions:

```text
Python       3.10
torch        2.6.0+cu124
transformers 5.20.2
diffusers    0.41.0
accelerate   1.15.0
modelscope   1.40.3
```

The environment successfully imports `QwenImage21Pipeline`. A 2-step
image-editing smoke test using `--cpu-offload` completed successfully.

## Training environment requirement

The vendored official `train_dreambooth_lora_qwenimage21_img2img.py` checks
for diffusers `0.44.0.dev0` and imports APIs added after the pip release
`0.41.0`. It also requires Python `>=3.11` (diffusers main packaging
requirement).

The inference environment `new_crisp_qwen` is Python 3.10 with diffusers
0.41.0. It is sufficient for the official img2img inference smoke tests,
but it cannot run the official LoRA trainer.

The dedicated training environment is `new_crisp_qwen_img2img`
(Python 3.11, diffusers 0.44.0.dev0, peft 0.22.0). See
`docs/TRAINING_ENV.md`. The vendored trainer is kept unmodified so the
version boundary stays explicit.
