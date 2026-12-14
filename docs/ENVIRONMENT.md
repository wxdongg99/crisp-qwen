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
