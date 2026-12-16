"""Run the vendored img2img trainer with a separate frozen text encoder device."""

import argparse
import hashlib
import importlib.util
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from zju_common import atomic_json, require
from zju_protocol import SIZE
from zju_vae import add_vae, default_model, resolve_vae

TRAINER = (
    Path(__file__).resolve().parents[1]
    / "third_party/diffusers/examples/dreambooth"
    / "train_dreambooth_lora_qwenimage21_img2img.py"
)


def route_encoder(trainer, text_device):
    """Only change placement. Keep the stock prompt, VAE and optimizer computations."""

    @contextmanager
    def place(module, *, device, offload):
        require(offload, "Split text encoding requires offload")
        if not isinstance(module, trainer.QwenImage21Pipeline):
            module.to(device)
            yield
            return
        if module.text_encoder.device != text_device:
            module.to(text_device)
        encode = module.encode_prompt

        def routed(*args, **kw):
            kw["device"] = text_device
            with torch.no_grad():
                result = encode(*args, **kw)
            return tuple(x.to(device) if torch.is_tensor(x) else x for x in result)

        module.encode_prompt = routed
        try:
            yield
        finally:
            del module.encode_prompt

    trainer.offload_models = place


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_vae(p)
    p.add_argument("--model", default=default_model())
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--text-device", default="cpu", help="cpu or a second visible GPU such as cuda:1")
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=23)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new output directory to preserve prior runs")
    # The vendored trainer initializes its own Hub clients on import.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    spec = importlib.util.spec_from_file_location("upstream_qwen21", TRAINER)
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    route_encoder(tr, torch.device(a.text_device))
    vae = resolve_vae(a.model, a.vae)
    # Replace the trainer module's local loader only, never the global Diffusers class.
    from types import SimpleNamespace

    tr.AutoencoderKLQwenImage21 = SimpleNamespace(from_pretrained=lambda *args, **kwargs: vae.load())
    opts = [
        "--pretrained_model_name_or_path",
        str(a.model),
        "--dataset_name",
        str(a.pairs),
        "--cond_image_column",
        "condition",
        "--image_column",
        "image",
        "--caption_column",
        "caption",
        "--instance_prompt",
        "Edit the textile photograph.",
        "--output_dir",
        str(a.out),
        "--mixed_precision",
        "bf16",
        "--resolution",
        str(SIZE),
        "--center_crop",
        "--train_batch_size",
        "1",
        "--gradient_accumulation_steps",
        "1",
        "--gradient_checkpointing",
        "--cache_latents",
        "--offload",
        "--learning_rate",
        str(a.lr),
        "--lr_scheduler",
        "constant",
        "--lr_warmup_steps",
        "0",
        "--rank",
        str(a.rank),
        "--lora_alpha",
        str(a.rank),
        "--max_train_steps",
        str(a.steps),
        "--checkpointing_steps",
        str(a.steps),
        "--seed",
        str(a.seed),
        "--skip_final_inference",
        "--report_to",
        "tensorboard",
    ]
    tr.args = tr.parse_args(opts)
    a.out.mkdir(parents=True, exist_ok=False)
    metadata = {
        "vae": vae.identity,
        "args": opts,
        "text_device": a.text_device,
        "torch": torch.__version__,
        "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "trainer_sha256": hashlib.sha256(TRAINER.read_bytes()).hexdigest(),
        "pairs_sha256": hashlib.sha256((a.pairs / "train.parquet").read_bytes()).hexdigest(),
    }
    atomic_json(a.out / "launch.json", metadata)
    start = time.monotonic()
    tr.main(tr.args)
    adapter = a.out / "pytorch_lora_weights.safetensors"
    from safetensors.torch import load_file

    weights = load_file(str(adapter))
    require(
        weights and all(x.isfinite().all() for x in weights.values()), "Missing or nonfinite LoRA weights"
    )
    b = [x for k, x in weights.items() if "lora_B" in k]
    require(b and all(x.count_nonzero() > 0 for x in b), "Missing or unchanged LoRA B matrices")
    result = {
        "elapsed_s": time.monotonic() - start,
        "adapter_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(),
        "tensors": len(weights),
        "nonzero_B": len(b),
        "params": sum(v.numel() for v in weights.values()),
        "peak_MiB": [
            torch.cuda.max_memory_allocated(i) / 2**20 for i in range(torch.cuda.device_count())
        ],
    }
    atomic_json(a.out / "train_receipt.json", result)
    print(result)


if __name__ == "__main__":
    main()
