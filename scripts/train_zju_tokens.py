"""Class-conditioned textual inversion for Qwen-Image-2.1 image editing.

Replace the single 'pattern' lookup in the common instruction with one learned
vector per fabric. The embedding enters Qwen3-VL before contextualization.
No full hidden-state delta, no updates to vision, text, VAE or DiT weights.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
from safetensors.torch import save_file, load_file
import torch
from torch import nn
from diffusers import QwenImage21Pipeline
from zju_pairs import CLASSES


class FabricTokens:
    def __init__(self, pipe, path=None):
        table = pipe.text_encoder.get_input_embeddings()
        (self.token_id,) = pipe.processor.tokenizer.encode("pattern", add_special_tokens=False)
        self.initial = table.weight[self.token_id].detach().float().clone()
        loaded = load_file(str(path)) if path else {}
        if path and set(loaded) != set(CLASSES):
            raise ValueError("Incomplete token bank")
        self.bank = nn.ParameterDict(
            {
                k: nn.Parameter((loaded[k].to(self.initial) if path else self.initial).clone())
                for k in CLASSES
            }
        )
        self.label = None
        self.handle = table.register_forward_hook(self.replace)

    def replace(self, module, inputs, output):
        if self.label is None:
            return output
        mask = inputs[0] == self.token_id
        if not (mask.sum(1) == 1).all():
            raise ValueError("Expected one 'pattern' token per instruction")
        return torch.where(mask.unsqueeze(-1), self.bank[self.label].to(output), output)

    def save(self, path):
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in self.bank.items()},
            str(path),
            metadata={"replacement": "pattern", "token_id": str(self.token_id)},
        )


def pixel_tensor(im):
    x = torch.from_numpy(np.array(im.convert("RGBA"))).float() / 127.5 - 1.0
    return x.permute(2, 0, 1)[None, :, None].contiguous().to("cuda:0", torch.bfloat16)


def train(a):
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Select two devices for the frozen DiT and Qwen3-VL")
    a.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    pipe = QwenImage21Pipeline.from_pretrained(a.model, torch_dtype=torch.bfloat16)
    pipe.text_encoder.to("cuda:1").eval().requires_grad_(False)
    pipe.vae.to("cuda:0").eval().requires_grad_(False)
    pipe.transformer.to("cuda:0").eval().requires_grad_(False)
    pipe.transformer.enable_gradient_checkpointing()
    tokens = FabricTokens(pipe)
    optimizer = torch.optim.Adam(tokens.bank.parameters(), lr=a.lr)
    rows = [r for r in json.loads((a.data / "manifest.json").read_text()) if r["split"] == "train"]
    expected = {f"{label}_{i:03d}" for label in CLASSES for i in range(1, 7)}
    if len(rows) != 24 or {r["key"] for r in rows} != expected:
        raise ValueError("Expected the four six-shot support sets")
    dtype = torch.bfloat16
    mean = torch.tensor(pipe.vae.config.latents_mean, device="cuda:0").view(1, 64, 1, 1, 1)
    invstd = 1.0 / torch.tensor(pipe.vae.config.latents_std, device="cuda:0").view(1, 64, 1, 1, 1)
    cached = []
    with torch.no_grad():
        for r in rows:
            folder = a.data / "pairs" / r["key"]
            cond = Image.open(folder / "guide.png").convert("RGBA")
            target = Image.open(folder / "target.png").convert("RGBA")
            state = pipe.vae.encode(pixel_tensor(target)).latent_dist.sample()
            ref = pipe.vae.encode(pixel_tensor(cond)).latent_dist.mode()
            cached.append((cond, ((ref - mean) * invstd).to(dtype), ((state - mean) * invstd).to(dtype)))
        assert state.shape == (1, 64, 1, 16, 16)
        orig = pipe.encode_prompt(rows[0]["caption"], image=[cached[0][0]], device="cuda:1")[0]
        tokens.label = rows[0]["label"]
        same = pipe.encode_prompt(rows[0]["caption"], image=[cached[0][0]], device="cuda:1")[0]
        init_diff = (orig - same).abs().max().item()
        assert init_diff == 0
    pipe.vae.to("cpu")
    torch.cuda.empty_cache()
    start = time.monotonic()
    step = 0
    for epoch in range(a.epochs):
        order = list(range(len(rows)))
        # Match both shuffles in the upstream batch-size-one bucket sampler.
        rng.shuffle(order)
        rng.shuffle(order)
        for j in order:
            r = rows[j]
            cond, xref, x = cached[j]
            tokens.label = r["label"]
            optimizer.zero_grad(set_to_none=True)
            e, m, pad = pipe.encode_prompt(r["caption"], image=[cond], device="cuda:1")
            assert e.requires_grad and int(pad.sum()) == 64
            noise = torch.randn_like(x)
            idx = int(torch.rand(1).item() * pipe.scheduler.config.num_train_timesteps)
            t = pipe.scheduler.timesteps[idx : idx + 1].to("cuda:0")
            sigma = pipe.scheduler.sigmas[idx].to("cuda:0", dtype)
            xt = (1 - sigma) * x + sigma * noise

            def pack(z):
                return pipe._pack_latents(z, 1, 64, 16, 16)

            imgmask = torch.cat([pad, pad.new_ones((1, xt.shape[3] * xt.shape[4] // 4))], 1).to("cuda:0")
            pred = pipe.transformer(
                hidden_states=torch.cat([pack(xref), pack(xt)], 1),
                encoder_hidden_states=e.to("cuda:0"),
                encoder_hidden_states_mask=None if m is None else m.to("cuda:0"),
                timestep=t / 1000,
                img_shapes=[[(1, 16, 16), (1, 16, 16)]],
                img_mask=imgmask,
                return_dict=False,
            )[0][:, -256:]
            velocity = pipe._unpack_latents(pred, 256, 256, 16)
            loss = (velocity.float() - (noise - x).float()).square().mean()
            loss.backward()
            grad = nn.utils.clip_grad_norm_(tokens.bank.parameters(), 1.0, error_if_nonfinite=True)
            assert grad.item() > 0 and loss.isfinite()
            optimizer.step()
            step += 1
            with (a.out / "steps.jsonl").open("a") as fh:
                print(
                    json.dumps(
                        dict(
                            step=step, key=r["key"], sigma=float(sigma), loss=loss.item(), grad=grad.item()
                        )
                    ),
                    file=fh,
                )
            if step == 1 or step % 12 == 0:
                print(
                    step, r["key"], loss.item(), grad.item(), round(time.monotonic() - start, 1), flush=True
                )
    for module in [pipe.transformer, pipe.text_encoder, pipe.vae]:
        assert not any(p.grad is not None or p.requires_grad for p in module.parameters())
    path = a.out / "tokens.safetensors"
    tokens.save(path)
    updates = {k: float((v.detach() - tokens.initial).norm()) for k, v in tokens.bank.items()}
    assert all(x > 0 for x in updates.values())
    result = dict(
        steps=step,
        seed=a.seed,
        lr=a.lr,
        token_id=tokens.token_id,
        initial_embed_error=init_diff,
        trainable=sum(p.numel() for p in tokens.bank.parameters()),
        update_norm=updates,
        peak_mib=[torch.cuda.max_memory_allocated(i) / 2**20 for i in range(2)],
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    (a.out / "train_receipt.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="models/Qwen-Image-2.1")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--epochs", type=int, default=5)
    train(p.parse_args())
