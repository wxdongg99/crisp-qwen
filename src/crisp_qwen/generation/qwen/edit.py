"""Common batch-safe Qwen editing helpers for LoRA and direct DiT adapters."""

import torch
from diffusers import QwenImage21Pipeline
from PIL import Image

from crisp_qwen.generation.qwen.compat import execution_device
from crisp_qwen.core.images import fingerprint
from crisp_qwen.core.geometry import IMAGE_SIZE, SIZE


class BatchEdit(QwenImage21Pipeline):
    """Use one guide per sample and retain the positive and negative slot layouts separately."""

    def encode_prompt(self, *args, **kwargs):
        embeds = kwargs.get("prompt_embeds")
        if embeds is not None:
            kwargs["image_pad_mask"] = self.layouts[embeds]
        return super().encode_prompt(*args, **kwargs)

    def prepare_latents(self, images, batch_size, *args, **kwargs):
        # The public img2img call otherwise repeats guide zero for every prompt.
        if len(images) == len(self.guides) == 1 and self.guides[0].size == IMAGE_SIZE and batch_size > 1:
            return super().prepare_latents(images, batch_size, *args, **kwargs)
        if len(images) != 1 or batch_size != len(self.guides) or self.guides[0].size != IMAGE_SIZE:
            raise ValueError("Expected one 256px condition per sample")
        tensors = [images[0]] + [
            self.image_processor.preprocess(x, width=SIZE, height=SIZE).unsqueeze(2)
            for x in self.guides[1:]
        ]
        return super().prepare_latents([torch.cat(tensors)], batch_size, *args, **kwargs)


def guide(data, row):
    x = Image.open(data / "pairs" / row["key"] / "guide.png").convert("RGBA")
    if x.size != IMAGE_SIZE or fingerprint(x) != row["guide_sha"]:
        raise ValueError(f"Changed condition {row['key']}")
    return x


def stack(pipe, states):
    if any(a is not None or not torch.equal(mask, states[0][2]) for _, a, mask in states):
        raise ValueError("Cannot share these image token layouts")
    e = torch.cat([x[0] for x in states]).to(execution_device(pipe))
    pipe.layouts[e] = torch.cat([x[2] for x in states]).to(e.device)
    return e


def batches(rows, n):
    for start in range(0, len(rows), n):
        yield rows[start : start + n]
