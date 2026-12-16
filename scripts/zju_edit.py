"""Common batch-safe Qwen editing helpers for LoRA and direct DiT adapters."""

import torch
from diffusers import QwenImage21Pipeline
from PIL import Image

from zju_pairs import fingerprint


class BatchEdit(QwenImage21Pipeline):
    """Use one guide per sample and retain the positive and negative slot layouts separately."""

    def encode_prompt(self, *args, **kwargs):
        embeds = kwargs.get("prompt_embeds")
        if embeds is not None:
            kwargs["image_pad_mask"] = self.layouts[id(embeds)]
        return super().encode_prompt(*args, **kwargs)

    def prepare_latents(self, images, batch_size, *args, **kwargs):
        # The public img2img call otherwise repeats guide zero for every prompt.
        if len(images) != 1 or batch_size != len(self.guides) or self.guides[0].size != (256, 256):
            raise ValueError("Expected one 256px condition per sample")
        tensors = [images[0]] + [
            self.image_processor.preprocess(x, width=256, height=256).unsqueeze(2)
            for x in self.guides[1:]
        ]
        return super().prepare_latents([torch.cat(tensors)], batch_size, *args, **kwargs)


def guide(data, row):
    x = Image.open(data / "pairs" / row["key"] / "guide.png").convert("RGBA")
    if x.size != (256, 256) or fingerprint(x) != row["guide_sha"]:
        raise ValueError(f"Changed condition {row['key']}")
    return x


def stack(pipe, states):
    if any(a is not None or not torch.equal(mask, states[0][2]) for _, a, mask in states):
        raise ValueError("Cannot share these image token layouts")
    e = torch.cat([x[0] for x in states]).cuda()
    pipe.layouts[id(e)] = torch.cat([x[2] for x in states]).cuda()
    return e


def batches(rows, n):
    for start in range(0, len(rows), n):
        yield rows[start : start + n]
