"""Fixed 256px image-editing layout for Qwen 2.1. Check it against upstream before capture."""

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImage21Transformer2DModel
from peft import LoraConfig

from crisp_qwen.data.spec import ZJU_PANEL
from crisp_qwen.generation.qwen.compat import prefix_segments
from crisp_qwen.core.io import require
from crisp_qwen.generation.qwen.views import region_losses
from crisp_qwen.generation.qwen.batches import validation_rows
from crisp_qwen.core.geometry import GRID, GUIDE_SLOTS, LATENT_CHANNELS, TARGET_TOKENS
from crisp_qwen.generation.qwen.condition import spatial_condition


def model_with_lora(path):
    net = QwenImage21Transformer2DModel.from_pretrained(
        path, subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True
    )
    return configure_lora(net.cuda())


def configure_lora(net):
    net.requires_grad_(False)
    net.add_adapter(
        LoraConfig(
            r=8,
            lora_alpha=8,
            lora_dropout=0.0,
            init_lora_weights="gaussian",
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        )
    )
    params = {k: p for k, p in net.named_parameters() if p.requires_grad}
    count = len(net.transformer_blocks) * 4 * 2
    if len(params) != count or sum(p.numel() for p in params.values()) != count * net.inner_dim * 8:
        raise ValueError("Unexpected LoRA targets")
    for name, p in params.items():
        require("lora_" in name, "Unexpected trainable parameter")
        p.data = p.data.float()
    return net.train(), params


FEATURES = ("condition", "target", "prompt", "mask")
METRICS = ("objective", "global", "foreground", "background")


class FlowInputs:
    """The same time/noise protocol for training, independent validation and replay."""

    rows = None
    prompt_encoder = None
    select_row = None

    def __init__(self, path, bank):
        self.bank = bank
        self.rows = {v: j for j, v in enumerate(bank["row_ids"].tolist())} if "row_ids" in bank else None
        sched = FlowMatchEulerDiscreteScheduler.from_pretrained(
            path, subfolder="scheduler", local_files_only=True
        )
        self.times = sched.timesteps.cuda() / 1000
        self.sigmas = sched.sigmas.to("cuda", torch.bfloat16)
        if sched.config.num_train_timesteps != 1000:
            raise ValueError("Unexpected flow training schedule")
        self.generator = torch.Generator(device="cuda")

    def __call__(self, i, t, seed, *, buffers=None):
        if self.select_row is not None:
            self.select_row(i)
        if self.rows is not None:
            i = self.rows[i]
        # Training uses the graph's existing storage. Validation keeps independent inputs.
        parts = []
        for j, key in enumerate(FEATURES):
            if key == "prompt" and self.prompt_encoder is not None:
                value = self.prompt_encoder(i).to(self.times.device)
            elif buffers is None:
                value = self.bank[key][i : i + 1].to(self.times.device, non_blocking=True)
            else:
                value = buffers[j]
                value.copy_(self.bank[key][i : i + 1], non_blocking=True)
            parts.append(value)
        noise = torch.randn(
            (1, LATENT_CHANNELS, TARGET_TOKENS),
            device=self.times.device,
            dtype=torch.bfloat16,
            generator=self.generator.manual_seed(seed),
        ).transpose(1, 2)
        return parts + [noise, self.times[t : t + 1], self.sigmas[t : t + 1]]


@torch.no_grad()
def validate_flow(flow, data, rows, indices, pattern=None, *, panel=ZJU_PANEL):
    records = []
    selected = validation_rows(rows, pattern, panel=panel)
    if len(indices) != 4:
        raise ValueError("Expected four reference timesteps")
    training = flow.model.training
    flow.model.eval()
    try:
        for v, row in selected:
            for j, t in enumerate(indices):
                batch = data(len(rows) - len(panel.val) + v, t, 700_000 + 4 * v + j)
                result = flow.compute(batch, reference=True)
                records.append(dict(key=row["key"], index=t, **dict(zip(METRICS, result.tolist()))))
    finally:
        flow.model.train(training)
    avg = {k: sum(r[k] for r in records) / len(records) for k in METRICS}
    if not torch.isfinite(torch.tensor(list(avg.values()))).all():
        raise ValueError("Nonfinite validation")
    return dict(mean=avg, records=records)


class FlowStep:
    """Cache a common condition layout followed by one contiguous target image."""

    shapes = [(1, GRID, GRID), (1, GRID, GRID)]

    def __init__(self, model, bank, objective, *, capture_stream=None):
        self.model = model
        self.lfp = objective == "lfp"
        device = next(model.parameters()).device
        require(
            bank["condition"].shape == bank["target"].shape
            and bank["target"].shape[1:] == (TARGET_TOKENS, LATENT_CHANNELS),
            "Expected one grid each for the guide and the target",
        )
        self.img_mask = bank["img_mask"].to(device)
        require(
            model.config.causal_condition
            and self.img_mask.shape == (1, bank["prompt"].shape[1] + GUIDE_SLOTS)
            and self.img_mask.dtype == torch.bool
            and self.img_mask[0, :-GUIDE_SLOTS].sum() == GUIDE_SLOTS
            and self.img_mask[0, -GUIDE_SLOTS:].all(),
            "Expected a causal guide layout ending in target image slots",
        )
        # Same operations as QwenImage21Transformer2DModel.forward, with indices
        # and positions created once outside CUDA graph capture.
        mask = self.img_mask[0]
        self.expand = torch.arange(len(mask), device=device).repeat_interleave(torch.where(mask, 4, 1))
        layout = mask[self.expand]
        self.positions = layout.nonzero(as_tuple=True)[0]
        self.rotary = model.pos_embed(self.shapes, layout, device=layout.device)
        ids, self.is_target = model.build_token_metadata(layout, self.shapes)
        # Both forwards slice the output by position. Check that against the pinned
        # model's target metadata once, outside the captured training step.
        prefix_len = len(layout) - TARGET_TOKENS
        require(
            self.is_target.shape == layout.shape
            and not self.is_target[:prefix_len].any()
            and self.is_target[prefix_len:].all(),
            "Target image tokens must be the final contiguous span",
        )
        self.segments = prefix_segments(ids, prefix_len)
        self.fixed = [torch.empty_like(bank[k][:1], device=device) for k in FEATURES]
        self.fixed.extend(
            [
                torch.empty_like(self.fixed[1]),
                torch.empty(1, device=device),
                torch.empty(1, device=device, dtype=torch.bfloat16),
            ]
        )
        self.graph = None
        self.capture_stream = capture_stream

    def static_forward(self, images, prompt, t):
        net = self.model
        x = net.img_in(images)
        text = net.txt_in(prompt)
        joint = torch.cat((text, text.new_zeros(1, GUIDE_SLOTS, text.shape[2])), dim=1).index_select(
            1, self.expand
        )
        joint.index_copy_(1, self.positions, x)
        t = t.to(x.dtype)
        temb = net.time_text_embed(torch.cat([t, t.new_zeros(1)]), x)
        mod = net.modulation(temb)
        for block in net.transformer_blocks:
            joint = block(
                hidden_states=joint,
                modulation=mod,
                rotary_emb=self.rotary,
                target_token_mask=self.is_target,
                segments=self.segments,
            )
        return net.proj_out(net.norm_out(joint, temb, self.is_target))

    def compute(self, data, reference=False):
        if not reference and hasattr(self.model, "lfp_projection"):
            raise ValueError("Use the eager Diffusers forward for spatial conditioning")
        condition, x, prompt, mask, noise, t, sigma = data
        noisy = (1 - sigma) * x + sigma * noise
        images = torch.cat([condition, noisy], dim=1)
        with spatial_condition(self.model, mask), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=images.is_cuda, cache_enabled=False
        ):
            if reference:
                v = self.model(
                    hidden_states=images,
                    encoder_hidden_states=prompt,
                    timestep=t,
                    img_shapes=[self.shapes],
                    img_mask=self.img_mask,
                    return_dict=False,
                )[0]
            else:
                v = self.static_forward(images, prompt, t)
        # Only x was interpolated with noise. The prefix has no velocity label.
        sq = (v[:, -TARGET_TOKENS:].float() - (noise - x).float()).square()
        g, fg, bg = region_losses(sq, mask)
        objective = (fg + bg) * 0.5 if self.lfp else g
        return torch.stack((objective, g, fg, bg)).flatten()

    def backward(self, reference=False):
        self.model.zero_grad(set_to_none=True)
        self.fixed[2].grad = None
        stats = self.compute(self.fixed, reference)
        stats[0].backward()
        return stats.detach()

    @torch.no_grad()
    def copy(self, data):
        for x, y in zip(self.fixed, data):
            if x is not y:
                x.copy_(y)

    def prepare(self, data, params, eager=False):
        self.copy(data)
        if data[2].requires_grad:
            self.fixed[2].requires_grad_(True)
            params = [*params, self.fixed[2]]
        baseline = self.backward(reference=True)
        gradients = [p.grad.detach().clone() for p in params]
        again = self.backward(reference=True)
        ref_diff = torch.stack([(p.grad - g).abs().max() for p, g in zip(params, gradients)]).max()
        print("ref reproducibility", ref_diff.item(), (baseline - again).abs().max().item(), flush=True)
        print("upstream", baseline.tolist(), "MiB", torch.cuda.max_memory_allocated() / 2**20, flush=True)
        if eager:
            return
        stream = self.capture_stream if self.capture_stream is not None else torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.backward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.stats = self.backward()
        self.graph.replay()
        torch.testing.assert_close(self.stats, baseline, atol=1e-6, rtol=1e-5)
        diff = torch.stack([(p.grad - g).abs().max() for p, g in zip(params, gradients)]).max()
        if not torch.isfinite(diff) or diff > 1e-5:
            raise ValueError(f"Gradient parity failed: {diff.item()}")
        print("graph validated loss", self.stats.tolist(), "max grad error", diff.item(), flush=True)

    def __call__(self, data):
        self.copy(data)
        if self.graph is None:
            result = self.backward(reference=True)
        else:
            self.graph.replay()
            result = self.stats.clone()
        # The captured DiT consumes a static leaf. Send its VJP through the live text encoder.
        if self.fixed[2].requires_grad:
            require(data[2].requires_grad and self.fixed[2].grad is not None, "Missing text gradient")
            data[2].backward(self.fixed[2].grad)
        return result
