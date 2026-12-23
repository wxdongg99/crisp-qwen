"""Single-image CUDA graph for the frozen Qwen3-VL encoder used by cache_zju_lfp."""

import torch

from crisp_qwen.generation.qwen.compat import prompt_ids
from crisp_qwen.core.io import require
from crisp_qwen.core.geometry import GUIDE_SLOTS, IMAGE_SIZE


def guide_tokens(pipe, caption, guide):
    # mark() produces opaque guidance. RGB is identical to compositing this over white.
    require(guide.size == IMAGE_SIZE and guide.mode == "RGB", "Expected one opaque RGB guide")
    return pipe.processor(
        text=[pipe.prompt_template_ti2i.format(caption)],
        images=[guide],
        padding=True,
        padding_side="left",
        return_tensors="pt",
    )


def capture_word(forward, sample):
    # The captured function copies new inputs into the sample's storage. Passing
    # a bank leaf directly would overwrite that fabric on a different label.
    buffer = sample.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        return torch.cuda.make_graphed_callables(forward, (buffer,), num_warmup_iters=3)


class PromptGraph:
    """One guide span, no text padding. Recompute both image and text states on every replay."""

    def __init__(self, pipe, tokens, device, *, learnable=None):
        from transformers.vision_utils import (
            get_vision_cu_seqlens,
            get_vision_interpolation_indices_and_weights,
            get_vision_position_ids,
        )

        net = pipe.text_encoder.model
        visual, language = net.visual, net.language_model
        require(not net.training and not torch.is_grad_enabled(), "The encoder must be frozen")
        require(
            visual.config._attn_implementation == "sdpa"
            and language.config._attn_implementation == "sdpa",
            "The prompt graph requires SDPA",
        )
        self.grid = tokens.image_grid_thw
        self.types = tokens.mm_token_type_ids
        ids, self.image_id = prompt_ids(pipe, tokens)
        self.layout = tokens.input_ids == self.image_id
        self.pad = (ids == self.image_id).unsqueeze(0)
        self.ids = tokens.input_ids.to(device)
        self.pixels = tokens.pixel_values.to(device)
        slots = self.layout[0].nonzero().flatten()
        require(
            len(slots) == GUIDE_SLOTS
            and self.pad.sum() == GUIDE_SLOTS
            and int(slots[-1] - slots[0]) + 1 == GUIDE_SLOTS
            and tokens.attention_mask.all(),
            "Expected a single contiguous guide span without padding",
        )
        start, stop = int(slots[0]), int(slots[-1]) + 1
        grid = self.grid.to(device)
        indices, weights = get_vision_interpolation_indices_and_weights(
            grid,
            num_grid_per_side=visual.num_grid_per_side,
            mode=visual.interpolation_mode,
            align_corners=visual.interpolation_align_corners,
            spatial_merge_size=visual.config.spatial_merge_size,
        )
        # The SDPA vision blocks split by lengths.tolist(). Keep just that fixed metadata on CPU.
        layout = dict(
            grid_thw=grid,
            interp_indices=indices,
            interp_weights=weights,
            position_ids=get_vision_position_ids(grid, visual.spatial_merge_size),
            cu_seqlens=get_vision_cu_seqlens(grid).cpu(),
        )
        pos = net.get_rope_index(
            self.ids, self.types.to(device), grid, attention_mask=tokens.attention_mask.to(device)
        )[0]
        rotary = language.rotary_emb(language.embed_tokens(self.ids), pos)

        def forward(word=None):
            features = visual(self.pixels.to(visual.dtype), **layout)
            hidden = language.embed_tokens(self.ids)
            if word is not None:
                hidden = torch.where((self.ids == self.word_id).unsqueeze(-1), word.to(hidden), hidden)
            hidden[:, start:stop].copy_(features.pooler_output)
            # Same decoder blocks, with a fixed slice instead of boolean indexing in DeepStack.
            for i, layer in enumerate(language.layers):
                hidden = layer(hidden, position_embeddings=rotary, attention_mask=None)
                if i < len(features.deepstack_features):
                    hidden[:, start:stop].add_(features.deepstack_features[i])
            # Diffusers consumes the pre-RMSNorm features, after dropping the system prefix.
            return hidden[:, -self.pad.shape[1] :]

        if learnable is not None:
            self.word_id, sample = learnable
            # A captured graph keeps pointers, not the Python owner of the frozen weights.
            self.constants = (net, layout, rotary)
            self.online = capture_word(forward, sample)
            return
        self.graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                forward()
        torch.cuda.current_stream().wait_stream(side)
        with torch.cuda.graph(self.graph, stream=side):
            self.output = forward()
        # CUDA graph replay references fixed addresses even after this constructor returns.
        self.constants = (net, layout, rotary)

    def encode(self, tokens, word=None):
        require(
            torch.equal(self.grid, tokens.image_grid_thw)
            and torch.equal(self.types, tokens.mm_token_type_ids)
            and torch.equal(self.layout, tokens.input_ids == self.image_id)
            and tokens.attention_mask.all()
            and self.pixels.shape == tokens.pixel_values.shape,
            "Guide layout changed. Use --prompt-encoder eager.",
        )
        self.ids.copy_(tokens.input_ids, non_blocking=True)
        self.pixels.copy_(tokens.pixel_values, non_blocking=True)
        if word is not None:
            return self.online(word), self.pad
        self.graph.replay()
        return self.output.cpu(), self.pad


class GuideEncoder:
    """Keep eager encoding as a reference; refuse mixed results on any parity failure."""

    def __init__(self, pipe, device, mode):
        self.pipe = pipe
        self.device = device
        self.mode = mode
        self.graph = None
        self.checked = set()

    def reference(self, caption, guide):
        e, mask, pad = self.pipe.encode_prompt(caption, image=[guide], device=self.device)
        require(
            mask is None and int(pad.sum()) == GUIDE_SLOTS, "Unexpected prompt padding or condition size"
        )
        return e.cpu(), pad.cpu()

    @torch.no_grad()
    def __call__(self, caption, guide):
        if self.mode == "eager":
            return self.reference(caption, guide)
        with torch.cuda.device(self.device):
            tokens = guide_tokens(self.pipe, caption, guide)
            if self.graph is None:
                try:
                    self.graph = PromptGraph(self.pipe, tokens, self.device)
                except (ImportError, AttributeError, TypeError, ValueError) as exc:
                    if self.mode != "auto":
                        raise
                    print("Unsupported prompt graph. Falling back to eager:", exc, flush=True)
                    self.mode = "eager"
                    return self.reference(caption, guide)
            e, pad = self.graph.encode(tokens)
            if caption not in self.checked:
                ref, ref_pad = self.reference(caption, guide)
                require(
                    torch.equal(e, ref) and torch.equal(pad, ref_pad),
                    "Prompt graph differs from Diffusers. Retry with --prompt-encoder eager.",
                )
                self.checked.add(caption)
                print("CUDA prompt graph verified for", len(self.checked), "captions", flush=True)
            return e, pad
