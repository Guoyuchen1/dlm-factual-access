"""Loading LLaDA / Dream and a thin adapter that hides their structural differences.

Coordinate convention used everywhere in this repository
---------------------------------------------------------
All token positions are *prompt coordinates*: indices into
``tokenizer.encode(text, add_special_tokens=False)``.

* LLaDA is a native masked LM: ``logits[:, p]`` predicts token ``p`` and module
  hooks see the same sequence.
* Dream keeps Qwen2.5's autoregressive head (``h_i`` predicts token ``i+1``) and
  expects a BOS token. ``DLM`` wraps ``model.forward`` to prepend BOS and drop the
  last logit row, so ``logits[:, p]`` again predicts token ``p``. Module hooks,
  however, still see the BOS-prefixed sequence; ``DLM.offset`` (1 for Dream, 0
  for LLaDA) converts a prompt position into a hook position.
"""

import torch

LLADA_MASK_ID = 126336

MODEL_ALIASES = {
    "llada": "GSAI-ML/LLaDA-8B-Base",
    "dream": "Dream-org/Dream-v0-Base-7B",
    "llada-instruct": "GSAI-ML/LLaDA-8B-Instruct",
    "dream-instruct": "Dream-org/Dream-v0-Instruct-7B",
}


def resolve_model_path(name_or_path):
    return MODEL_ALIASES.get(name_or_path, name_or_path)


def model_slug(model_path):
    """File-name slug used by the covariance cache (kept compatible with old caches)."""
    return model_path.replace("/", "__").replace("\\", "__")


def _install_dream_shift(model, bos_id):
    real_forward = model.forward

    def shifted_forward(input_ids=None, *args, **kwargs):
        if input_ids is None:
            return real_forward(input_ids=input_ids, *args, **kwargs)
        bos = input_ids.new_full((input_ids.shape[0], 1), bos_id)
        out = real_forward(input_ids=torch.cat([bos, input_ids], dim=1), *args, **kwargs)
        out.logits = out.logits[:, :-1, :]
        return out

    model.forward = shifted_forward


class DLM:
    """A masked diffusion LM plus the handles every experiment needs."""

    def __init__(self, model, tokenizer, model_path, mask_id=None):
        self.model = model
        self.tokenizer = tokenizer
        self.model_path = model_path
        inner = model.model
        if hasattr(inner, "transformer"):
            self.arch = "llada"
            self.layers = list(inner.transformer.blocks)
        elif hasattr(inner, "layers"):
            self.arch = "dream"
            self.layers = list(inner.layers)
        else:
            raise ValueError(f"Unsupported architecture: {type(model).__name__}")
        self.n_layers = len(self.layers)

        if mask_id is None:
            mask_id = getattr(tokenizer, "mask_token_id", None)
        if mask_id is None:
            if self.arch != "llada":
                raise ValueError("tokenizer has no mask_token_id; pass mask_id explicitly")
            mask_id = LLADA_MASK_ID
        self.mask_id = mask_id

        self.offset = 0
        if self.arch == "dream":
            _install_dream_shift(model, tokenizer.bos_token_id)
            self.offset = 1

    # ── module handles ─────────────────────────────────────────────────────
    def block(self, layer):
        return self.layers[layer]

    def attn_out(self, layer):
        """Attention output projection (its output is the attention write to the residual)."""
        blk = self.layers[layer]
        return blk.attn_out if self.arch == "llada" else blk.self_attn.o_proj

    def mlp_out(self, layer):
        """MLP down-projection. Its input is the editing *key*, its output the *value*."""
        blk = self.layers[layer]
        return blk.ff_out if self.arch == "llada" else blk.mlp.down_proj

    def module(self, kind, layer):
        if kind == "block":
            return self.block(layer)
        if kind == "attn":
            return self.attn_out(layer)
        if kind == "mlp":
            return self.mlp_out(layer)
        raise ValueError(kind)

    # ── convenience ────────────────────────────────────────────────────────
    @property
    def device(self):
        return self.model.device

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def tensor(self, ids):
        """list[int] or list[list[int]] -> LongTensor on the model device (batched)."""
        if ids and isinstance(ids[0], int):
            ids = [ids]
        return torch.tensor(ids, device=self.device)

    def logits(self, ids):
        return self.model(input_ids=ids if torch.is_tensor(ids) else self.tensor(ids)).logits

    @torch.no_grad()
    def mlp_io(self, layer, ids, positions=None, which="in"):
        """Input (``"in"``, the key) or output (``"out"``, the value) of ``mlp_out(layer)``.

        ``ids``: [B, L] tensor. ``positions``: one prompt position per row, or ``None``
        for the full sequence (hook coordinates, i.e. including Dream's BOS column).
        Returned in float32.
        """
        cap = {}

        def hook(mod, inp, out):
            cap["v"] = (inp[0] if which == "in" else out).detach()

        h = self.mlp_out(layer).register_forward_hook(hook)
        try:
            self.model(input_ids=ids)
        finally:
            h.remove()
        v = cap["v"]
        if positions is None:
            return v.float()
        rows = torch.arange(v.shape[0], device=v.device)
        pos = torch.as_tensor(positions, device=v.device) + self.offset
        return v[rows, pos].float()

    def freeze(self):
        for p in self.model.parameters():
            p.requires_grad_(False)
        return self


def load_dlm(name_or_path, device="cuda:0", dtype=torch.bfloat16, mask_id=None):
    """Load a LLaDA / Dream checkpoint (``llada``, ``dream`` or any HF path)."""
    from transformers import AutoModel, AutoTokenizer

    path = resolve_model_path(name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModel.from_pretrained(path, trust_remote_code=True,
                                      torch_dtype=dtype).to(device).eval()
    return DLM(model, tokenizer, path, mask_id=mask_id).freeze()
