"""Batch-first self/cross attention and reusable streaming memory."""
import math
import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention
from .encoding import MackeyRoPE


def mha_mask(attn_mask=None, key_padding_mask=None, *, num_heads=1):
    """Convert PyTorch MHA blocked positions to an SDPA visibility/additive mask."""
    if type(num_heads) is not int or num_heads <= 0:
        raise ValueError("num_heads must be a positive integer")
    for mask in (attn_mask, key_padding_mask):
        if mask is not None and mask.dtype != torch.bool and not mask.is_floating_point():
            raise TypeError("Expected bool or additive float masks")
    a, b = attn_mask, key_padding_mask
    if a is not None:
        if a.ndim == 3 and a.size(0) % num_heads == 0:
            a = a.unflatten(0, (-1, num_heads))
        elif a.ndim != 2:
            raise ValueError("Expected [Q,K] or [B*H,Q,K] attention mask")
    if b is not None:
        if b.ndim != 2:
            raise ValueError("Expected [B,K] key padding mask")
        b = b[:, None, None, :]
    if a is None or b is None:
        single = a if b is None else b
        return ~single if single is not None and single.dtype == torch.bool else single
    if a.size(-1) != b.size(-1) or (a.ndim == 4 and a.size(0) != b.size(0)):
        raise ValueError("Mask batch or key sizes differ")
    if a.dtype == b.dtype == torch.bool:
        return ~(a | b)
    if a.dtype == torch.bool:
        a = torch.zeros_like(a, dtype=b.dtype).masked_fill(a, -torch.inf)
    if b.dtype == torch.bool:
        b = torch.zeros_like(b, dtype=a.dtype).masked_fill(b, -torch.inf)
    return a + b


def _attend(q, k, v, codec, pose, mask, causal, dropout):
    if mask is not None:
        if causal:
            raise ValueError("Pass either a mask or causal=True")
        if mask.dtype != torch.bool:
            if not mask.is_floating_point():
                raise TypeError("Mask must be boolean (True = visible) or additive floating point")
            mask = mask.to(q.dtype)
        if mask.ndim not in (2, 4):
            raise ValueError("Mask shape must be [Q,K] or broadcastable [B,H,Q,K]")
    if causal and q.size(-2) != k.size(-2):
        raise ValueError("Use an explicit mask for non-square causal attention")
    out = scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout,
                                       is_causal=causal,
                                       scale=1/math.sqrt(getattr(codec, "scale_dim", codec.input_dim)))
    return codec.decode(out, pose)


class MackeyAttention(nn.Module):
    """Projected multi-head attention on [B,N,embed_dim]. Camera-to-world poses."""
    def __init__(self, embed_dim, num_heads, codec=None, *, dropout=0., bias=True):
        super().__init__()
        if min(embed_dim, num_heads) <= 0 or not 0 <= dropout < 1:
            raise ValueError("Check embed_dim, num_heads and dropout")
        self.codec = codec if codec is not None else MackeyRoPE()
        self.num_heads = num_heads
        self.dropout = dropout
        hidden = num_heads * self.codec.input_dim
        self.q_proj = nn.Linear(embed_dim, hidden, bias=bias)
        self.k_proj = nn.Linear(embed_dim, hidden, bias=bias)
        self.v_proj = nn.Linear(embed_dim, hidden, bias=bias)
        self.out_proj = nn.Linear(hidden, embed_dim, bias=bias)

    @classmethod
    def from_ray192(cls, state):
        """Import one isolated 156→192 branch with its saved frequency tensors."""
        from .camera import RayMackey192
        keys = {"kappas_octa", "kappas_icosa"}
        names = ("q_proj", "k_proj", "v_proj", "out_proj")
        keys.update(f"{p}.{suffix}" for p in names for suffix in ("weight", "bias"))
        if set(state) != keys:
            raise ValueError("Expected exactly four biased projections and two frequency banks "
                             "from an isolated Ray-192 branch (no parent prefixes)")
        ko, ki = state["kappas_octa"], state["kappas_icosa"]
        w = state["q_proj.weight"]
        if (ko.shape != (6,) or ki.shape != (3,) or w.ndim != 2 or w.size(0) != 156
                or not all(t.is_floating_point() for t in state.values())):
            raise ValueError("Expected 6 + 3 bands and 156 projection channels")
        codec = RayMackey192(frequencies=ko.tolist()+ki.tolist())
        layer = cls(w.size(1), 1, codec).to(device=w.device, dtype=w.dtype)
        for p in names:
            sub = {s: state[f"{p}.{s}"] for s in ("weight", "bias")}
            if any(t.dtype != w.dtype or t.device != w.device for t in sub.values()):
                raise ValueError("All projection tensors must share a dtype and device")
            getattr(layer, p).load_state_dict(sub)
        return layer

    @classmethod
    @torch.no_grad()
    def from_mha(cls, source, codec=None):
        """Copy packed MHA projections. Supply poses at call time. Rebuild optimizers."""
        if (type(source) is not nn.MultiheadAttention or source.in_proj_weight is None
                or not source.batch_first or source.add_zero_attn
                or source.bias_k is not None or source.bias_v is not None):
            raise ValueError("Expected plain batch_first MultiheadAttention with packed QKV "
                             "and no extra attention slots")
        dim = source.embed_dim // source.num_heads
        if codec is None:
            codec = MackeyRoPE.for_head_dim(dim)
        if codec.input_dim != dim:
            raise ValueError(f"Source head width is {dim}, codec expects {codec.input_dim}. "
                             "Choose a matching input width or train new projections.")
        w, bias = source.in_proj_weight, source.in_proj_bias
        if (source.out_proj.bias is None) != (bias is None):
            raise ValueError("Inconsistent MHA biases")
        result = cls(source.embed_dim, source.num_heads, codec, dropout=source.dropout,
                     bias=bias is not None).to(device=w.device, dtype=w.dtype)
        for i, dest in enumerate((result.q_proj, result.k_proj, result.v_proj)):
            dest.weight.copy_(w.chunk(3)[i]).requires_grad_(w.requires_grad)
            if bias is not None:
                dest.bias.copy_(bias.chunk(3)[i]).requires_grad_(bias.requires_grad)
        for dest, src in zip(result.out_proj.parameters(), source.out_proj.parameters()):
            dest.copy_(src).requires_grad_(src.requires_grad)
        return result.train(source.training)

    def _project(self, layer, x):
        if x.ndim != 3 or x.size(-1) != layer.in_features or x.size(1) < 1:
            raise ValueError(f"Expected nonempty [B,N,{layer.in_features}] tokens")
        return layer(x).unflatten(-1, (self.num_heads, -1)).transpose(1, 2)

    def _kv(self, memory, pose):
        return tuple(self.codec.encode_kv(self._project(layer, memory), pose)
                     for layer in (self.k_proj, self.v_proj))

    def _output(self, q, k, v, pose, mask, causal):
        y = _attend(q, k, v, self.codec, pose, mask, causal,
                    self.dropout if self.training else 0.)
        return self.out_proj(y.transpose(1, 2).flatten(-2))

    def forward(self, x, pose, memory=None, memory_pose=None, *, mask=None, causal=False):
        """Omit both memory arguments for self attention. Boolean True means keep."""
        if (memory is None) != (memory_pose is None):
            raise ValueError("Pass both memory and memory_pose, or neither")
        if memory is None:
            memory, memory_pose = x, pose
        if x.size(0) != memory.size(0):
            raise ValueError("Query and memory batch sizes differ")
        q = self.codec.encode_query(self._project(self.q_proj, x), pose)
        k, v = self._kv(memory, memory_pose)
        return self._output(q, k, v, pose, mask, causal)

    def _cache_stamp(self):
        if self.training:
            raise RuntimeError("Streaming is inference-only. Call layer.eval() first.")
        params = [p for layer in (self.k_proj, self.v_proj) for p in layer.parameters()]
        if any(torch.is_inference(p) for p in params):
            raise RuntimeError("Construct weights outside inference_mode() for cache version "
                               "checks. Calls to read/write may use inference_mode().")
        return (id(self.codec), *((id(p), p._version, p.device, p.dtype) for p in params))

    @torch.no_grad()
    def write(self, cache, memory, pose):
        """Encode only incoming tokens, without touching the stored prefix."""
        version = self._cache_stamp()
        k, v = self._kv(memory, pose)
        cache._append(self, version, k, v)
        return cache

    @torch.no_grad()
    def read(self, cache, x, pose, *, mask=None):
        """Cross-attend to all written slots or an explicit visibility mask."""
        version = self._cache_stamp()
        q = self.codec.encode_query(self._project(self.q_proj, x), pose)
        k, v = cache._read(self, version, q)
        return self._output(q, k, v, pose, mask, False)
