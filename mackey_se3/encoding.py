"""L=1 spherical plane waves with real packing (paper Eqs. 4–6)."""
import math
import torch
from torch import nn
from .config import ConfiguredCodec
from .geometry import Layout, SIZES, hemisphere


def _prepare(x, pose, width):
    if x.ndim != 4 or x.size(-1) != width or not x.is_floating_point():
        raise ValueError(f"Expected floating features [batch, heads, tokens, {width}]")
    R, t = pose
    if (R.ndim not in (3, 4) or R.shape[-2:] != (3, 3)
            or t.shape != R.shape[:-1] or R.size(-3) != x.size(-2)
            or (R.ndim == 4 and R.size(0) not in (1, x.size(0)))):
        raise ValueError("Pose must match tokens: R [B,N,3,3], t [B,N,3] or unbatched")
    if not (R.is_floating_point() and t.is_floating_point()):
        raise TypeError("Camera poses must be floating point")
    if R.device != x.device or t.device != x.device:
        raise ValueError("Camera poses and features must be on the same device")
    dtype = torch.float64 if torch.float64 in (x.dtype, R.dtype, t.dtype) else torch.float32
    return (x.to(dtype), R.to(dtype).reshape(-1, 1, x.size(2), 3, 3),
            t.to(dtype).reshape(-1, 1, x.size(2), 1, 3))


def _preset(name="octa6", width=64, kappa_min=.05, kappa_max=3.):
    layout = Layout.preset(name, width, kappa_min, kappa_max)
    # Build the experiment schedule on CPU, independent of torch's default dtype.
    if name == "adaptive6o2i":
        levels = torch.logspace(math.log10(kappa_min), math.log10(kappa_max),
                                len(layout.rules), dtype=torch.float32, device="cpu")
    else:
        levels = torch.linspace(math.log(kappa_min), math.log(kappa_max),
                                len(layout.rules), dtype=torch.float32, device="cpu").exp()
    return Layout(layout.rules, levels.tolist(), layout.passthrough)


def _phase(angle):
    if angle.dtype == torch.float32:
        # Two-part range reduction for moderate phases. For larger arguments
        # leave range reduction to the backend's trigonometric functions.
        n = (angle / (2*math.pi)).round()
        hi = 6.28125
        reduced = (angle - hi*n) - (2*math.pi-hi)*n
        angle = torch.where(angle.abs() <= 30000, reduced, angle)
    return angle.cos(), angle.sin()


class _Group(nn.Module):
    """One contiguous set of equal quadrature rules, vectorized over bands."""
    def __init__(self, rule, frequencies):
        super().__init__()
        self.rule = rule
        self.count = len(frequencies)
        self.packed = self.count * SIZES[rule]
        nodes, weights = zip(*hemisphere(rule))
        # These are derived constants. Preserve their precision even if the layer
        # is converted to fp16/bfloat16, then use the requested compute dtype.
        self.constants = (nodes, tuple(math.sqrt(2*w) for w in weights), frequencies)
        self._tables = {}

    def _apply(self, fn, *args, **kwargs):
        self._tables.clear()
        return super()._apply(fn, *args, **kwargs)

    def tables(self, ref):
        key = (ref.device, ref.dtype)
        if key not in self._tables:
            # Tables built during streaming inference can later be used for training.
            with torch.inference_mode(False):
                self._tables[key] = tuple(ref.new_tensor(a) for a in self.constants)
        return self._tables[key]

    def transform(self, x, R, t, inverse):
        omega, scale, freq = self.tables(x)
        # Contract over xyz before adding the band axis. A batched 1x3 GEMM
        # can round differently at large origins, especially on oblique axes.
        displacement = torch.einsum("bni,mi->bnm", t[:, 0, :, 0], omega)
        angle = displacement[:, None, :, None, :] * freq[:, None]
        c, s = _phase(angle)
        if inverse:
            re, im = x.unflatten(-1, (self.count, -1)).chunk(2, dim=-1)
            scalar = ((re*c + im*s)*scale).sum(-1, keepdim=True)
            xyz = ((im*c - re*s)*scale) @ omega @ R
            out = torch.cat((scalar, math.sqrt(3)*xyz), dim=-1)
        else:
            block = x.unflatten(-1, (self.count, 4))
            scalar = block[..., :1]
            xyz = math.sqrt(3) * ((block[..., 1:] @ R.mT) @ omega.T)
            out = torch.cat(((scalar*c - xyz*s)*scale, (scalar*s + xyz*c)*scale), -1)
        return out.flatten(-2)


class MackeyRoPE(ConfiguredCodec):
    """Per-head encoding. Use encode on Q, K and V, and decode on SDPA output."""
    def __init__(self, layout=None):
        super().__init__()
        self.layout = _preset() if layout is None else layout
        self._set_spec("native-v2", self.layout.rules, self.layout.frequencies,
                       self.layout.passthrough)
        self.input_dim = self.layout.input_dim
        self.output_dim = self.layout.output_dim
        self.groups = nn.ModuleList()
        i = 0
        while i < len(self.layout.rules):
            rule = self.layout.rules[i]
            j = i + 1
            while j < len(self.layout.rules) and self.layout.rules[j] == rule:
                j += 1
            self.groups.append(_Group(rule, self.layout.frequencies[i:j]))
            i = j

    @classmethod
    def preset(cls, name="octa6", width=64, kappa_min=0.05, kappa_max=3.0):
        return cls(_preset(name, width, kappa_min, kappa_max))

    @classmethod
    def for_head_dim(cls, head_dim, *, kappa_min=.05, kappa_max=3.):
        """Keep all input channels of a pretrained head, expanding encoded width."""
        if type(head_dim) is not int or head_dim < 4:
            raise ValueError("A head must contain at least four channels")
        if not 0 < kappa_min <= kappa_max < float("inf"):
            raise ValueError("Require finite 0 < kappa_min <= kappa_max")
        count, tail = divmod(head_dim, 4)
        freqs = tuple(kappa_min * (kappa_max/kappa_min)**(i/max(1, count-1))
                      for i in range(count))
        return cls(Layout(("octa6",)*count, freqs, tail))

    def extra_repr(self):
        return f"in={self.input_dim}, out={self.output_dim}, layout={self.layout!r}"

    def _map(self, x, pose, inverse):
        original = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            x, R, t = _prepare(x, pose, self.output_dim if inverse else self.input_dim)
            parts = []
            start = 0
            for group in self.groups:
                end = start + (group.packed if inverse else 4 * group.count)
                parts.append(group.transform(x[..., start:end], R, t, inverse))
                start = end
            if self.layout.passthrough:
                parts.append(x[..., start:])
            return torch.cat(parts, dim=-1).to(original)

    def encode(self, x, pose):
        return self._map(x, pose, False)

    def decode(self, y, pose):
        return self._map(y, pose, True)

    forward = encode
    encode_query = encode
    encode_kv = encode
