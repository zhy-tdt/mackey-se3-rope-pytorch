"""Appendix B local lifts. These use distinct Q and KV maps, not the native isometry."""
import math
import torch
from .config import ConfiguredCodec
from .encoding import _prepare


class T3(ConfiguredCodec):
    """Lift affine [xyz,w] or adjoint [omega,v] blocks with identity gauge.

    The adjoint convention is (omega, v) -> (R omega, R v + t cross R omega).
    Non-identity gauges belong outside this module. See docs/math.md.
    """
    def __init__(self, mode="sin", kappa=0.02, blocks=1, passthrough=0):
        super().__init__()
        if mode not in ("sin", "octa6", "adj") or not (math.isfinite(kappa) and kappa > 0):
            raise ValueError("Expected sin, octa6 or adj and a finite positive frequency")
        if type(blocks) is not int or blocks < 1 or type(passthrough) is not int or passthrough < 0:
            raise ValueError("Invalid number of blocks or passthrough channels")
        self.mode, self._kappa, self.blocks = mode, float(kappa), blocks
        self._set_spec("t3-v2", mode, self._kappa, blocks, passthrough)
        self.d = 6 if mode == "adj" else 4
        self.m = {"sin": 10, "octa6": 6, "adj": 18}[mode]
        self.input_dim = blocks * self.d + passthrough
        self.output_dim = blocks * self.m + passthrough

    @property
    def kappa(self):
        return self._kappa

    def _map(self, x, pose, op):
        original = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            x, R, t = _prepare(x, pose, self.output_dim if op == "decode" else self.input_dim)
            k = self.kappa
            phase = t.double() * k
            phase = (phase - (2*math.pi)*(phase/(2*math.pi)).round()).to(t.dtype)
            c, s = phase.cos(), phase.sin()
            stride = self.m if op == "decode" else self.d
            end = self.blocks * stride
            b = x[..., :end].unflatten(-1, (self.blocks, stride))
            if op == "decode":
                if self.mode == "octa6":
                    a, h = b.chunk(2, -1)
                    base = torch.cat((h*c-a*s, (a*c+h*s).sum(-1, keepdim=True)*(k/3)), -1)
                else:
                    base = b[..., :self.d]
                    a, h = b[..., self.d:].chunk(2, -1)
                    if self.mode == "adj":
                        u, v = ((a*c.repeat_interleave(2, -1) + h*s.repeat_interleave(2, -1))
                                / math.sqrt(k)).unflatten(-1, (3, 2)).unbind(-1)
                        extra = u.roll(2, -1) - v.roll(1, -1)
                        base = torch.cat((base[..., :3], base[..., 3:] + extra), -1)
                    else:
                        base = torch.cat((base[..., :3]+(a*c-h*s)/math.sqrt(k), base[..., 3:]), -1)
                tail = base[..., 3:] @ R if self.mode == "adj" else base[..., 3:]
                y = torch.cat((base[..., :3] @ R, tail), -1)
            else:
                xyz = b[..., :3] @ R.mT
                tail = b[..., 3:] @ R.mT if self.mode == "adj" else b[..., 3:]
                if self.mode == "octa6":
                    a = tail * (k/3 if op == "q" else 1/k)
                    y = torch.cat((a*c-xyz*s, a*s+xyz*c), -1)
                else:
                    if self.mode == "adj":
                        # q_v dot (e_j cross k_omega) for each axis j.
                        u = (tail.roll(-2, -1), -tail.roll(-1, -1)) if op == "q" else (
                            xyz.roll(-1, -1), xyz.roll(-2, -1))
                        u = torch.stack(u, -1).flatten(-2)
                        c, s = c.repeat_interleave(2, -1), s.repeat_interleave(2, -1)
                    else:
                        u = xyz if op == "q" else tail
                    u = u / math.sqrt(k)
                    re, im = (u*c, -u*s) if op == "q" else (u*s, u*c)
                    if self.mode == "adj":
                        im = -im
                    y = torch.cat((xyz, tail, re, im), -1)
            return torch.cat((y.flatten(-2), x[..., end:]), -1).to(original)

    def encode_query(self, x, pose):
        return self._map(x, pose, "q")

    def encode_kv(self, x, pose):
        return self._map(x, pose, "kv")

    def decode(self, x, pose):
        return self._map(x, pose, "decode")

    forward = encode_query
