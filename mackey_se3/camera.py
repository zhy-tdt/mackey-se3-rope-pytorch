"""A 156-to-192 camera head with explicit per-token ray frames and patch indices."""
import math
import torch
from .config import ConfiguredCodec
from .encoding import MackeyRoPE, _prepare
from .geometry import Layout


def patch_grid(height, width, frames=1, *, device=None):
    """Frame-major, row-major patch indices (u,v), shape [frames*height*width,2]."""
    if any(type(v) is not int or v < 1 for v in (height, width, frames)):
        raise ValueError("Grid sizes and frames must be positive integers")
    index = torch.arange(height*width, device=device)
    return torch.stack((index % width, index // width), dim=-1).repeat(frames, 1)


class RayMackey192(ConfiguredCodec):
    """Single-head camera layout. Pose is (R_ray_to_world, t_world, patch_xy).

    Explicit xy permits a query subset or a chunk that starts in mid-frame.
    Use MackeyAttention(..., 1, RayMackey192()) for a projected camera branch.
    """
    input_dim = 156
    output_dim = 192
    scale_dim = 192

    def __init__(self, kappa_min=.2, kappa_max=12., *, frequencies=None):
        super().__init__()
        if frequencies is None:
            if not 0 < kappa_min <= kappa_max < float("inf"):
                raise ValueError("Require finite 0 < kappa_min <= kappa_max")
            frequencies = torch.linspace(math.log(kappa_min), math.log(kappa_max), 9,
                                         device="cpu", dtype=torch.float32).exp().tolist()
        layout = Layout(("octa6",)*6 + ("icosa12",)*3, frequencies)
        self.bands = MackeyRoPE(layout)
        self._set_spec("ray192-v1", layout.frequencies)

    @staticmethod
    def _grid_rotation(features, xy, inverse):
        # Two orthogonal 48-channel blocks, each stored as two halves.
        freq = 100. ** (-torch.arange(24, device=features.device, dtype=features.dtype) / 24)
        theta = xy.unsqueeze(-1) * freq
        a, b = features.unflatten(-1, (2, 48)).chunk(2, -1)
        c = theta.cos()
        s = theta.sin() if inverse else -theta.sin()
        return torch.cat((a*c - b*s, a*s + b*c), -1).flatten(-2)

    def _transform(self, z, pose, inverse):
        if len(pose) != 3:
            raise ValueError("Provide ray-to-world rotation, world origin and patch indices")
        R, t, xy = pose
        if (xy.ndim not in (2, 3) or xy.shape[-2:] != (z.size(2), 2)
                or (xy.ndim == 3 and xy.size(0) not in (1, z.size(0)))):
            raise ValueError("Patch indices must be [N,2] or [B,N,2] in (column,row) order")
        with torch.autocast(device_type=z.device.type, enabled=False):
            x, rot, _ = _prepare(z, (R, t), self.output_dim if inverse else self.input_dim)
            xy = xy.to(x).reshape(-1, 1, z.size(2), 2)
            vectors, waves, grid = x.split((24, 72 if inverse else 36, 96), dim=-1)
            vectors = vectors.unflatten(-1, (8, 3)) @ (rot if inverse else rot.mT)
            transform = self.bands.decode if inverse else self.bands.encode
            return torch.cat((vectors.flatten(-2), transform(waves, (R, t)),
                              self._grid_rotation(grid, xy, inverse)), -1).to(z.dtype)

    def encode(self, x, pose):
        return self._transform(x, pose, False)

    def decode(self, y, pose):
        return self._transform(y, pose, True)

    forward = encode
    encode_query = encode
    encode_kv = encode
