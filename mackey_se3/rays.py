"""Camera helpers. Poses map camera columns into the world: x_w = R x_c + t."""
import torch


def validate_pose(pose, atol=1e-4):
    """Optional eager validation, outside the training hot path."""
    R, t = pose
    if R.shape[-2:] != (3, 3) or t.shape != R.shape[:-1]:
        raise ValueError("Expected R [...,3,3] and t [...,3]")
    if not (R.is_floating_point() and t.is_floating_point()
            and R.isfinite().all() and t.isfinite().all()):
        raise ValueError("Pose must be finite floating point")
    M = R.to(torch.float64 if R.dtype == torch.float64 else torch.float32)
    eye = torch.eye(3, device=M.device, dtype=M.dtype)
    if not torch.allclose(M.mT @ M, eye.expand_as(M), atol=atol, rtol=0) or (torch.linalg.det(M) < 0).any():
        raise ValueError("Expected a proper rotation (orthogonal with determinant +1)")


def pose_from_matrix(matrix, *, world_to_camera=False):
    """Convert [...,3,4] or [...,4,4] rigid transforms to camera-to-world poses."""
    if matrix.shape[-2:] not in ((3, 4), (4, 4)):
        raise ValueError("Expected a 3x4 or 4x4 rigid transform")
    R, t = matrix[..., :3, :3], matrix[..., :3, 3]
    if world_to_camera:
        R = R.mT
        with torch.autocast(device_type=R.device.type, enabled=False):
            if R.dtype in (torch.float16, torch.bfloat16):
                R, t = R.float(), t.float()
            t = -(R @ t.unsqueeze(-1)).squeeze(-1)
    return R, t


def pinhole_rays(K, pixels):
    """K [...,3,3] and pixel centers [...,P,2] in (u,v) order -> unit local rays."""
    if K.shape[-2:] != (3, 3) or pixels.shape[-1] != 2:
        raise ValueError("Expected K [...,3,3] and pixels [...,P,2]")
    if not K.is_floating_point():
        raise TypeError("Camera intrinsics must be floating point")
    dtype = torch.float64 if torch.float64 in (K.dtype, pixels.dtype) else torch.float32
    with torch.autocast(device_type=K.device.type, enabled=False):
        xy = pixels.to(device=K.device, dtype=dtype)
        uv1 = torch.cat((xy, torch.ones_like(xy[..., :1])), -1)
        dirs = torch.linalg.solve(K.to(dtype), uv1.mT).mT
        return torch.nn.functional.normalize(dirs, dim=-1)


def ray_rotation(d):
    """Minimal rotation +z -> d. At exactly -z choose pi about the x axis."""
    if d.size(-1) != 3 or not d.is_floating_point():
        raise ValueError("Rays must be floating [...,3]")
    if d.dtype in (torch.float16, torch.bfloat16):
        d = d.float()
    length = torch.linalg.vector_norm(d, dim=-1, keepdim=True)
    if not torch.isfinite(length).all() or (length == 0).any():
        raise ValueError("Rays must be finite and nonzero")
    x, y, z = (d / length).unbind(-1)
    # Stable near either pole. South uses the equivalent (1-z)/(x²+y²).
    xy2 = x.square() + y.square()
    south = (xy2 == 0) & (z < 0)
    inv = torch.where(z >= 0, 1/(1+z.clamp_min(0)),
                      (1-z)/torch.where(xy2 > 0, xy2, torch.ones_like(xy2)))
    a, b, c = 1-x*x*inv, -x*y*inv, 1-y*y*inv
    c = torch.where(south, -torch.ones_like(c), c)
    return torch.stack((a,b,x, b,c,y, -x,-y,z), -1).unflatten(-1, (3, 3))


def patch_pose(pose, rays):
    """Eq. (9). For F cameras and P rays each, return F*P tokens in frame-major order."""
    R, t = pose
    if (R.ndim not in (3, 4) or R.shape[-2:] != (3, 3) or t.shape != R.shape[:-1]
            or rays.shape[:-2] != R.shape[:-2]):
        raise ValueError("Expected [B,F,3,3], [B,F,3], [B,F,P,3] (or all unbatched)")
    local = ray_rotation(rays)
    dtype = torch.promote_types(R.dtype, local.dtype)
    with torch.autocast(device_type=R.device.type, enabled=False):
        rotations = R.to(dtype).unsqueeze(-3) @ local.to(dtype)
    origins = t.unsqueeze(-2).expand(*t.shape[:-1], rays.size(-2), 3)
    return rotations.flatten(-4, -3), origins.flatten(-3, -2)
