"""Independent implementation of Mackey-SE(3)-RoPE. Torch is loaded on demand."""
from importlib import import_module
from .geometry import Layout, hemisphere, ORDERS

__version__ = "0.2.0"
_MODULES = {
    "MackeyRoPE": "encoding", "MackeyAttention": "attention", "KVCache": "cache",
    "RayMackey192": "camera", "patch_grid": "camera", "mha_mask": "attention",
    "T3": "t3", "pose_from_matrix": "rays", "ray_rotation": "rays",
    "patch_pose": "rays", "pinhole_rays": "rays", "validate_pose": "rays",
}
__all__ = ["Layout", "hemisphere", "ORDERS", *_MODULES]


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    symbol = getattr(import_module("." + _MODULES[name], __name__), name)
    globals()[name] = symbol
    return symbol
