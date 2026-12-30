"""Checkpoint guards for fixed, non-trainable geometry."""
import json
import torch
from torch import nn


class ConfiguredCodec(nn.Module):
    def _set_spec(self, *fields):
        # A byte tensor survives module.half(), weights_only and tensor-only formats.
        raw = json.dumps(fields, separators=(",", ":"), allow_nan=False).encode("ascii")
        self.register_buffer("_geometry_spec", torch.tensor(list(raw), dtype=torch.uint8))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        key = prefix + "_geometry_spec"
        if key in state_dict:
            saved = state_dict[key]
            if (saved.dtype != torch.uint8 or
                    not torch.equal(saved.cpu(), self._geometry_spec.cpu())):
                raise RuntimeError(f"Incompatible geometry at {key}. Recreate the same codec, "
                                   "layout and frequencies before loading.")
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)
