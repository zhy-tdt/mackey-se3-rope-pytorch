# Integrating geometric attention

## Choose the representation before changing a model

| Intended use | Projected → stored per head | What changes |
| --- | --- | --- |
| Preserve all channels of a 64D MHA head | 64 → 96 | Sixteen Octa6 bands, identical projection shapes, 1.5× KV elements |
| Match a 64D cache budget | 44 → 64, 32 → 64, 24 → 64 | Learn projections for Octa6, Adaptive 4O3I or Icosa12 |
| Use a 6O2I variant | 36 → 64 | Select `MackeyRoPE.preset("adaptive6o2i")` |
| Mix ray orientation, position and 2D patch indices | 156 → 192 | Use `RayMackey192` in a separate camera branch |
| Retrofit structured affine or adjoint channels | Depends on block count | Check the basis, gauge and scalar position in [math.md](math.md) |

Geometric attention needs a meaningful pose for **each** token. Make an explicit decision for special tokens. Text-only tokens with no pose may require a separate attention branch. A shared pose is a useful control because native encoding is an isometry. For genuinely different poses the attention weights and the value map both change. Measure the target task and allow for fine-tuning.

## Copy existing weights

```python
import torch
from torch import nn
from mackey_se3 import MackeyAttention, mha_mask

base = nn.MultiheadAttention(256, 4, batch_first=True).eval()
# In an application, load the trained weights into base before conversion.
geo = MackeyAttention.from_mha(base)
x = torch.randn(2, 24, 256)
pose = torch.eye(3).expand(2, 24, 3, 3), torch.zeros(2, 24, 3)
padding = torch.zeros(2, 24, dtype=torch.bool)
padding[1, -3:] = True
reference = base(x, x, x, key_padding_mask=padding, need_weights=False)[0]
actual = geo(x, pose, mask=mha_mask(key_padding_mask=padding))
torch.testing.assert_close(actual, reference, rtol=1e-5, atol=2e-6)
```

The adapter copies the ordinary packed QKV and output weights, bias, dropout, train/eval mode, dtype and gradient flags. Use it before wrapping the model for distributed training. Construct a new optimizer after replacing parameters. The call returns a tensor. Update the enclosing forward method to supply poses, handle the tensor return, and keep the original residuals and normalizations. See [the complete encoder layer](../examples/transfer.py). Run `python -m examples.transfer` from the source root.

- The converter accepts plain batch-first PyTorch MHA with equally sized inputs and no extra slots. Cross-attention uses one memory tensor for both K and V. GQA, separate K/V inputs, arbitrary attention subclasses and custom fused or quantized layers require explicit integration. For projected tensors call the codec directly, then SDPA, then decode per head before the output projection.
- MHA boolean masks use True to block. The geometric layer uses True for visible positions. Convert once with `mha_mask(attn_mask, key_padding_mask, num_heads=H)`. Causal chunks after a history need an explicit offset mask. A square causal mask is sufficient only for a single full sequence.
- Construct weights outside `torch.inference_mode()`. Cached reads and writes can use that context. Each sequence, model layer, coordinate frame and precision needs a fresh cache. Discard memory after parameter changes or manual storage edits.
- Preserve an existing model's intended temperature. Native and T3 attention use the inverse square root of the original projected head size. A model with Q/K normalization, another position transform, a learned temperature or logit bias needs a manual choice of how those operations compose.

## Mixed camera head

```python
import torch
from mackey_se3 import MackeyAttention, RayMackey192, patch_grid, patch_pose

h, w, frames = 3, 4, 2
xy = patch_grid(h, w, frames)
rays = torch.cat(((xy.float() - torch.tensor([1.5, 1.])) / 4,
                  torch.ones(len(xy), 1)), -1).reshape(frames, h*w, 3)
cameras = torch.eye(3).expand(frames,3,3), torch.randn(frames,3)
R, t = patch_pose(cameras, rays)
branch = MackeyAttention(128, 1, RayMackey192())
out = branch(torch.randn(1, len(xy), 128), (R, t, xy))
assert out.shape == (1, 24, 128)
```

For calibrated data use local rays from the actual camera model. Use a ray-to-world rotation, world-space camera origin and explicit zero-based grid coordinates (column, row) for each token. Use the same token order in all three tensors. Pass the corresponding index slice when streaming. The frequency convention is radians per world unit. The default bank spans 0.2–12. The branch uses eight rotated vectors, six Octa6 and three Icosa12 bands and two 48D split-half grid rotations. Its SDPA scale is 192⁻¹ᐟ². A generic native 192D preset has different channels.

If available, call `MackeyAttention.from_ray192(state)` with one isolated branch dictionary containing weights and biases for `q_proj`, `k_proj`, `v_proj`, `out_proj` and the six and three values in `kappas_octa`, `kappas_icosa`. Remove parent prefixes first. The importer reads the saved frequencies, including any original rounding. Use `.eval()` for inference. A newly initialized branch uses ordinary linear initialization. To add a parallel residual branch without changing an existing network on day one, zero its output projection before training. Never zero a trained branch on import.

## Optional full-network test

The [DeiT example](../examples/deit.py) loads a local, non-distilled [DeiT-Tiny checkpoint](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/tree/main) into torchvision's VisionTransformer, with strict tensor and key validation. It compares all 12 layers with a common pose, gives each patch an individual ray, checks gradients, updates weights and tests a fresh checkpoint reload. It uses two deterministic noise inputs. The test measures integration and numerical equivalence in the common-pose case. It provides no ImageNet accuracy estimate.

Use an existing environment with PyTorch, matching torchvision and safetensors. The optional check was run with CPU PyTorch 2.13.0, torchvision 0.28.0 and safetensors 0.8.0. These extra packages and the DeiT weights are outside the offline distribution.

```bash
python -m examples.deit /path/to/model.safetensors
```

The tested model file has SHA-256 `21d4764d94f6c3ffdb6da3581115a0a1ee2d505537d96883b540e54766407c9e`.

## Migration

Version 0.2 changes the native default range from 0.05–0.8 to 0.05–3.0 and standardizes the signed ordering of Icosa12 and T3-Sin. These coordinate changes preserve complete attention with consistent Q/K/V and decoder conventions. Do not mix old encoded memories with new encoders. Always rebuild them from raw tokens. Explicitly pass the earlier frequency range when needed. The model used in the RGB demonstration has always used 0.6–2.8.

State dictionaries now carry a tensor with the codec specification. Use strict loading for current checkpoints. Version 0.1 had no saved layout. For a known 0.1 projection-only checkpoint first reconstruct its exact configuration from your training record. Only then use the following one-time migration on a fresh instance.

```python
old = torch.load("old.pt", map_location="cpu", weights_only=True)
# model must already have the verified old layout and frequency range.
expected = model.state_dict()
missing = set(expected) - set(old)
if missing != {k for k in expected if k.endswith("_geometry_spec")}:
    raise ValueError("Expected a complete legacy checkpoint without geometry metadata")
model.load_state_dict({**old, **{k: expected[k] for k in missing}}, strict=True)
torch.save(model.state_dict(), "migrated.pt")
```

Keep the old checkpoint until the outputs agree on held-out examples. If the old frequency range is unknown, tensor shapes alone cannot recover it.
