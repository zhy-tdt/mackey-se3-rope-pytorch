# Mackey-SE(3)-RoPE

[Project page](https://zhy-tdt.github.io/Mackey-SE3-RoPE/) · [Paper (arXiv)](https://arxiv.org/abs/2612.46967) · [BibTeX](CITATION.bib) · [中文快速开始](START_HERE_zh.md)

Unofficial PyTorch implementation of **Mackey-SE(3)-RoPE: A Unitary Geometric Encoding for 3D Attention**.

**Can 3D attention combine exact SE(3) invariance, bounded operators and a write-once KV cache?**

Shifting the world origin or rotating the axes leaves the relative camera poses unchanged. What does it take to keep their attention score unchanged too?

**The limit.** For continuous bilinear kernels that depend on translation and factor into finite-dimensional, per-pose query and key operators, exact left-SE(3) invariance forces **both** operator families to be unbounded. This is the scope of [Theorem 1](https://arxiv.org/html/2612.46967v1#S2).

**The construction.** Mackey samples plane waves on a sphere and packs opposite directions into real features. Its native encoder preserves **feature norms** and **global translation invariance** exactly. Keys and values can be written once. Only invariance to arbitrary shared rotations is approximate, with a local error bound set by the spherical quadrature rule. See [Theorem 2](https://arxiv.org/html/2612.46967v1#S3).

![A 1 km common shift changes scores by at most 7.21e-14 in this run. Rotation error varies with separation and sampling rule.](docs/frame-change.svg)

[Watch a 500 m origin shift](https://zhy-tdt.github.io/Mackey-SE3-RoPE/#film-worldplay) · [Explore the geometry](https://zhy-tdt.github.io/Mackey-SE3-RoPE/#demos) · [Integrate a PyTorch layer](docs/integration.md) · [Training report](sample/report.html)

## Quick start

### 1. Change the world frame

Run from the source root with Python 3.10 or later. This check uses only the standard library.

~~~bash
python -m examples.geometry_check
~~~

The [experiment](examples/geometry_check.py) keeps the same unit query and key features for each camera pair, then applies the same shift or rotation to both poses. It also checks that moving just one camera still changes scores. Run with `--json` for the values behind the figure.

The left side reports the largest observed errors across all three rules. The right side shows RMS differences between two evaluations of each discrete kernel. These are sample measurements. The paper's [local bound](docs/math.md) concerns approximation of a continuous kernel. The three rules use 6, 12 and 26 output channels per 4D block, so this is not a fixed-width model comparison.

### 2. Reuse the same cache from 16 views

With PyTorch 2.4+ installed, run the [cache example](examples/one_cache.py). It copies the projections of a standard attention layer, then compares repeated reads with recomputing the same history.

~~~bash
python -m examples.one_cache
~~~

With 128 history tokens and 16 query poses, K and V projections each run once instead of 16 times. The example checks the outputs against recomputation. Every query still reads the history. Preserving the original weights in this example expands each stored head from 64 to 96 channels. Projection counts alone do not measure speedup.

## Choose a starting point

| What you have | What to run from this folder |
| --- | --- |
| A PyTorch environment | Run `python run.py --offline` to check the math, train the toy model and reload its weights. |
| Python 3.10+ without any packages | Run `python demo.py` for a deterministic offline reference with four layouts. |
| Python 3.11–3.14, internet, no PyTorch | Run `python run.py` (or `python3 run.py` on macOS/Linux). The launcher sets up CPU PyTorch 2.13.0 if needed. |
| Windows x64 portable ZIP (separate package) | Extract the entire ZIP to a writable directory. Double-click **RUN_WINDOWS.cmd**. Python, CPU PyTorch and all wheels are included. No network needed. |

The Windows portable ZIP contains the same source plus a local runtime. On first use, it checks the bundled wheels and expands the needed files under `runtime/deps`. Keep about 1 GB free. Give extraction and the first import a few minutes. Use a short path such as `C:\Mackey` on machines with Windows path limits. The runtime also works from a terminal with `runtime\python.exe -B -m examples.stream` once initialized.

The source launcher reuses an existing PyTorch interpreter. If PyTorch is missing it uses a dedicated environment under `%USERPROFILE%\.mse3` on Windows or `.venv` on Unix. Set `MACKEY_VENV` to choose another empty directory. It leaves the original Python installation alone. For CUDA or unsupported platforms, install a compatible [PyTorch build](https://pytorch.org/get-started/locally/) first. The source library uses PyTorch 2.4+ APIs. The tested CPU runtime is 2.13.0.

## Train and inspect

The default run trains one attention layer from scratch. Each generated map stores 16 random RGB triples at shuffled camera positions. The queries have **identical content** and independently rotated cameras with a small position jitter. The model learns to retrieve the right color from relative geometry. The evaluation maps are sampled separately from the training batches. This is a controlled test of spatial retrieval.

Open **runs/demo/report.html** after training. It shows the target, initial prediction, final prediction with a frozen cache, INT8 replay and the actual validation curve. The same directory contains `metrics.json` and `weights.pt`. Re-running the default demo replaces these three outputs. For another run, choose a different output directory.

```bash
python -m unittest discover -s tests -v
python -m examples.train --steps 160 --seed 42 --output runs/experiment
python -m examples.replay --folder runs/experiment
python -m examples.replay --folder sample
python -m examples.stream --frames 16 --repeats 10
```

These commands use your active Python with PyTorch. Run all examples from the source root. The replay script loads weights with `weights_only=True` and checks 16 separate cache reads against one dense forward. It evaluates on CPU. A different device, library version or seed can change the numbers. Use `python run.py --offline --check-only` to skip training. To exercise a CUDA installation use `python -m examples.train --device cuda` or `python -m examples.stream --device cuda`.

## Use in your model

**Have existing weights?** Read [the integration and migration guide](docs/integration.md).
Run `python -m examples.transfer` for a stock Transformer layer or see the optional
[pretrained DeiT example](examples/deit.py). Both examples use local inputs.

| Goal | Construction | Channels per head, before → after |
| --- | --- | --- |
| Preserve all Q/K/V and output weights of a standard 64-wide head | `MackeyAttention.from_mha(layer)` | 64 → 96 |
| Train with a fixed 64-wide cache | `MackeyRoPE.preset("octa6")` | 44 → 64 |
| Train a 4O3I or 6O2I head | `"adaptive"` or `"adaptive6o2i"` | 32 → 64 or 36 → 64 |
| Mix ray rotation, translation and 2D patch indices | `RayMackey192()` | 156 → 192 |

The native default frequency range is 0.05–3.0 in v0.2. The state dictionary now
checks the geometry configuration. [Migration notes](docs/integration.md#migration)
cover older weights. A generic `width=192` layout omits the ray and image-grid blocks.

Install the library with `python -m pip install .` in an environment with PyTorch, or import straight from this folder. The installable package is `mackey_se3`. No runtime download takes place on import.

```python
import torch
from mackey_se3 import MackeyRoPE, MackeyAttention, KVCache

torch.manual_seed(7)
model = MackeyAttention(128, 4, MackeyRoPE.preset("adaptive")).eval()
memory = torch.randn(2, 32, 128)
query = torch.randn(2, 3, 128)

def pose(n):
    return torch.eye(3).expand(2, n, 3, 3), torch.randn(2, n, 3)

mp, qp = pose(32), pose(3)
cache = model.write(KVCache(capacity=128), memory, mp)
with torch.no_grad():
    streamed = model.read(cache, query, qp)
    full = model(query, qp, memory, mp)
    torch.testing.assert_close(streamed, full, atol=1e-5, rtol=1e-4)
print(streamed.shape)  # [2, 3, 128]

model.train()
loss = model(memory, mp, causal=True).square().mean()
loss.backward()
```

- Tokens use `[batch, tokens, embed_dim]`. A pose is `(R, t)` with shapes `[batch, tokens, 3, 3]` and `[batch, tokens, 3]`. To share poses across the batch omit both batch axes. The convention is camera-to-world. Use `pose_from_matrix(M, world_to_camera=True)` for inverse extrinsics.
- A boolean `mask` uses **True for visible**. Use `[Q,K]` or broadcastable `[B,H,Q,K]`. Floating masks are additive. For a causal chunk after cached history, explicitly pass a mask covering the full prefix. For one token, write it then read all visible tokens.
- Streaming calls require `eval()` and use no gradients. Each append writes new slots into preallocated buffers. Use one cache per layer, sequence batch and fixed frame. Clear it when changing weights, pose conventions, batch order or precision. Capacity overflow raises an error. Reading still attends over the history.
- Select `KVCache(128, "int8")` or `KVCache(128, "fp8")` for actual 8-bit payloads plus per-head, per-token, per-K/V float32 scales. The reader dequantizes before standard SDPA. Use `cache.nbytes` for allocated storage including capacity and scales. Backend support for float8 conversion is required.
- Keep poses at float32 or float64 even when content uses BF16. Move poses and features to the same device. Use `validate_pose((R,t))` to check finite values and proper rotations at data ingestion.

### Use existing Q/K/V projections

```python
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from mackey_se3 import MackeyRoPE

codec = MackeyRoPE.preset("octa6", width=64)
pose = (torch.eye(3).expand(12, 3, 3), torch.randn(12, 3))
q, k, v = torch.randn(3, 2, 4, 12, codec.input_dim)
out = sdpa(codec.encode_query(q, pose), codec.encode_kv(k, pose),
           codec.encode_kv(v, pose), scale=codec.input_dim ** -0.5)
y = codec.decode(out, pose)
print(y.shape)  # [2, 4, 12, 44]
```

The preset names are `octa6`, `icosa12` and `adaptive`. For a 64-wide encoded head the corresponding input widths are 44, 24 and 32. For a weighted rule try `MackeyRoPE(Layout(("lebedev26",), (0.7,)))` after importing `Layout` from `mackey_se3`. Choose the layout before creating projections. Recreate the same layout and frequencies before loading a state dictionary. Fixed geometry constants are reconstructed from configuration.

## What this distribution covers

| Component | Implementation |
| --- | --- |
| §3.1 and Theorem 2 | Positive antipodal quadrature, real packing, transpose, mixed frequency bands, tests against a direct complex full-sphere sum |
| §3.2 | Trainable self/cross attention and direct Q/K/V use with PyTorch SDPA |
| §3.3 | Calibrated local rays, pinhole helper, patch rotations, incremental KV storage |
| Appendix B | T3-Sin, T3-Octa6 and T3-Adj algebra for compatible blocks, including value decoding |
| Demonstrations | Synthetic training, checkpoint replay, independent scalar oracle, streaming timings on your device |

The repository contains an independent reference implementation. The paper's proprietary training pipelines, pretrained video or navigation weights, datasets, Triton kernels, custom SageAttention integrations, Lean proofs and published benchmark reproductions are outside this package. The local examples measure their own synthetic workloads. T3 requires a matching block convention and cannot automatically convert an arbitrary checkpoint.

## Troubleshooting

- **Long paths on Windows**. Extract near a drive root or set `MACKEY_VENV` to a short writable path. Avoid running inside the ZIP viewer.
- **Windows DLL import error**. Check that the OS is 64-bit x86 and install the [Microsoft Visual C++ x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) if your machine lacks it.
- **No network or no supported wheel**. `python demo.py` uses only the standard library. Windows x64 users can run the complete portable package offline. For other platforms use a preinstalled supported PyTorch distribution.
- **Numerical differences**. Compare float64 first. Absolute pose rounding in low precision can hide small relative displacements. The rotation bound in Eq. (8) is local.

See [CITATION.bib](CITATION.bib) for the paper citation. No software license has been selected for the new source. Third-party components retain their own licenses.
