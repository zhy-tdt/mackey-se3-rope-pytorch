# Geometry and integration notes

The implementation uses camera-to-world matrices acting on **columns**. Code tensors store features in their final axis, so the corresponding row operation is `x @ R.T`. Poses are shared across attention heads. Both frames and tokens may carry different rotations.

## Native L = 1 encoder

A band's four inputs are ordered as a scalar and a three-vector. For one representative of each antipodal pair, use the full-sphere normalized weight w. In the following equations κ has units of radians per unit of translation.

```text
v = R x[1:4]
a = x[0]
b = sqrt(3) dot(v, omega)
theta = kappa dot(omega, t)
z = sqrt(2w) exp(i theta) (a + i b)
```

The omitted opposite node contributes the conjugate. Each band stores all real parts followed by all imaginary parts. The decoder multiplies by the conjugate phase, sums real and projected imaginary channels with the same gains, then applies the transpose rotation. The second moment of every quadrature is I/3, so the native encoder has orthonormal columns. Its transpose is a left inverse. A cross-view attention output need not lie in the range of the query encoder. Decoding then projects onto its columns.

The real inner product cancels a **common translation** separately at every node. The relative translation is retained. Arbitrary common rotations require numerical quadrature. The first unintegrated order at L = 1 is D − 1. The analytic bound of Eq. (8) applies for κ‖Δt‖ ≤ 2p/e. Tests cover exact polynomial moments, a direct sum over every node with Python complex numbers, the linear term of Eq. (7), and the local trend of rotation errors. The bound compares a discrete kernel to a continuous one. A comparison of two jointly rotated discrete evaluations allows twice that bound.

| Rule | Full node count | Weight per node | D | Local order p |
| --- | ---: | --- | ---: | ---: |
| Octa6 | 6 | 1/6 | 3 | 2 |
| Icosa12 | 12 | 1/12 | 5 | 4 |
| Lebedev26 | 26 | 1/21 on axes, 4/105 on edge midpoints, 9/280 on body diagonals | 7 | 6 |

The three canonical 64-wide layouts follow §3.2. Native widths 128 and 192 scale their band and passthrough counts proportionally. The additional 6O2I variant has width 64 only. Lower frequencies use Octa6 in mixed layouts. The native default is 0.05–3.0 radians per coordinate unit. The 0.05–0.8 navigation schedule, 0.6–2.8 toy training schedule and 0.2–12 camera schedule serve different scales. The §3.2 scale is based on the projected input width. The separate mixed camera adapter uses the SDPA default for its 192 encoded channels.

```python
from mackey_se3 import Layout, MackeyRoPE
codec = MackeyRoPE(Layout(("octa6", "icosa12", "lebedev26"), (0.1, 0.35, 0.8), 4))
print(codec.input_dim, codec.output_dim)  # 16, 48
```

Pose arithmetic runs in float32 or float64 with autocast disabled. The encoded output returns to the input feature dtype. Native float32 phases up to 30,000 radians use split-constant reduction before sine and cosine. Use float64 input poses or one fixed nearby origin for large scenes. Measure the residual on your own coordinate scale. The library uses eager operations and PyTorch SDPA.

## Patch rays

The optical axis is +z. For each normalized ray d, the minimal rotation taking +z to d is composed on the right of the camera rotation. At the antipode the axis is not unique. We choose a half-turn about x. For the pinhole helper, K maps camera coordinates to pixel homogeneous coordinates. Pass the center of each patch in (u,v) order. For fisheye or other calibrated central cameras supply precomputed local rays. A frame with P patches contributes P successive tokens sharing one origin. See `examples/stream.py`.

## Local T3 lifts

The T3 maps operate on existing **affine or adjoint blocks**, with position-independent channels placed at the end. They are asymmetric. The SDPA scale remains the inverse square root of the original per-head width. Native Mackey uses scalar-first input. T3-Sin and T3-Octa6 use scalar-last homogeneous coordinates. T3-Adj uses angular then linear coordinates.

| Codec | Input block | Packed width | Intended relative action |
| --- | --- | ---: | --- |
| `T3("sin")` | [xyz,w] | 10 | Rotate into world axes, translate by sin(κΔt)/κ times w, rotate back |
| `T3("octa6")` | [xyz,w] | 6 | Coupled cosine and sine terms from Appendix B |
| `T3("adj")` | [angular,linear] | 18 | Add sin(κΔt)/κ crossed with the world angular vector to the linear component |

Sine is componentwise. For a homogeneous block the reference affine term uses Δt = t_key − t_query. T3-Sin and T3-Adj have a local cubic residual. T3-Octa6 also introduces cosine attenuation and a reverse cross-term. At a fixed frequency these features remain bounded over translations. In contrast to the native construction, their norms can grow as κ approaches zero. Validate local-window accuracy and quantization error together.

```python
from mackey_se3 import T3
# Eight 4D affine blocks plus 32 channels left unchanged.
lift = T3("sin", kappa=0.02, blocks=8, passthrough=32)
assert (lift.input_dim, lift.output_dim) == (64, 112)
```

To retrofit an actual trained layer, retain its existing projections. Pass projected Q through `lift.encode_query`, K and V through `lift.encode_kv`, and the attention result through `lift.decode`. If the original relative transform uses an invertible gauge Kᵢ ρ(gᵢ)⁻¹ ρ(gⱼ) Kⱼ⁻¹, first apply Kᵢᵀ to query columns and solve Kⱼ x = k or v for key/value columns. Apply Kᵢ to the decoded output. Reorder coordinates explicitly if the model uses a different convention. No learned model-specific projection or gauge is inferred by this package.

The default demo uses the native codec. T3 tests in `tests/test_math.py` independently check the three closed-form pairwise expressions and their corresponding value maps.
