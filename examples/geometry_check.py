"""Change the world frame while keeping the same two cameras. No dependencies.

Run from the repository root with: python -m examples.geometry_check
Use --json to emit all measurements. Synthetic checks of the L=1 encoder
illustrate Theorem 2. The impossibility result in Theorem 1 is analytical.
"""
import argparse
import json
import math
import random

from mackey_se3 import Layout, ORDERS
from mackey_se3.reference import dot, encode


def unit(rng, n):
    x = [rng.gauss(0, 1) for _ in range(n)]
    size = math.sqrt(dot(x, x))
    return tuple(t / size for t in x)


def rotation(rng):
    # A uniform unit quaternion gives a uniform rotation in SO(3).
    w, x, y, z = unit(rng, 4)
    return ((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)),
            (2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)),
            (2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)))


def rotate(A, pose):
    R, t = pose
    return (tuple(tuple(dot(row, col) for col in zip(*R)) for row in A),
            tuple(dot(row, t) for row in A))


def shift(pose):
    R, (x, y, z) = pose
    return R, (x + 1000., y, z)


def measure(rule, n=128, seed=17):
    rng = random.Random(seed)  # identical camera pairs and features for every rule
    radii = [1/16, 1/8, 1/4, 1/2, 1.]  # kappa = 1 rad/m
    layout = Layout((rule,), (1.,))
    rotation_deltas = [[] for _ in radii]
    norm_err = shift_err = signal = 0.
    for _ in range(n):
        q, k = unit(rng, 4), unit(rng, 4)
        R, S, A = rotation(rng), rotation(rng), rotation(rng)
        direction = unit(rng, 3)
        first = R, (0., 0., 0.)
        zq = encode(q, first, layout)
        q_shift = encode(q, shift(first), layout)
        q_rot = encode(q, rotate(A, first), layout)
        zero = dot(zq, encode(k, (S, (0., 0., 0.)), layout))
        for i, r in enumerate(radii):
            second = S, tuple(r*x for x in direction)
            zk = encode(k, second, layout)
            k_shift = encode(k, shift(second), layout)
            k_rot = encode(k, rotate(A, second), layout)
            score = dot(zq, zk)
            signal = max(signal, abs(score - zero))
            shift_err = max(shift_err, abs(dot(q_shift, k_shift) - score))
            for a, b in ((zq, zk), (q_shift, k_shift), (q_rot, k_rot)):
                norm_err = max(norm_err, abs(math.sqrt(dot(a, a))-math.sqrt(dot(q, q))),
                               abs(math.sqrt(dot(b, b))-math.sqrt(dot(k, k))))
            rotation_deltas[i].append(dot(q_rot, k_rot) - score)
    rms = [math.sqrt(math.fsum(x*x for x in row)/n) for row in rotation_deltas]
    if not (norm_err < 1e-12 and shift_err < 1e-10 and signal > 1e-3):
        raise RuntimeError(f"Norm, translation or relative-displacement check failed: {rule}")
    if not all(math.isfinite(x) and x > 0 for x in rms):
        raise RuntimeError(f"Invalid rotation check: {rule}")
    return dict(rule=rule, p=ORDERS[rule], encoded_width=layout.output_dim,
                pairs=n, seed=seed, scaled_distance=radii, rotation_rms=rms,
                max_norm_error=norm_err, max_shift_score_change=shift_err,
                max_relative_displacement_effect=signal)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--json", action="store_true")
    args = cli.parse_args()
    rows = [measure(rule) for rule in ("octa6", "icosa12", "lebedev26")]
    if args.json:
        print(json.dumps(rows, indent=2, allow_nan=False))
        return
    print("One L=1 block | 128 pose pairs | seed 17 | double precision")
    print("Columns: max norm error, max score change after a shared 1 km shift,")
    print("then RMS score change after a shared rotation at each scaled distance.")
    print("rule        norm max   shift max    1/16       1/8        1/4        1/2        1")
    for row in rows:
        values = [row['max_norm_error'], row['max_shift_score_change'], *row['rotation_rms']]
        print(f"{row['rule']:<11}" + "  ".join(f"{x:.3e}" for x in values))
    print("Relative displacement still changes scores. The sampled errors are not bounds.")


if __name__ == "__main__":
    main()
