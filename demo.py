"""Offline CPU demo. Run: python demo.py (Python 3.10+, no packages)."""
from math import cos, sin, dist
from random import Random
from mackey_se3 import Layout
from mackey_se3.reference import encode, decode, dot, attend, kernel


def pose(i, origin=0.):
    a = 0.17*i
    return ((cos(a), 0., sin(a)), (0., 1., 0.), (-sin(a), 0., cos(a))), (origin+i, i/4, -i/3)


def run():
    print("Mackey-SE(3)-RoPE  /  offline CPU reference  /  synthetic data")
    for layout in (Layout.preset(), Layout.preset("icosa12"), Layout.preset("adaptive"),
                   Layout(("lebedev26",), (0.7,))):
        rng = Random(2026)
        def vector():
            return [rng.gauss(0, 1) for _ in range(layout.input_dim)]
        q = vector()
        k, v = [vector() for _ in range(8)], [vector() for _ in range(8)]
        def memory(offset):
            return [(encode(x, pose(i, offset), layout), encode(y, pose(i, offset), layout))
                    for i, (x, y) in enumerate(zip(k, v))]
        cache = memory(0.)
        weights, y = attend(q, pose(2), cache, layout)
        _, second = attend(q, pose(5), cache, layout)
        _, moved = attend(q, pose(2, 1000.), memory(1000.), layout)
        z = encode(q, pose(2), layout)
        errors = [abs(dot(q, q)-dot(z, z)), dist(decode(z, pose(2), layout), q),
                  dist(moved, y), abs(sum(weights)-1),
                  abs(dot(z, cache[0][0])-kernel(q, k[0], pose(2), pose(0), layout))]
        if not all(e < 1e-9 for e in errors) or dist(y, second) < 1e-6:
            raise RuntimeError(f"Numerical check failed: {errors}")
        name = layout.rules[0] if len(set(layout.rules)) == 1 else "adaptive"
        print(f"PASS  {name:10} {layout.input_dim:2} -> {layout.output_dim:2}  "
              f"1 km shift error {errors[2]:.2e}  different query delta {dist(y,second):.3f}")
    print("All four layouts passed. Run python run.py to set up the PyTorch training demo.")


if __name__ == "__main__":
    run()
