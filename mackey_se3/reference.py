"""Small independent scalar oracle: direct complex arithmetic, full-sphere integration."""
import cmath
import math
from .geometry import hemisphere


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def _wave(block, pose, omega, k):
    R, t = pose
    v = [dot(row, block[1:]) for row in R]
    return cmath.exp(1j*k*dot(t, omega)) * complex(block[0], math.sqrt(3)*dot(v, omega))


def kernel(q, k, qpose, kpose, layout):
    """Full sphere, no real packing. Deliberately slow ground truth for small tests."""
    if len(q) != layout.input_dim or len(k) != layout.input_dim:
        raise ValueError("Channel count does not match layout")
    total = 0j
    for i, (rule, freq) in enumerate(zip(layout.rules, layout.frequencies)):
        block = slice(4*i, 4*i+4)
        for w, weight in hemisphere(rule):
            for omega in (w, tuple(-x for x in w)):
                total += weight * _wave(q[block], qpose, omega, freq).conjugate() * (
                    _wave(k[block], kpose, omega, freq))
    n = 4 * len(layout.rules)
    return total.real + dot(q[n:], k[n:])


def encode(x, pose, layout):
    if len(x) != layout.input_dim:
        raise ValueError("Channel count does not match layout")
    out = []
    for i, (rule, freq) in enumerate(zip(layout.rules, layout.frequencies)):
        z = [_wave(x[4*i:4*i+4], pose, w, freq)*math.sqrt(2*weight)
             for w, weight in hemisphere(rule)]
        out.extend(a.real for a in z)
        out.extend(a.imag for a in z)
    return out + list(x[4*len(layout.rules):])


def decode(y, pose, layout):
    # Construct the transpose from columns without relying on the torch decoder.
    return [dot(y, encode([float(j == i) for j in range(layout.input_dim)], pose, layout))
            for i in range(layout.input_dim)]


def attend(q, qpose, cache, layout):
    key = encode(q, qpose, layout)
    logits = [dot(key, k)/math.sqrt(layout.input_dim) for k, _ in cache]
    peak = max(logits)
    weights = [math.exp(a-peak) for a in logits]
    norm = sum(weights)
    weights = [a/norm for a in weights]
    y = [dot(weights, channel) for channel in zip(*(v for _, v in cache))]
    return weights, decode(y, qpose, layout)
