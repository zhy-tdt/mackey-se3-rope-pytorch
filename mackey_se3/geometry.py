"""Antipodal representatives and channel layouts, using only the standard library."""
from dataclasses import dataclass
from math import isfinite, sqrt

SIZES = {"octa6": 6, "icosa12": 12, "lebedev26": 26}
ORDERS = {"octa6": 2, "icosa12": 4, "lebedev26": 6}


def hemisphere(rule):
    """Yield (unit direction, full-sphere weight) for one point of each pair."""
    if rule not in SIZES:
        raise ValueError(f"Unknown quadrature {rule!r}. Choose from {tuple(SIZES)}")
    axes = [(1., 0., 0.), (0., 1., 0.), (0., 0., 1.)]
    if rule == "icosa12":
        phi = (1 + sqrt(5)) / 2
        # Keep a fixed signed order even when reading a pre-encoded memory.
        for i in range(3):
            for sign in (1., -1.):
                a = (0., sign, phi)
                yield tuple(x / sqrt(1 + phi**2) for x in a[i:] + a[:i]), 1/12
        return
    for a in axes:
        yield a, (1/6 if rule == "octa6" else 1/21)
    if rule == "lebedev26":
        for s in (-1, 1):
            a = (0., 1., float(s))
            for i in range(3):
                yield tuple(x / sqrt(2) for x in a), 4/105
                a = a[1:] + a[:1]
            for t in (-1, 1):
                yield tuple(x / sqrt(3) for x in (1, s, t)), 9/280


@dataclass(frozen=True)
class Layout:
    """One four-channel content block per band, followed by optional bypass channels."""
    rules: tuple[str, ...]
    frequencies: tuple[float, ...]
    passthrough: int = 0

    def __post_init__(self):
        object.__setattr__(self, "rules", tuple(self.rules))
        object.__setattr__(self, "frequencies", tuple(float(k) for k in self.frequencies))
        if not self.rules or any(r not in SIZES for r in self.rules):
            raise ValueError("Use one or more of octa6, icosa12, lebedev26")
        if len(self.rules) != len(self.frequencies):
            raise ValueError("Each band needs exactly one frequency")
        if any(not isfinite(k) or k <= 0 for k in self.frequencies):
            raise ValueError("Frequencies must be finite and positive")
        if type(self.passthrough) is not int or self.passthrough < 0:
            raise ValueError("passthrough must be a nonnegative integer")

    @property
    def input_dim(self):
        return 4 * len(self.rules) + self.passthrough

    @property
    def output_dim(self):
        return sum(SIZES[r] for r in self.rules) + self.passthrough

    @classmethod
    def preset(cls, name="octa6", width=64, kappa_min=0.05, kappa_max=3.0):
        # The 64D layouts are from §3.2. Wider heads use proportional band counts.
        banks = {"octa6": ("octa6",)*10, "icosa12": ("icosa12",)*5,
                 "adaptive": ("octa6",)*4 + ("icosa12",)*3}
        if width == 64:
            banks["adaptive6o2i"] = ("octa6",)*6 + ("icosa12",)*2
        if name not in banks or type(width) is not int or width not in (64, 128, 192):
            raise ValueError("Expected octa6, icosa12 or adaptive and width 64, 128 or 192, or adaptive6o2i at 64")
        if not (0 < kappa_min <= kappa_max < float("inf")):
            raise ValueError("Require finite 0 < kappa_min <= kappa_max")
        scale = width // 64
        rules = tuple(r for r in banks[name] for _ in range(scale))
        freqs = tuple(kappa_min * (kappa_max/kappa_min)**(i/(len(rules)-1))
                      for i in range(len(rules)))
        return cls(rules, freqs, 4 * scale)
