"""One shared memory, sixteen camera poses. Run python -m examples.one_cache."""
import math
import torch
from torch import nn

from mackey_se3 import KVCache, MackeyAttention


def poses(x):
    """Camera-to-world poses, with x measured in meters and yaw in radians."""
    yaw = x * 0.25
    c, s, z = yaw.cos(), yaw.sin(), torch.zeros_like(x)
    R = torch.stack((c, z, s, z, torch.ones_like(x), z, -s, z, c), dim=-1)
    t = torch.stack((x, z, z), dim=-1)
    return R.reshape(1, -1, 3, 3), t.reshape(1, -1, 3)


@torch.no_grad()
def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    source = nn.MultiheadAttention(128, 2, batch_first=True).eval()
    # Replace source with a compatible loaded attention layer to use your weights.
    layer = MackeyAttention.from_mha(source).eval()
    memory = torch.randn(1, 128, 128)
    query = torch.randn(1, 1, 128)  # fixed content, camera pose varies
    history_pose = poses(torch.linspace(-2, 2, memory.size(1)))
    views = [poses(x) for x in torch.linspace(-1, 1, 16)]

    # At a common pose the conversion should match the original layer.
    original = source(query, memory, memory, need_weights=False)[0]
    shared = layer(query, poses(torch.zeros(1)), memory, poses(torch.zeros(128)))
    torch.testing.assert_close(shared, original, atol=2e-6, rtol=1e-5)

    counts = {"K": 0, "V": 0}
    def counter(key):
        def hook(module, inputs, output):
            counts[key] += 1
        return hook
    hooks = [proj.register_forward_hook(counter(key))
             for key, proj in (("K", layer.k_proj), ("V", layer.v_proj))]
    try:
        # Reference: recompute the same memory for each new viewpoint.
        dense = torch.cat([layer(query, view, memory, history_pose) for view in views], 1)
        direct = counts.copy()
        counts.update(K=0, V=0)

        # Reuse: one write, then give read() only the cached memory and new queries.
        cache = layer.write(KVCache(capacity=memory.size(1)), memory, history_pose)
        cached = torch.cat([layer.read(cache, query, view) for view in views], 1)
    finally:
        for hook in hooks:
            hook.remove()

    torch.testing.assert_close(cached, dense, atol=2e-6, rtol=1e-5)
    assert direct == {"K": len(views), "V": len(views)}
    assert counts == {"K": 1, "V": 1} and cache.length == memory.size(1)
    change = (cached[:, -1] - cached[:, 0]).abs().max().item()
    assert math.isfinite(change) and change > 1e-6
    print(f"CPU FP32 | {memory.size(1)} memory tokens | {len(views)} camera poses")
    print(f"Original MHA vs. shared-pose conversion: max error {(shared-original).abs().max().item():.3g}")
    print(f"Recompute: K={direct['K']}, V={direct['V']} projection calls")
    print(f"Reuse:     K={counts['K']}, V={counts['V']} projection calls")
    print(f"Cached vs. recomputed: max error {(cached-dense).abs().max().item():.3g}")
    print(f"First vs. last camera: max output change {change:.3g}")
    print(f"Stored channels per head: {source.head_dim} -> {layer.codec.output_dim}" if hasattr(layer.codec, "output_dim")
          else f"Native FP32 cache allocation: {cache.nbytes:,} bytes")
    print("PASS. Projection counts measure reuse, not wall-clock speed.")


if __name__ == "__main__":
    main()
