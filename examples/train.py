"""Learn an RGB lookup on fresh synthetic 3D maps. No downloaded data or weights."""
import argparse
import json
import math
from pathlib import Path
import torch
from torch.nn.functional import mse_loss
from mackey_se3 import MackeyAttention, MackeyRoPE, KVCache

SIDE = 4
N = SIDE**2


def scene(batch, device):
    """Random RGB per location. Query content is constant, with independent camera poses."""
    def yaw():
        a = torch.rand(batch, N, device=device)*math.tau
        c, s, o, i = a.cos(), a.sin(), torch.zeros_like(a), torch.ones_like(a)
        return torch.stack((c, -s, o, s, c, o, o, o, i), -1).reshape(batch, N, 3, 3)

    u = torch.arange(SIDE, device=device) - 1.5
    xy = torch.cartesian_prod(u, u).expand(batch, N, 2)
    t = torch.cat((xy, 0.08*torch.randn(batch, N, 1, device=device)), -1)
    color = torch.rand(batch, N, 3, device=device)
    ids = torch.rand(batch, N, device=device).argsort(1)
    pick = torch.arange(batch, device=device)[:, None], ids
    one = torch.ones(batch, N, 1, device=device)
    query = torch.cat((one, torch.zeros_like(color)), -1)
    memory = torch.cat((one, color[pick]), -1)
    return query, (yaw(), t + 0.025*torch.randn_like(t)), memory, (yaw(), t[pick]), color


def model_for_demo():
    # Input channels are [constant, red, green, blue]. Pose is never concatenated.
    codec = MackeyRoPE.preset("octa6", kappa_min=0.6, kappa_max=2.8)
    return MackeyAttention(4, 2, codec)


def score(model, batch):
    q, qp, memory, mp, target = batch
    pred = model(q, qp, memory, mp)[..., :3]
    return mse_loss(pred, target), pred


def grid(colors):
    cells = []
    for rgb in colors.detach().clamp(0, 1).mul(255).round().int().tolist():
        code = "#%02x%02x%02x" % tuple(rgb)
        cells.append(f'<i title="{code}" style="background:{code}"></i>')
    return '<div class="grid">' + ''.join(cells) + '</div>'


def report(path, losses, target, before, after, quantized, results):
    start, stop = losses[0], losses[-1]
    cards = "".join(f'<section>{grid(colors)}<h2>{title}</h2></section>' for title, colors in (
        ("Target", target), ("Before training", before), ("Frozen KV", after),
        ("INT8 KV", quantized)))
    pts = " ".join(f"{i*800/(len(losses)-1):.2f},{129-122*x/max(losses):.2f}"
                   for i, x in enumerate(losses))
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mackey · Synthetic RGB lookup</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f2f6f5;color:#142c37;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:1000px;padding:5vw 4vw;margin:auto}}strong{{color:#056762;letter-spacing:.12em;font-size:12px}}
h1{{font-size:clamp(29px,4.3vw,46px);line-height:1.12;margin:15px 0}}p{{max-width:75ch;color:#48616b}}
h2{{font-size:15px;margin:10px 0}}article{{display:grid;grid-template-columns:repeat(4,1fr);gap:18px;margin:32px 0}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:2px;overflow:hidden;border-radius:7px}}
i{{aspect-ratio:1}}aside{{padding:18px 24px;background:white;border:1px solid #d4e3e1;border-radius:12px}}
svg{{width:100%;height:auto;background:repeating-linear-gradient(#e7eeed 0 1px,transparent 1px 25%)}}
footer{{margin-top:24px;font-size:13px;color:#4a646f}}@media(max-width:650px){{article{{grid-template-columns:1fr 1fr}}}}
</style><main><strong>MACKEY-SE(3)-ROPE &nbsp; / &nbsp; UNOFFICIAL</strong>
<h1>Can a new camera recover the map?</h1>
<p>Sixteen locations have random colors. The layer reads shuffled observations, then predicts
each color from a slightly different pose. Compare the same held-out map across all four panels.</p>
<article>{cards}</article>
<aside><strong>HELD-OUT RGB MEAN SQUARED ERROR</strong>
<h2>{start:.6f} &nbsp; → &nbsp; {stop:.6f} &nbsp; · &nbsp; {len(losses)-1} training steps</h2>
<svg viewBox="0 0 800 132" role="img" aria-label="Validation error over training steps">
<polyline points="{pts}" fill="none" stroke="#00746d" stroke-width="3"/></svg>
<p>INT8 cache MSE {results['int8_mse']:.6f} · Maximum change after a shared 1 km origin shift
{results['shift_max_abs']:.2e} · Sixteen queries per map</p></aside>
<footer>Local run · Seed {results['seed']} · {results['maps']} evaluation maps · Synthetic demonstration.
All panels come from this run. Quantized memory is decoded before attention.</footer></main></html>""",
                    encoding="utf-8")


def main(steps=160, seed=42, device="cpu", output="runs/demo"):
    if steps < 1:
        raise ValueError("steps must be positive")
    torch.manual_seed(seed)
    if str(device) == "cpu":
        torch.set_num_threads(1)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    model = model_for_demo().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.025, weight_decay=0.001)
    held = scene(24, device)
    with torch.no_grad():
        initial, before = score(model, held)
    curve = [initial.item()]
    print(f"step    0 | validation MSE {curve[0]:.6f}")
    for step in range(1, steps+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, _ = score(model, scene(12, device))
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            curve.append(score(model, held)[0].item())
        if step % max(steps//4, 1) == 0 or step == steps:
            print(f"step {step:4} | validation MSE {curve[-1]:.6f}")
    q, qp, x, xp, target = held
    with torch.no_grad():
        def replay(storage):
            cache = KVCache(N, storage)
            for part in (slice(0, 8), slice(8, 16)):
                model.write(cache, x[:, part], tuple(v[:, part] for v in xp))
            return model.read(cache, q, qp)[..., :3]
        after, quantized = replay("native"), replay("int8")
        direct = model(q, qp, x, xp)[..., :3]
        torch.testing.assert_close(after, direct, rtol=1e-4, atol=1e-5)
        shift = q.new_tensor([1000., 0., 0.])
        shifted = model(q, (qp[0], qp[1]+shift), x, (xp[0], xp[1]+shift))[..., :3]
        result = dict(seed=seed, steps=steps, maps=len(q), initial_mse=curve[0],
                      final_mse=curve[-1], int8_mse=mse_loss(quantized, target).item(),
                      shift_max_abs=(shifted-direct).abs().max().item(),
                      cache_max_abs=(after-direct).abs().max().item())
    print(json.dumps(result, indent=2, allow_nan=False))
    torch.save(model.state_dict(), out/"weights.pt")
    (out/"metrics.json").write_text(json.dumps(dict(**result, curve=curve), indent=2,
                                               allow_nan=False), encoding="utf-8")
    report(out/"report.html", curve, target[0], before[0], after[0], quantized[0], result)
    print("Open", (out/"report.html").resolve())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="runs/demo")
    main(**vars(parser.parse_args()))
