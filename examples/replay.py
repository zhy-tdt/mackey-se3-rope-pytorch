"""Reload a trained demo, reconstruct the held-out scenes, and verify frozen reads."""
import argparse
import json
from pathlib import Path
import torch
from .train import model_for_demo, scene, N
from mackey_se3 import KVCache


def main(folder="runs/demo"):
    root = Path(folder)
    meta = json.loads((root/"metrics.json").read_text(encoding="utf-8"))
    torch.set_num_threads(1)
    torch.manual_seed(meta["seed"])
    model = model_for_demo().eval()
    model.load_state_dict(torch.load(root/"weights.pt",map_location="cpu",weights_only=True))
    q, qp, x, xp, target = scene(meta["maps"],"cpu")
    with torch.inference_mode():
        cache = model.write(KVCache(N), x, xp)
        outputs = []
        for i in range(N):
            outputs.append(model.read(cache, q[:,i:i+1], tuple(a[:,i:i+1] for a in qp)))
        actual = torch.cat(outputs,dim=1)
        expected = model(q,qp,x,xp)
        torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-4)
        mse = (actual[...,:3]-target).square().mean().item()
        if not torch.isfinite(actual).all():
            raise RuntimeError("Non-finite prediction")
        print(f"Reloaded weights | {N} separate reads per map | CPU evaluation MSE {mse:.7f}")
        print(f"Max difference vs uncached forward: {(actual-expected).abs().max().item():.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",default="runs/demo")
    main(**vars(parser.parse_args()))
