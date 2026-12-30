"""Patch-ray memory with two appends, an unseen query and a simple timing probe."""
import argparse
from time import perf_counter
import torch
from mackey_se3 import MackeyAttention, MackeyRoPE, KVCache, patch_pose, pinhole_rays


def main(device, frames, repeats):
    if frames < 2 or repeats < 1:
        raise ValueError("Use frames>=2 and repeats>=1")
    torch.set_num_threads(1)
    torch.manual_seed(123)
    K = torch.tensor([[8.,0.,3.5],[0.,8.,3.5],[0.,0.,1.]],device=device)
    pixels = torch.cartesian_prod(*[torch.arange(8,device=device)]*2)
    rays = pinhole_rays(K, pixels)
    count = frames*len(pixels)
    R = torch.eye(3,device=device).expand(frames+1,3,3)
    t = torch.zeros(frames+1,3,device=device)
    t[:,0] = torch.arange(frames+1,device=device)*.1
    P = patch_pose((R,t),rays.expand(frames+1,-1,-1))
    qpose = tuple(a[count:] for a in P)
    kpose = tuple(a[:count] for a in P)
    model = MackeyAttention(32,2,MackeyRoPE.preset("adaptive")).to(device).eval()
    x = torch.randn(1,count,32,device=device)
    q = torch.randn(1,len(pixels),32,device=device)
    def sync():
        if q.is_cuda:
            torch.cuda.synchronize(q.device)
    def timed(fn):
        fn()
        sync()
        t0 = perf_counter()
        for _ in range(repeats):
            fn()
        sync()
        return 1000*(perf_counter()-t0)/repeats
    with torch.no_grad():
        baseline = lambda: model(q,qpose,x,kpose)
        ref = baseline()
        print(f"{device} | history={count} | query={len(pixels)} | full forward {timed(baseline):.3f} ms")
        for fmt in ("native","int8","fp8"):
            if fmt == "fp8" and not hasattr(torch,"float8_e4m3fn"):
                continue
            cache = KVCache(count,fmt)
            for s in (slice(0,count//2),slice(count//2,count)):
                model.write(cache,x[:,s],tuple(a[s] for a in kpose))
            read = lambda: model.read(cache,q,qpose)
            y = read()
            relative = (y-ref).norm()/ref.norm().clamp_min(1e-12)
            print(f"{fmt:6s} | {cache.nbytes/1024:7.1f} KiB | {timed(read):7.3f} ms/read | relative L2 {relative:.3e}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="cpu")
    p.add_argument("--frames",type=int,default=16)
    p.add_argument("--repeats",type=int,default=10)
    main(**vars(p.parse_args()))
