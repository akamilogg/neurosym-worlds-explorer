"""How fast the surrogate's token is (SPEC-COLONIA-HUESPED §20-§21), eager-captured against torch.compile'd and
captured, on a problem the size of P2a's (rows, individuals with heads, conduits, tokens), and whether both give the
same estimate.
Usage: surrogate_bench.py [--rows 34] [--tokens 141] [--repeat 5]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))
sys.path.insert(0, os.path.join(root, "runs", ".triton"))
os.environ.setdefault("CC", os.path.join(root, "runs", ".triton", "triton", "runtime", "tcc", "tcc.exe"))
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(root, "runs", ".triton-cache"))
from colony_world.host_link import Conduits  # noqa: E402
from colony_world.tools.host_p2a import Surrogate  # noqa: E402
from parasite_world.genome import Generator  # noqa: E402


def problem(rows, dev, seed=0):
    g = torch.Generator().manual_seed(seed)
    H, L = 4864, 11
    n_e, n_i = 35, 90
    sl = torch.randint(1, 9, (n_e,), generator=g)
    dl = sl + torch.where(torch.rand(n_e, generator=g) < .5, 1, -1)
    e = (sl, torch.randint(0, H, (n_e,), generator=g), dl, torch.randint(0, H, (n_e,), generator=g),
         torch.rand(n_e, generator=g) * .05)
    ends = torch.cat([torch.stack([e[0], e[1]], 1), torch.stack([e[2], e[3]], 1)])
    pick = ends[torch.randint(0, len(ends), (n_i,), generator=g)]
    hd = dict(layer=pick[:, 0], neuron=pick[:, 1], code=torch.randn(n_i, 64, generator=g) * .3,
              species=torch.randint(1, 5, (n_i,), generator=g), feats=torch.rand(n_i, 3, generator=g))
    rws = [dict(edges=e, mode="own", heads=hd) for _ in range(rows - 1)] + [dict(edges=e, mode="own")]
    mu, sd = torch.zeros(L, H), torch.ones(L, H) * .1
    head = Generator(7, dev, p=Conduits.HEAD_IN, out=2)
    return rws, mu, sd, head, L, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=34)
    ap.add_argument("--tokens", type=int, default=141)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--mode", default="default", help="torch.compile mode")
    a = ap.parse_args()
    dev = torch.device("cuda")
    rows, mu, sd, head, L, H = problem(a.rows, dev)
    g = torch.Generator(device=dev).manual_seed(1)
    h = torch.randn(L, a.tokens, H, device=dev, generator=g) * .1
    grad = torch.randn(L, a.tokens, H, device=dev, generator=g) * 1e-3
    out = {}
    for compiled in (False, True):
        c = Conduits(list(range(11)), H, rows, dev, beta=.05, kappa=100., mu=mu, sd=sd, tokens=a.tokens, head=head)
        if compiled:
            c.perturb = torch.compile(c.perturb, mode=a.mode, dynamic=False)
        t = time.time()
        sur = Surrogate(c, L, a.tokens, H, dev)
        torch.cuda.synchronize()
        build = time.time() - t
        sur(h, grad)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(a.repeat):
            est = sur(h, grad)
        torch.cuda.synchronize()
        per = (time.time() - t) / a.repeat
        out[compiled] = est
        print(f"{'compiled' if compiled else 'eager   '}: {per:.4f} s per task ({per / a.rows:.5f} per row), "
              f"build {build:.1f}s", flush=True)
    diff = (out[True] - out[False]).abs().max() / out[False].abs().max().clamp_min(1e-12)
    print(f"largest relative difference between the two: {float(diff):.2e}")


if __name__ == "__main__":
    main()
