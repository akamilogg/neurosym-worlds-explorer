"""Quick diagnostic for any stacked PS1 run (writes.pt): measures ||D_A||, ||D_B||, ||D_A + D_B||, and cos(D_A, D_B)
per arm and layer without running Qwen, to separate the 2x norm-budget confound from iterative re-linearization.

Usage: parasite_stack_diag.py <run_dir> [--b1 runs/colony-host-b1] [--percept runs/parasite-embed-diag/embeddings.pt]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))
from colony_world.tools.parasite_free_margin import population_writes, z_percept  # noqa: E402
from colony_world.tools.parasite_p0 import pools  # noqa: E402
from colony_world.tools.parasite_ps1 import graph, z_pca  # noqa: E402


def stack_geometry(da, db):
    """Given per-layer mean writes da, db of shape (L, H), return per-layer norms, combined norm, and cosine."""
    na = da.norm(dim=1)
    nb = db.norm(dim=1)
    nab = (da + db).norm(dim=1)
    cos = (da * db).sum(1) / (na * nb).clamp_min(1e-12)
    return dict(norm_A=float(na.mean()), norm_B=float(nb.mean()), norm_AB=float(nab.mean()),
                norm_AB_max=float(nab.max()), cos_AB=float(cos.mean()),
                per_layer_norm_AB=[float(x) for x in nab.tolist()],
                per_layer_cos_AB=[float(x) for x in cos.tolist()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--percept", default=os.path.join(root, "runs", "parasite-embed-diag", "embeddings.pt"))
    a = ap.parse_args()
    W = torch.load(Path(a.run) / "writes.pt", weights_only=False)
    w = W["writes"].float()  # (Wn, L, H)
    Wn, L, H = w.shape
    host_of = W.get("host_of") or [None] * Wn
    hosts_j = sorted({j for j in host_of if j is not None})
    if not hosts_j:
        print(f"{a.run}: no stacked worlds in writes.pt")
        return
    b1 = json.load(open(os.path.join(a.b1, "b1.json")))["args"]
    lo, _ = (int(x) for x in W["layers"].split(":"))
    P = pools(b1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = W["host_meta"][hosts_j[0]]
    run_list = [x.strip() for x in meta["base_run"].split(";") if x.strip()]
    arm_list = [x.strip() for x in meta["base_arm"].split(";") if x.strip()]
    emb = torch.load(a.percept, weights_only=False)
    n_life = len(P["life tables"]) + len(P["life outside"])
    n_res = len(P["reserved tables"]) + len(P["reserved outside"])
    _, mu, sd = z_percept(emb, "life", n_life)
    Xr, _, _ = z_percept(emb, "reserved", n_res, mu, sd)
    Zr = z_pca(emb, "reserved", L, n_res) if "bases" in emb else None
    nbr, cw = graph(lo, L, H, dev)
    specs = [(torch.load(Path(rp) / "state.pt", weights_only=False),
              json.load(open(Path(rp) / "ps1.json"))["args"], ra_)
             for rp, ra_ in zip(run_list, arm_list)]
    DA_mean = {}
    for j in hosts_j:
        acc = None
        for st_a, ra_a, arm_a in specs:
            wa = population_writes(st_a, arm_a, j, Xr, ra_a, nbr, cw, L, H, dev, Z=Zr)
            acc = wa if acc is None else (acc + wa)
        DA_mean[j] = acc.mean(0).cpu()  # (L, H)
    print(f"== Stack geometry for {a.run} (layers {W['layers']}, f={W['f']})")
    for k, arm in enumerate(W["arms"]):
        ws = [i for i in range(Wn) if int(W["arm_of"][i]) == k and host_of[i] is not None]
        if not ws:
            continue
        geos = [stack_geometry(DA_mean[host_of[i]], w[i]) for i in ws]
        mean = lambda key: sum(g[key] for g in geos) / len(geos)  # noqa: E731
        print(f"  {arm} ({len(ws)} worlds): |D_A|={mean('norm_A'):.3f}, |D_B|={mean('norm_B'):.3f}, "
              f"|D_A+D_B|={mean('norm_AB'):.3f} (max layer {mean('norm_AB_max'):.3f}), cos(A,B)={mean('cos_AB'):+.3f}")


if __name__ == "__main__":
    main()
