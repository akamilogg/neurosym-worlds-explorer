"""COMPOSICION §16.9: how much of a frozen population A's exact effect does Qwen's own (fixed) free surrogate predict?

For each world j of a PS1 arm, A's write per reserved question D_A(q) is rebuilt (as parasite_free_margin.py) and the
fixed surrogate's verdict change on Qwen, v = 1[m + f D_A(q).G(q) > 0] - 1[m > 0] (m, G: Qwen's free margin and its
gradient), is set against the exact change, right at host' (Qwen + A, traced) minus right at Qwen. If the fixed
surrogate sees A's effect, B can live on Qwen's surrogate with A's write as a frozen offset, with no new trace.

Usage: parasite_fixed_surrogate.py --base-run R --base-arm ARM --host-dir D [--worlds 0-7]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))
from colony_world.tools.parasite_free_margin import parse_worlds, population_writes, z_percept  # noqa: E402
from colony_world.tools.parasite_p0 import pools  # noqa: E402
from colony_world.tools.parasite_ps1 import graph, z_pca  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-run", required=True)
    ap.add_argument("--base-arm", required=True)
    ap.add_argument("--host-dir", required=True, help="where qwen/qwen.pt and hostA/world<j>.pt (traced) are")
    ap.add_argument("--worlds", default="0-7")
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--percept", default=os.path.join(root, "runs", "parasite-embed-diag", "embeddings.pt"))
    ap.add_argument("--virtual-out", default="",
                    help="also write virtual hosts <dir>/hostA/world<j>.pt: Qwen's free G with A's write as a frozen "
                         "offset in the margin (m + f D_A.G), for parasite_ps1.py --host-dir <dir> (no trace)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b1 = json.load(open(os.path.join(a.b1, "b1.json")))["args"]
    lo, hi = (int(x) for x in b1["layers"].split(":"))
    L, H = hi - lo, 4864
    P = pools(b1)
    n_t = len(P["reserved tables"])
    n_life = len(P["life tables"]) + len(P["life outside"])
    n_res = n_t + len(P["reserved outside"])
    emb = torch.load(a.percept, weights_only=False)
    _, mu, sd = z_percept(emb, "life", n_life)
    Xr, _, _ = z_percept(emb, "reserved", n_res, mu, sd)
    Zr = z_pca(emb, "reserved", L, n_res) if "bases" in emb else None
    nbr, cw = graph(lo, L, H, dev)
    st = torch.load(Path(a.base_run) / "state.pt", weights_only=False)
    ra = json.load(open(Path(a.base_run) / "ps1.json"))["args"]
    f = float(ra["f"])
    qall = torch.load(Path(a.host_dir) / "qwen" / "qwen.pt", weights_only=False)
    q = qall["reserved"]
    m, G, rq = q["m_free"].to(dev), q["G_free"].float().view(n_res, -1).to(dev), q["right"].to(dev)
    Xl, _, _ = z_percept(emb, "life", n_life)
    Zl = z_pca(emb, "life", L, n_life) if "bases" in emb else None
    if a.virtual_out:
        vo = Path(a.virtual_out)
        (vo / "hostA").mkdir(parents=True, exist_ok=True)
        (vo / "qwen").mkdir(parents=True, exist_ok=True)
        torch.save(qall, vo / "qwen" / "qwen.pt")

    def virtual(j):
        """World j's virtual host: per part, Qwen's free G and A's write as an offset in Qwen's free margin."""
        res = dict(base_run=a.base_run, base_arm=a.base_arm, world=j, f=f, layers=b1["layers"], virtual=True)
        for part, X_, Z_ in (("life", Xl, Zl), ("reserved", Xr, Zr)):
            x = qall[part]
            n_q = len(x["ids"])
            D_ = population_writes(st, a.base_arm, j, X_, ra, nbr, cw, L, H, dev, Z=Z_).view(n_q, -1).float()
            mv = x["m_free"].to(dev) + f * (D_ * x["G_free"].float().view(n_q, -1).to(dev)).sum(1)
            res[part] = dict(ids=x["ids"], G_free=x["G_free"], m_free=mv.cpu(), right=(mv > 0).cpu(),
                             valid=x["valid"].clone(), step=x["step"].clone())
        torch.save(res, Path(a.virtual_out) / "hostA" / f"world{j}.pt")
    rows = []
    for j in parse_worlds(a.worlds):
        D = population_writes(st, a.base_arm, j, Xr, ra, nbr, cw, L, H, dev, Z=Zr).view(n_res, -1).float()
        shift = f * (D * G).sum(1)
        v_pred = (m + shift > 0).int() - (m > 0).int()
        hj = torch.load(Path(a.host_dir) / "hostA" / f"world{j}.pt", weights_only=False)["reserved"]
        assert hj["ids"] == q["ids"]
        v_true = hj["right"].to(dev).int() - rq.int()
        r = {}
        for part, sl in (("tables", slice(0, n_t)), ("outside", slice(n_t, n_res))):
            vp, vt = v_pred[sl], v_true[sl]
            r[part] = dict(pred_net=int(vp.sum()), true_net=int(vt.sum()),
                           true_damage=int((vt < 0).sum()), damage_seen=int(((vt < 0) & (vp < 0)).sum()),
                           true_rescue=int((vt > 0).sum()), rescue_seen=int(((vt > 0) & (vp > 0)).sum()),
                           false_alarms=int(((vt == 0) & (vp != 0)).sum()))
        rows.append(r)
        if a.virtual_out:
            virtual(j)
        print(f"world {j}: " + "; ".join(f"{p} pred {x['pred_net']:+d} true {x['true_net']:+d} (damages {x['damage_seen']}/"
                                          f"{x['true_damage']} seen, rescues {x['rescue_seen']}/{x['true_rescue']} seen, "
                                          f"false {x['false_alarms']})" for p, x in r.items()), flush=True)
    for p in ("tables", "outside"):
        s = {k: sum(r[p][k] for r in rows) / len(rows) for k in rows[0][p]}
        print(f"mean {p}: predicted net {s['pred_net']:+.1f}, true net {s['true_net']:+.1f}; damages seen "
              f"{s['damage_seen']:.1f}/{s['true_damage']:.1f}, rescues seen {s['rescue_seen']:.1f}/{s['true_rescue']:.1f}, "
              f"false alarms {s['false_alarms']:.1f}")


if __name__ == "__main__":
    main()
