"""F2 (SPEC-PARASITOS-COMPOSICION §3): fuse the populations of an F1 run, world j of the tables' population with
world j of the competent families', into the start of a joint life (parasite_ps1.py --arm-set f2 --resume).

The fused world j is the union of the two, with no crossing between them (the competent population's species get new
ids, their maps copied), the layer's norm budget shared (the physics: nothing to do here), at most --node-cap per neuron
(the surplus dropped at random, counted). The other arms of F2 are F1's worlds as they were: "tables alone", "competent
alone", "both". Every world has room for --n-max individuals.

--suffix ", perceives": the F1 arms of that name (a p1 run, COMPOSICION §8), for an F2 with --arm-set p2.
Usage: parasite_fuse.py <f1_run>/state.pt <out>/state.pt [--n-max 8192] [--node-cap 4] [--seed 0] [--suffix S]
"""
import argparse
import json
import os
from pathlib import Path

import torch

from colony_world.tools.parasite_ps1 import S_MAX_DEFAULT, place

F1_TABLES, F1_COMPETENT, F1_BOTH = "lamarck, tables", "lamarck, competent", "lamarck, both"
F2_ARMS = ["fused", "tables alone", "competent alone", "both"]
PER_IND = ("alive", "node", "spc", "code", "code0", "E", "age")


def fuse_world(a_ind, b_ind, relabel, nodes, cap, n_max, g):
    """One fused world: individuals of A then B (dicts of tensors of the living), B's species through relabel,
    at most cap per neuron (the surplus dropped at random). Returns the slots (dict, n_max long) and how many were
    dropped."""
    ind = {k: torch.cat([a_ind[k], b_ind[k]]) for k in a_ind}
    nb = len(b_ind["spc"])
    if nb:
        ind["spc"][-nb:] = torch.tensor([relabel[int(x)] for x in b_ind["spc"]], dtype=ind["spc"].dtype)
    order = torch.randperm(len(ind["node"]), generator=g)
    ok = torch.zeros(len(order), dtype=torch.bool)
    ok[order] = place(ind["node"][order], torch.zeros(nodes), cap)
    keep = ok.nonzero().squeeze(1)
    assert len(keep) <= n_max, f"{len(keep)} living > n_max {n_max}"
    out = {}
    for k, x in ind.items():
        y = torch.zeros((n_max,) + tuple(x.shape[1:]), dtype=x.dtype)
        y[:len(keep)] = x[keep]
        out[k] = y
    out["alive"][:len(keep)] = True
    return out, int((~ok).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("f1_state")
    ap.add_argument("out_state")
    ap.add_argument("--n-max", type=int, default=8192)
    ap.add_argument("--node-cap", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suffix", default="", help="the F1 arms' suffix, e.g. ', perceives'")
    a = ap.parse_args()
    f1_t, f1_c, f1_b = (x + a.suffix for x in (F1_TABLES, F1_COMPETENT, F1_BOTH))
    st = torch.load(a.f1_state, weights_only=False)
    N, Wpa = st["n_max"], st["worlds_per_arm"]
    nodes = st["field"].shape[1]
    W0, U, V = st["W0"].clone(), st["U"].clone(), st["V"].clone()
    S_MAX = W0.shape[0]
    assert S_MAX == S_MAX_DEFAULT
    code0 = st.get("code0", st["code"])

    def world(arm, j):
        w = st["arms"].index(arm) * Wpa + j
        s_ = slice(w * N, (w + 1) * N)
        al = st["alive"][s_]
        src = dict(alive=st["alive"], node=st["node"], spc=st["spc"], code=st["code"], code0=code0, E=st["E"],
                   age=st["age"])
        return {k: src[k][s_][al].clone() for k in PER_IND}, st["field"][w]

    used = set(int(x) for x in st["spc"][st["alive"]].tolist())
    free = [i for i in range(S_MAX) if i not in used]
    g = torch.Generator().manual_seed(a.seed)
    out = {k: [] for k in PER_IND}
    fields, report = [], dict(dropped=[], fused_alive=[], relabelled=[])
    for arm in F2_ARMS:
        for j in range(Wpa):
            if arm == "fused":
                (ai, af), (bi, bf) = world(f1_t, j), world(f1_c, j)
                relabel = {}
                for s in sorted(set(int(x) for x in bi["spc"].tolist())):
                    new = free.pop(0)
                    W0[new], U[new], V[new] = W0[s], U[s], V[s]
                    relabel[s] = new
                slots, dropped = fuse_world(ai, bi, relabel, nodes, a.node_cap, a.n_max, g)
                fields.append(af + bf)
                report["dropped"].append(dropped)
                report["fused_alive"].append(int(slots["alive"].sum()))
                report["relabelled"].append(len(relabel))
            else:
                src = {"tables alone": f1_t, "competent alone": f1_c, "both": f1_b}[arm]
                wi, wf = world(src, j)
                slots, _ = fuse_world(wi, {k: v[:0] for k, v in wi.items()}, {}, nodes, a.node_cap, a.n_max, g)
                fields.append(wf)
            for k in PER_IND:
                out[k].append(slots[k])
    res = {k: torch.cat(v) for k, v in out.items()}
    res.update(field=torch.stack(fields), W0=W0, U=U, V=V, next_species=max(set(range(S_MAX)) - set(free)) + 1,
               arms=F2_ARMS,
               worlds_per_arm=Wpa, n_max=a.n_max, write_scale=st["write_scale"], tick=0)
    Path(a.out_state).parent.mkdir(parents=True, exist_ok=True)
    torch.save(res, a.out_state)
    report.update(source=a.f1_state, source_tick=st.get("tick"), suffix=a.suffix)
    json.dump(report, open(os.path.join(os.path.dirname(a.out_state), "fuse.json"), "w"), indent=1)
    print(f"fused {Wpa} worlds: living {report['fused_alive']}, dropped for room {report['dropped']}, "
          f"species relabelled {report['relabelled']}; written {a.out_state}")


if __name__ == "__main__":
    main()
