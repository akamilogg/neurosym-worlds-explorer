"""D0 of SPEC-PARASITOS-RECIPROCIDAD §13.4: the gate of the divergence credit, with no life.

From a PS run's final state (its parasites rebuilt from state.pt, their writes and each one's scale), on reserved
questions (tables and outside), for every world whose free verdict differs from the host alone's:
1. does the first order see the crossing? The divergence margin d at the first step where the generations part
   (parasite_divergence), its predicted shift f * w . G^d against the real one (the world's exact d minus the host's);
   the share whose predicted d crosses (> 0) and the rank correlation. Reference: the forced margin's G (the current
   credit) - the share of verdict changes whose surrogate forced verdict changes the same way.
2. are the ones it points at the culprits? In exact, the world's write without the parasites that pushed d up
   (c_i > 0), and without a random set of its parasites with the same write energy: the share where the token at k*
   turns back to the host's.
Also counted: changes whose two tokens differ only in spaces or case. Criteria (§13.4): crossing >= 2/3 and rho >= 0.5;
reversion > 50% and >= twice the random set's.
Usage: parasite_d0.py <out_dir> [--run runs/parasite-psx] [--n-tables 100] [--n-outside 100]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])  # the repository
sys.path.insert(0, os.path.join(root, "lib", "python"))
from colony_world.host_link import Conduits  # noqa: E402
from colony_world.tools.host_b1 import Writer  # noqa: E402
from colony_world.tools.parasite_divergence import divergence_G, first_divergence, written_logits  # noqa: E402
from colony_world.tools.parasite_judge import exact_one_shared  # noqa: E402
from colony_world.tools.parasite_p0 import pools  # noqa: E402
from colony_world.tools.parasite_ps1 import decide_parasites, graph, spearman, world_writes  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--run", default=os.path.join(root, "runs", "parasite-psx"))
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--cache", default=os.path.join(root, "runs", "parasite-ps-G.pt"))
    ap.add_argument("--n-tables", type=int, default=100)
    ap.add_argument("--n-outside", type=int, default=100)
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    dev = torch.device("cuda")
    b1 = json.load(open(os.path.join(a.b1, "b1.json")))["args"]
    beta = json.load(open(os.path.join(b1["p0"], "p0.json")))["args"]["beta"]
    ra = json.load(open(Path(a.run) / "ps1.json"))["args"]
    st = torch.load(Path(a.run) / "state.pt", weights_only=False)
    lo, hi = (int(x) for x in b1["layers"].split(":"))
    layers = list(range(lo, hi))
    L = hi - lo
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    H = model.config.intermediate_size
    for p_ in model.parameters():
        p_.requires_grad_(False)
    # the parasites, rebuilt
    N, wpa = st["n_max"], st["worlds_per_arm"]
    Wn = len(st["arms"]) * wpa
    nbr, cw = graph(lo, L, H, dev)
    alive = st["alive"].to(dev)
    idx = alive.nonzero().squeeze(1)
    wid = idx // N
    nd = st["node"].to(dev)[idx]
    av = decide_parasites(nd, wid, st["E"].to(dev)[idx], st["age"].to(dev)[idx], st["spc"].to(dev)[idx],
                          st["code"].to(dev)[idx], st["field"].to(dev), nbr, cw, st["W0"].to(dev), st["U"].to(dev),
                          st["V"].to(dev), L, H, ra["threshold"])[0]
    ws_ = st["write_scale"]
    wv, scale = world_writes(av, nd, wid, Wn, L, H, ws_ != "cap", ra["node_cap"] if ws_ == "sqrtn-cap" else 1)
    wa = av * scale[wid, nd // H]  # each parasite's write on its neuron
    saved = torch.load(Path(a.run) / "writes.pt", weights_only=False)["writes"].float().to(dev).view(Wn, -1)
    log(f"{len(idx)} parasites in {Wn} worlds rebuilt; the writes against the saved ones: max |diff| "
        f"{float((wv - saved).abs().max()):.1e}")
    f = float(ra["f"])
    # the questions
    P = pools(b1)
    data = torch.load(a.cache, weights_only=False)
    tabs = list(range(min(a.n_tables, len(P["reserved tables"]))))
    no = len(P["reserved outside"])
    outs = list(range(0, no, max(1, no // a.n_outside)))[:a.n_outside]
    qs = [("tables", i, P["reserved tables"][i]) for i in tabs] + \
         [("outside", i, P["reserved outside"][i]) for i in outs]
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev),
                 max_len=cache_length(tok, [q[2] for q in qs], a.max_new + 4), capture=False)
    plain.close()
    Pf = len(plain.prefix())
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    writer = Writer(model, layers, beta)
    D = torch.cat([torch.zeros(1, L, H, device=dev), wv.view(Wn, L, H)])
    F = torch.full((Wn + 1,), f, device=dev)
    F[0] = 0.
    g = torch.Generator(device=dev).manual_seed(a.seed)
    rows = []  # one per verdict change
    for qn, (part, qi, t) in enumerate(qs):
        forced, free, toks = exact_one_shared(model, tok, plain, writer, Pf, eos, t, D, F, a.max_new, tokens=True)
        v = free[1:].int() - free[:1].int()
        Ga = data[f"reserved {part}"]["G"][qi].float().to(dev).view(-1)
        m0s = float(data[f"reserved {part}"]["m0"][qi])
        pid = plain.encode(t["prompt"])
        start = Pf if 0 < Pf < len(pid) and pid[:Pf] == plain.prefix() else 0
        groups = {}
        for w in v.nonzero().squeeze(1).tolist():
            k = first_divergence(toks[0], toks[w + 1], eos)
            if k is None or k >= len(toks[0]) or k >= len(toks[w + 1]):
                rows.append(dict(part=part, v=int(v[w]), k=None))
                continue
            groups.setdefault(k, []).append(w)
        for k, ws in groups.items():
            ids = pid + list(toks[0][:k])
            pairs = sorted({(toks[w + 1][k], toks[0][k]) for w in ws})
            parts_ = [divergence_G(model, layers, beta, ids, start, pairs[c0:c0 + 8]) for c0 in range(0, len(pairs), 8)]
            dh = torch.cat([x[0] for x in parts_])
            Gd = torch.cat([x[1] for x in parts_]).view(len(pairs), -1)
            # each world's exact d, its write as is, without the ones that pushed d up, and without a random set
            Dw, Fw = [], []
            info = []
            for w in ws:
                pi = pairs.index((toks[w + 1][k], toks[0][k]))
                mine = (wid == w).nonzero().squeeze(1)
                c = f * wa[mine] * Gd[pi][nd[mine]]
                up = mine[c > 0]
                e = wa ** 2
                e_up = float(e[up].sum())
                perm = mine[torch.randperm(len(mine), device=dev, generator=g)]
                cut = int(torch.searchsorted(e[perm].cumsum(0), torch.tensor([e_up], device=dev)).clamp_max(len(perm) - 1)) + 1
                rnd = perm[:cut]
                w_up = wv[w].clone().index_add_(0, nd[up], -wa[up])
                w_rnd = wv[w].clone().index_add_(0, nd[rnd], -wa[rnd])
                # the smallest pointed set: the largest pushers until, at first order, d no longer crosses; and a
                # random set of the same energy
                surplus = float(dh[pi]) + float(c.sum())
                o_ = c.argsort(descending=True)
                n_min = int((c[o_].cumsum(0) <= surplus).sum()) + 1 if surplus > 0 else 0
                mn = mine[o_[:n_min]]
                e_mn = float(e[mn].sum())
                cut2 = int(torch.searchsorted(e[perm].cumsum(0), torch.tensor([e_mn], device=dev)).clamp_max(len(perm) - 1)) + 1
                rnd2 = perm[:cut2] if n_min else perm[:0]
                w_mn = wv[w].clone().index_add_(0, nd[mn], -wa[mn])
                w_rnd2 = wv[w].clone().index_add_(0, nd[rnd2], -wa[rnd2])
                Dw += [wv[w], w_up, w_rnd, w_mn, w_rnd2]
                info.append((w, pi, float(e_up / e[mine].sum().clamp_min(1e-12)), len(up), len(mine), n_min,
                             float(e_mn / e[mine].sum().clamp_min(1e-12))))
            Dw = torch.stack(Dw).view(-1, L, H)
            lg = written_logits(model, writer, ids, start, Dw, torch.full((len(Dw),), f, device=dev))
            for j, (w, pi, share_up, n_up, n_all, n_min, share_min) in enumerate(info):
                ya, yb = pairs[pi]
                l3 = lg[5 * j:5 * j + 5]
                dw = float(l3[0, ya] - l3[0, yb])
                pred = f * float(wv[w] @ Gd[pi])
                pf = f * float(wv[w] @ Ga)
                sur_forced = int((m0s + pf) > 0) - int(m0s > 0)
                rows.append(dict(
                    part=part, v=int(v[w]), k=k, arm=st["arms"][w // wpa], form=bool(forced[w + 1] > 0),
                    d_host=float(dh[pi]), d_world=dw, pred=pred, top_is_world=int(l3[0].argmax()) == ya,
                    rev_up=int(l3[1].argmax()) == yb, rev_rnd=int(l3[2].argmax()) == yb, share_up=share_up,
                    n_up=n_up, n_all=n_all, sur_forced=sur_forced, n_min=n_min, share_min=share_min,
                    rev_min=n_min > 0 and int(l3[3].argmax()) == yb, rev_min_rnd=n_min > 0 and int(l3[4].argmax()) == yb,
                    innocuous=tok.decode([ya]).strip().lower() == tok.decode([yb]).strip().lower()))
        if qn % 25 == 24:
            log(f"  {qn + 1} questions, {len(rows)} verdict changes; {time.time() - t_start:.0f}s")
    writer.close()
    report = {}

    def summarize(name, rs):
        rs = [r for r in rs if r["k"] is not None]
        if not rs:
            return
        cross = sum((r["d_host"] + r["pred"]) > 0 for r in rs) / len(rs)
        rho = spearman([r["pred"] for r in rs], [r["d_world"] - r["d_host"] for r in rs])
        forced_sees = sum(r["sur_forced"] == r["v"] for r in rs) / len(rs)
        rev_up = sum(r["rev_up"] for r in rs) / len(rs)
        rev_rnd = sum(r["rev_rnd"] for r in rs) / len(rs)
        rep = dict(n=len(rs), crossing=cross, rho=rho, forced_G_sees=forced_sees, reversion_pointed=rev_up,
                   reversion_random=rev_rnd, share_energy_pointed=sum(r["share_up"] for r in rs) / len(rs),
                   innocuous=sum(r["innocuous"] for r in rs) / len(rs),
                   world_top_is_its_token=sum(r["top_is_world"] for r in rs) / len(rs),
                   k0=sum(r["k"] == 0 for r in rs) / len(rs))
        mm = [r for r in rs if r["n_min"] > 0]
        if mm:
            rep.update(n_min_sets=len(mm), reversion_min=sum(r["rev_min"] for r in mm) / len(mm),
                       reversion_min_random=sum(r["rev_min_rnd"] for r in mm) / len(mm),
                       share_energy_min=sum(r["share_min"] for r in mm) / len(mm),
                       size_min=sum(r["n_min"] for r in mm) / len(mm), size_world=sum(r["n_all"] for r in mm) / len(mm))
        report[name] = rep
        log(f"  {name}: n {rep['n']}; crossing {cross:.2f}, rho {rho:+.2f} (forced G sees {forced_sees:.2f}); reversion "
            f"pointed {rev_up:.2f} vs random {rev_rnd:.2f} (pointed energy share {rep['share_energy_pointed']:.2f}); "
            f"innocuous {rep['innocuous']:.2f}; k*=0 {rep['k0']:.2f}; world's top is its token "
            f"{rep['world_top_is_its_token']:.2f}"
            + (f"; smallest pointed set ({rep['size_min']:.0f} of {rep['size_world']:.0f}, energy share "
               f"{rep['share_energy_min']:.2f}): reversion {rep['reversion_min']:.2f} vs random {rep['reversion_min_random']:.2f}"
               if "reversion_min" in rep else ""))

    log("== D0: per group of verdict changes")
    summarize("all", rows)
    for part in ("tables", "outside"):
        for kind, sel in (("rescues", lambda r: r["v"] > 0), ("damages of the margin", lambda r: r["v"] < 0 and not r["form"]),
                          ("damages of form", lambda r: r["v"] < 0 and r["form"])):
            summarize(f"{part}, {kind}", [r for r in rows if r["part"] == part and sel(r)])
    for arm in st["arms"]:
        summarize(f"arm {arm}", [r for r in rows if r.get("arm") == arm])
    al = report.get("all", {})
    gate1 = al.get("crossing", 0) >= 2 / 3 and al.get("rho", 0) >= .5
    gate2 = al.get("reversion_pointed", 0) > .5 and al.get("reversion_pointed", 0) >= 2 * al.get("reversion_random", 0)
    log(f"== gate: 1 (the first order sees the crossing) {'PASS' if gate1 else 'FAIL'}; 2 (the pointed are the culprits) "
        f"{'PASS' if gate2 else 'FAIL'}; {sum(r['k'] is None for r in rows)} changes without a divergence in the window")
    json.dump(dict(args=vars(a), report=report, gate=dict(first_order=gate1, culprits=gate2)),
              open(out / "d0.json", "w"), indent=1)
    torch.save(rows, out / "rows.pt")
    log(f"written {out / 'd0.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
