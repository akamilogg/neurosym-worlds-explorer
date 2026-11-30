"""The paired test of the effective move choice with move_choice="place" (review of 29/11): per living individual, its
genome, energy, exploration, signals and neighbours kept; only where the food is changes. Two scenarios:
- here: its node has stock r0 (and had it), the neighbours none;
- moved: its node has none now but its recent average r0 (the source just went off), one valid neighbour j has r0.
Its perception and network are recomputed for each; the choice's probabilities are the softmax of the scores (the Gumbel
choice draws by them). Reported: P(stay | here), P(j | moved), P(j | here), and the response P(j | moved) - P(j | here).
Usage: choice_test.py <life_dir> <checkpoint|founders> [worlds...]"""
import json
import os
import sys

import torch

root = str(__import__("pathlib").Path(__file__).resolve().parents[4])  # the repository
os.chdir(root)
sys.path.insert(0, os.path.join(root, "lib", "python"))
from colony_world.life import CHANNEL, LEARNING, founders_nodes
from colony_world.regimes import physics as regime_physics
from colony_world.world import PERCEPTS, ColonyWorld, distances
from parasite_world.substrate import Substrate

life, ck = sys.argv[1], sys.argv[2]
only = [int(x) for x in sys.argv[3:]]
dev = torch.device("cuda")
sub = Substrate.load("runs/.substrates/qwen05-24L-k8.pt", dev)
manifest = json.load(open(os.path.join(life, "manifest.json")))
conds, ph0 = manifest["conditions"], manifest["physics"]
with torch.inference_mode():
    # the life's batch as it was made (the regimes as they were then: transfer_loss of the manifest)
    phs = [regime_physics(c["regime"], capacity=ph0["capacity"], initial=ph0["initial"], minimum=ph0["minimum"],
                          repopulation=ph0["repopulation"], learn_every=ph0["learn_every"],
                          channel_credit=CHANNEL[c["channel"]][1], credit_loss=CHANNEL[c["channel"]][2],
                          habitat_margin=ph0["habitat_margin"], contrast=ph0["contrast"],
                          move_choice=ph0["move_choice"], transfer_loss=ph0["transfer_loss"]) for c in conds]
    w = ColonyWorld(sub, phs, manifest["seed"], dev, arms=[LEARNING[c["learning"]] for c in conds],
                    channels=[CHANNEL[c["channel"]][0] for c in conds], kernels=False)
    if ck == "founders":
        geo = w.geometry
        d_a, d_b = distances(w.g, geo["seed_a"]), distances(w.g, geo["seed_b"])
        g = torch.Generator().manual_seed(manifest["seed"] + 5)
        w.place(founders_nodes(w.g, geo, d_a, d_b, "source", g, src_a=w.src_a, habitat=w.habitat))
    else:
        w.restore(torch.load(os.path.join(life, ck), map_location="cpu", weights_only=False)["state"])
    w.begin()  # the exploration of this tick, kept in eps, and what each reads
    G, K = w.G, w.g.nbr.shape[1]
    sel = w.alive.clone()
    if only:
        keep = torch.zeros(w.B, dtype=torch.bool, device=dev)
        keep[only] = True
        sel &= keep[w.wid]
    idx = sel.nonzero().squeeze(1)
    node = w.node[idx]
    S = w.cq("storage")[idx]
    nbrs = w.g.nbr[node]
    ok_n = w.g.valid[node] & w.habitat[nbrs]
    has = ok_n.any(1)
    idx, node, S, nbrs, ok_n = idx[has], node[has], S[has], nbrs[has], ok_n[has]
    n = idx.numel()
    gen = torch.Generator(device=dev).manual_seed(7)
    # one valid neighbour per individual, at random
    pick = torch.multinomial(ok_n.float(), 1, generator=gen).squeeze(1)
    j = nbrs.gather(1, pick[:, None]).squeeze(1)
    r0 = 0.6
    x0 = w.perceive()[idx]
    wn = w.g.w[node]
    c = (w.code[idx] + w.eps[idx]).clamp(-1, 1)
    fv = w.field.view(-1, 2)
    wid = w.wid[idx]

    def probs(R_own, R_prev_own, R_nb):
        """R_nb (n, K): the stock at each neighbour entry. Returns P over [neighbours..., own]."""
        x = x0.clone()
        x[:, PERCEPTS.index("stock")] = torch.tanh(R_own / S)
        x[:, PERCEPTS.index("stock_change")] = torch.tanh((R_own - R_prev_own) / S)
        x[:, PERCEPTS.index("neighbour_stock")] = torch.tanh((R_nb * wn).sum(1) / S)
        out = w.gen.forward(x, w.species[idx], c)
        Rc = torch.cat([R_nb, R_own[:, None]], 1)
        cand = torch.cat([nbrs, node[:, None]], 1)
        ok = torch.cat([ok_n, torch.ones_like(ok_n[:, :1])], 1)
        ww = wn.clamp_min(1e-9) * ok_n
        edge = torch.cat([(ww / ww.sum(1, keepdim=True).clamp_min(1e-9)).clamp_min(1e-9).log(), -out[:, 0:1]], 1)
        cg = wid[:, None] * G + cand
        score = out[:, 13:14] * Rc + out[:, 14:15] * fv[cg, 0] + out[:, 15:16] * fv[cg, 1] + edge - 1e9 * (~ok).float()
        return torch.softmax(score, 1), out

    zero = torch.zeros(n, device=dev)
    nb_here = torch.zeros(n, K, device=dev)
    nb_moved = (nbrs == j[:, None]).float() * r0
    nb_moved = torch.where(torch.arange(K, device=dev)[None, :] == pick[:, None], r0, 0.)
    p_here, o_here = probs(zero + r0, zero + r0, nb_here)
    p_moved, o_moved = probs(zero, zero + r0, nb_moved)
    at_j = lambda p: p.gather(1, pick[:, None]).squeeze(1)
    stay_here, j_moved, j_here = p_here[:, -1], at_j(p_moved), at_j(p_here)
    resp = j_moved - j_here
    deg = ok_n.sum(1).float()
    print(f"{ck} {('worlds ' + str(only)) if only else 'all worlds'}: {n} individuals, valid neighbours mean {float(deg.mean()):.1f}")
    print(f"  P(stay | food here)           mean {float(stay_here.mean()):.3f}")
    print(f"  P(go to j | food moved to j)  mean {float(j_moved.mean()):.3f}   (1/(deg+1) mean {float((1 / (deg + 1)).mean()):.3f})")
    print(f"  P(go to j | food here)        mean {float(j_here.mean()):.3f}")
    print(f"  response P(j|moved) - P(j|here): mean {float(resp.mean()):.3f}; share > 0.3: {float((resp > .3).float().mean()):.3f}; "
          f"share > 0.6: {float((resp > .6).float().mean()):.3f}; share < -0.1: {float((resp < -.1).float().mean()):.3f}")
    print(f"  food preference out13: mean {float(o_here[:, 13].mean()):.2f}, share > 0: {float((o_here[:, 13] > 0).float().mean()):.3f}; "
          f"stay bias -out0: mean {float(-o_here[:, 0].mean()):.2f}")
    if only:
        for b in only:
            m = wid == b
            if m.any():
                print(f"    world {b}: n {int(m.sum())}, response mean {float(resp[m].mean()):.3f}, P(j|moved) {float(j_moved[m].mean()):.3f}, "
                      f"P(stay|here) {float(stay_here[m].mean()):.3f}, out13>0 {float((o_here[m, 13] > 0).float().mean()):.2f}")
