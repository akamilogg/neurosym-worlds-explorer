"""A of SPEC-MUNDO-COLONIAS §16 (§16.2): the instrument's test - can a genome respond to the resource and to the others'
signals, and is the map from genome to behaviour both local and rich?

Worlds as a life makes them (founders at A, the calibrated regimes, the move choice "place"), one per `output_base`,
run `ticks` ticks so that the states are a life's; then over the living:
- the paired tests (genome, energy, exploration, neighbours kept; only one thing changes): food here vs food moved to a
  neighbour j (the stock and its recent average as when a source goes off), and a signal at j vs none, with no food
  around; the response is the change of P(choose j) (the Gumbel choice draws by the softmax of the scores);
- locality and richness of genome -> behaviour (after the argument of arXiv 2611.32393): a genome's behaviour is its
  outputs (tanh(out/4)) over a fixed set of the life's states; per mutation scale sigma, rho is the correlation of a
  parent's behaviour with its child's, and the effective rank is exp of the entropy of the normalised singular values
  of the changes of 32 children.
Usage: genome_map.py [--ticks 200] [--worlds 8]
"""
import json
import os
import sys

import numpy as np
import torch

root = str(__import__("pathlib").Path(__file__).resolve().parents[4])  # the repository
os.chdir(root)
sys.path.insert(0, os.path.join(root, "lib", "python"))
from colony_world.life import founders_nodes
from colony_world.regimes import physics as regime_physics
from colony_world.world import PERCEPTS, ColonyWorld, distances
from parasite_world.substrate import Substrate

SIGMAS = (1., .3, .1, .03, .01, 1e-3, 1e-4)


def world(sub, output_base, worlds, seed=11):
    phs = [regime_physics(("relays", "crossing")[b % 2], capacity=512, initial=64, minimum=0, learn_every=500,
                          habitat_margin=0, contrast=.5, move_choice="place", output_base=output_base,
                          channel_credit=0.) for b in range(worlds)]
    w = ColonyWorld(sub, phs, seed, sub.nbr.device, arms=["c6"] * worlds, channels="off", kernels=False)
    geo = w.geometry
    d_a, d_b = distances(w.g, geo["seed_a"]), distances(w.g, geo["seed_b"])
    w.place(founders_nodes(w.g, geo, d_a, d_b, "source", torch.Generator().manual_seed(seed + 5), src_a=w.src_a,
                           habitat=w.habitat))
    w.place_b(2)
    w.e_mark.copy_(w.energy)
    return w


def paired(w, r0=0.6):
    """The two paired tests over the living (see the module's doc)."""
    dev = w.dev
    w.begin()
    G, K = w.G, w.g.nbr.shape[1]
    idx = w.alive.nonzero().squeeze(1)
    node = w.node[idx]
    nbrs = w.g.nbr[node]
    ok_n = w.g.valid[node] & w.habitat[nbrs]
    has = ok_n.any(1)
    idx, node, nbrs, ok_n = idx[has], node[has], nbrs[has], ok_n[has]
    n = idx.numel()
    S = w.cq("storage")[idx]
    pick = torch.multinomial(ok_n.float(), 1, generator=torch.Generator(device=dev).manual_seed(7)).squeeze(1)
    x0 = w.perceive()[idx]
    wn = w.g.w[node]
    c = (w.code[idx] + w.eps[idx]).clamp(-1, 1)
    wid = w.wid[idx]
    field = w.field.view(-1, 2)
    around = field[(wid[:, None] * G + nbrs)[ok_n], 0].abs()  # the signal where the living could go
    level = float(around.quantile(.9)) if around.numel() else 1.
    level = level if level > 0 else 1.
    onehot = (torch.arange(K, device=dev)[None, :] == pick[:, None]).float()

    def probs(R_own, R_prev_own, R_nb, f_own, f_nb):
        x = x0.clone()
        x[:, PERCEPTS.index("stock")] = torch.tanh(R_own / S)
        x[:, PERCEPTS.index("stock_change")] = torch.tanh((R_own - R_prev_own) / S)
        x[:, PERCEPTS.index("neighbour_stock")] = torch.tanh((R_nb * wn).sum(1) / S)
        x[:, PERCEPTS.index("signal0")] = f_own
        out = w.gen.forward(x, w.species[idx], c)
        Rc = torch.cat([R_nb, R_own[:, None]], 1)
        fc = torch.cat([f_nb, f_own[:, None]], 1)
        ok = torch.cat([ok_n, torch.ones_like(ok_n[:, :1])], 1)
        ww = wn.clamp_min(1e-9) * ok_n
        edge = torch.cat([(ww / ww.sum(1, keepdim=True).clamp_min(1e-9)).clamp_min(1e-9).log(), -out[:, 0:1]], 1)
        cand = torch.cat([nbrs, node[:, None]], 1)
        f1 = field[wid[:, None] * G + cand, 1]
        score = out[:, 13:14] * Rc + out[:, 14:15] * fc + out[:, 15:16] * f1 + edge - 1e9 * (~ok).float()
        return torch.softmax(score, 1).gather(1, pick[:, None]).squeeze(1)

    z, zk = torch.zeros(n, device=dev), torch.zeros(n, K, device=dev)
    food = probs(z, z + r0, onehot * r0, z, zk) - probs(z + r0, z + r0, zk, z, zk)
    signal = probs(z, z, zk, z, onehot * level) - probs(z, z, zk, z, zk)
    both = ((food.abs() > .3) & (signal.abs() > .3)).float().mean()
    return dict(individuals=n, signal_level=round(level, 3),
                food=dict(mean=round(float(food.mean()), 3), share_toward=round(float((food > .3).float().mean()), 3),
                          share_away=round(float((food < -.3).float().mean()), 3)),
                signal=dict(mean=round(float(signal.mean()), 3),
                            share_toward=round(float((signal > .3).float().mean()), 3),
                            share_away=round(float((signal < -.3).float().mean()), 3)),
                share_responding_to_both=round(float(both), 3),
                correlation_food_signal=round(float(torch.corrcoef(torch.stack([food, signal]))[0, 1]), 3))


def locality(w, states=64, parents=64, children=32, seed=3):
    """rho and effective rank of genome -> behaviour per mutation scale (see the module's doc)."""
    dev = w.dev
    g = torch.Generator(device=dev).manual_seed(seed)
    alive = w.alive.nonzero().squeeze(1)
    xs = w.perceive()[alive[torch.randperm(alive.numel(), generator=g, device=dev)[:states]]]
    par = alive[torch.randperm(alive.numel(), generator=g, device=dev)[:parents]]
    code, species = w.code[par], w.species[par]
    R = xs.shape[0]

    def behaviour(codes, sp):  # codes (P, C), sp (P,) -> (P, R * OUT)
        P = codes.shape[0]
        x = xs[None].expand(P, R, -1).reshape(P * R, -1)
        out = w.gen.forward(x, sp[:, None].expand(P, R).reshape(-1), codes[:, None, :].expand(P, R, -1)
                            .reshape(P * R, -1))
        return torch.tanh(out / 4).view(P, -1)

    base = behaviour(code, species)
    rows = {}
    for sigma in SIGMAS:
        rho, ranks = [], []
        for p in range(par.numel()):
            kids = (code[p][None] + sigma * torch.randn(children, code.shape[1], generator=g, device=dev)).clamp(-1, 1)
            b = behaviour(kids, species[p].expand(children))
            d = b - base[p][None]
            rho.append(float(torch.corrcoef(torch.stack([base[p], b[0]]))[0, 1]))
            s = torch.linalg.svdvals(d.double())
            q = s / s.sum().clamp_min(1e-300)
            q = q[q > 0]
            ranks.append(float(torch.exp(-(q * q.log()).sum())))
        rows[str(sigma)] = dict(rho=round(float(np.nanmean(rho)), 3), effective_rank=round(float(np.mean(ranks)), 2))
    return dict(states=R, parents=par.numel(), children=children, mutation=w.ph.mutation, by_sigma=rows)


def main():
    args = sys.argv[1:]
    ticks = int(args[args.index("--ticks") + 1]) if "--ticks" in args else 200
    worlds = int(args[args.index("--worlds") + 1]) if "--worlds" in args else 8
    dev = torch.device("cuda")
    sub = Substrate.load("runs/.substrates/qwen05-24L-k8.pt", dev)
    out = {}
    with torch.inference_mode():
        for base in ("shared", "code"):
            w = world(sub, base, worlds)
            for _ in range(ticks):
                w.advance()
            out[base] = dict(alive=int(w.alive.sum()), paired=paired(w), locality=locality(w))
            print(f"== output_base {base}: alive {out[base]['alive']} after {ticks} ticks")
            print("   paired:", json.dumps(out[base]["paired"]))
            print("   locality (mutation", out[base]["locality"]["mutation"], "):",
                  json.dumps(out[base]["locality"]["by_sigma"]))
    os.makedirs("runs/colony-genome-map", exist_ok=True)
    json.dump(out, open("runs/colony-genome-map/genome-map.json", "w"), indent=1)


if __name__ == "__main__":
    main()
