"""Can the individuals' network express what the reference policy does (SPEC-MUNDO-COLONIAS §18, step 2)?

The reference's setting (tools/reference.py): founders with full stores on the patch that is on, the patches changing,
no gifts or births (World policy 6: the network decides everything else). Every world is one candidate genome, shared
by all its founders (one species, no exploration, no learning), and each candidate lives in `seeds` worlds (different
draws). A simple evolution strategy over the code: the mean of the best quarter, a spread that shrinks. Fitness: the
founders alive after `periods` periods, plus a quarter of the mean alive along the way. Run once with the presence cue
and once without: if the best genome with it beats the best without, the network can express using it.
Usage: expressibility.py <out.json> [--presence 1] [--senses 0] [--generations 20] [--candidates 24] [--seeds 2]
       [--periods 4] [--width 2] [--storage 1]
"""
import argparse
import json
import os
import sys

import torch

root = str(__import__("pathlib").Path(__file__).resolve().parents[4])  # the repository
sys.path.insert(0, os.path.join(root, "lib", "python"))
sys.path.insert(0, os.path.join(root, "runs", ".triton"))
os.environ.setdefault("CC", os.path.join(root, "runs", ".triton", "triton", "runtime", "tcc", "tcc.exe"))
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(root, "runs", ".triton-cache"))
from colony_world.regimes import physics as regime_physics  # noqa: E402
from colony_world.run import Ticker  # noqa: E402
from colony_world.world import ColonyWorld  # noqa: E402
from parasite_world.genome import CODE  # noqa: E402
from parasite_world.substrate import Substrate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--presence", type=float, default=1.)
    ap.add_argument("--senses", type=float, default=0.)
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--candidates", type=int, default=24)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--periods", type=int, default=4)
    ap.add_argument("--width", type=int, default=2)
    ap.add_argument("--storage", type=float, default=1.)
    ap.add_argument("--founders", type=int, default=12)
    ap.add_argument("--sigma", type=float, default=.5)
    a = ap.parse_args()
    dev = torch.device("cuda")
    sub = Substrate.load(os.path.join(root, "runs", ".substrates", "qwen05-24L-k8.pt"), dev)
    B = a.candidates * a.seeds
    S = a.storage
    ph = regime_physics("crossing", capacity=64, initial=a.founders, minimum=0, repopulation="none", habitat_margin=0,
                        habitat_width=a.width, patches=3, period=2000, contrast=1., company_relief=4.,
                        presence_range=1.5, presence_radius=3, presence=a.presence, presence_senses=a.senses,
                        presence_fed=1., presence_mark="eating", move_choice="place", output_base="code",
                        learn_every=0, adapt=1e-3, adapt_gain=.5, storage=S, energy0=S, rep_threshold=.8 * S,
                        cross_threshold=.7 * S)
    g = torch.Generator().manual_seed(7)
    history = []
    with torch.inference_mode():
        w = ColonyWorld(sub, [ph] * B, 11, dev)
        on0 = int(w.patch_schedule[0])
        w.place(w.patch_masks[on0].nonzero().squeeze(1))
        w.policy.fill_(6)
        w.age.fill_(1)
        w.explore.zero_()
        w.eta.zero_()
        w.species.copy_(w.species_pool[0].expand_as(w.species))
        w.e_mark.copy_(w.energy)
        start = w.state()
        ticker = Ticker(w, block=100)
        mean = torch.zeros(CODE)
        sigma = a.sigma
        best = (-1., None)
        for gen in range(a.generations):
            cands = (mean[None] + sigma * torch.randn(a.candidates, CODE, generator=g)).clamp(-1, 1)
            cands[0] = mean  # the mean itself is always tried
            w.restore(start)
            code = cands.repeat_interleave(a.seeds, 0).to(dev)  # (B, CODE): world b is candidate b // seeds
            w.code.copy_(code[w.wid])
            w.code_birth.copy_(w.code)
            along = torch.zeros(B, device=dev)
            for k in range(a.periods):
                ticker.run(w.ph.period)
                along += w.alive.view(B, w.N).sum(1).float()
            alive = w.alive.view(B, w.N).sum(1).float()
            fit = (alive + .25 * along / a.periods).view(a.candidates, a.seeds).mean(1).cpu()
            order = fit.argsort(descending=True)
            elite = cands[order[:max(2, a.candidates // 4)]]
            mean = elite.mean(0)
            sigma *= .9
            if float(fit[order[0]]) > best[0]:
                best = (float(fit[order[0]]), cands[order[0]].tolist())
            history.append(dict(generation=gen, best=round(float(fit[order[0]]), 3), median=round(float(fit.median()), 3),
                                mean_candidate=round(float(fit[0]), 3),
                                best_alive=round(float(alive.view(a.candidates, a.seeds).mean(1)[order[0]]), 2)))
            print(f"gen {gen + 1}/{a.generations}: best {history[-1]['best']} (alive {history[-1]['best_alive']}), "
                  f"median {history[-1]['median']}, mean genome {history[-1]['mean_candidate']}", flush=True)
    json.dump(dict(args=vars(a), history=history, best=best[0], best_code=best[1]), open(a.out, "w"), indent=1)
    print("written", a.out)


if __name__ == "__main__":
    main()
