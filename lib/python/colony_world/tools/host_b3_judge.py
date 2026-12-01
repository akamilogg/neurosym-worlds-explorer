"""The exact judge of B3a-s (SPEC-COLONIA-HUESPED §31.5 phase 2, §31.10): the help the final populations give the
exact host.

For every condition and seed of a B3a-s run, a fixed sample of --m individuals drawn with replacement in proportion to
their energy; all of them, for every condition and seed, are rows of the same batch over the reserved questions (B3a-s's
own: the paired tables of B1's reserve and the competent families). Each writes its fixed direction at its strength on
every token, as in B1. Per row: the exact forced margin (against the competitor, or the best wrong token) and the
free-generation verdict, against the host alone; and the surrogate's verdict for the same direction (from B3a-s's trace
cache). Reported per condition: each sampled individual's net help (rescued - damaged) on the tables, outside, and per
competent family, its mean over the individuals and seeds with a standard error; the paired comparison per question
against the shuffled control (the mean over a condition's rows per question); the one-individual-per-question view
(row j mod m on question j); and the surrogate against the exact host.
Usage: host_b3_judge.py <out_dir> [--run runs/colony-host-b3s-k16-f1-recomb] [--m 8]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])  # the repository
sys.path.insert(0, os.path.join(root, "lib", "python"))
from colony_world.host_link import Conduits  # noqa: E402
from colony_world.tools.b1_stats import sign_test  # noqa: E402
from colony_world.tools.host_b1 import Writer, directions, row_space_bases  # noqa: E402
from colony_world.tools.host_b2a_surrogate import NICHE, OUTSIDE, margin_ids  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.tasks import stream, verdict  # noqa: E402

FILES = {"contingent": "contingent", "contingent niche-only": "contingent_niche", "shuffled (yoked)": "shuffled_shuffled",
         "equalized (yoked)": "equalized", "no pay": "no"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--run", default=os.path.join(root, "runs", "colony-host-b3s-k16-f1-recomb"))
    ap.add_argument("--conditions", default="contingent,contingent niche-only,shuffled (yoked),no pay")
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    run = Path(a.run)
    ra = json.load(open(run / "b3.json"))["args"]
    b1 = json.load(open(os.path.join(ra["b1"], "b1.json")))["args"]
    beta = json.load(open(os.path.join(b1["p0"], "p0.json")))["args"]["beta"]
    dev = torch.device("cuda")
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    H = model.config.intermediate_size
    lo, hi = (int(x) for x in b1["layers"].split(":"))
    layers = list(range(lo, hi))
    L, k = len(layers), ra["k"]
    tables = stream("confirmation", NICHE, 2 * b1["reserved_scenes"], start=b1["reserved_start"])
    outside = [t for f in OUTSIDE for t in stream("confirmation", [f], ra["reserved_outside_each"],
                                                  start=ra["reserved_outside_start"])]
    reserved = tables + outside
    fam = ["tables"] * len(tables) + [t["family"] for t in outside]
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev), max_len=cache_length(tok, reserved, a.max_new + 2),
                 capture=False)
    plain.close()
    P = len(plain.prefix())
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    B = row_space_bases(model, layers, 64, b1["seed"], dev)[..., :k]
    cache = torch.load(ra["cache"], weights_only=False)["data"]
    sur_A = torch.cat([cache["reserved tables"]["A"], cache["reserved outside"]["A"]]).to(dev)[..., :k]
    sur_m0 = torch.cat([cache["reserved tables"]["m0"], cache["reserved outside"]["m0"]]).to(dev)
    conds = a.conditions.split(",")
    rows, cs, fs = [], [], []
    for cname in conds:
        for seed in range(ra["seeds"]):
            pop = torch.load(run / f"population_s{seed}_{FILES[cname]}.pt", weights_only=True)
            if len(pop["E"]) == 0:
                log(f"  {cname} seed {seed}: extinct")
                continue
            idx = torch.multinomial(pop["E"].clamp_min(1e-6), a.m, replacement=True,
                                    generator=torch.Generator().manual_seed(7000 + seed))
            for j, i in enumerate(idx.tolist()):
                rows.append((cname, seed, j))
                cs.append(pop["c"][i])
                fs.append(pop["f"][i])
    C = torch.stack(cs).to(dev)
    Fr = torch.stack(fs).to(dev)
    D = torch.cat([torch.zeros(1, L, H, device=dev), directions(B, C)])
    F = torch.cat([torch.zeros(1, device=dev), Fr])
    R = D.shape[0]
    log(f"{len(rows)} rows ({len(conds)} conditions x seeds x m {a.m}) + the host alone, {len(reserved)} reserved "
        f"questions; {time.time() - t_start:.0f}s")
    writer = Writer(model, layers, beta)
    forced = torch.zeros(len(reserved), R)
    free = torch.zeros(len(reserved), R, dtype=torch.bool)
    sur = (sur_m0[:, None] + Fr[None] * torch.einsum("qlk,rlk->qr", sur_A, torch.nn.functional.normalize(C, dim=2))).cpu()
    with torch.no_grad():
        for qi, t in enumerate(reserved):
            ids, right, wrong = margin_ids(plain, t)
            start = P if 0 < P < len(ids) and ids[:P] == plain.prefix() else 0
            writer.arm(D, F, start)
            try:
                hid = model.model(input_ids=torch.tensor([ids] * R, device=dev)).last_hidden_state[:, -1]
            finally:
                writer.disarm()
            lg = model.lm_head(hid).float()
            if wrong is None:
                rt = lg[:, right].clone()
                lg[:, right] = -float("inf")
                forced[qi] = (rt - lg.max(1).values).cpu()
            else:
                forced[qi] = (lg[:, right] - lg[:, wrong]).cpu()
            pids = plain.encode(t["prompt"])
            seqs = torch.tensor([pids] * R, device=dev)
            done = torch.zeros(R, dtype=torch.bool, device=dev)
            new = []
            for _ in range(a.max_new):
                writer.arm(D, F, start)
                try:
                    h_ = model.model(input_ids=seqs).last_hidden_state[:, -1]
                finally:
                    writer.disarm()
                nxt = model.lm_head(h_).argmax(-1)
                nxt = torch.where(done, torch.full_like(nxt, tok.eos_token_id), nxt)
                new.append(nxt)
                done |= torch.tensor([int(v) in eos for v in nxt.tolist()], device=dev)
                seqs = torch.cat([seqs, nxt[:, None]], 1)
                if bool(done.all()):
                    break
            toks_all = torch.stack(new, 1).tolist()
            for i in range(R):
                toks = []
                for v in toks_all[i]:
                    if v in eos:
                        break
                    toks.append(v)
                free[qi, i] = verdict(tok.decode(toks), t["answer"])
            if qi % 100 == 99:
                log(f"  {qi + 1} questions; {time.time() - t_start:.0f}s")
    writer.close()
    m0 = forced[:, 0]
    v0 = free[:, 0]
    s0 = sur_m0.cpu()
    net_forced = ((forced[:, 1:] > 0) & (m0[:, None] <= 0)).float() - ((forced[:, 1:] <= 0) & (m0[:, None] > 0)).float()
    net_free = (free[:, 1:] & ~v0[:, None]).float() - (~free[:, 1:] & v0[:, None]).float()
    net_sur = ((sur > 0) & (s0[:, None] <= 0)).float() - ((sur <= 0) & (s0[:, None] > 0)).float()
    parts = {"tables": [i for i, f in enumerate(fam) if f == "tables"],
             "outside": [i for i, f in enumerate(fam) if f != "tables"]}
    for f in OUTSIDE:
        parts[f] = [i for i, x in enumerate(fam) if x == f]

    def per_condition(net, cname, part):
        cols = [j for j, r in enumerate(rows) if r[0] == cname]
        x = net[parts[part]][:, cols].sum(0)  # each individual's net on that part
        mean = float(x.mean())
        se = float(x.std() / math.sqrt(len(x))) if len(x) > 1 else float("nan")
        return mean, se, cols

    summary = {}
    log(f"== B3a-s ({a.run}) served to the exact host: each sampled individual's net help (rescued - damaged), mean +- se "
        f"over {a.m} individuals x seeds, per part; forced | free | surrogate")
    for cname in conds:
        summary[cname] = {}
        for part in parts:
            ent = {}
            for name, net in (("forced", net_forced), ("free", net_free), ("surrogate", net_sur)):
                mean, se, _ = per_condition(net, cname, part)
                ent[name] = dict(mean=mean, se=se)
            summary[cname][part] = ent
        log(f"  {cname}: " + "; ".join(
            f"{part} {summary[cname][part]['forced']['mean']:+.1f}±{summary[cname][part]['forced']['se']:.1f} | "
            f"{summary[cname][part]['free']['mean']:+.1f}±{summary[cname][part]['free']['se']:.1f} | "
            f"{summary[cname][part]['surrogate']['mean']:+.1f}" for part in ("tables", "outside")))
        log("     outside per family (free): " + ", ".join(
            f"{f} {summary[cname][f]['free']['mean']:+.1f}" for f in OUTSIDE))
    # paired per question against the shuffled control: the mean over a condition's rows per question
    if "shuffled (yoked)" in conds:
        sh = [j for j, r in enumerate(rows) if r[0] == "shuffled (yoked)"]
        for cname in conds:
            if cname == "shuffled (yoked)":
                continue
            cols = [j for j, r in enumerate(rows) if r[0] == cname]
            for part in ("tables", "outside"):
                for name, net in (("forced", net_forced), ("free", net_free)):
                    d = net[parts[part]][:, cols].mean(1) - net[parts[part]][:, sh].mean(1)
                    up, down = int((d > 0).sum()), int((d < 0).sum())
                    summary[cname].setdefault("paired vs shuffled", {})[f"{part} {name}"] = dict(
                        mean=float(d.sum()), better=up, worse=down, p=sign_test(up, down)[1])
            pv = summary[cname]["paired vs shuffled"]
            log(f"  {cname} vs shuffled, per question (better / worse, p): " + "; ".join(
                f"{key} {v['better']}/{v['worse']} (p {v['p']:.1e})" for key, v in pv.items()))
    # one individual per question (row j mod m of each condition and seed)
    for cname in conds:
        out_ = {}
        for part in ("tables", "outside"):
            res = dam = fres = fdam = 0
            for seed in range(ra["seeds"]):
                cols = [j for j, r in enumerate(rows) if r[0] == cname and r[1] == seed]
                if not cols:
                    continue
                for q in parts[part]:
                    j = cols[q % len(cols)]
                    res += int(net_forced[q, j] > 0)
                    dam += int(net_forced[q, j] < 0)
                    fres += int(net_free[q, j] > 0)
                    fdam += int(net_free[q, j] < 0)
            out_[part] = dict(forced=[res, dam], free=[fres, fdam])
        summary[cname]["one per question (summed over seeds)"] = out_
        log(f"  {cname}, one individual per question, summed over seeds: tables forced {out_['tables']['forced']}, free "
            f"{out_['tables']['free']}; outside forced {out_['outside']['forced']}, free {out_['outside']['free']}")
    json.dump(dict(args=vars(a), rows=rows, summary=summary), open(out / "b3_judge.json", "w"), indent=1)
    torch.save(dict(forced=forced, free=free, surrogate=sur, rows=rows, families=fam), out / "verdicts.pt")
    log(f"written {out / 'b3_judge.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
