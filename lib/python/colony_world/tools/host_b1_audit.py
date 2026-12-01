"""The audit of B1 (SPEC-COLONIA-HUESPED §30.8): correction or a calibration of position, and what it costs elsewhere.

B1's genomes (theta.pt of each seed's run, the window of every token) are judged again, exactly, keeping every
question's margin and free-generation verdict (B1's own JSON kept only the counts):
1. On B1's reserved questions, split 2 x 2: the table asked (current / archived) x where it stands in the prompt (first /
   second), and by family (archivedp4 / archivedp8). Per cell: the host alone's accuracy and mean margin; per genome
   and scale, the mean shift, rescues and damages. A genome pushing one position up and the other down calibrates a
   bias of position; one rescuing errors in both positions reads better.
2. On the other families of parasite_world.tasks (new questions of the confirmation partition): rescues and damages
   against the host alone - forced choice and free generation. The forced margin is against the competitor where the
   family has one (the other table, the other number), else against the best wrong token at the answer's first token
   (§30.11: m > 0 iff greedy gets that token right). A write that is always on may cost elsewhere.
Usage: host_b1_audit.py <out_dir> [--runs runs/colony-host-b1,runs/colony-host-b1-s47,runs/colony-host-b1-s48]
       [--scales 0.1,0.3,1.0] [--others linear,archived4,archived8,archivedq4,archivedq8] [--per-family 100]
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
from colony_world.tools.b1_stats import sign_test  # noqa: E402
from colony_world.tools.host_b1 import Writer, directions, row_space_bases  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.tasks import stream, verdict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--runs", default=",".join(os.path.join(root, "runs", r) for r in
                                               ("colony-host-b1", "colony-host-b1-s47", "colony-host-b1-s48")))
    ap.add_argument("--window", default="all")
    ap.add_argument("--scales", default="0.1,0.3,1.0")
    ap.add_argument("--others", default="linear,archived4,archived8,archivedq4,archivedq8")
    ap.add_argument("--per-family", type=int, default=100)
    ap.add_argument("--others-start", type=int, default=2000)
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
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    H = model.config.intermediate_size
    runs = [Path(r) for r in a.runs.split(",")]
    args = [json.load(open(r / "b1.json"))["args"] for r in runs]
    b0 = args[0]
    if any((x["layers"], x["k"], x["families"], x["reserved_start"], x["reserved_scenes"]) !=
           (b0["layers"], b0["k"], b0["families"], b0["reserved_start"], b0["reserved_scenes"]) for x in args):
        raise SystemExit("the runs differ in more than their seed")
    lo, hi = (int(x) for x in b0["layers"].split(":"))
    layers = list(range(lo, hi))
    beta = json.load(open(os.path.join(b0["p0"], "p0.json")))["args"]["beta"]
    scales = [float(x) for x in a.scales.split(",")]
    reserved = stream("confirmation", b0["families"].split(","), 2 * b0["reserved_scenes"], start=b0["reserved_start"])
    others = {f: stream("confirmation", [f], a.per_family, start=a.others_start) for f in a.others.split(",")}
    every = reserved + [t for ts in others.values() for t in ts]
    max_len = cache_length(tok, every, b0["max_new"] + 2)
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev), max_len=max_len, capture=False)
    plain.close()
    P = len(plain.prefix())
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    # the rows: the host alone, then every seed's searched genome at every scale
    names, dirs, F = ["host alone"], [torch.zeros(len(layers), H, device=dev)], [0.]
    for r, x in zip(runs, args):
        B = row_space_bases(model, layers, x["k"], x["seed"], dev)
        th = torch.load(r / "theta.pt", weights_only=True)[a.window].to(dev)
        d = directions(B, th[None])[0]
        for f in scales:
            names.append(f"seed {x['seed']}, {f:g}")
            dirs.append(d)
            F.append(f)
    D = torch.stack(dirs)
    F = torch.tensor(F, device=dev)
    writer = Writer(model, layers, beta)
    log(f"{len(names) - 1} genome rows ({len(runs)} seeds x {len(scales)} scales); {len(reserved)} reserved and "
        f"{sum(len(v) for v in others.values())} other questions; {time.time() - t_start:.0f}s")

    @torch.no_grad()
    def judge(task):
        ids = plain.encode(task["prompt"])
        start = P if 0 < P < len(ids) and ids[:P] == plain.prefix() else 0
        R = D.shape[0]
        forced = None
        con = plain.contrast(task)
        if con is not None:
            cur, arch, kc = con
            writer.arm(D, F, start)
            try:
                hid = model.model(input_ids=torch.tensor([ids + cur[:kc]] * R, device=dev)).last_hidden_state[:, -1]
            finally:
                writer.disarm()
            lg = model.lm_head(hid).float()
            forced = (lg[:, cur[kc]] - lg[:, arch[kc]]).tolist()
        else:  # no competitor: the answer's first token against the best wrong one
            first = tok.encode(task["answer"], add_special_tokens=False)[0]
            writer.arm(D, F, start)
            try:
                hid = model.model(input_ids=torch.tensor([ids] * R, device=dev)).last_hidden_state[:, -1]
            finally:
                writer.disarm()
            lg = model.lm_head(hid).float()
            right = lg[:, first].clone()
            lg[:, first] = -float("inf")
            forced = (right - lg.max(1).values).tolist()
        seqs = torch.tensor([ids] * R, device=dev)
        done = torch.zeros(R, dtype=torch.bool, device=dev)
        new = []
        for _ in range(b0["max_new"]):
            writer.arm(D, F, start)
            try:
                hid = model.model(input_ids=seqs).last_hidden_state[:, -1]
            finally:
                writer.disarm()
            nxt = model.lm_head(hid).argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, tok.eos_token_id), nxt)
            new.append(nxt)
            done |= torch.tensor([int(v) in eos for v in nxt.tolist()], device=dev)
            seqs = torch.cat([seqs, nxt[:, None]], 1)
            if bool(done.all()):
                break
        free = []
        for r in range(R):
            toks = []
            for v in torch.stack(new, 1)[r].tolist():
                if v in eos:
                    break
                toks.append(v)
            free.append(verdict(tok.decode(toks), task["answer"]))
        return forced, free

    rows = []
    for task in every:
        forced, free = judge(task)
        first = task["prompt"].startswith("Current table")
        pos = None
        if task.get("asks"):
            pos = "first" if (task["asks"] == "current") == first else "second"
        rows.append(dict(task=task["id"], family=task["family"], asks=task.get("asks"), position=pos,
                         forced=forced, free=free))
    writer.close()
    log(f"judged; {time.time() - t_start:.0f}s")

    def cell(sel, i):
        fr = [r for r in sel if r["forced"] is not None]
        res = sum(r["forced"][i] > 0 >= r["forced"][0] for r in fr)
        dam = sum(r["forced"][0] > 0 >= r["forced"][i] for r in fr)
        fres = sum(r["free"][i] and not r["free"][0] for r in sel)
        fdam = sum(r["free"][0] and not r["free"][i] for r in sel)
        shift = sum(r["forced"][i] - r["forced"][0] for r in fr) / max(len(fr), 1)
        return dict(rescued=res, damaged=dam, free_rescued=fres, free_damaged=fdam, shift=shift)

    summary = {}
    res_rows = [r for r in rows if r["family"] in b0["families"].split(",")]
    groups = {}
    for q in ("current", "archived"):
        for pos in ("first", "second"):
            groups[f"asks {q}, the table asked {pos}"] = [r for r in res_rows if r["asks"] == q and r["position"] == pos]
    for pos in ("first", "second"):
        groups[f"the table asked {pos} (both asks)"] = [r for r in res_rows if r["position"] == pos]
    for fam in b0["families"].split(","):
        groups[f"family {fam}"] = [r for r in res_rows if r["family"] == fam]
    log("== 1. B1's reserved questions: per cell, the host alone (n, accuracy, mean margin), then per genome rescued / "
        "damaged (free) and the mean shift")
    for gname, sel in groups.items():
        acc = sum(r["forced"][0] > 0 for r in sel) / max(len(sel), 1)
        m0 = sum(r["forced"][0] for r in sel) / max(len(sel), 1)
        summary[gname] = dict(n=len(sel), host_accuracy=acc, host_margin=m0,
                              genomes={names[i]: cell(sel, i) for i in range(1, len(names))})
        log(f"  {gname}: n {len(sel)}, host accuracy {acc:.0%}, mean margin {m0:+.2f}")
        for f in scales:
            parts = []
            for i in range(1, len(names)):
                if names[i].endswith(f", {f:g}"):
                    c = summary[gname]["genomes"][names[i]]
                    parts.append(f"{names[i].split(',')[0]} {c['rescued']}/{c['damaged']} ({c['free_rescued']}/"
                                 f"{c['free_damaged']}) {c['shift']:+.2f}")
            log(f"     at {f:g}: " + "; ".join(parts))
    log("== 2. the other families: per genome rescued / damaged, forced (where there is a competitor) and free, with the "
        "sign test's one-sided p on the free verdicts")
    for fam in others:
        sel = [r for r in rows if r["family"] == fam]
        accf = sum(r["free"][0] for r in sel) / len(sel)
        summary[f"other {fam}"] = dict(n=len(sel), host_free_accuracy=accf,
                                       genomes={names[i]: cell(sel, i) for i in range(1, len(names))})
        log(f"  {fam}: n {len(sel)}, host free accuracy {accf:.0%}")
        for f in scales:
            parts = []
            for i in range(1, len(names)):
                if names[i].endswith(f", {f:g}"):
                    c = summary[f"other {fam}"]["genomes"][names[i]]
                    pf = sign_test(c["free_rescued"], c["free_damaged"])
                    forced = f"{c['rescued']}/{c['damaged']} " if sel[0]["forced"] is not None else ""
                    parts.append(f"{names[i].split(',')[0]} {forced}(free {c['free_rescued']}/{c['free_damaged']}, "
                                 f"p two-sided {pf[1]:.2g})")
            log(f"     at {f:g}: " + "; ".join(parts))
    json.dump(dict(args=vars(a), names=names, summary=summary, rows=rows), open(out / "audit.json", "w"), indent=1)
    log(f"written {out / 'audit.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
