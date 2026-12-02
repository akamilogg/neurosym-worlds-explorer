"""The exact judge of a PS1 run (SPEC-PARASITOS-RECIPROCIDAD §7.5, step 3): the final writes of its worlds in exact Qwen.

Every world's final write (writes.pt: per layer a vector over the down_proj input, norm <= 1) is a row of one batch,
written as in B (tools/host_b1.Writer: f * beta * ||h|| * w_l on every token), over the reserved questions of B3 (the
paired tables of B1's reserve and the competent families). Per row: the exact forced margin (against the competitor, or
the best wrong token) and the free-generation verdict with the key-value cache, against the host alone (row 0). Per
arm, the mean over its worlds of rescued / damaged on the tables, by where the table asked stands (first / second), and
outside, forced and free, with the sign test on the arm's pooled counts; and the surrogate's prediction for the same
writes.
One prefill per question by default (exact_one_shared, checked against the two-prefill path by
parasite_psx_check.py); --two-prefills for the reference path.
Usage: parasite_judge.py <out_dir> [--run runs/parasite-ps1] [--max-new 8] [--two-prefills]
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
from colony_world.tools.host_b1 import Writer, generate  # noqa: E402
from colony_world.tools.host_b2a_surrogate import margin_ids  # noqa: E402
from colony_world.tools.parasite_p0 import pools  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402
from parasite_world.tasks import verdict  # noqa: E402


@torch.no_grad()
def exact_one(model, tok, plain, writer, Pf, eos, t, D, F, max_new):
    """One question in exact Qwen for every row of D (row 0 the host alone, F[0] = 0): the forced margin (against the
    competitor, or the best wrong token) and the free-generation verdict with the key-value cache. (R,), (R,) bool."""
    dev = D.device
    R = D.shape[0]
    ids, right, wrong = margin_ids(plain, t)
    start = Pf if 0 < Pf < len(ids) and ids[:Pf] == plain.prefix() else 0
    writer.arm(D, F, start)
    try:
        hid = model.model(input_ids=torch.tensor([ids] * R, device=dev)).last_hidden_state[:, -1]
    finally:
        writer.disarm()
    lg = model.lm_head(hid).float()
    if wrong is None:
        rt = lg[:, right].clone()
        lg[:, right] = -float("inf")
        forced = (rt - lg.max(1).values).cpu()
    else:
        forced = (lg[:, right] - lg[:, wrong]).cpu()
    toks = generate(model, writer, plain.encode(t["prompt"]), D, F, start, max_new, eos)
    free = torch.tensor([bool(verdict(tok.decode(toks[i]), t["answer"])) for i in range(R)])
    return forced, free


@torch.no_grad()
def exact_one_shared(model, tok, plain, writer, Pf, eos, t, D, F, max_new, tokens=False):
    """exact_one with one prefill instead of two: the prompt's prefill gives the first generated token and, for a
    question without contrast, the forced margin; with a contrast (the table's own words before the differing token),
    the cache is cropped back to the prompt after the generation and fed those words, written whole (every position is
    past `start`). The same quantities up to float rounding (checked by tools/parasite_psx_check.py). With tokens,
    also each row's generated tokens, uncut (R, steps), for the divergence (SPEC-PARASITOS-RECIPROCIDAD §13)."""
    dev = D.device
    R = D.shape[0]
    ids, right, wrong = margin_ids(plain, t)
    pid = plain.encode(t["prompt"])
    assert ids[:len(pid)] == pid
    start = Pf if 0 < Pf < len(ids) and ids[:Pf] == plain.prefix() else 0
    ends = torch.tensor(sorted(eos), device=dev)
    writer.arm(D, F, start)
    try:
        o = model.model(input_ids=torch.tensor([pid] * R, device=dev), use_cache=True)
        past = o.past_key_values
        lg = model.lm_head(o.last_hidden_state[:, -1]).float()
        nxt = lg.argmax(-1)
        done = torch.zeros(R, dtype=torch.bool, device=dev)
        new = []
        for step in range(max_new):
            new.append(nxt)
            done |= torch.isin(nxt, ends)
            if bool(done.all()) or step == max_new - 1:
                break
            o = model.model(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
            past = o.past_key_values
            nxt = model.lm_head(o.last_hidden_state[:, -1]).argmax(-1)
        if len(ids) > len(pid):
            if hasattr(past, "crop"):
                past.crop(len(pid))
            else:  # the legacy cache: per layer (key, value), each (R, heads, T, d)
                past = tuple((k[:, :, :len(pid)], v[:, :, :len(pid)]) for k, v in past)
            writer.arm(D, F, 0)
            o = model.model(input_ids=torch.tensor([ids[len(pid):]] * R, device=dev), past_key_values=past,
                            use_cache=True)
            lg = model.lm_head(o.last_hidden_state[:, -1]).float()
    finally:
        writer.disarm()
    if wrong is None:
        rt = lg[:, right].clone()
        lg[:, right] = -float("inf")
        forced = (rt - lg.max(1).values).cpu()
    else:
        forced = (lg[:, right] - lg[:, wrong]).cpu()
    toks = torch.stack(new, 1).tolist()
    free = []
    for row in toks:
        cut = []
        for v in row:
            if v in eos:
                break
            cut.append(v)
        free.append(bool(verdict(tok.decode(cut), t["answer"])))
    if tokens:
        return forced, torch.tensor(free), toks
    return forced, torch.tensor(free)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--run", default=os.path.join(root, "runs", "parasite-ps1"))
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--cache", default=os.path.join(root, "runs", "parasite-ps-G.pt"))
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--two-prefills", action="store_true", help="the reference path (exact_one) instead of one prefill")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    b1 = json.load(open(os.path.join(a.b1, "b1.json")))["args"]
    beta = json.load(open(os.path.join(b1["p0"], "p0.json")))["args"]["beta"]
    W = torch.load(Path(a.run) / "writes.pt", weights_only=False)
    dev = torch.device("cuda")
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    H = model.config.intermediate_size
    lo, hi = (int(x) for x in W["layers"].split(":"))
    layers = list(range(lo, hi))
    P = pools(b1)
    reserved = P["reserved tables"] + P["reserved outside"]
    nt = len(P["reserved tables"])
    first = [(t["prompt"].startswith("Current table") == (t["asks"] == "current")) if t.get("asks") else None
             for t in reserved]
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev),
                 max_len=cache_length(tok, reserved, a.max_new + 2), capture=False)
    plain.close()
    Pf = len(plain.prefix())
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    w = W["writes"].float().to(dev)  # (Wn, L, H)
    Wn = w.shape[0]
    D = torch.cat([torch.zeros(1, len(layers), H, device=dev), w])
    F = torch.full((Wn + 1,), float(W["f"]), device=dev)
    F[0] = 0.
    writer = Writer(model, layers, beta)
    forced = torch.zeros(len(reserved), Wn + 1)
    free = torch.zeros(len(reserved), Wn + 1, dtype=torch.bool)
    log(f"{Wn} worlds ({len(W['arms'])} arms) + the host alone, {len(reserved)} reserved questions; "
        f"{time.time() - t_start:.0f}s")
    with torch.no_grad():
        for qi, t in enumerate(reserved):
            fn = exact_one if a.two_prefills else exact_one_shared
            forced[qi], free[qi] = fn(model, tok, plain, writer, Pf, eos, t, D, F, a.max_new)
            if qi % 100 == 99:
                log(f"  {qi + 1} questions; {time.time() - t_start:.0f}s")
    writer.close()
    data = torch.load(a.cache, weights_only=False)
    G = torch.cat([data["reserved tables"]["G"], data["reserved outside"]["G"]]).float()
    m0s = torch.cat([data["reserved tables"]["m0"], data["reserved outside"]["m0"]])
    sur = m0s[:, None] + float(W["f"]) * torch.einsum("wlh,qlh->qw", w.cpu(), G)  # (Q, Wn)
    m0, v0 = forced[:, 0], free[:, 0]
    nf = ((forced[:, 1:] > 0) & (m0[:, None] <= 0)).float() - ((forced[:, 1:] <= 0) & (m0[:, None] > 0)).float()
    nv = (free[:, 1:] & ~v0[:, None]).float() - (~free[:, 1:] & v0[:, None]).float()
    ns = ((sur > 0) & (m0s[:, None] <= 0)).float() - ((sur <= 0) & (m0s[:, None] > 0)).float()
    parts = {"tables, asked first": [i for i in range(nt) if first[i]],
             "tables, asked second": [i for i in range(nt) if not first[i]],
             "outside": list(range(nt, len(reserved)))}
    ao = W["arm_of"]
    summary = {}
    log("== the exact judge: per arm, the mean over its worlds of rescued / damaged (forced | free | surrogate), and "
        "the sign test on the pooled free counts")
    for k, arm in enumerate(W["arms"]):
        cols = (ao == k).nonzero().squeeze(1)
        summary[arm] = {}
        line = []
        for part, q in parts.items():
            ent = {}
            for name, net in (("forced", nf), ("free", nv), ("surrogate", ns)):
                x = net[q][:, cols]
                ent[name] = [float((x > 0).sum(0).float().mean()), float((x < 0).sum(0).float().mean())]
            pooled = nv[q][:, cols]
            ent["p_free"] = sign_test(int((pooled > 0).sum()), int((pooled < 0).sum()))[1]
            summary[arm][part] = ent
            line.append(f"{part}: {ent['forced'][0]:.1f}/{ent['forced'][1]:.1f} | {ent['free'][0]:.1f}/"
                        f"{ent['free'][1]:.1f} | {ent['surrogate'][0]:.1f}/{ent['surrogate'][1]:.1f} "
                        f"(p {ent['p_free']:.1e})")
        log(f"  {arm}: " + "; ".join(line))
    json.dump(dict(args=vars(a), summary=summary), open(out / "parasite_judge.json", "w"), indent=1)
    torch.save(dict(forced=forced, free=free), out / "verdicts.pt")
    log(f"written {out / 'parasite_judge.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
