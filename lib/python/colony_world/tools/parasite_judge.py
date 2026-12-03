"""The exact judge of a PS1 run (SPEC-PARASITOS-RECIPROCIDAD §7.5, step 3): the final writes of its worlds in exact Qwen.

Every world's final write (writes.pt: per layer a vector over the down_proj input, norm <= 1) is a row of one batch,
written as in B (tools/host_b1.Writer: f * beta * ||h|| * w_l on every token), over the reserved questions of B3 (the
paired tables of B1's reserve and the competent families). Per row: the exact forced margin (against the competitor, or
the best wrong token) and the free-generation verdict with the key-value cache, against the host alone (row 0). Per
arm, the mean over its worlds of rescued / damaged on the tables, by where the table asked stands (first / second), and
outside, forced and free, with the sign test on the arm's pooled counts; and the surrogate's prediction for the same
writes.
The statistics are over worlds (§15.1, 5): per arm and part, each world's net (rescued - damaged) with the mean +- se
over its worlds, how many are positive, a t test and a sign test over worlds; per competent family outside; and paired
per question against the controls (the arm's mean over its worlds minus the control's, a sign test over questions).
The pooled sign test of the earlier version treated correlated worlds as independent and is no longer reported.
One prefill per question by default (exact_one_shared, checked against the two-prefill path by
parasite_psx_check.py); --two-prefills for the reference path.
A run whose parasites perceive the question (COMPOSICION §8) saves each individual's write on its neuron per reserved
question (writes.pt "qwrites"); then each question gets its own writes, and the surrogate too.
A stacked run (COMPOSICION §13: writes.pt "host_of", world w on Qwen + A_j, A frozen from its run) adds a row per A_j
alone; each stacked world is written A_j + B, and is reported against Qwen alone and, as "<arm> (vs host')", against
A_j alone; "A alone" against Qwen alone.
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
from colony_world.tools.parasite_free_margin import population_writes, z_percept  # noqa: E402
from colony_world.tools.parasite_p0 import pools  # noqa: E402
from colony_world.tools.parasite_ps1 import graph, z_pca  # noqa: E402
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


def world_stats(net):
    """net (Q, n): each question's net verdict (-1, 0, +1) for each of an arm's n worlds. Per world its sum, and over
    worlds the mean, standard error, positives / negatives, a two-sided t test and a sign test (§15.1, 5)."""
    import math
    from scipy import stats
    x = net.float().sum(0)
    n = len(x)
    mean = float(x.mean())
    se = float(x.std() / math.sqrt(n)) if n > 1 else float("nan")
    pos, neg = int((x > 0).sum()), int((x < 0).sum())
    p_t = float(stats.ttest_1samp(x.numpy(), 0.).pvalue) if n > 1 and float(x.std()) > 0 else float("nan")
    return dict(per_world=[int(v) for v in x.tolist()], mean=mean, se=se, positive=pos, negative=neg, p_t=p_t,
                p_sign_worlds=sign_test(pos, neg)[1])


def paired_questions(net_a, net_b):
    """Per question, the mean over arm a's worlds minus arm b's: better / worse questions and a sign test over them."""
    d = net_a.float().mean(1) - net_b.float().mean(1)
    up, down = int((d > 0).sum()), int((d < 0).sum())
    return dict(diff=float(d.sum()), better=up, worse=down, p=sign_test(up, down)[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--run", default=os.path.join(root, "runs", "parasite-ps1"))
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--cache", default=os.path.join(root, "runs", "parasite-ps-G.pt"))
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--percept", default=os.path.join(root, "runs", "parasite-embed-diag", "embeddings.pt"))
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
    host_of = W.get("host_of") or [None] * Wn
    hosts_j = sorted({j for j in host_of if j is not None})
    off = 1 + len(hosts_j)  # row 0 Qwen alone, rows 1..off-1 A_j alone, then the worlds
    R = off + Wn
    DA = None
    f_host = float(W["f"])
    if hosts_j:  # A frozen (single or semicolon-separated stack): its write per reserved question, world by world
        meta = W["host_meta"][hosts_j[0]]
        run_list = [x.strip() for x in meta["base_run"].split(";") if x.strip()]
        arm_list = [x.strip() for x in meta["base_arm"].split(";") if x.strip()]
        assert len(run_list) == len(arm_list)
        emb = torch.load(a.percept, weights_only=False)
        _, mu, sd = z_percept(emb, "life", len(P["life tables"]) + len(P["life outside"]))
        Xr, _, _ = z_percept(emb, "reserved", len(reserved), mu, sd)
        Zr = z_pca(emb, "reserved", len(layers), len(reserved)) if "bases" in emb else None
        nbr, cw = graph(lo, len(layers), H, dev)
        specs_a = [(torch.load(Path(rp) / "state.pt", weights_only=False),
                    json.load(open(Path(rp) / "ps1.json"))["args"], ra_)
                   for rp, ra_ in zip(run_list, arm_list)]
        f_host = float(specs_a[0][1]["f"])
        assert all(float(ra_a["f"]) == f_host for _, ra_a, _ in specs_a)
        da_rows = []
        for j in hosts_j:
            acc = None
            for st_a, ra_a, arm_a in specs_a:
                w_a = population_writes(st_a, arm_a, j, Xr, ra_a, nbr, cw, len(layers), H, dev, Z=Zr)
                acc = w_a if acc is None else (acc + w_a)
            da_rows.append(acc.half())
        DA = torch.stack(da_rows)  # (nJ, Q, L, H)
        del specs_a, emb
    jpos = torch.tensor([hosts_j.index(j) if j is not None else -1 for j in host_of], device=dev)
    stacked = (jpos >= 0).nonzero().squeeze(1)
    D = torch.zeros(R, len(layers), H, device=dev)
    D[off:] = w
    f_of = W["f_of"].float().to(dev) if "f_of" in W else torch.full((Wn,), float(W["f"]), device=dev)
    F = torch.full((R,), float(W["f"]), device=dev)
    F[0] = 0.
    if hosts_j:
        F[1:off] = f_host
    F[off:] = f_of
    if hosts_j and len(stacked):
        assert torch.allclose(f_of[stacked], torch.full_like(f_of[stacked], f_host)), \
            "stacked worlds must share f with their frozen host A"
    writer = Writer(model, layers, beta)
    forced = torch.zeros(len(reserved), R)
    free = torch.zeros(len(reserved), R, dtype=torch.bool)
    log(f"{Wn} worlds ({len(W['arms'])} arms) + the host alone, {len(reserved)} reserved questions; "
        f"{time.time() - t_start:.0f}s")
    data = torch.load(a.cache, weights_only=False)
    G = torch.cat([data["reserved tables"]["G"], data["reserved outside"]["G"]]).float()
    qw = W.get("qwrites")
    if qw is not None:  # per question, every world's write rebuilt from its individuals' writes on their neurons
        q_node, q_wid, q_A = qw["node"].to(dev), qw["wid"].to(dev), qw["A"].to(dev)
        assert q_A.shape[1] == len(reserved)
        LH = len(layers) * H
        sur_q = torch.zeros(len(reserved), Wn)
    with torch.no_grad():
        for qi, t in enumerate(reserved):
            if qw is not None:
                wq = torch.zeros(Wn * LH, device=dev).index_add_(0, q_wid * LH + q_node, q_A[:, qi].float())
                D[off:] = wq.view(Wn, len(layers), H)
                sur_q[qi] = (f_of * (wq.view(Wn, LH) @ G[qi].reshape(-1).to(dev))).cpu()
            if DA is not None:
                D[1:off] = DA[:, qi].float()
                if qw is None:
                    D[off:] = w
                D[off + stacked] += DA[jpos[stacked], qi].float()
            fn = exact_one if a.two_prefills else exact_one_shared
            forced[qi], free[qi] = fn(model, tok, plain, writer, Pf, eos, t, D, F, a.max_new)
            if qi % 100 == 99:
                log(f"  {qi + 1} questions; {time.time() - t_start:.0f}s")
    writer.close()
    m0s = torch.cat([data["reserved tables"]["m0"], data["reserved outside"]["m0"]])
    sur = m0s[:, None] + (sur_q if qw is not None else f_of.cpu()[None] * torch.einsum("wlh,qlh->qw", w.cpu(), G))
    def nets(cols, refs):
        """Each column's forced and free net per question against its reference column."""
        fc, vc, m0, v0 = forced[:, cols], free[:, cols], forced[:, refs], free[:, refs]
        return (((fc > 0) & (m0 <= 0)).float() - ((fc <= 0) & (m0 > 0)).float(),
                (vc & ~v0).float() - (~vc & v0).float())
    nf, nv = nets(list(range(off, R)), [0] * Wn)
    ns = ((sur > 0) & (m0s[:, None] <= 0)).float() - ((sur <= 0) & (m0s[:, None] > 0)).float()
    ao = W["arm_of"].clone()
    arm_names = list(W["arms"])
    if hosts_j:  # the stacked worlds against their host (A_j alone), and A alone against Qwen alone
        st_cols = stacked.cpu().tolist()
        hf, hv = nets([off + c for c in st_cols], [1 + int(jpos[c]) for c in st_cols])
        af, av_ = nets(list(range(1, off)), [0] * len(hosts_j))
        nf, nv = torch.cat([nf, hf, af], 1), torch.cat([nv, hv, av_], 1)
        ns = torch.cat([ns, torch.zeros(len(reserved), len(st_cols) + len(hosts_j))], 1)
        k0 = len(arm_names)
        extra = []
        for c in st_cols:
            nm = W["arms"][int(W["arm_of"][c])] + " (vs host')"
            if nm not in arm_names:
                arm_names.append(nm)
            extra.append(arm_names.index(nm))
        arm_names.append("A alone")
        extra += [len(arm_names) - 1] * len(hosts_j)
        ao = torch.cat([ao, torch.tensor(extra, dtype=ao.dtype)])
        assert k0 < len(arm_names)
    parts = {"tables, asked first": [i for i in range(nt) if first[i]],
             "tables, asked second": [i for i in range(nt) if not first[i]],
             "outside": list(range(nt, len(reserved)))}
    fams = [t["family"] for t in reserved]
    outside_fams = sorted({fams[i] for i in parts["outside"]})
    summary = {}
    log("== the exact judge, over worlds: per arm and part, the mean net (rescued - damaged) per world +- se, worlds "
        "positive / negative, t test p (forced | free | surrogate); rescued / damaged means")
    cols_of = {arm: (ao == k).nonzero().squeeze(1) for k, arm in enumerate(arm_names)}
    for arm, cols in cols_of.items():
        summary[arm] = {}
        for part, q in parts.items():
            ent = {}
            for name, net in (("forced", nf), ("free", nv), ("surrogate", ns)):
                x = net[q][:, cols]
                ent[name] = world_stats(x)
                ent[name]["rescued_damaged"] = [float((x > 0).sum(0).float().mean()), float((x < 0).sum(0).float().mean())]
            summary[arm][part] = ent
            f_, v_ = ent["forced"], ent["free"]
            log(f"  {arm}, {part}: forced {f_['mean']:+.1f}±{f_['se']:.1f} | free {v_['mean']:+.1f}±{v_['se']:.1f} "
                f"({v_['positive']}+/{v_['negative']}- worlds, p_t {v_['p_t']:.2g}) | surrogate "
                f"{ent['surrogate']['mean']:+.1f}; free rescued/damaged {v_['rescued_damaged'][0]:.1f}/"
                f"{v_['rescued_damaged'][1]:.1f}; per world {v_['per_world']}")
        fam_ent = {}
        for fam in outside_fams:
            q = [i for i in parts["outside"] if fams[i] == fam]
            fam_ent[fam] = world_stats(nv[q][:, cols])
        summary[arm]["outside per family (free)"] = fam_ent
        log("     outside per family (free): " + ", ".join(f"{f} {e['mean']:+.1f}±{e['se']:.1f}" for f, e in fam_ent.items()))
    controls = [c for c in cols_of if c.startswith("shuffled") or c == "no pay"]
    for arm, cols in cols_of.items():
        for c in controls:
            if c == arm:
                continue
            ent = {}
            for part, q in parts.items():
                ent[part] = paired_questions(nv[q][:, cols], nv[q][:, cols_of[c]])
            summary[arm][f"paired per question vs {c} (free)"] = ent
            log(f"  {arm} vs {c}, per question (better/worse, p): " + "; ".join(
                f"{part} {e['better']}/{e['worse']} (p {e['p']:.1e})" for part, e in ent.items()))
    json.dump(dict(args=vars(a), summary=summary), open(out / "parasite_judge.json", "w"), indent=1)
    torch.save(dict(forced=forced, free=free, rows_before_worlds=off, hosts_j=hosts_j), out / "verdicts.pt")
    log(f"written {out / 'parasite_judge.json'}; {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
