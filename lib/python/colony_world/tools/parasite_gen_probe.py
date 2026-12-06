"""SPEC-NOCHES-SUCESIVAS §15: what Qwen represents while it writes a `linear` answer, not only at the prompt's end.

For each question the right answer is forced (prompt + ref[:-1]); at every answer step the residual stream of each layer
(25: the embeddings and the 24 layers' outputs) and the MLP's own neurons (down_proj input) of each layer are kept.
Linear probes (ridge, closed form, lambda by a validation split of the training questions) are fitted on fresh
`linear` questions and evaluated on others:
  - per step role (first token, first digit, second digit, end): the right next token, against Qwen's own forced
    accuracy at that step, overall and on the steps Qwen gets wrong;
  - at the prompt's end: the operands (a, b, c, x, y: accuracy) and the partial results (a*x, b*y, a*x+b*y, f: R^2).
If a probe recovers the right token where Qwen's own output does not, the answer is represented but unsaid there, and a
write conditioned on that representation can bring it out. If not, the colony has to compute it itself.

  parasite_gen_probe.py <out> [--train 3000] [--test 800] [--layers all|own]
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))
from parasite_world.host import encode  # noqa: E402
from parasite_world.tasks import linear  # noqa: E402


def questions(n, seed, avoid):
    rng, out, seen = random.Random(seed), [], set(avoid)
    while len(out) < n:
        p, ans = linear(rng)
        if p in seen:
            continue
        seen.add(p)
        out.append((p, ans))
    return out


def operands(p):
    # "Given f(x,y) = {a}*x + ({b})*y + ({c}), what is f({x},{y})? ..."
    head, rest = p.split(" = ", 1)[1].split(", what is f(")
    a = int(head.split("*x")[0])
    b = int(head.split("+ (")[1].split(")*y")[0])
    c = int(head.split("+ (")[2].rstrip(")"))
    x, y = (int(v) for v in rest.split(")?")[0].split(","))
    return a, b, c, x, y


@torch.no_grad()
def capture(model, tok, qs, im_end, dev, log, tag):
    """Per question and answer step: residual (25, 896) and own neurons (24, H) at the step's position, the target
    token, Qwen's forced argmax, and the step's role."""
    L = model.config.num_hidden_layers
    cap = {}
    hooks = [model.model.layers[li].mlp.down_proj.register_forward_pre_hook(
        lambda m, inp, li=li: cap.__setitem__(li, inp[0][0])) for li in range(L)]
    R, N, tgt, pred, role, qi = [], [], [], [], [], []
    t0 = time.time()
    try:
        for i, (p, ans) in enumerate(qs):
            pid = encode(tok, p)
            ref = tok.encode(ans, add_special_tokens=False) + [im_end]
            ids = pid + ref[:-1]
            o = model.model(input_ids=torch.tensor([ids], device=dev), output_hidden_states=True)
            pos = torch.arange(len(pid) - 1, len(ids), device=dev)
            hsx = torch.stack(o.hidden_states)[:, 0, pos]  # (25, K, 896)
            lg = model.lm_head(o.last_hidden_state[0, pos])
            R.append(hsx.transpose(0, 1).half().cpu())
            N.append(torch.stack([cap[li][pos] for li in range(L)]).transpose(0, 1).half().cpu())
            pr = lg.argmax(-1).tolist()
            digits = 0
            is_neg = tok.decode([ref[0]]) == "-"
            for k, r in enumerate(ref):
                s = tok.decode([r])
                if r == im_end:
                    ro = "end"
                elif s == "-":
                    ro = "sign"
                elif digits == 0:
                    ro = "d1_neg" if is_neg else "d1_pos"
                    digits += 1
                else:
                    ro = f"d{digits + 1}"
                    digits += 1
                tgt.append(r)
                pred.append(pr[k])
                role.append(ro)
                qi.append(i)
            if (i + 1) % 500 == 0:
                log(f"  {tag}: {i + 1}/{len(qs)}; {time.time() - t0:.0f}s")
    finally:
        for h in hooks:
            h.remove()
    return dict(R=torch.cat(R), N=torch.cat(N), tgt=torch.tensor(tgt), pred=torch.tensor(pred), role=role,
                qi=torch.tensor(qi))


def ridge_fit(X, Y, lams, val_frac=0.2):
    """Closed-form ridge on standardized X (n, d) -> Y (n, c); lambda by a held-out part of the training rows.
    Returns (mu, sd, W, b)."""
    n = X.shape[0]
    mu, sd = X.mean(0), X.std(0) + 1e-4
    Z = (X - mu) / sd
    nv = max(1, int(n * val_frac))
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(X.device)
    va, tr = perm[:nv], perm[nv:]

    def solve(Zt, Yt, lam):
        ym = Yt.mean(0)
        d = Zt.shape[1]
        if Zt.shape[0] < d:  # dual
            K = Zt @ Zt.T
            A = torch.linalg.solve(K + lam * torch.eye(K.shape[0], device=K.device), Yt - ym)
            return Zt.T @ A, ym
        A = Zt.T @ Zt + lam * torch.eye(d, device=Zt.device)
        return torch.linalg.solve(A, Zt.T @ (Yt - ym)), ym

    best, bl = None, lams[0]
    for lam in lams:
        W, ym = solve(Z[tr], Y[tr], lam)
        err = ((Z[va] @ W + ym - Y[va]) ** 2).mean()
        if best is None or err < best:
            best, bl = err, lam
    W, ym = solve(Z, Y, bl)
    return mu, sd, W, ym


def probe_class(Xtr, ytr, Xte, lams):
    classes = torch.unique(ytr)
    Y = (ytr[:, None] == classes[None]).float()
    mu, sd, W, b = ridge_fit(Xtr, Y, lams)
    out = ((Xte - mu) / sd) @ W + b
    return classes[out.argmax(1)]


def probe_reg(Xtr, ytr, Xte, lams):
    mu, sd, W, b = ridge_fit(Xtr, ytr[:, None].float(), lams)
    return (((Xte - mu) / sd) @ W + b)[:, 0]


def r2(p, y):
    y = y.float()
    return float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def probe_mlp_class(Xtr, ytr, Xte, hidden=64, steps=200, lr=1e-2, wd=1e-2):
    """Small 1-hidden-layer MLP probe to test whether nonlinear/modular digit features exist where ridge fails."""
    classes = torch.unique(ytr)
    y_idx = (ytr[:, None] == classes[None]).long().argmax(1)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-4
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(Ztr.shape[1], hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, len(classes))).to(Xtr.device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(Ztr), y_idx).backward()
        opt.step()
    with torch.no_grad():
        return classes[net(Zte).argmax(1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--test", type=int, default=800)
    ap.add_argument("--layers", default="all", help="all: residual 0..24 and neurons 0..23; own: neurons 0..10 only")
    ap.add_argument("--mlp", action="store_true", help="also fit a 1-hidden-layer MLP probe on residual layers")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        f.write(msg + "\n")
        f.flush()

    from parasite_world.__main__ import load
    dev = torch.device("cuda")
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    pool = torch.load(Path(root) / "runs" / "parasite-nights" / "pool" / "pool.pt", weights_only=False)
    res = [pool["tasks"][i] for i in pool["reserved"]["Lin"]]
    avoid = [t["prompt"] for t in pool["tasks"] if t["family"] == "linear"]
    tr_q = questions(a.train, 101, avoid)
    te_q = [(t["prompt"], t["answer"]) for t in res] + questions(a.test, 202, avoid + [p for p, _ in tr_q])
    log(f"gen-probe: train {len(tr_q)}, test {len(te_q)} (the pool's 200 reserved Lin first)")
    tr = capture(model, tok, tr_q, im_end, dev, log, "train")
    te = capture(model, tok, te_q, im_end, dev, log, "test")
    lams = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5]
    roles = ["d1_pos", "d1_neg", "d2", "end"]
    summary = dict(steps={}, prompt_end={})

    # ---- sign at k=0 (negative '-' vs positive first digit)
    f0_tr = torch.tensor([True] + [bool(tr["qi"][j] != tr["qi"][j - 1]) for j in range(1, len(tr["qi"]))])
    f0_te = torch.tensor([True] + [bool(te["qi"][j] != te["qi"][j - 1]) for j in range(1, len(te["qi"]))])
    minus_id = tok.encode("-", add_special_tokens=False)[0]
    ys_tr = (tr["tgt"][f0_tr] == minus_id).long()
    ys_te = (te["tgt"][f0_te] == minus_id).long()
    sign_res = []
    for l in range(tr["R"].shape[1]):
        p = probe_class(tr["R"][f0_tr, l].float().to(dev), ys_tr.to(dev), te["R"][f0_te, l].float().to(dev), lams).cpu()
        sign_res.append(round(float((p == ys_te).float().mean()), 3))
    summary["steps"]["sign_k0"] = dict(n=int(f0_te.sum()), majority=float(max(ys_te.float().mean(), 1 - ys_te.float().mean())),
                                       resid=sign_res)
    log(f"step sign_k0: n {int(f0_te.sum())}, resid 0..24 acc: {' '.join(f'{v:.2f}' for v in sign_res)}")

    # ---- next token per step role (d1 split into positive at prompt-end vs negative after '-')
    for ro in roles:
        mtr = torch.tensor([r == ro for r in tr["role"]])
        mte = torch.tensor([r == ro for r in te["role"]])
        if mtr.sum() < 50 or mte.sum() < 20:
            continue
        y_tr, y_te = tr["tgt"][mtr], te["tgt"][mte]
        qwen_ok = (te["pred"][mte] == y_te)
        maj = float((y_te == torch.mode(y_tr).values).float().mean())
        line = dict(n=int(mte.sum()), qwen=float(qwen_ok.float().mean()), majority=maj, qwen_wrong=int((~qwen_ok).sum()),
                    resid=[], resid_on_wrong=[], neur=[], neur_on_wrong=[])
        if a.mlp:
            line["resid_mlp"] = []
        for kind, key in (("resid", "R"), ("neur", "N")):
            nl = tr[key].shape[1]
            for l in range(nl):
                if kind == "neur" and a.layers == "own" and l > 10:
                    break
                Xtr = tr[key][mtr, l].float().to(dev)
                Xte = te[key][mte, l].float().to(dev)
                p = probe_class(Xtr, y_tr.to(dev), Xte, lams).cpu()
                ok = p == y_te
                line[kind].append(round(float(ok.float().mean()), 3))
                line[kind + "_on_wrong"].append(round(float(ok[~qwen_ok].float().mean()), 3) if (~qwen_ok).any() else None)
                if a.mlp and kind == "resid":
                    pm = probe_mlp_class(Xtr, y_tr.to(dev), Xte).cpu()
                    line["resid_mlp"].append(round(float((pm == y_te).float().mean()), 3))
                del Xtr, Xte
        summary["steps"][ro] = line
        log(f"step {ro}: n {line['n']}, Qwen forced right {line['qwen']:.3f}, majority {maj:.3f}, Qwen wrong on "
            f"{line['qwen_wrong']}")
        log(f"  residual 0..24 acc:        {' '.join(f'{v:.2f}' for v in line['resid'])}")
        if a.mlp:
            log(f"  residual MLP 0..24 acc:    {' '.join(f'{v:.2f}' for v in line['resid_mlp'])}")
        log(f"  residual on Qwen-wrong:    {' '.join(f'{v:.2f}' for v in line['resid_on_wrong'] if v is not None)}")
        log(f"  neurons 0..{len(line['neur']) - 1} acc:         {' '.join(f'{v:.2f}' for v in line['neur'])}")
        log(f"  neurons on Qwen-wrong:     {' '.join(f'{v:.2f}' for v in line['neur_on_wrong'] if v is not None)}")

    # ---- what is at the prompt's end (first step's position)
    def at_end(d, qs):
        first = torch.tensor([True] + [bool(d["qi"][j] != d["qi"][j - 1]) for j in range(1, len(d["qi"]))])
        ops = torch.tensor([operands(p) for p, _ in qs])
        return first, ops
    ftr, otr = at_end(tr, tr_q)
    fte, ote = at_end(te, te_q)
    targets = dict(a=("c", 0), b=("c", 1), c=("c", 2), x=("c", 3), y=("c", 4))
    regs = dict(ax=lambda o: o[:, 0] * o[:, 3], by=lambda o: o[:, 1] * o[:, 4],
                axby=lambda o: o[:, 0] * o[:, 3] + o[:, 1] * o[:, 4],
                f=lambda o: o[:, 0] * o[:, 3] + o[:, 1] * o[:, 4] + o[:, 2])
    for kind, key in (("resid", "R"), ("neur", "N")):
        nl = tr[key].shape[1]
        for name, (_, col) in targets.items():
            accs = []
            for l in range(nl):
                if kind == "neur" and a.layers == "own" and l > 10:
                    break
                p = probe_class(tr[key][ftr, l].float().to(dev), otr[:, col].to(dev), te[key][fte, l].float().to(dev),
                                lams).cpu()
                accs.append(round(float((p == ote[:, col]).float().mean()), 3))
            summary["prompt_end"][f"{kind}:{name}"] = accs
            log(f"prompt end {kind} {name} acc: {' '.join(f'{v:.2f}' for v in accs)}")
        for name, fn in regs.items():
            vals = []
            for l in range(nl):
                if kind == "neur" and a.layers == "own" and l > 10:
                    break
                p = probe_reg(tr[key][ftr, l].float().to(dev), fn(otr).to(dev), te[key][fte, l].float().to(dev),
                              lams).cpu()
                vals.append(round(r2(p, fn(ote)), 3))
            summary["prompt_end"][f"{kind}:{name}"] = vals
            log(f"prompt end {kind} {name} R2:  {' '.join(f'{v:.2f}' for v in vals)}")
    json.dump(summary, open(out / "gen_probe.json", "w"), indent=1)
    log(f"written {out / 'gen_probe.json'}")


if __name__ == "__main__":
    main()
