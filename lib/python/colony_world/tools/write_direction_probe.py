"""Where a colony stack writes, not only how much: direction of dh by task, by colony and along each answer.

dh = beta * ||h|| * d_tot on the layer's union support, so its direction is d_tot's. Through the stack's read-only
`sink`, this records, while the host generates greedily on each task (benchmark_loop's concise prompts; optional
gsm8k under the standard prompt, `gsm8k_std`):
  - d_tot and, as the control, h (the down_proj input before the write) on the same support, at --vec-layers;
  - at every hooked layer, each member's pre-cap norm and its share of the write, <c_k, S> / ||S||^2 with
    S = sum_k c_k (the shares sum to 1).
Prompt positions the stack writes are subsampled (--prompt-keep per answer); generated tokens are all kept.

Questions it answers, each for dh and, as the baseline, for h on the same neurons:
  1. task dependence: per-task consistency (length of the mean unit vector), centroid cosines between tasks,
     the global push (mean cosine to the all-task mean direction), and nearest-centroid task decoding (folds by
     answer, balanced accuracy; raw and with the all-task mean removed). If dh decodes the task no better than
     h, the stack only inherits the task from its input; if dh is one direction for every task, it is a global push.
  2. which colony writes: mean share and at-cap rate of each member, per task and per layer.
  3. dynamics inside an answer: cosine between the directions of tokens `lag` apart, and between the mean
     directions of the first and last fifth of the answers.

  write_direction_probe.py <out> --stack <run dirs> [--tasks gsm8k,linear_cot,...] [--n 48]

Writes <out>/write_direction_<tag>.json (the analysis) and, unless --no-raw, write_direction_<tag>.pt (the
recorded tensors, float16, for re-analysis with --analyze-only).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, os.path.join(root, "lib", "python"))

TRAINED = ("gsm8k", "linear_cot", "commonsense_qa", "openbookqa")
LAGS = (1, 2, 4, 8, 16, 32, 64)


class Recorder:
    """The stack's sink: keeps, per hooked layer, member norms/shares and (at vec layers) d_tot and h."""

    def __init__(self, n_members, vec_layers):
        self.M = n_members
        self.vec = set(vec_layers)
        self.pre_idx = None
        self.pre, self.dec, self._last = {}, [], None

    def start(self, pre_idx):
        self.pre_idx, self.pre, self.dec, self._last = pre_idx, {}, [], None

    def __call__(self, l_i, B, T, x_flat, union_neu, members, d_tot):
        S = torch.zeros_like(d_tot)
        for _, c, _ in members:
            S += c
        ssq = (S * S).sum(1).clamp_min(1e-12)
        norms = torch.zeros(d_tot.shape[0], self.M, device=d_tot.device)
        shares = torch.zeros_like(norms)
        for k, c, n in members:
            norms[:, k] = n
            shares[:, k] = (c * S).sum(1) / ssq
        rec = dict(norms=norms, shares=shares, snorm=d_tot.norm(dim=1))
        if l_i in self.vec:
            rec["d"] = d_tot.half()
            rec["h"] = x_flat[:, union_neu].half()
        if T > 1:
            self.pre[l_i] = {k: v[self.pre_idx] for k, v in rec.items()}
        else:
            if self._last is None or l_i <= self._last:
                self.dec.append({})
            self.dec[-1][l_i] = rec
        self._last = l_i


def load_tasks(names, n, max_std, split="reserved"):
    """`split` 'reserved' (the test questions every run reports) or 'life' (training-side questions)."""
    from colony_world.benchmarks import _fetch_hf_rows, load_benchmark
    from colony_world.tools.gsm8k_standard_eval import STANDARD_SUFFIX
    out = {}
    for name in names:
        if name == "gsm8k_std":
            if split != "reserved":
                raise ValueError("gsm8k_std is test-only")
            rows = _fetch_hf_rows("openai/gsm8k", "main", "test", n)
            gold = load_benchmark("gsm8k", n_life=0, n_holdout=0, n_reserved=n)["reserved"]
            out[name] = [dict(g, prompt=f"{r['question'].strip()}\n{STANDARD_SUFFIX}", max_new_tokens=max_std)
                         for r, g in zip(rows, gold)]
        else:
            life = split == "life"
            b = load_benchmark(name, n_life=n if life else 0, n_holdout=0, n_reserved=0 if life else n)
            out[name] = [dict(t, max_new_tokens=int(t.get("max_new_tokens", b["max_new_tokens"])),
                              verifier=t.get("verifier", b["verifier"])) for t in b[split]]
    return out


def collect(a):
    from colony_world.benchmarks import verify_answer
    from colony_world.colony_net import ColonyNet
    from colony_world.dual_surrogate import MultiColonySinglePassHook
    from colony_world.tools.benchmark_loop import _nkl_kw, _start_of, resolve_resume_checkpoints
    from colony_world.tools.colony_sleep import load_full_host
    from colony_world.tools.gsm8k_standard_eval import standard_right

    names = a.tasks.split(",")
    sizes = {t: (a.n_std if t == "gsm8k_std" else a.n) for t in names}
    tasks = {}
    for t in names:
        tasks.update(load_tasks([t], sizes[t], a.max_std, getattr(a, "split", "reserved")))
    hs = load_full_host([dict(prompt="What is 10 + 10?", answer="20")], layers=None, beta=a.beta,
                        dtype=torch.bfloat16, attn_implementation="sdpa", model_path=Path(a.host_model).resolve())
    hs["writer"].close()
    dev, model, tok, plain, im_end = hs["dev"], hs["model"], hs["tok"], hs["plain"], hs["im_end"]
    ckpts = resolve_resume_checkpoints(a.stack)
    stack = []
    for cp in ckpts:
        ck = torch.load(cp, map_location="cpu")
        stack.append(dict(colony=ColonyNet.from_state_dict(ck["colony_state"], device=dev),
                          world_j=int(ck["world_j"]), f_scale=float(ck["f_scale"]), mu_x=ck["mu_x"],
                          sd_x=ck["sd_x"], pca_bases=ck.get("pca_bases")))
    hook = MultiColonySinglePassHook(model, stack, beta=a.beta, layers=hs["layers"],
                                     stack_budget=a.stack_budget, stack_cap_max=a.stack_cap_max)
    M, L = len(hook.packed), len(hook.layers)
    members = [str(c) for c, s in zip(ckpts, stack) if s["f_scale"] != 0.0]
    vec_layers = [int(x) for x in a.vec_layers.split(",") if int(x) < L]
    rec = Recorder(M, vec_layers)
    hook.sink = rec
    print(f"stack {len(ckpts)} ({M} active); {L} layers; vec layers {vec_layers}; eff_stack_cap "
          f"{hook.eff_stack_cap:.3f}; tasks {sizes}", flush=True)

    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else im_end
    store = dict(norms=[[] for _ in range(L)], shares=[[] for _ in range(L)], snorm=[[] for _ in range(L)],
                 d={li: [] for li in vec_layers}, h={li: [] for li in vec_layers})
    meta = dict(task=[], row=[], pos=[], phase=[])
    rows_meta, acc, row_id = [], {}, 0
    for ti, name in enumerate(names):
        t1, ts = time.time(), tasks[name]
        bs = a.batch_size_std if name == "gsm8k_std" else a.batch_size
        enc = [plain.encode(t["prompt"]) for t in ts]
        starts = [_start_of(plain, t["prompt"]) for t in ts]
        order = sorted(range(len(ts)), key=lambda i: len(enc[i]))
        right = 0
        for i0 in range(0, len(ts), bs):
            idxs = order[i0:i0 + bs]
            mx = max(len(enc[i]) for i in idxs)
            inp = torch.full((len(idxs), mx), pad_id, dtype=torch.long, device=dev)
            attn = torch.zeros_like(inp)
            st = []
            for j, i in enumerate(idxs):
                pl = mx - len(enc[i])
                inp[j, pl:] = torch.tensor(enc[i], device=dev)
                attn[j, pl:] = 1
                st.append(pl + starts[i])
            pre_rows, pre_pos, flat = [], [], []
            for j, s in enumerate(st):
                n_pos = mx - s
                keep = torch.linspace(0, n_pos - 1, min(a.prompt_keep, n_pos)).round().long().unique().tolist()
                for p in keep:
                    pre_rows.append(j)
                    pre_pos.append(p)
                    flat.append(j * mx + s + p)
            rec.start(torch.tensor(flat, device=dev))
            hook.arm(start=torch.tensor(st, device=dev))
            with torch.no_grad():
                o = model.generate(input_ids=inp, attention_mask=attn, max_new_tokens=ts[0]["max_new_tokens"],
                                   do_sample=False, repetition_penalty=1.0, eos_token_id=im_end, pad_token_id=pad_id,
                                   **_nkl_kw(model))
            hook.disarm()
            glen = []
            for j, i in enumerate(idxs):
                seq = o[j, mx:].tolist()
                seq = seq[:seq.index(im_end) + 1] if im_end in seq else seq
                glen.append(len(seq))
                txt = tok.decode(seq, skip_special_tokens=True)
                ok = standard_right(txt, ts[i]["answer"]) if name == "gsm8k_std" else \
                    verify_answer(txt, ts[i]["answer"], ts[i]["verifier"])
                right += int(ok)
                rows_meta.append(dict(task=name, id=ts[i].get("id", i), right=bool(ok), gen_len=len(seq)))
            base_row = row_id
            row_id += len(idxs)
            # prompt pass
            for li in range(L):
                r = rec.pre.get(li)
                n_k = len(flat)
                for k in ("norms", "shares", "snorm"):
                    store[k][li].append(r[k].cpu() if r is not None else
                                        torch.zeros((n_k, M) if k != "snorm" else (n_k,)))
                if li in rec.vec:
                    store["d"][li].append(r["d"].cpu() if r is not None else None)
                    store["h"][li].append(r["h"].cpu() if r is not None else None)
            meta["task"] += [ti] * len(flat)
            meta["row"] += [base_row + j for j in pre_rows]
            meta["pos"] += pre_pos
            meta["phase"] += [0] * len(flat)
            # generated tokens: step s feeds generated token s; a row's tokens are steps < gen_len - 1
            S = len(rec.dec)
            if S:
                gl = torch.tensor(glen, device=dev)
                mask = torch.arange(S, device=dev)[:, None] < (gl[None, :] - 1)  # [S, B]
                ss, jj = mask.nonzero(as_tuple=True)
                for li in range(L):
                    have = all(li in step for step in rec.dec)
                    for k in ("norms", "shares", "snorm"):
                        if have:
                            x = torch.stack([step[li][k] for step in rec.dec])  # [S, B, ...]
                            store[k][li].append(x[ss, jj].cpu())
                        else:
                            store[k][li].append(torch.zeros((len(ss), M) if k != "snorm" else (len(ss),)))
                    if li in rec.vec:
                        for k in ("d", "h"):
                            store[k][li].append(torch.stack([step[li][k] for step in rec.dec])[ss, jj].cpu()
                                                if have else None)
                meta["task"] += [ti] * len(ss)
                meta["row"] += (base_row + jj).tolist()
                meta["pos"] += ss.tolist()
                meta["phase"] += [1] * len(ss)
            rec.start(None)
        acc[name] = dict(right=right, n=len(ts), pct=round(100 * right / len(ts), 1),
                         seconds=round(time.time() - t1, 2))
        print(f"  {name}: {right}/{len(ts)} = {acc[name]['pct']}%; {time.time() - t1:.0f}s", flush=True)
    hook.close()
    raw = dict(names=names, members=members, vec_layers=vec_layers, layer_cap=hook.layer_cap,
               eff_stack_cap=hook.eff_stack_cap, acc=acc, rows=rows_meta,
               support=[0 if u is None else len(u) for u in hook.layer_union],
               union=[None if u is None else u.cpu() for u in hook.layer_union], beta=hook.beta,
               meta={k: torch.tensor(v) for k, v in meta.items()},
               norms=[torch.cat(x) for x in store["norms"]], shares=[torch.cat(x) for x in store["shares"]],
               snorm=[torch.cat(x) for x in store["snorm"]],
               d={li: torch.cat(v) for li, v in store["d"].items() if v and all(x is not None for x in v)},
               h={li: torch.cat(v) for li, v in store["h"].items() if v and all(x is not None for x in v)})
    return raw


def unit(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)


def r4(x):
    return round(float(x), 4)


def direction_stats(X, task, row, names):
    """Task dependence of the directions X [N, d] (rows of answers `row`, tasks `task`)."""
    U = unit(X.float())
    present = [t for t in range(len(names)) if (task == t).any()]
    cent = {t: U[task == t].mean(0) for t in present}
    cons = {names[t]: r4(cent[t].norm()) for t in present}
    g = unit(torch.stack([cent[t] for t in present]).mean(0, keepdim=True))[0]
    push = {names[t]: r4((U[task == t] @ g).mean()) for t in present}
    cos = [[r4(unit(cent[t][None])[0] @ unit(cent[s][None])[0]) for s in present] for t in present]
    dec = {}
    for centered in (False, True):
        accs = []
        for f in (0, 1):
            tr, te = (row % 2) != f, (row % 2) == f
            ps = [t for t in present if (tr & (task == t)).any() and (te & (task == t)).any()]
            C = torch.stack([U[tr & (task == t)].mean(0) for t in ps])
            V = U[te]
            if centered:
                mu = C.mean(0, keepdim=True)
                C, V = C - mu, V - mu
            pred = torch.tensor(ps)[(unit(V) @ unit(C).T).argmax(1)]
            tt = task[te]
            accs.append(sum(float((pred[tt == t] == t).float().mean()) for t in ps) / len(ps))
        dec["centered" if centered else "raw"] = r4(sum(accs) / 2)
    return dict(consistency=cons, global_push=push, centroid_cos=cos, decode=dec, chance=r4(1 / len(present)))


def dynamics(X, task, row, pos, names):
    U = unit(X.float())
    out = {}
    for t in range(len(names)):
        sel = task == t
        if not sel.any():
            continue
        lag_num, lag_cnt = {k: 0.0 for k in LAGS}, {k: 0 for k in LAGS}
        early, late = [], []
        for r in row[sel].unique().tolist():
            m = sel & (row == r)
            Ur = U[m][pos[m].argsort()]
            n = Ur.shape[0]
            for k in LAGS:
                if n > k:
                    lag_num[k] += float((Ur[:-k] * Ur[k:]).sum(1).sum())
                    lag_cnt[k] += n - k
            if n >= 10:
                q = max(1, n // 5)
                early.append(Ur[:q])
                late.append(Ur[-q:])
        d = dict(lag_cos={k: r4(lag_num[k] / lag_cnt[k]) for k in LAGS if lag_cnt[k]})
        if early:
            e, l_ = torch.cat(early).mean(0), torch.cat(late).mean(0)
            d.update(early_late_cos=r4(unit(e[None])[0] @ unit(l_[None])[0]),
                     early_consistency=r4(e.norm()), late_consistency=r4(l_.norm()), answers=len(early))
        out[names[t]] = d
    return out


def analyze(raw):
    names, meta = raw["names"], raw["meta"]
    task, row, pos, phase = meta["task"], meta["row"], meta["pos"], meta["phase"]
    M, L = raw["norms"][0].shape[1], len(raw["norms"])
    res = dict(acc=raw["acc"], members=raw["members"], eff_stack_cap=raw["eff_stack_cap"], support=raw["support"],
               tokens={ph: {n: int(((task == t) & (phase == p)).sum()) for t, n in enumerate(names)}
                       for p, ph in ((0, "prompt"), (1, "generated"))},
               direction={}, dynamics={}, colonies={})
    for li in raw["d"]:
        res["direction"][li] = {}
        for p, ph in ((1, "generated"), (0, "prompt")):
            sel = phase == p
            res["direction"][li][ph] = {k: direction_stats(raw[k][li][sel], task[sel], row[sel], names)
                                        for k in ("d", "h")}
        sel = phase == 1
        res["dynamics"][li] = {k: dynamics(raw[k][li][sel], task[sel], row[sel], pos[sel], names)
                               for k in ("d", "h")}
    # colonies: share and at-cap rate per task (generated tokens, all layers), and per layer (all tasks)
    cap = raw["layer_cap"]
    for p, ph in ((1, "generated"), (0, "prompt")):
        sel = phase == p
        sh = torch.stack([raw["shares"][li][sel] for li in range(L)])  # [L, N, M]
        nr = torch.stack([raw["norms"][li][sel] for li in range(L)])
        tk = task[sel]
        by_task, at_cap = {}, {}
        for t, n in enumerate(names):
            m = tk == t
            if not m.any():
                continue
            by_task[n] = [r4(x) for x in sh[:, m].mean((0, 1))]
            act = nr[:, m] > 0
            at_cap[n] = [r4(((nr[:, m][..., k] >= 0.999 * cap) & act[..., k]).sum() / act[..., k].sum().clamp_min(1))
                         for k in range(M)]
        res["colonies"][ph] = dict(share_by_task=by_task, at_cap_by_task=at_cap,
                                   share_by_layer=[[r4(x) for x in sh[li].mean(0)] for li in range(L)],
                                   stack_cap_binding=r4((torch.stack([raw["snorm"][li][sel] for li in range(L)])
                                                         >= 0.999 * raw["eff_stack_cap"]).float().mean()))
    return res


def report(res, names):
    print("\n== 1. Task dependence (generated tokens): decoding accuracy, balanced, chance "
          f"{1 / len(names):.3f} ==")
    print("layer | dh raw  dh cent | h raw   h cent | global push dh / h (mean over tasks)")
    for li, v in res["direction"].items():
        g = v["generated"]
        pd = sum(g["d"]["global_push"].values()) / len(g["d"]["global_push"])
        phh = sum(g["h"]["global_push"].values()) / len(g["h"]["global_push"])
        print(f"{li:5} | {g['d']['decode']['raw']:.3f}  {g['d']['decode']['centered']:.3f}   | "
              f"{g['h']['decode']['raw']:.3f}  {g['h']['decode']['centered']:.3f}  | {pd:.3f} / {phh:.3f}")
    li0 = list(res["direction"])[len(res["direction"]) // 2]
    g = res["direction"][li0]["generated"]["d"]
    print(f"\nlayer {li0}, dh: consistency per task {g['consistency']}")
    print(f"layer {li0}, dh: centroid cosines (rows/cols {list(g['consistency'])}):")
    for r in g["centroid_cos"]:
        print("   ", " ".join(f"{x:5.2f}" for x in r))
    print("\n== 2. Colonies: mean share of the write, generated tokens, all layers ==")
    cb = res["colonies"]["generated"]
    print("task            | " + " ".join(f"  m{k}" for k in range(len(res["members"]))))
    for n, s in cb["share_by_task"].items():
        print(f"{n:15} | " + " ".join(f"{x:5.2f}" for x in s))
    print("at layer cap    | " + " ".join(f"{x:5.2f}" for x in next(iter(cb["at_cap_by_task"].values()))) +
          f"   (first task); stack cap binding: {cb['stack_cap_binding']}")
    print("\n== 3. Dynamics inside answers (generated tokens): cos at lag / early-vs-late ==")
    for li, v in res["dynamics"].items():
        for n in ("gsm8k_std", "gsm8k", "linear_cot", "svamp"):
            if n in v["d"]:
                d, h = v["d"][n], v["h"][n]
                print(f"layer {li:2} {n:10} dh lag1 {d['lag_cos'].get(1, 0):.3f} lag16 {d['lag_cos'].get(16, 0):.3f} "
                      f"early/late {d.get('early_late_cos', float('nan')):.3f} | h lag1 {h['lag_cos'].get(1, 0):.3f} "
                      f"lag16 {h['lag_cos'].get(16, 0):.3f} early/late {h.get('early_late_cos', float('nan')):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--host-model", default="runs/.models/qwen15")
    ap.add_argument("--stack", default="")
    ap.add_argument("--stack-budget", default="sqrt", choices=("shared", "sqrt", "independent"))
    ap.add_argument("--stack-cap-max", type=float, default=3.0)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--tasks", default="gsm8k,linear_cot,commonsense_qa,openbookqa,C,svamp,arc_easy,arc_challenge,"
                                       "gsm8k_std")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--n-std", type=int, default=16)
    ap.add_argument("--max-std", type=int, default=768)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--batch-size-std", type=int, default=16)
    ap.add_argument("--prompt-keep", type=int, default=32)
    ap.add_argument("--vec-layers", default="0,3,6,9,12,15,18,21,24,27")
    ap.add_argument("--tag", default="stack12n")
    ap.add_argument("--no-raw", action="store_true")
    ap.add_argument("--analyze-only", action="store_true", help="re-analyze <out>/write_direction_<tag>.pt")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    raw_path = out / f"write_direction_{a.tag}.pt"
    if a.analyze_only:
        raw = torch.load(raw_path, weights_only=False)
    else:
        if not a.stack:
            ap.error("--stack is required unless --analyze-only")
        raw = collect(a)
        if not a.no_raw:
            torch.save(raw, raw_path)
    res = analyze(raw)
    report(res, raw["names"])
    json.dump(res, open(out / f"write_direction_{a.tag}.json", "w"), indent=1)
    print(f"\nwritten {out / f'write_direction_{a.tag}.json'}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
