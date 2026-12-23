#!/usr/bin/env python3
"""What information is missing to predict the next concept block? (SPEC-SUENO-GENERATIVO-CONCEPTOS.md, section 14)

Measurement only, never a component. Every arm predicts block t from the REAL blocks before it, is trained on the same
EVO traces, selected on `evo_val` and reported on `gate_sel`:

  linear        the pilot's surrogate: state s (4 moving averages) + question summary p
  mlp_state     nonlinear, exactly the same inputs s + p  -> what a colony reading that state could at most add
  history       every previous concept in order + p       -> does the moving-average memory lose something?
  question      history + the full question memory        -> is the 128-d question summary the bottleneck?
  text          question + the tokens already written     -> does the dream need to read its own text?
  host_state    mlp_state + the host's own activation at the last token before the block -> upper reference: what the
                block concept allows even when the predictor sees what the host is about to write

`--dream ARM` also lets that arm dream from the question alone (64 paths, P2 questions), because a low cosine with one
given trace does not rule out writing a different valid solution.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from colony_world.tools import v7_generative_dream as T  # noqa: E402
from colony_world.v3.generative_dream import DIM, memory_states, path_noise  # noqa: E402
from colony_world.v3.strict_verify import accept  # noqa: E402

K = T.K


class Mlp(nn.Module):
    def __init__(self, width: int = 1024, drop: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5 * DIM, width), nn.GELU(), nn.Dropout(drop), nn.Linear(width, width), nn.GELU(),
                                 nn.Dropout(drop), nn.Linear(width, DIM))

    def forward(self, b):
        return b["lin"] + self.net(torch.cat([b["s"], b["p"][:, None].expand(-1, b["s"].shape[1], -1)], -1))


class HostState(Mlp):
    def __init__(self, d_host: int = 1536, width: int = 1024, drop: float = 0.2):
        super().__init__(width, drop)
        self.net = nn.Sequential(nn.Linear(5 * DIM + d_host, width), *list(self.net)[1:])
        self.norm = nn.LayerNorm(d_host)
        self.skip = nn.Linear(d_host, DIM)

    def forward(self, b):
        g = self.norm(b["g"].float())
        return b["lin"] + self.skip(g) + self.net(torch.cat([b["s"], b["p"][:, None].expand(-1, b["s"].shape[1], -1), g], -1))


class Seq(nn.Module):
    """Causal transformer over blocks. Position t sees only blocks < t (and, for `text`, only their tokens)."""

    def __init__(self, embed: torch.Tensor, question: bool, text: bool, d: int = 384, layers: int = 4, drop: float = 0.2):
        super().__init__()
        self.question, self.text = question, text
        self.inp = nn.Linear(2 * DIM, d)
        self.pos = nn.Parameter(torch.randn(1, T.MAX_BLOCKS, d) * 0.02)
        if text:
            self.register_buffer("embed", embed, persistent=False)
            self.tok = nn.Sequential(nn.LayerNorm(embed.shape[1]), nn.Linear(embed.shape[1], 96))
            self.tok_out = nn.Linear(96 * K, d)
        if question:
            self.mem = nn.Sequential(nn.LayerNorm(embed.shape[1]), nn.Linear(embed.shape[1], d))
            self.body = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, 6, 4 * d, drop, "gelu", batch_first=True, norm_first=True), layers)
        else:
            self.body = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 6, 4 * d, drop, "gelu", batch_first=True, norm_first=True), layers,
                                              enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, DIM))
        nn.init.zeros_(self.out[1].weight)

    def forward(self, b):
        n = b["z"].shape[1]
        prev = F.pad(b["z"][:, :-1], (0, 0, 1, 0))
        x = self.inp(torch.cat([prev, b["p"][:, None].expand(-1, n, -1)], -1)) + self.pos[:, :n]
        if self.text:
            e = self.tok(F.embedding(b["prev_toks"].clamp_min(0), self.embed).float()) * (b["prev_toks"] >= 0)[..., None]
            x = x + self.tok_out(e.flatten(2))
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=x.device), 1)
        if self.question:
            x = self.body(x, self.mem(b["h"].float()), tgt_mask=mask, memory_key_padding_mask=b["hpad"])
        else:
            x = self.body(x, mask=mask)
        return b["lin"] + self.out(x)


def collate(rows, prompts, sur, need_h: bool):
    n = max(len(r["z"]) for r in rows)
    B = len(rows)
    z = torch.zeros(B, n, DIM)
    keep = torch.zeros(B, n, dtype=torch.bool)
    s = torch.zeros(B, n, 4 * DIM)
    toks = torch.full((B, n, K), -1, dtype=torch.long)
    for i, r in enumerate(rows):
        m = len(r["z"])
        z[i, :m], keep[i, :m], s[i, :m] = r["z"], True, r["s"]
        full = r["resp"][:(m - 1) * K]
        toks[i, 1:m] = full.reshape(m - 1, K)
    b = dict(z=z, keep=keep, s=s, prev_toks=toks, p=torch.stack([prompts[r["qid"]]["p"] for r in rows]))
    if need_h:
        L = max(len(prompts[r["qid"]]["h"]) for r in rows)
        h = torch.zeros(B, L, prompts[rows[0]["qid"]]["h"].shape[1], dtype=torch.float16)
        pad = torch.ones(B, L, dtype=torch.bool)
        for i, r in enumerate(rows):
            x = prompts[r["qid"]]["h"]
            h[i, :len(x)], pad[i, :len(x)] = x, False
        b.update(h=h, hpad=pad)
    if "g" in rows[0]:
        g = torch.zeros(B, n, rows[0]["g"].shape[1], dtype=torch.float16)
        for i, r in enumerate(rows):
            g[i, :len(r["g"])] = r["g"]
        b["g"] = g
    b = {k: v.cuda(non_blocking=True) for k, v in b.items()}
    b["lin"] = b["s"] @ sur.W + (b["p"] @ sur.P)[:, None] + sur.b
    return b


@torch.no_grad()
def evaluate(model, rows, prompts, sur, need_h):
    """Mean cosine per block, mean over the last 3 blocks of each trace, and the predictions."""
    if model is not None:
        model.eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["z"]))
    preds, cos, last = [None] * len(rows), [], []
    for i in range(0, len(order), 32):
        idx = order[i:i + 32]
        b = collate([rows[j] for j in idx], prompts, sur, need_h)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = b["lin"] if model is None else model(b)
        y = F.normalize(y.float(), dim=-1)
        for j, yy, zz in zip(idx, y, b["z"]):
            m = len(rows[j]["z"])
            c = (yy[:m] * zz[:m]).sum(-1)
            preds[j] = yy[:m].cpu()
            cos.append(c)
            last.append(c[-3:].mean())
    return float(torch.cat(cos).mean()), float(torch.stack(last).mean()), preds


def train(model, rows, val, prompts, sur, need_h, *, epochs, lr, seed=0):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, fused=True)
    rows = sorted(rows, key=lambda r: len(r["z"]))
    batches = [rows[i:i + 32] for i in range(0, len(rows), 32)]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(batches), pct_start=0.1)
    best = (-1.0, 0, None)
    for ep in range(epochs):
        model.train()
        rng.shuffle(batches)
        for bt in batches:
            b = collate(bt, prompts, sur, need_h)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = model(b)
            loss = 1 - F.cosine_similarity(y.float(), b["z"], dim=-1)[b["keep"]].mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
        c, _, _ = evaluate(model, val, prompts, sur, need_h)
        if c > best[0]:
            best = (c, ep + 1, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    return best[1], float(loss)


def add_host_state(rows, recs):
    """g[t]: activation at the concept layer of the token just before block t."""
    import gc
    host = T.HostReader(T.MODEL, T.CONCEPT_LAYER)
    order = sorted(rows, key=lambda r: len(r["resp"]))
    for i in range(0, len(order), 16):
        b = order[i:i + 16]
        ps = [[int(x) for x in recs[r["qid"]]["prompt_ids"]] for r in b]
        for r, p, h in zip(b, ps, host([p + r["resp"].tolist() for r, p in zip(b, ps)])):
            r["g"] = h[torch.arange(len(r["z"]), device=h.device) * K + len(p) - 1].to(torch.float16).cpu()
    del host
    gc.collect()
    torch.cuda.empty_cache()


class Dreamer:
    """The interface of `DreamGenerator.concepts`, with a sequence predictor in place of the linear surrogate."""

    def __init__(self, model, sur, dec, noise_L):
        self.model, self.sur, self.dec, self.noise_L, self.max_prompt = model.eval(), sur, dec, noise_L, 256

    @torch.no_grad()
    def generate(self, prompts, h_prompts, *, seed, n_paths, tau, arm="full", mode="causal"):
        zs, ps = [], []
        for ids, h in zip(prompts, h_prompts):
            p = self.sur.prompt_summary(T.prompt_features(h.cuda(), self.sur.n_header))
            eps = path_noise(ids, seed, n_paths).cuda() @ self.noise_L.T
            z, st = torch.zeros(n_paths, T.MAX_BLOCKS, DIM, device="cuda"), torch.zeros(n_paths, 4, DIM, device="cuda")
            lam = torch.tensor(self.sur.decays, device="cuda")[None, :, None]
            S = torch.zeros(n_paths, T.MAX_BLOCKS, 4 * DIM, device="cuda")
            P = p.expand(n_paths, -1)
            for t in range(T.MAX_BLOCKS):
                S[:, t] = st.reshape(n_paths, -1)
                b = dict(z=z[:, :t + 1], p=P, s=S[:, :t + 1])
                b["lin"] = b["s"] @ self.sur.W + (P @ self.sur.P)[:, None] + self.sur.b
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = self.model(b)[:, -1].float()
                z[:, t] = F.normalize(y + tau * eps[:, t], dim=-1)
                st = lam * st + (1 - lam) * z[:, t][:, None]
            zs.append(z)
            ps.append(p)
        z = torch.stack(zs)
        return z, self.dec.decode([h[-256:] for h in h_prompts], z, torch.stack(ps), [i[-1] for i in prompts], mode=mode)


@torch.no_grad()
def residual_noise(model, rows, prompts, sur):
    """Cholesky factor of the covariance of (concept - raw prediction), like the surrogate's own noise."""
    model.eval()
    R = []
    for i in range(0, len(rows), 32):
        b = collate(rows[i:i + 32], prompts, sur, False)
        R.append((b["z"] - model(b).float())[b["keep"]])
    R = torch.cat(R).double()
    return torch.linalg.cholesky(R.T @ R / len(R) + 1e-8 * torch.eye(DIM, device="cuda", dtype=R.dtype)).float()


def transcribe(dec, rows, zs, prompts, recs, tok):
    """Answers kept by the pilot's decoder when it reads `zs` instead of the real concepts."""
    ok = {}
    for i in range(0, len(rows), 16):
        b, zz = rows[i:i + 16], zs[i:i + 16]
        z = torch.zeros(len(b), 1, max(map(len, zz)), DIM)
        for j, x in enumerate(zz):
            z[j, 0, :len(x)] = x
        out = dec.decode([prompts[r["qid"]]["h"] for r in b], z.cuda(), torch.stack([prompts[r["qid"]]["p"] for r in b]).cuda(),
                         [r["prompt_last"] for r in b], n_blocks=torch.tensor([len(x) for x in zz]))
        for j, r in enumerate(b):
            g = recs[r["qid"]]
            ok[r["qid"]] = accept(tok.decode(out[j, 0], skip_special_tokens=True), g["answer"], g["verifier"], ended=bool(dec.ended[j, 0]))
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="mlp_state,history,question,text")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--frac", type=float, default=1.0, help="share of the training questions (learning curve)")
    ap.add_argument("--out", default="predictor_ceiling.json")
    ap.add_argument("--dream", default="", help="arm that also dreams from the question alone")
    ap.add_argument("--taus", default="0.25,0.5,0.75,1.0")
    a = ap.parse_args()
    t0 = time.time()
    d, sur, tok = T.load_extract(), T.load_surrogate(), T.tokenizer()
    recs = {r["qid"]: r for r in T.v6_records()}
    tr, prompts = T.decoder_rows(d, ["evo_train"], sur, "128")
    va, pv = T.decoder_rows(d, ["evo_val"], sur, "128")
    ga, pg = T.decoder_rows(d, ["gate_sel"], sur, "128")
    prompts = {**prompts, **pv, **pg}
    for r in tr + va + ga:
        r["s"] = memory_states(r["z"])
    if a.frac < 1:
        qs = sorted({r["qid"] for r in tr})
        random.Random(0).shuffle(qs)
        keep = set(qs[:int(a.frac * len(qs))])
        tr = [r for r in tr if r["qid"] in keep]
    dens = set(T.load_json("p1_decoder_128_ctx1.json")["denominator_qids"])
    gd = [i for i, r in enumerate(ga) if r["qid"] in dens]
    dec = T.load_decoder("decoder_128_ctx1")
    embed = dec.embed
    T.log(f"[ceiling] {len(tr)} train / {len(va)} val / {len(ga)} gate traces, prepared in {time.time() - t0:.0f}s")
    out = {}

    def report(name, model, need_h, extra):
        cv, _, _ = evaluate(model, va, prompts, sur, need_h)
        cg, cl, preds = evaluate(model, ga, prompts, sur, need_h)
        ok = transcribe(dec, [ga[i] for i in gd], [preds[i] for i in gd], prompts, recs, tok)
        out[name] = dict(val_cos=cv, gate_cos=cg, gate_cos_last3=cl, solved=sum(ok.values()), n=len(ok), **extra)
        T.log(f"[ceiling] {name:10s}", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in out[name].items()}))

    report("linear", None, False, {})
    for name in a.arms.split(","):
        t = time.time()
        torch.manual_seed(0)
        need_h = name in ("question", "text")
        if name == "host_state":
            add_host_state(tr + va + ga, recs)
            T.log(f"[ceiling] host activations read in {time.time() - t:.0f}s")
        model = (Mlp() if name == "mlp_state" else HostState() if name == "host_state" else Seq(embed, need_h, name == "text")).cuda()
        ep, loss = train(model, tr, va, prompts, sur, need_h, epochs=a.epochs, lr=1e-3 if name in ("mlp_state", "host_state") else 4e-4)
        report(name, model, need_h, dict(best_epoch=ep, epochs=a.epochs, train_cos=1 - loss, params=sum(p.numel() for p in model.parameters()),
                                         seconds=time.time() - t))
        if name == a.dream:
            nl = residual_noise(model, va, prompts, sur)
            qs, golds = T._questions("gate_sel", tok)
            h, _ = T._read_questions(qs)
            gen = Dreamer(model, sur, dec, nl)
            out[name]["dream"] = []
            for tau in map(float, a.taus.split(",")):
                r = T.summarize(T.dream_arm(gen, tok, qs, h, "full", tau, T.SEED, golds))
                out[name]["dream"].append(r)
                T.log("[dream]", json.dumps({k: round(r[k], 4) for k in ("tau", "raw@1", "raw@16", "raw@64", "chance@64", "adj@64", "ended", "stated", "seconds_generate")}))
    T.save_json(a.out, dict(frac=a.frac, n_train=len(tr), arms=out))


if __name__ == "__main__":
    main()
