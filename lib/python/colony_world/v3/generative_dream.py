"""Autonomous concept dreams: a linear surrogate that writes concept blocks from the question alone.

See SPEC-SUENO-GENERATIVO-CONCEPTOS.md, sections 3.1 and 12.

    z[t+1] = normalize( W s[t] + P p + b + push[t] + tau * noise[t] )

`z` is the 128-d concept of one 8-token block, `s` the exponential moving averages of past concepts at several speeds
(zero at the start), `p` a linear summary of the question. Nothing in this module receives an answer, a reference
trace, or a length taken from one: `DreamGenerator.generate` takes question tokens, a seed and a budget.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

CHUNK = 8
DIM = 128
DECAYS = (0.0, 0.5, 0.8, 0.95)
MAX_BLOCKS = 64            # 512 tokens
NOISE_PATHS = 64           # noise is always drawn for this many paths, so the first K are the same for every K


def block_spans(n: int, chunk: int = CHUNK) -> List[Tuple[int, int]]:
    """Exact blocks of `chunk` tokens; only the last one may be shorter."""
    return [(a, min(n, a + chunk)) for a in range(0, n, chunk)]


@dataclass
class ConceptSpace:
    """The one fixed map from a block's host activations to its concept. Fitted once, on EVO training traces."""
    mu: torch.Tensor       # (D,)
    U: torch.Tensor        # (D, 128)

    @classmethod
    def fit(cls, c_raw: torch.Tensor, dim: int = DIM) -> "ConceptSpace":
        x = c_raw.double()
        mu = x.mean(0)
        x = x - mu
        _, vec = torch.linalg.eigh(x.T @ x / x.shape[0])
        return cls(mu.float(), vec[:, -dim:].flip(1).float())

    def encode(self, c_raw: torch.Tensor) -> torch.Tensor:
        return F.normalize((c_raw.float() - self.mu.to(c_raw.device)) @ self.U.to(c_raw.device), dim=-1)


def prompt_features(h_prompt: torch.Tensor, n_header: int) -> torch.Tensor:
    """(2D,) mean over the question's own tokens, and its last token."""
    h = h_prompt.float()
    body = h[n_header:] if h.shape[0] > n_header else h
    return torch.cat([body.mean(0), h[-1]])


def memory_states(z: torch.Tensor, decays: Sequence[float] = DECAYS) -> torch.Tensor:
    """(T, D) -> (T, S*D): row t is the state *before* block t, built only from blocks < t."""
    st = torch.zeros(len(decays), z.shape[1], dtype=z.dtype, device=z.device)
    lam = torch.tensor(decays, dtype=z.dtype, device=z.device)[:, None]
    out = []
    for t in range(z.shape[0]):
        out.append(st.reshape(-1))
        st = lam * st + (1 - lam) * z[t]
    return torch.stack(out)


def _ridge(X: torch.Tensor, Y: torch.Tensor, lam: float, n_free: int = 1) -> torch.Tensor:
    """Least squares with ridge on every column except the last `n_free` (the constant)."""
    X, Y = X.double(), Y.double()
    reg = torch.full((X.shape[1],), lam * X.shape[0] / X.shape[1], dtype=X.dtype, device=X.device)
    reg[-n_free:] = 1e-8
    return torch.linalg.solve(X.T @ X + torch.diag(reg), X.T @ Y).float()


@dataclass
class LinearDreamSurrogate:
    space: ConceptSpace
    p_mu: torch.Tensor
    p_U: torch.Tensor
    p_sd: torch.Tensor
    n_header: int
    W: torch.Tensor                 # (S*D, D)
    P: torch.Tensor                 # (D, D)
    b: torch.Tensor                 # (D,)
    noise_L: torch.Tensor           # (D, D) lower Cholesky factor of the residual covariance
    P_nomem: torch.Tensor           # the same question map refitted without memory
    b_nomem: torch.Tensor
    mean_concept: torch.Tensor      # (D,) mean training concept, used by the constant control
    end_w: torch.Tensor             # (S*D + D + 1,) linear "the answer ends in this block" output
    decays: Tuple[float, ...] = DECAYS
    info: Dict = field(default_factory=dict)

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(cls, space: ConceptSpace, n_header: int, prompt_feats: Dict[str, torch.Tensor],
            train: Sequence[Tuple[str, torch.Tensor, bool]], val: Sequence[Tuple[str, torch.Tensor, bool]],
            *, lams: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0), device: str = "cuda") -> "LinearDreamSurrogate":
        """`train`/`val`: (qid, z of one trace, whether the text ended by itself). Ridge strength is chosen on `val`."""
        dev = torch.device(device)
        PF = torch.stack([prompt_feats[q] for q in sorted({q for q, _, _ in train})]).to(dev).double()
        p_mu = PF.mean(0)
        p_sd = (PF - p_mu).std(0).clamp_min(1e-6)
        X = (PF - p_mu) / p_sd
        _, _, Vh = torch.linalg.svd(X, full_matrices=False)
        p_U = Vh[:DIM].T
        obj = cls(space, p_mu.float(), p_U.float(), p_sd.float(), n_header, *(torch.zeros(0),) * 8)

        def design(rows):
            S, Pm, Y, E, first = [], [], [], [], []
            for q, z, ended in rows:
                z = z.to(dev).float()
                S.append(memory_states(z))
                Pm.append(obj.prompt_summary(prompt_feats[q].to(dev)).expand(z.shape[0], -1))
                Y.append(z)
                e = torch.zeros(z.shape[0], device=dev)
                e[-1] = float(ended)
                E.append(e)
                f = torch.zeros(z.shape[0], dtype=torch.bool, device=dev)
                f[0] = True
                first.append(f)
            return [torch.cat(v) for v in (S, Pm, Y, E, first)]

        S, Pm, Y, E, first = design(train)
        Sv, Pv, Yv, Ev, firstv = design(val)
        one, onev = torch.ones(len(Y), 1, device=dev), torch.ones(len(Yv), 1, device=dev)

        def pick(X, Xv):
            best = None
            for lam in lams:
                B = _ridge(X, Y, lam)
                cos = F.cosine_similarity(Xv @ B, Yv, dim=-1)
                if best is None or cos.mean() > best[0]:
                    best = (float(cos.mean()), lam, B, cos)
            return best

        c_full, lam_full, B, cosv = pick(torch.cat([S, Pm, one], 1), torch.cat([Sv, Pv, onev], 1))
        c_nm, lam_nm, Bn, _ = pick(torch.cat([Pm, one], 1), torch.cat([Pv, onev], 1))
        ns = S.shape[1]
        obj.W, obj.P, obj.b = B[:ns], B[ns:ns + DIM], B[-1]
        obj.P_nomem, obj.b_nomem = Bn[:DIM], Bn[-1]
        obj.mean_concept = Y.mean(0)
        R = Y - torch.cat([S, Pm, one], 1) @ B
        cov = (R.T @ R / len(R)).double()
        obj.noise_L = torch.linalg.cholesky(cov + 1e-8 * torch.eye(DIM, device=dev, dtype=cov.dtype)).float()

        # Linear end output: does the answer end in block t, given the state after block t and the question?
        def after(rows_S, rows_Y):
            lam = torch.tensor(DECAYS, device=dev).repeat_interleave(DIM)
            return lam * rows_S + (1 - lam) * rows_Y.repeat(1, len(DECAYS))
        obj.end_w = _ridge(torch.cat([after(S, Y), Pm, one], 1), E[:, None], 1e-2)[:, 0]
        sc = torch.cat([after(Sv, Yv), Pv, onev], 1) @ obj.end_w
        pos, neg = sc[Ev > 0], sc[Ev == 0]
        auc = float((pos[:, None] > neg[None]).float().mean()) if len(pos) and len(neg) else float("nan")
        prev = torch.cat([Yv[:1], Yv[:-1]])
        obj.info = dict(
            n_train_traces=len(train), n_train_blocks=len(Y), n_val_traces=len(val), n_val_blocks=len(Yv),
            ridge=lam_full, ridge_nomem=lam_nm, val_cos=c_full, val_cos_nomem_refit=c_nm,
            val_cos_first_block=float(cosv[firstv].mean()),
            val_cos_persist=float(F.cosine_similarity(prev, Yv, dim=-1)[~firstv].mean()),
            val_cos_mean=float(F.cosine_similarity(obj.mean_concept[None], Yv, dim=-1).mean()),
            noise_rms=float(cov.trace() ** 0.5), end_auc_val=auc)
        return obj

    # ------------------------------------------------------------------ dreaming
    def prompt_summary(self, feats: torch.Tensor) -> torch.Tensor:
        d = feats.device
        return F.normalize(((feats.float() - self.p_mu.to(d)) / self.p_sd.to(d)) @ self.p_U.to(d), dim=-1)

    def rollout(self, p: torch.Tensor, noise: torch.Tensor, tau: float, *, arm: str = "full",
                push: Optional[Callable[[torch.Tensor, int], Tuple[torch.Tensor, torch.Tensor]]] = None) -> torch.Tensor:
        """p (N, D) and white noise (N, T, D) -> concepts (N, T, D). The state only ever sees dreamed concepts.

        arm: `full`; `no_memory` drops W s; `no_memory_refit` uses the map refitted without memory; `constant` ignores
        both memory and question. All arms receive the same noise with the same covariance.
        """
        N, T, D = noise.shape
        eps = noise @ self.noise_L.T.to(noise)
        lam = torch.tensor(self.decays, device=p.device, dtype=p.dtype)[None, :, None]
        st = torch.zeros(N, len(self.decays), D, device=p.device, dtype=p.dtype)
        base = {"full": p @ self.P + self.b, "no_memory": p @ self.P + self.b,
                "no_memory_refit": p @ self.P_nomem + self.b_nomem,
                "constant": self.mean_concept.expand(N, D)}[arm]
        out = []
        for t in range(T):
            x = base + st.reshape(N, -1) @ self.W if arm == "full" else base
            tau_t = tau
            if push is not None:
                dx, tau_t = push(st, t)
                x = x + dx
            z = F.normalize(x + tau_t * eps[:, t], dim=-1)
            out.append(z)
            st = lam * st + (1 - lam) * z[:, None]
        return torch.stack(out, 1)

    _T = ("p_mu", "p_U", "p_sd", "W", "P", "b", "noise_L", "P_nomem", "b_nomem", "mean_concept", "end_w")

    def to(self, device) -> "LinearDreamSurrogate":
        for k in self._T:
            setattr(self, k, getattr(self, k).to(device))
        self.space = ConceptSpace(self.space.mu.to(device), self.space.U.to(device))
        return self

    def state_dict(self) -> Dict:
        d = {k: getattr(self, k).cpu() for k in self._T}
        return dict(d, space_mu=self.space.mu.cpu(), space_U=self.space.U.cpu(), n_header=self.n_header,
                    decays=self.decays, info=self.info)

    @classmethod
    def from_state_dict(cls, d: Dict) -> "LinearDreamSurrogate":
        return cls(ConceptSpace(d["space_mu"], d["space_U"]), n_header=d["n_header"], decays=tuple(d["decays"]),
                   info=d["info"], **{k: d[k] for k in cls._T})


def path_noise(prompt_ids: Sequence[int], seed: int, n_paths: int, n_blocks: int = MAX_BLOCKS) -> torch.Tensor:
    """White noise of one question. Depends only on its tokens and the seed; path k is the same for every budget."""
    if n_paths > NOISE_PATHS:
        raise ValueError(f"at most {NOISE_PATHS} paths per seed")
    h = hashlib.sha256((str(int(seed)) + "|" + ",".join(map(str, prompt_ids))).encode()).digest()
    g = torch.Generator().manual_seed(int.from_bytes(h[:7], "big"))
    return torch.randn(NOISE_PATHS, MAX_BLOCKS, DIM, generator=g)[:n_paths, :n_blocks]


class HostReader:
    """The host's only role in a dream: one read of the question up to the concept layer. Reads are counted."""

    def __init__(self, model_dir: str, concept_layer: int, device: str = "cuda"):
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16)
        m.model.layers = m.model.layers[:concept_layer]
        m.model.config.num_hidden_layers = concept_layer
        self.model = m.model.to(device).eval().requires_grad_(False)
        self.device = device
        self.n_reads = 0
        self._h: Optional[torch.Tensor] = None
        self.model.norm.register_forward_pre_hook(lambda _m, a: setattr(self, "_h", a[0].detach()))

    @torch.no_grad()
    def __call__(self, ids_list: Sequence[Sequence[int]]) -> List[torch.Tensor]:
        """Activations entering the concept layer, one (len, D) tensor per sequence (right padded batch)."""
        n = max(map(len, ids_list))
        ids = torch.zeros(len(ids_list), n, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, x in enumerate(ids_list):
            ids[i, :len(x)] = torch.tensor(list(x))
            mask[i, :len(x)] = 1
        self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device), use_cache=False)
        self.n_reads += len(ids_list)
        return [self._h[i, :len(x)] for i, x in enumerate(ids_list)]


class DreamGenerator:
    """Question tokens + seed + budget -> concepts and tokens. This is the whole interface; it has no answer input."""

    def __init__(self, surrogate: LinearDreamSurrogate, decoder, max_prompt: int = 256):
        self.sur, self.dec, self.max_prompt = surrogate, decoder, max_prompt

    def concepts(self, prompt_ids: Sequence[int], h_prompt: torch.Tensor, *, seed: int, n_paths: int, tau: float,
                 n_blocks: int = MAX_BLOCKS, arm: str = "full") -> Tuple[torch.Tensor, torch.Tensor]:
        dev = self.sur.W.device
        p = self.sur.prompt_summary(prompt_features(h_prompt.to(dev), self.sur.n_header))
        z = self.sur.rollout(p.expand(n_paths, -1), path_noise(prompt_ids, seed, n_paths, n_blocks).to(dev), tau, arm=arm)
        return z, p

    @torch.no_grad()
    def generate(self, prompts: Sequence[Sequence[int]], h_prompts: Sequence[torch.Tensor], *, seed: int, n_paths: int,
                 tau: float, n_blocks: int = MAX_BLOCKS, arm: str = "full", mode: str = "causal",
                 z_from: Optional[Sequence[int]] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """-> concepts (Q, K, T, D) and tokens (Q, K, T*8), padded with eos after the end.

        `z_from[i]`: index of the question whose *dreamed* concepts question i receives (swapped-concept control); the
        decoder keeps question i's own text and initial summary.
        """
        zp = [self.concepts(ids, h, seed=seed, n_paths=n_paths, tau=tau, n_blocks=n_blocks, arm=arm)
              for ids, h in zip(prompts, h_prompts)]
        z = torch.stack([zp[i if z_from is None else z_from[i]][0] for i in range(len(prompts))])
        p = torch.stack([x[1] for x in zp])
        toks = self.dec.decode([h[-self.max_prompt:] for h in h_prompts], z, p, [ids[-1] for ids in prompts], mode=mode)
        return z, toks
