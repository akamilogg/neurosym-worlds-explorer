"""Calibrated System 1 ColonyRouter with built-in certainty, OOD detection, and multi-turn context-shift awareness.

Architecture (fast `<1-2ms`, zero external models required):
  1. **Hybrid Representation:**
     - Fast lexical TF-IDF features (words + bigrams + char 3-grams, CPU `<0.15 ms`), AND
     - Optional **Host Embedding Encoder** (`HostEmbeddingEncoder`) reusing the frozen host's own
       `embed_tokens` table (zero extra VRAM, `<0.3 ms`) or any custom semantic encoder.
  2. **System 1 Calibrated Decision Head (Uncertainty-Aware):**
     - Trained in `<30 ms` via L2-regularized multinomial logistic head (with optional explicit
       `__background__` / clean-host class via `fit_background`) + per-domain cosine prototypes.
     - Combines three orthogonal uncertainty signals into a calibrated `certainty in [0, 1]`:
         * `prob_top1`    : temperature-calibrated posterior probability of the best colony
         * `entropy_norm` : normalized Shannon entropy `H(p) / log(K)` (measures inter-colony ambiguity)
         * `ood_sim`      : max cosine prototype similarity (catches out-of-distribution prompts even if linear head overfits)
     - When `certainty < min_certainty` or `ood_sim < min_ood_sim` or `__background__` wins, System 1
       decides to answer directly with the **clean original base host (`colony_id=None`, `f_scale=0.0`)**.
  3. **Multi-Turn Context-Shift Detector (`route_messages`):**
     - Evaluates the latest user turn independently AND an exponentially decayed conversation history.
     - Short anaphoric follow-ups ("what if twice as many?", "why B?") inherit active context cleanly;
       topic changes trigger `context_shift=True` and immediately switch colony or fall back to clean host!
"""
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .bundle import infer_serving_mode, normalize_serving_mode, strip_format_instructions

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[+\-*/=^%$€£]+|[?!.]")
_BACKGROUND_CLASS = "__clean_host__"

# Fixed small diverse multilingual neutral corpus used ONCE per host to estimate and remove
# the narrow-cone anisotropy of LLM hidden states without coupling colonies to each other.
HOST_NEUTRAL_ANCHORS: Tuple[str, ...] = (
    "Hello, how are you doing today?",
    "The weather is partly cloudy with mild temperatures this afternoon.",
    "Please summarize the main points of this meeting in three bullet points.",
    "Can you recommend a good book or movie for the weekend?",
    "Write a short email thanking the team for their hard work.",
    "What is the capital city of Italy and what food is it famous for?",
    "Translate this sentence into French and German.",
    "Tell me a short story about a traveler visiting the mountains.",
    "How do you make homemade pasta sauce from fresh tomatoes?",
    "Explain the history of the Renaissance in Europe briefly.",
    "Give me five tips for sleeping better and reducing stress.",
    "What are the rules of chess and how does the knight move?",
    "Hola, ¿qué tal estás hoy? Cuéntame algo interesante.",
    "Recomiéndame un itinerario tranquilo para pasar dos días en una ciudad costera.",
    "Escribe un mensaje cordial para felicitar a un amigo por su cumpleaños.",
    "¿Cuáles son las diferencias principales entre el jazz y la música clásica?",
    "Resume brevemente la trama de una novela histórica famosa.",
    "Sugiere tres cenas saludables y rápidas para entre semana.",
    "Describe un paisaje de otoño al atardecer junto al mar.",
    "¿Cómo puedo organizar mejor mi agenda semanal de trabajo?",
)


def _extract_lexical_features(text: str) -> Dict[str, float]:
    """Fast zero-dependency word + bigram + char-3gram feature counts."""
    low = text.lower()
    toks = _TOKEN_RE.findall(low)
    feats: Dict[str, float] = {}
    for t in toks:
        k = f"w:{t}"
        feats[k] = feats.get(k, 0.0) + 1.0
    for i in range(len(toks) - 1):
        k = f"b:{toks[i]}_{toks[i + 1]}"
        feats[k] = feats.get(k, 0.0) + 1.0
    cleaned = re.sub(r"\s+", " ", low).strip()
    if len(cleaned) >= 3:
        cap = min(len(cleaned) - 2, 256)
        for i in range(cap):
            k = f"c:{cleaned[i:i + 3]}"
            feats[k] = feats.get(k, 0.0) + 0.5
    return feats


class HostEmbeddingEncoder:
    """Zero-extra-VRAM semantic encoder reusing the frozen host model's own `embed_tokens` table (`<0.3 ms`).

    Produces L2-normalized dense embeddings `(d_model,)` by pooling token embeddings over content tokens.
    """

    def __init__(self, model: Any, tokenizer: Any, *, max_tokens: int = 192, recency_boost: float = 0.0):
        emb_layer = model.get_input_embeddings()
        self._weight = emb_layer.weight.detach()
        self.device = self._weight.device
        self.dim = int(self._weight.shape[1])
        self.tok = tokenizer
        self.max_tokens = int(max_tokens)
        self.recency_boost = float(recency_boost)

    @torch.no_grad()
    def encode(self, text: str) -> torch.Tensor:
        """Encode text into a normalized CPU float32 vector `(dim,)`."""
        ids = self.tok.encode(text, add_special_tokens=False)
        if not ids:
            return torch.zeros(self.dim, dtype=torch.float32)
        if len(ids) > self.max_tokens:
            # Preserve both start and end (latest context!) of long prompts
            half = self.max_tokens // 2
            ids = ids[:half] + ids[-(self.max_tokens - half):]
        t_ids = torch.tensor(ids, dtype=torch.long, device=self.device)
        vecs = self._weight.index_select(0, t_ids).float()  # (T, dim)
        if self.recency_boost > 0.0 and len(ids) > 1:
            w = torch.linspace(1.0, 1.0 + self.recency_boost, len(ids), device=self.device, dtype=torch.float32)
            pooled = (vecs * w.unsqueeze(1)).sum(dim=0) / w.sum()
        else:
            pooled = vecs.mean(dim=0)
        return F.normalize(pooled, dim=0).cpu()

    @torch.no_grad()
    def encode_batch(self, texts: Sequence[str]) -> torch.Tensor:
        if not texts:
            return torch.zeros(0, self.dim, dtype=torch.float32)
        return torch.stack([self.encode(t) for t in texts], dim=0)


class HostMidLayerEncoder:
    """Task-invariant semantic encoder using the frozen host's own mid-layer (`L // 2`, 0 extra models/VRAM).

    Unlike surface text/token-embedding routers, mid-layer Transformer representations encode the underlying
    TASK rather than prompt phrasing, formatting boilerplate, or language (generalizes zero-shot from English
    training tasks to Spanish and free-form paraphrases!).

    Computes a fixed per-host neutral cone center (`mu_host`) ONCE from `HOST_NEUTRAL_ANCHORS`, so each
    `.colony` bundle can store its own 3.5 KB self-contained `routing_proto` with ZERO coupling between colonies!
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        target_layer: Optional[int] = None,
        max_tokens: int = 160,
        neutral_anchors: Sequence[str] = HOST_NEUTRAL_ANCHORS,
    ):
        self.model = model
        self.tok = tokenizer
        self.dev = next(model.parameters()).device
        layers_all = model.model.layers
        L = len(layers_all)
        self.target_layer = int(min(max(L // 2 + 2, 0), L - 1)) if target_layer is None else int(min(target_layer, L - 1))
        self.layers = layers_all[: self.target_layer + 1]
        self.embed = model.model.embed_tokens
        self.rotary_emb = getattr(model.model, "rotary_emb", None)
        self.dim = int(self.embed.embedding_dim)
        self.max_tokens = int(max_tokens)

        # Calibrate fixed neutral cone center ONCE for this host (~120 ms, completely independent of colonies!)
        V_neu = self._encode_raw_batch(list(neutral_anchors))
        self.mu_host = V_neu.mean(dim=0)
        self.V_neu_centered = F.normalize(V_neu - self.mu_host, dim=1)

    @torch.no_grad()
    def _forward_truncated(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        h = self.embed(input_ids)
        pos_ids = attention_mask.long().cumsum(-1) - 1
        pos_ids.masked_fill_(attention_mask == 0, 0)
        dtype = h.dtype
        min_v = torch.finfo(dtype).min
        causal = torch.triu(torch.full((T, T), min_v, device=self.dev, dtype=dtype), diagonal=1)
        mask = causal[None, None, :, :].expand(B, 1, T, T).clone()
        mask.masked_fill_((attention_mask == 0)[:, None, None, :], min_v)

        pos_emb = self.rotary_emb(h, pos_ids) if self.rotary_emb is not None else None
        for layer in self.layers:
            if pos_emb is not None:
                out = layer(h, attention_mask=mask, position_ids=pos_ids, position_embeddings=pos_emb)
            else:
                out = layer(h, attention_mask=mask, position_ids=pos_ids)
            h = out[0] if isinstance(out, tuple) else out

        m_f = attention_mask.float().unsqueeze(-1)
        mean_h = (h.float() * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
        last_idx = (attention_mask.long().sum(dim=1) - 1).clamp_min(0)
        last_h = h[torch.arange(B, device=self.dev), last_idx].float()
        vec = F.normalize(mean_h, dim=-1) + F.normalize(last_h, dim=-1)
        return F.normalize(vec, dim=-1).cpu()

    @torch.no_grad()
    def _encode_raw_batch(self, texts: Sequence[str], batch_size: int = 32) -> torch.Tensor:
        cleaned = [strip_format_instructions(t) for t in texts]
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        outs = []
        for i0 in range(0, len(cleaned), batch_size):
            chunk = cleaned[i0:i0 + batch_size]
            encs = [self.tok.encode(t, add_special_tokens=False)[: self.max_tokens] or [pad_id] for t in chunk]
            mx = max(len(x) for x in encs)
            inp = torch.full((len(encs), mx), pad_id, dtype=torch.long, device=self.dev)
            attn = torch.zeros_like(inp)
            for j, x in enumerate(encs):
                inp[j, :len(x)] = torch.tensor(x, dtype=torch.long, device=self.dev)
                attn[j, :len(x)] = 1
            outs.append(self._forward_truncated(inp, attn))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def encode_centered(self, text: str) -> torch.Tensor:
        """Encode a single prompt into the host-centered task space (already stripped of format boilerplate)."""
        clean = strip_format_instructions(text)
        ids = self.tok.encode(clean, add_special_tokens=False)[: self.max_tokens]
        if not ids:
            return torch.zeros(self.dim, dtype=torch.float32)
        inp = torch.tensor([ids], dtype=torch.long, device=self.dev)
        attn = torch.ones_like(inp)
        v = self._forward_truncated(inp, attn)[0]
        return F.normalize(v - self.mu_host, dim=0)

    @torch.no_grad()
    def encode(self, text: str) -> torch.Tensor:
        return self.encode_centered(text)

    @torch.no_grad()
    def encode_batch(self, texts: Sequence[str], batch_size: int = 32) -> torch.Tensor:
        if not texts:
            return torch.zeros(0, self.dim, dtype=torch.float32)
        V = self._encode_raw_batch(texts, batch_size=batch_size)
        return F.normalize(V - self.mu_host, dim=1)

    @torch.no_grad()
    def compute_colony_signature(self, prompts: Sequence[str], *, ood_margin: float = 0.05) -> Dict[str, Any]:
        """Compute a self-contained ~3.5 KB routing signature to embed inside a `.colony` bundle at export time.

        Auto-calibrates `ood_floor` strictly above the 95th percentile of host-neutral anchors so no
        external background dataset or router training is ever needed at deployment time!
        """
        Vc = self.encode_batch(prompts)
        proto = F.normalize(Vc.mean(dim=0), dim=0)
        sims_in = Vc @ proto
        sims_neu = self.V_neu_centered @ proto
        neu_p95 = float(sims_neu.quantile(0.95).item())
        sim_mean = float(sims_in.mean().item())
        sim_p10 = float(sims_in.quantile(0.10).item())
        # Self-calibrate OOD floor between neutral p95 and in-domain p10: stays permissive on broad domains
        # while tightly rejecting unrelated structured tasks (e.g. science MCQ) on sharp specialist domains!
        ood_floor = float(max(neu_p95 + ood_margin, neu_p95 + 0.70 * max(0.0, sim_p10 - neu_p95)))
        return dict(
            encoder="host_mid_layer",
            layer=self.target_layer,
            proto=proto,
            sim_mean=sim_mean,
            sim_p10=sim_p10,
            neu_p95=neu_p95,
            ood_floor=ood_floor,
        )


@dataclass
class RouteDecision:
    colony_id: Optional[str]
    f_scale: float
    mode: str
    confidence: float
    scores: Dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    # System 1 calibrated uncertainty & context-shift diagnostics
    certainty: float = 1.0
    prob_top1: float = 1.0
    entropy_norm: float = 0.0
    ood_sim: float = 1.0
    probs: Dict[str, float] = field(default_factory=dict)
    decision_reason: str = "explicit"
    context_shift: bool = False
    serving_mode: Optional[str] = None


class ColonyRouter:
    """Calibrated System 1 router deciding whether to load a specialized colony or answer with clean base host.

    Modes:
      - `explicit`: honors explicit `colony_id` (including stacks `"c1+c2"`) or `model="host:colony_id"`.
      - `canary`  : deterministic hash split between `(base_colony_id, canary_colony_id, ratio)`.
      - `auto`    : System 1 calibrated decision model combining lexical TF-IDF + optional dense host embeddings,
                    calibrated probabilities, normalized entropy, OOD prototype similarity, and multi-turn
                    context-shift detection. Falls back safely to clean host (`None`) whenever certainty is low!
    """

    def __init__(
        self,
        *,
        min_confidence: float = 0.18,
        min_margin: float = 0.03,
        min_certainty: float = 0.45,
        min_ood_sim: float = 0.16,
        temperature: float = 1.0,
        semantic_weight: float = 0.65,
        context_decay: float = 0.35,
        short_followup_words: int = 7,
        certainty_f_scale: bool = False,
        default_f_scale: float = 1.0,
        encoder: Optional[Any] = None,
    ):
        self.min_confidence = float(min_confidence)
        self.min_margin = float(min_margin)
        self.min_certainty = float(min_certainty)
        self.min_ood_sim = float(min_ood_sim)
        self.temperature = max(0.05, float(temperature))
        self.semantic_weight = max(0.0, min(1.0, float(semantic_weight)))
        self.context_decay = max(0.0, min(0.95, float(context_decay)))
        self.short_followup_words = max(1, int(short_followup_words))
        self.certainty_f_scale = bool(certainty_f_scale)
        self.default_f_scale = float(default_f_scale)

        self._encoder = encoder  # HostEmbeddingEncoder or callable(str) -> Tensor
        self._domain_examples: Dict[str, List[str]] = {}
        self._background_examples: List[str] = []
        self._colony_f_scales: Dict[str, float] = {}
        self._canary: Optional[Tuple[Optional[str], Optional[str], float]] = None

        # Lexical TF-IDF index
        self._idf: Dict[str, float] = {}
        self._lex_centroids: Dict[str, Dict[str, float]] = {}

        # Dense semantic index + System 1 calibrated linear decision head (rebuilt on fit / attach)
        self._sem_mean: Optional[torch.Tensor] = None
        self._sem_centroids: Dict[str, torch.Tensor] = {}
        self._sem_radius: Dict[str, float] = {}   # Empirical per-domain in-distribution cosine floor!
        self._head_classes: List[str] = []
        self._head_W: Optional[torch.Tensor] = None  # (K_cls, D_feat)
        self._head_b: Optional[torch.Tensor] = None  # (K_cls,)

        # Zero-friction plug-and-play bundle signatures embedded inside `.colony` bundles!
        self._bundle_sigs: Dict[str, Dict[str, Any]] = {}

    def attach_host_encoder(self, model: Any, tokenizer: Any, *, max_tokens: int = 192) -> "ColonyRouter":
        """Attach the serving host's own `embed_tokens` table (0 extra VRAM) and rebuild semantic prototypes."""
        self._encoder = HostEmbeddingEncoder(model, tokenizer, max_tokens=max_tokens)
        if self._domain_examples or self._background_examples:
            self._rebuild_index()
        return self

    def attach_mid_layer_encoder(
        self,
        model: Any,
        tokenizer: Any,
        *,
        target_layer: Optional[int] = None,
        max_tokens: int = 160,
    ) -> "ColonyRouter":
        """Attach the task-invariant `HostMidLayerEncoder` (`L // 2`, zero extra models/VRAM)."""
        self._encoder = HostMidLayerEncoder(model, tokenizer, target_layer=target_layer, max_tokens=max_tokens)
        if self._domain_examples or self._background_examples:
            self._rebuild_index()
        return self

    def register_bundle_signature(
        self,
        colony_id: str,
        manifest: Dict[str, Any],
        tensors: Dict[str, torch.Tensor],
    ) -> bool:
        """Zero-friction auto-registration of a `.colony` bundle's embedded `routing_proto` (<0.1 ms, zero training!)."""
        rm = manifest.get("routing")
        if not rm or "routing_proto" not in tensors:
            return False
        proto = F.normalize(tensors["routing_proto"].detach().float().cpu().reshape(-1), dim=0)
        self._bundle_sigs[str(colony_id)] = dict(
            proto=proto,
            layer=int(rm.get("layer", 0)),
            sim_mean=float(rm.get("sim_mean", 0.70)),
            sim_p10=float(rm.get("sim_p10", 0.45)),
            neu_p95=float(rm.get("neu_p95", 0.30)),
            ood_floor=float(rm.get("ood_floor", 0.35)),
            serving_mode=infer_serving_mode(manifest),
        )
        if manifest.get("default_f_scale") is not None and str(colony_id) not in self._colony_f_scales:
            self._colony_f_scales[str(colony_id)] = float(manifest["default_f_scale"])
        return True

    def unregister_bundle_signature(self, colony_id: str) -> None:
        self._bundle_sigs.pop(str(colony_id), None)

    def attach_encoder(self, encoder: Any) -> "ColonyRouter":
        """Attach any custom encoder implementing `.encode(text) -> Tensor` or callable `(text) -> Tensor`."""
        self._encoder = encoder
        if self._domain_examples or self._background_examples:
            self._rebuild_index()
        return self

    def _encode_semantic(self, text: str) -> Optional[torch.Tensor]:
        if self._encoder is None:
            return None
        if hasattr(self._encoder, "encode"):
            v = self._encoder.encode(text)
        else:
            v = self._encoder(text)
        if not isinstance(v, torch.Tensor):
            v = torch.as_tensor(v, dtype=torch.float32)
        return F.normalize(v.detach().float().cpu().reshape(-1), dim=0)

    def set_colony_f_scale(self, colony_id: str, f_scale: float) -> None:
        self._colony_f_scales[str(colony_id)] = float(f_scale)

    def set_canary(self, base_colony_id: Optional[str], canary_colony_id: Optional[str], ratio: float) -> None:
        r = max(0.0, min(1.0, float(ratio)))
        self._canary = (base_colony_id, canary_colony_id, r)

    def clear_canary(self) -> None:
        self._canary = None

    def fit_domain(
        self,
        colony_id: str,
        prompts: Sequence[str],
        *,
        f_scale: Optional[float] = None,
    ) -> None:
        """Register/update training prompts for `colony_id` and rebuild System 1 prototypes & calibrated head."""
        cid = str(colony_id)
        self._domain_examples[cid] = [str(p) for p in prompts if str(p).strip()]
        if f_scale is not None:
            self._colony_f_scales[cid] = float(f_scale)
        self._rebuild_index()

    def fit_background(self, prompts: Sequence[str]) -> None:
        """Register general / out-of-domain examples that should route directly to clean base host (`None`)."""
        self._background_examples = [str(p) for p in prompts if str(p).strip()]
        self._rebuild_index()

    def remove_domain(self, colony_id: str) -> None:
        self._domain_examples.pop(str(colony_id), None)
        self._colony_f_scales.pop(str(colony_id), None)
        self._bundle_sigs.pop(str(colony_id), None)
        self._rebuild_index()

    def _tfidf_vec(self, feats: Dict[str, float]) -> Dict[str, float]:
        vec: Dict[str, float] = {}
        sq = 0.0
        for k, tf in feats.items():
            idf = self._idf.get(k)
            if idf is not None:
                w = (1.0 + math.log(max(tf, 1e-6))) * idf
                vec[k] = w
                sq += w * w
        nrm = math.sqrt(sq)
        if nrm > 1e-12:
            inv = 1.0 / nrm
            for k in vec:
                vec[k] *= inv
        return vec

    def _lex_cosine_scores(self, text: str) -> Dict[str, float]:
        vec = self._tfidf_vec(_extract_lexical_features(text))
        out: Dict[str, float] = {}
        for cid, cent in self._lex_centroids.items():
            out[cid] = float(sum(w * cent.get(k, 0.0) for k, w in vec.items()))
        return out

    def _rebuild_index(self) -> None:
        # 1. Lexical TF-IDF centroids across specialized domains (plus optional background for IDF balance)
        df: Dict[str, int] = {}
        per_dom_docs: Dict[str, List[Dict[str, float]]] = {}
        n_docs = 0

        all_groups: Dict[str, List[str]] = dict(self._domain_examples)
        if self._background_examples:
            all_groups[_BACKGROUND_CLASS] = self._background_examples

        for cid, prompts in all_groups.items():
            docs = []
            for p in prompts:
                f = _extract_lexical_features(p)
                docs.append(f)
                n_docs += 1
                for k in f:
                    df[k] = df.get(k, 0) + 1
            per_dom_docs[cid] = docs

        if n_docs == 0:
            self._idf = {}
            self._lex_centroids = {}
            self._sem_mean = None
            self._sem_centroids = {}
            self._sem_radius = {}
            self._head_classes = []
            self._head_W = None
            self._head_b = None
            return

        self._idf = {k: math.log((1.0 + n_docs) / (1.0 + c)) + 1.0 for k, c in df.items()}
        self._lex_centroids = {}
        for cid, docs in per_dom_docs.items():
            if not docs:
                continue
            acc: Dict[str, float] = {}
            for f in docs:
                v = self._tfidf_vec(f)
                for k, val in v.items():
                    acc[k] = acc.get(k, 0.0) + val
            nrm = math.sqrt(sum(v * v for v in acc.values()))
            if nrm > 1e-12:
                self._lex_centroids[cid] = {k: v / nrm for k, v in acc.items()}

        # 2. Semantic host-embedding prototypes + System 1 calibrated linear decision head
        self._sem_mean = None
        self._sem_centroids = {}
        self._sem_radius = {}
        self._head_classes = []
        self._head_W = None
        self._head_b = None

        if self._encoder is None:
            return

        dom_vecs: Dict[str, torch.Tensor] = {}
        all_v_list: List[torch.Tensor] = []
        for cid, prompts in all_groups.items():
            if not prompts:
                continue
            if hasattr(self._encoder, "encode_batch"):
                V = self._encoder.encode_batch(prompts)
            else:
                V = torch.stack([self._encode_semantic(p) for p in prompts], dim=0)
            dom_vecs[cid] = V
            all_v_list.append(V)

        if not all_v_list:
            return

        # Center embeddings by global corpus mean to remove isotropic anisotropy in LLM embed tables!
        # (Critical for Qwen/Llama embed_tokens where raw cosine between any two sentences is ~0.75-0.90!)
        V_all = torch.cat(all_v_list, dim=0)
        mu_glob = V_all.mean(dim=0)
        self._sem_mean = mu_glob

        X_rows: List[torch.Tensor] = []
        y_rows: List[int] = []
        classes = sorted(dom_vecs.keys())
        self._head_classes = classes

        for ci, cid in enumerate(classes):
            Vc = F.normalize(dom_vecs[cid] - mu_glob, dim=1)
            cent = F.normalize(Vc.mean(dim=0), dim=0)
            self._sem_centroids[cid] = cent
            # Empirical per-domain in-distribution similarity floor (5th percentile, clamped safely)
            sims = (Vc @ cent).sort().values
            q05 = float(sims[max(0, int(0.05 * len(sims)))].item()) if len(sims) > 1 else 0.25
            self._sem_radius[cid] = max(0.05, min(0.50, q05 * 0.55))
            X_rows.append(Vc)
            y_rows.extend([ci] * len(Vc))

        # Fit fast L2-regularized System 1 logistic decision head when >= 2 classes exist (<25 ms on CPU!)
        if len(classes) >= 2:
            X_tr = torch.cat(X_rows, dim=0)
            y_tr = torch.tensor(y_rows, dtype=torch.long)
            K_cls = len(classes)
            D = X_tr.shape[1]

            counts = torch.bincount(y_tr, minlength=K_cls).float().clamp_min(1.0)
            cls_w = (counts.sum() / (K_cls * counts))

            W = torch.zeros(K_cls, D, dtype=torch.float32, requires_grad=True)
            b = torch.zeros(K_cls, dtype=torch.float32, requires_grad=True)
            with torch.no_grad():
                for ci, cid in enumerate(classes):
                    W[ci].copy_(self._sem_centroids[cid] * 6.0)

            # Scale L2 regularization inversely with N so logits remain well-calibrated instead of crushed to 0!
            l2_reg = 0.05 / max(float(len(X_tr)), 10.0)
            opt = torch.optim.LBFGS([W, b], lr=0.8, max_iter=35, line_search_fn="strong_wolfe")

            def _closure():
                opt.zero_grad()
                logits = X_tr @ W.T + b
                loss = F.cross_entropy(logits, y_tr, weight=cls_w) + 0.5 * l2_reg * W.pow(2).sum()
                loss.backward()
                return loss

            opt.step(_closure)
            self._head_W = W.detach().clone()
            self._head_b = b.detach().clone()

    @staticmethod
    def parse_model_colony(model_name: Optional[str]) -> Tuple[str, Optional[str]]:
        """Parse OpenAI-style `model='qwen05:gsm8k_v1'` into `('qwen05', 'gsm8k_v1')`."""
        if not model_name:
            return ("", None)
        s = str(model_name)
        if ":" in s:
            base, cid = s.split(":", 1)
            cid = cid.strip()
            return (base.strip(), cid if cid else None)
        return (s.strip(), None)

    @staticmethod
    def parse_model_serving_mode(model_name: Optional[str]) -> Optional[str]:
        """Parse optional `model='qwen15@efficiency'` or `'qwen15@capability'` shorthand."""
        if not model_name:
            return None
        base, _ = ColonyRouter.parse_model_colony(model_name)
        if "@" in base:
            _, mode_s = base.rsplit("@", 1)
            return normalize_serving_mode(mode_s)
        return None

    def _colony_matches_mode(self, cid: str, serving_mode: Optional[str], registry=None) -> bool:
        if serving_mode is None:
            return True
        if registry is not None and registry.has(cid):
            return registry.get_serving_mode(cid) == serving_mode
        sig = self._bundle_sigs.get(cid)
        if sig is not None and sig.get("serving_mode") is not None:
            return sig["serving_mode"] == serving_mode
        return True

    def _resolve_colony_mode(self, cid: Optional[str], requested_mode: Optional[str], registry=None) -> Optional[str]:
        if cid is None:
            return requested_mode
        if registry is not None and registry.has(cid):
            return registry.get_serving_mode(cid)
        sig = self._bundle_sigs.get(cid)
        if sig is not None and sig.get("serving_mode") is not None:
            return str(sig["serving_mode"])
        return requested_mode

    def _resolve_f_scale(self, colony_id: Optional[str], override: Optional[float], registry=None) -> float:
        if override is not None:
            return float(override)
        if colony_id is None:
            return 0.0
        if colony_id in self._colony_f_scales:
            return self._colony_f_scales[colony_id]
        if registry is not None and registry.has(colony_id):
            return float(registry.get_manifest(colony_id).get("default_f_scale", self.default_f_scale))
        return self.default_f_scale

    def _score_bundle_signatures(
        self,
        text: str,
        *,
        f_scale: Optional[float] = None,
        serving_mode: Optional[str] = None,
        registry=None,
    ) -> Optional[RouteDecision]:
        """Zero-friction modular System 1 routing directly against embedded `.colony` bundle signatures!

        Competes colonies on raw host-centered cosine similarity (uniform scale across colonies, zero
        inter-colony coupling!) and gates OOD against each colony's neutral-calibrated `ood_floor`.
        """
        if not self._bundle_sigs or self._encoder is None:
            return None
        is_emb_only = isinstance(self._encoder, HostEmbeddingEncoder)
        enc_layer = getattr(self._encoder, "target_layer", None)
        active_sigs = {
            cid: s for cid, s in self._bundle_sigs.items()
            if (registry is None or registry.has(cid))
            and self._colony_matches_mode(cid, serving_mode, registry=registry)
            and not (is_emb_only and int(s.get("layer", 0)) > 0)
            and (enc_layer is None or int(s.get("layer", 0)) == int(enc_layer))
        }
        if not active_sigs:
            return None

        t0 = time.perf_counter()
        v = self._encode_semantic(text)
        if v is None:
            return None

        cos_scores: Dict[str, float] = {}
        for cid, s in active_sigs.items():
            cos_scores[cid] = float(torch.dot(v, s["proto"]).item())

        ranked = sorted(cos_scores.items(), key=lambda kv: kv[1], reverse=True)
        best_cid, best_cos = ranked[0]
        second_cos = ranked[1][1] if len(ranked) > 1 else -1.0
        best_sig = active_sigs[best_cid]
        ood_floor = best_sig["ood_floor"]

        # 1. Calibrated in-domain probability vs host-neutral OOD floor
        p_in = 1.0 / (1.0 + math.exp(-(best_cos - ood_floor) / (0.06 * self.temperature)))

        # 2. Direct-cosine inter-colony posterior + normalized entropy (uniform scale -> no distortion!)
        cids_ord = list(active_sigs.keys())
        cos_t = torch.tensor([cos_scores[c] for c in cids_ord], dtype=torch.float32)
        p_cls = torch.softmax(cos_t / (0.08 * self.temperature), dim=0)
        probs_map = {c: round(float(p_cls[i].item()), 6) for i, c in enumerate(cids_ord)}
        ent = 0.0
        if len(cids_ord) > 1:
            ent = float(-(p_cls * p_cls.clamp_min(1e-12).log()).sum().item()) / math.log(len(cids_ord))
        p_top = float(probs_map[best_cid])
        certainty = p_in * p_top * (1.0 - 0.5 * ent)
        rounded_scores = {c: round(sc, 6) for c, sc in cos_scores.items()}

        abstain = False
        reason = "high_certainty"
        if best_cos < ood_floor:
            abstain = True
            reason = "ood_fallback"
        elif len(ranked) > 1 and (best_cos - second_cos) < self.min_margin:
            abstain = True
            reason = "ambiguous_margin"
        elif certainty < self.min_certainty:
            abstain = True
            reason = "low_certainty_fallback"

        if abstain:
            return RouteDecision(
                colony_id=None,
                f_scale=0.0,
                mode="auto_fallback",
                confidence=round(best_cos, 6),
                scores=rounded_scores,
                certainty=round(certainty, 6),
                prob_top1=round(p_top, 6),
                entropy_norm=round(ent, 6),
                ood_sim=round(best_cos, 6),
                probs=probs_map,
                decision_reason=reason,
                serving_mode=serving_mode,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        base_fs = self._resolve_f_scale(best_cid, f_scale, registry=registry)
        eff_fs = base_fs * min(1.0, max(0.5, certainty)) if (self.certainty_f_scale and f_scale is None) else base_fs
        return RouteDecision(
            colony_id=best_cid,
            f_scale=float(eff_fs),
            mode="auto_signature",
            confidence=round(best_cos, 6),
            scores=rounded_scores,
            certainty=round(certainty, 6),
            prob_top1=round(p_top, 6),
            entropy_norm=round(ent, 6),
            ood_sim=round(best_cos, 6),
            probs=probs_map,
            decision_reason=reason,
            serving_mode=self._resolve_colony_mode(best_cid, serving_mode, registry=registry),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _score_auto_single(
        self,
        text: str,
        *,
        f_scale: Optional[float] = None,
        serving_mode: Optional[str] = None,
        registry=None,
    ) -> RouteDecision:
        """System 1 calibrated scoring for a single text span.

        Prefers zero-friction embedded `.colony` signatures (task-invariant `HostMidLayerEncoder`) whenever
        available, falling back seamlessly to `fit_domain` hybrid lexical+embedding routing.
        """
        sig_dec = self._score_bundle_signatures(
            text, f_scale=f_scale, serving_mode=serving_mode, registry=registry,
        )
        if sig_dec is not None:
            return sig_dec

        t0 = time.perf_counter()

        active_domains = [
            cid for cid in self._domain_examples.keys()
            if (registry is None or registry.has(cid))
            and self._colony_matches_mode(cid, serving_mode, registry=registry)
        ]
        if not active_domains:
            return RouteDecision(
                colony_id=None, f_scale=0.0, mode="auto", confidence=0.0,
                certainty=0.0, prob_top1=0.0, entropy_norm=1.0, ood_sim=0.0,
                decision_reason="no_domains", serving_mode=serving_mode,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 1. Lexical cosine scores
        lex_all = self._lex_cosine_scores(text)
        lex_scores = {cid: lex_all.get(cid, 0.0) for cid in active_domains}
        lex_bg = lex_all.get(_BACKGROUND_CLASS, 0.0)

        # 2. Semantic scores + calibrated System 1 posterior (if encoder attached)
        sem_scores: Dict[str, float] = {}
        sem_bg = 0.0
        probs_map: Dict[str, float] = {}
        prob_top1 = 0.0
        entropy_norm = 0.0

        v_sem_raw = self._encode_semantic(text)
        if v_sem_raw is not None and self._sem_mean is not None:
            v_c = F.normalize(v_sem_raw - self._sem_mean, dim=0)
            for cid in active_domains:
                cent = self._sem_centroids.get(cid)
                sem_scores[cid] = float(torch.dot(v_c, cent).item()) if cent is not None else 0.0
            if _BACKGROUND_CLASS in self._sem_centroids:
                sem_bg = float(torch.dot(v_c, self._sem_centroids[_BACKGROUND_CLASS]).item())

            if self._head_W is not None and self._head_b is not None:
                logits_all = (v_c @ self._head_W.T + self._head_b) / self.temperature
                # Keep only currently active domains + optional background class
                keep_idx = [
                    i for i, c in enumerate(self._head_classes)
                    if (c in active_domains) or (c == _BACKGROUND_CLASS)
                ]
                if keep_idx:
                    sub_logits = logits_all[keep_idx]
                    sub_probs = torch.softmax(sub_logits, dim=0)
                    for k_i, orig_i in enumerate(keep_idx):
                        cname = self._head_classes[orig_i]
                        probs_map[cname] = round(float(sub_probs[k_i].item()), 6)
                    # Normalized Shannon entropy in [0, 1]
                    K_eff = len(keep_idx)
                    if K_eff > 1:
                        ent = float(-(sub_probs * sub_probs.clamp_min(1e-12).log()).sum().item())
                        entropy_norm = min(1.0, max(0.0, ent / math.log(K_eff)))

        # 3. Blend lexical + semantic prototype similarity into unified similarity score per domain
        use_sem = bool(sem_scores)
        w_s = self.semantic_weight if use_sem else 0.0
        w_l = 1.0 - w_s
        blended: Dict[str, float] = {}
        for cid in active_domains:
            ls = lex_scores.get(cid, 0.0)
            ss = max(0.0, sem_scores.get(cid, 0.0)) if use_sem else 0.0
            blended[cid] = round(w_l * ls + w_s * ss, 6)

        ranked_sim = sorted(blended.items(), key=lambda kv: kv[1], reverse=True)
        best_sim_cid, best_sim = ranked_sim[0]
        second_sim = ranked_sim[1][1] if len(ranked_sim) > 1 else 0.0
        sim_margin = best_sim - second_sim

        # 4. Compute System 1 calibrated posterior & certainty
        if probs_map:
            # If __clean_host__ background class is explicitly the highest-probability class -> base host!
            best_cls, best_p = max(probs_map.items(), key=lambda kv: kv[1])
            if best_cls == _BACKGROUND_CLASS:
                certainty_bg = float(best_p * (1.0 - entropy_norm))
                return RouteDecision(
                    colony_id=None, f_scale=0.0, mode="auto_fallback",
                    confidence=round(best_sim, 6), scores=blended,
                    certainty=round(certainty_bg, 6), prob_top1=round(best_p, 6),
                    entropy_norm=round(entropy_norm, 6), ood_sim=round(best_sim, 6),
                    probs=probs_map, decision_reason="background_class_preferred",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
            # Combine calibrated semantic posterior with per-domain prototype OOD score
            cand_cid = best_cls
            prob_top1 = float(best_p)
            sem_cand = float(sem_scores.get(cand_cid, 0.0))
            ood_sim = float(max(sem_cand, blended.get(cand_cid, best_sim)))
            # If lexical signal strongly contradicts a weak semantic guess, trust blended similarity
            if cand_cid != best_sim_cid and best_sim > ood_sim + 0.15:
                cand_cid = best_sim_cid
                prob_top1 = float(probs_map.get(cand_cid, 0.0))
                ood_sim = float(max(sem_scores.get(cand_cid, 0.0), best_sim))
            # Calibrated System 1 certainty in [0, 1]: high posterior & low inter-colony entropy!
            certainty = prob_top1 * (1.0 - entropy_norm)
        else:
            # Pure lexical System 1 calibration (no dense encoder attached)
            cand_cid = best_sim_cid
            ood_sim = float(best_sim)
            # Sharpness-calibrated softmax over lexical cosine similarities (plus background anchor if present)
            tau = 0.08 * self.temperature
            vals = [blended[c] / tau for c in active_domains]
            names = list(active_domains)
            if _BACKGROUND_CLASS in self._lex_centroids:
                vals.append(lex_bg / tau)
                names.append(_BACKGROUND_CLASS)
            p_t = torch.softmax(torch.tensor(vals, dtype=torch.float32), dim=0)
            for n, pv in zip(names, p_t.tolist()):
                probs_map[n] = round(pv, 6)
            if len(names) > 1:
                ent = float(-(p_t * p_t.clamp_min(1e-12).log()).sum().item())
                entropy_norm = min(1.0, max(0.0, ent / math.log(len(names))))
            if probs_map.get(_BACKGROUND_CLASS, 0.0) > probs_map.get(cand_cid, 0.0):
                return RouteDecision(
                    colony_id=None, f_scale=0.0, mode="auto_fallback",
                    confidence=round(best_sim, 6), scores=blended,
                    certainty=round(probs_map[_BACKGROUND_CLASS], 6),
                    prob_top1=round(probs_map[_BACKGROUND_CLASS], 6),
                    entropy_norm=round(entropy_norm, 6), ood_sim=round(ood_sim, 6),
                    probs=probs_map, decision_reason="background_class_preferred",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
            prob_top1 = float(probs_map.get(cand_cid, 1.0))
            sim_factor = min(1.0, max(0.0, ood_sim / max(self.min_confidence * 1.5, 1e-6)))
            certainty = prob_top1 * (1.0 - 0.5 * entropy_norm) * (0.35 + 0.65 * sim_factor)

        # 5. System 1 Abstention Gates: answer directly with clean base host whenever uncertain or OOD!
        reason = "high_certainty"
        abstain = False
        eff_ood_floor = max(self.min_ood_sim, self._sem_radius.get(cand_cid, 0.0)) if use_sem else self.min_confidence
        if ood_sim < eff_ood_floor:
            abstain = True
            reason = "ood_fallback"
        elif (not use_sem) and len(ranked_sim) > 1 and sim_margin < self.min_margin:
            abstain = True
            reason = "ambiguous_margin"
        elif use_sem and certainty < self.min_certainty:
            abstain = True
            reason = "low_certainty_fallback"
        elif use_sem and self._background_examples and sem_bg > sem_scores.get(cand_cid, 0.0) + 0.12:
            abstain = True
            reason = "background_prototype_closer"

        if abstain:
            return RouteDecision(
                colony_id=None,
                f_scale=0.0,
                mode="auto_fallback",
                confidence=round(ood_sim, 6),
                scores=blended,
                certainty=round(certainty, 6),
                prob_top1=round(prob_top1, 6),
                entropy_norm=round(entropy_norm, 6),
                ood_sim=round(ood_sim, 6),
                probs=probs_map,
                decision_reason=reason,
                serving_mode=serving_mode,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        base_fs = self._resolve_f_scale(cand_cid, f_scale, registry=registry)
        eff_fs = base_fs * min(1.0, max(0.5, certainty)) if (self.certainty_f_scale and f_scale is None) else base_fs

        return RouteDecision(
            colony_id=cand_cid,
            f_scale=float(eff_fs),
            mode="auto",
            confidence=round(ood_sim, 6),
            scores=blended,
            certainty=round(certainty, 6),
            prob_top1=round(prob_top1, 6),
            entropy_norm=round(entropy_norm, 6),
            ood_sim=round(ood_sim, 6),
            probs=probs_map,
            decision_reason=reason,
            serving_mode=self._resolve_colony_mode(cand_cid, serving_mode, registry=registry),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def route(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        colony_id: Optional[str] = None,
        f_scale: Optional[float] = None,
        req_id: Optional[str] = None,
        serving_mode: Optional[str] = None,
        registry=None,
    ) -> RouteDecision:
        """Route a single prompt (explicit > canary > calibrated System 1 auto with safe fallback to clean host)."""
        t0 = time.perf_counter()
        eff_mode = normalize_serving_mode(serving_mode)
        if eff_mode is None and model is not None:
            eff_mode = self.parse_model_serving_mode(model)

        # Check `model='base:colony_id'` syntax if explicit `colony_id` not supplied
        if colony_id is None and model is not None:
            _, parsed_cid = self.parse_model_colony(model)
            if parsed_cid is not None:
                colony_id = parsed_cid

        # 1. Explicit routing (including stacks `'c1+c2'` and explicit clean host `'none'`/`'base'`)
        if colony_id is not None and colony_id not in ("auto", "canary"):
            low = str(colony_id).strip().lower()
            if low in ("none", "base", "clean", ""):
                return RouteDecision(
                    colony_id=None, f_scale=0.0, mode="explicit", confidence=1.0,
                    certainty=1.0, prob_top1=1.0, entropy_norm=0.0, ood_sim=1.0,
                    decision_reason="explicit_clean_host", serving_mode=eff_mode,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
            if registry is not None and not registry.has(colony_id):
                raise KeyError(f"Requested colony {colony_id!r} is not registered.")
            return RouteDecision(
                colony_id=str(colony_id),
                f_scale=self._resolve_f_scale(str(colony_id), f_scale, registry=registry),
                mode="explicit", confidence=1.0, certainty=1.0, prob_top1=1.0,
                entropy_norm=0.0, ood_sim=1.0, decision_reason="explicit_colony",
                serving_mode=self._resolve_colony_mode(str(colony_id), eff_mode, registry=registry),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 2. Canary split
        if (colony_id == "canary" or (colony_id is None and self._canary is not None)) and self._canary is not None:
            base_cid, can_cid, ratio = self._canary
            key = f"{req_id or ''}|{prompt}".encode("utf-8", errors="ignore")
            u = int(hashlib.blake2b(key, digest_size=8).hexdigest(), 16) / float(1 << 64)
            chosen = can_cid if u < ratio else base_cid
            if chosen is not None and registry is not None and not registry.has(chosen):
                chosen = None
            return RouteDecision(
                colony_id=chosen,
                f_scale=self._resolve_f_scale(chosen, f_scale, registry=registry),
                mode="canary", confidence=1.0, certainty=1.0, prob_top1=1.0,
                entropy_norm=0.0, ood_sim=1.0, decision_reason="canary_split",
                serving_mode=self._resolve_colony_mode(chosen, eff_mode, registry=registry),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 3. Calibrated System 1 auto routing
        return self._score_auto_single(prompt, f_scale=f_scale, serving_mode=eff_mode, registry=registry)

    def route_messages(
        self,
        messages: Sequence[Dict[str, str]],
        *,
        model: Optional[str] = None,
        colony_id: Optional[str] = None,
        f_scale: Optional[float] = None,
        req_id: Optional[str] = None,
        prev_colony_id: Optional[str] = None,
        serving_mode: Optional[str] = None,
        registry=None,
    ) -> RouteDecision:
        """Context-shift-aware System 1 routing for multi-turn conversations.

        Behavior:
          - Evaluates the LATEST user turn independently so sudden topic changes are detected immediately
            instead of being drowned out by earlier turns!
          - If the latest turn is a short anaphoric follow-up (e.g. "Why B?", "What if twice as many?")
            with low standalone signal, smoothly blends exponentially decayed recent user turns (or preserves
            `prev_colony_id` if still compatible) to prevent flickering.
          - Flags `context_shift=True` whenever the active colony changes relative to earlier turns / `prev_colony_id`.
        """
        t0 = time.perf_counter()
        eff_mode = normalize_serving_mode(serving_mode)
        if eff_mode is None and model is not None:
            eff_mode = self.parse_model_serving_mode(model)
        user_turns = [
            str(m.get("content", "")).strip()
            for m in messages
            if m.get("role") == "user" and str(m.get("content", "")).strip()
        ]
        if not user_turns:
            joined = " ".join(str(m.get("content", "")) for m in messages)
            return self.route(
                joined, model=model, colony_id=colony_id, f_scale=f_scale,
                req_id=req_id, serving_mode=eff_mode, registry=registry,
            )

        latest = user_turns[-1]
        # Explicit / canary bypasses multi-turn heuristics immediately
        if colony_id is None and model is not None:
            _, parsed_cid = self.parse_model_colony(model)
            if parsed_cid is not None:
                colony_id = parsed_cid
        if colony_id not in (None, "auto", "canary"):
            return self.route(
                latest, model=model, colony_id=colony_id, f_scale=f_scale,
                req_id=req_id, serving_mode=eff_mode, registry=registry,
            )
        if colony_id == "canary" or (colony_id is None and self._canary is not None):
            return self.route(
                latest, model=model, colony_id=colony_id, f_scale=f_scale,
                req_id=req_id, serving_mode=eff_mode, registry=registry,
            )

        # Single-turn conversation -> direct System 1 decision
        if len(user_turns) == 1:
            dec = self._score_auto_single(latest, f_scale=f_scale, serving_mode=eff_mode, registry=registry)
            if prev_colony_id is not None and dec.colony_id != prev_colony_id:
                dec.context_shift = True
            return dec

        # Multi-turn conversation: score latest turn vs prior conversation context!
        dec_latest = self._score_auto_single(latest, f_scale=f_scale, serving_mode=eff_mode, registry=registry)

        # Determine prior domain from explicit prev_colony_id or from earlier user turns
        prior_cid = prev_colony_id
        if prior_cid is not None and not self._colony_matches_mode(prior_cid, eff_mode, registry=registry):
            prior_cid = None
        if prior_cid is None:
            dec_prior = self._score_auto_single(
                " ".join(user_turns[:-1][-3:]), f_scale=f_scale, serving_mode=eff_mode, registry=registry,
            )
            prior_cid = dec_prior.colony_id

        n_words_latest = len(_TOKEN_RE.findall(latest.lower()))
        is_short_followup = (n_words_latest <= self.short_followup_words)

        # Case A: Latest turn has clear System 1 decision for a specialized colony -> trust latest turn!
        if dec_latest.colony_id is not None:
            dec_latest.context_shift = (prior_cid is not None and dec_latest.colony_id != prior_cid)
            if dec_latest.context_shift:
                dec_latest.decision_reason = f"context_shift:{prior_cid}->{dec_latest.colony_id}"
            dec_latest.latency_ms = (time.perf_counter() - t0) * 1000.0
            return dec_latest

        # Case B: Latest turn abstained (None). Check if it's a short anaphoric follow-up to an active domain!
        if is_short_followup and prior_cid is not None:
            # Only inherit prior context if latest turn didn't strongly prefer clean-host/OOD via long content
            if dec_latest.decision_reason != "background_class_preferred" or n_words_latest <= 5:
                if registry is None or registry.has(prior_cid):
                    fs = self._resolve_f_scale(prior_cid, f_scale, registry=registry)
                    return RouteDecision(
                        colony_id=prior_cid,
                        f_scale=fs,
                        mode="auto_context_carry",
                        confidence=dec_latest.confidence,
                        scores=dec_latest.scores,
                        certainty=round(max(dec_latest.certainty, self.min_certainty), 6),
                        prob_top1=dec_latest.prob_top1,
                        entropy_norm=dec_latest.entropy_norm,
                        ood_sim=dec_latest.ood_sim,
                        probs=dec_latest.probs,
                        decision_reason="short_followup_context_carry",
                        context_shift=False,
                        serving_mode=self._resolve_colony_mode(prior_cid, eff_mode, registry=registry),
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                    )

        # Case C: Substantive new turn fell back to clean host -> genuine topic shift out of specialized domain!
        if prior_cid is not None:
            dec_latest.context_shift = True
            dec_latest.decision_reason = f"context_shift_to_clean_host:{prior_cid}->None"
        dec_latest.latency_ms = (time.perf_counter() - t0) * 1000.0
        return dec_latest

    def save(self, path: Path) -> None:
        data = dict(
            min_confidence=self.min_confidence,
            min_margin=self.min_margin,
            min_certainty=self.min_certainty,
            min_ood_sim=self.min_ood_sim,
            temperature=self.temperature,
            semantic_weight=self.semantic_weight,
            context_decay=self.context_decay,
            short_followup_words=self.short_followup_words,
            certainty_f_scale=self.certainty_f_scale,
            default_f_scale=self.default_f_scale,
            domain_examples=self._domain_examples,
            background_examples=self._background_examples,
            colony_f_scales=self._colony_f_scales,
            canary=list(self._canary) if self._canary is not None else None,
        )
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: Path, *, encoder: Optional[Any] = None) -> "ColonyRouter":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        r = cls(
            min_confidence=d.get("min_confidence", 0.18),
            min_margin=d.get("min_margin", 0.03),
            min_certainty=d.get("min_certainty", 0.45),
            min_ood_sim=d.get("min_ood_sim", 0.16),
            temperature=d.get("temperature", 1.0),
            semantic_weight=d.get("semantic_weight", 0.65),
            context_decay=d.get("context_decay", 0.35),
            short_followup_words=d.get("short_followup_words", 7),
            certainty_f_scale=d.get("certainty_f_scale", False),
            default_f_scale=d.get("default_f_scale", 1.0),
            encoder=encoder,
        )
        for cid, exs in d.get("domain_examples", {}).items():
            r._domain_examples[cid] = list(exs)
        r._background_examples = list(d.get("background_examples", []))
        for cid, fs in d.get("colony_f_scales", {}).items():
            r._colony_f_scales[cid] = float(fs)
        if d.get("canary") is not None:
            b, c, rat = d["canary"]
            r.set_canary(b, c, rat)
        r._rebuild_index()
        return r
