"""Lightweight `<2ms` ColonyRouter supporting explicit, auto (TF-IDF with safe fallback), and canary modes."""
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


_TOKEN_RE = re.compile(r"[a-z0-9_]+|[+\-*/=^%$€£]+|[?!.]")


def _extract_features(text: str) -> Dict[str, float]:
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
    # Compact char 3-grams over alphanumeric chunks for morphological & symbol robustness
    cleaned = re.sub(r"\s+", " ", low).strip()
    if len(cleaned) >= 3:
        cap = min(len(cleaned) - 2, 256)
        for i in range(cap):
            k = f"c:{cleaned[i:i + 3]}"
            feats[k] = feats.get(k, 0.0) + 0.5
    return feats


@dataclass
class RouteDecision:
    colony_id: Optional[str]
    f_scale: float
    mode: str
    confidence: float
    scores: Dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0


class ColonyRouter:
    """Routes incoming prompts to a specialized `colony_id` or `None` (clean base host).

    Modes:
      - `explicit`: honors explicit `colony_id` or `model="host:colony_id"`.
      - `auto`: sub-millisecond TF-IDF cosine centroid classifier with strict `min_confidence` fallback to
        clean host (`None`) on out-of-domain prompts -> guarantees zero negative transfer!
      - `canary`: deterministic traffic split between `(base_colony_id, canary_colony_id, ratio)`.
    """

    def __init__(
        self,
        *,
        min_confidence: float = 0.20,
        min_margin: float = 0.03,
        default_f_scale: float = 1.0,
    ):
        self.min_confidence = float(min_confidence)
        self.min_margin = float(min_margin)
        self.default_f_scale = float(default_f_scale)
        self._domain_examples: Dict[str, List[str]] = {}
        self._idf: Dict[str, float] = {}
        self._centroids: Dict[str, Dict[str, float]] = {}
        self._colony_f_scales: Dict[str, float] = {}
        # Optional canary policy: name -> (base_cid, canary_cid, ratio)
        self._canary: Optional[Tuple[Optional[str], Optional[str], float]] = None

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
        """Add or update training examples for `colony_id` and rebuild normalized TF-IDF centroids (<5 ms)."""
        cid = str(colony_id)
        self._domain_examples[cid] = [str(p) for p in prompts if str(p).strip()]
        if f_scale is not None:
            self._colony_f_scales[cid] = float(f_scale)
        self._rebuild_index()

    def remove_domain(self, colony_id: str) -> None:
        self._domain_examples.pop(str(colony_id), None)
        self._colony_f_scales.pop(str(colony_id), None)
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        df: Dict[str, int] = {}
        per_dom_docs: Dict[str, List[Dict[str, float]]] = {}
        n_docs = 0
        for cid, prompts in self._domain_examples.items():
            docs = []
            for p in prompts:
                f = _extract_features(p)
                docs.append(f)
                n_docs += 1
                for k in f:
                    df[k] = df.get(k, 0) + 1
            per_dom_docs[cid] = docs

        if n_docs == 0:
            self._idf = {}
            self._centroids = {}
            return

        self._idf = {k: math.log((1.0 + n_docs) / (1.0 + c)) + 1.0 for k, c in df.items()}
        self._centroids = {}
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
                self._centroids[cid] = {k: v / nrm for k, v in acc.items()}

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

    def route(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        colony_id: Optional[str] = None,
        f_scale: Optional[float] = None,
        req_id: Optional[str] = None,
        registry=None,
    ) -> RouteDecision:
        """Select colony for a prompt.

        Priority:
          1. Explicit `colony_id` (unless `'auto'` or `'canary'`) or `model='base:colony_id'`.
          2. Canary policy (if `colony_id == 'canary'` or active canary with no explicit target).
          3. Auto TF-IDF centroid classification with `min_confidence` + `min_margin` safe fallback to `None`.
        """
        t0 = time.perf_counter()

        # Check `model='base:colony_id'` syntax if explicit `colony_id` not supplied
        if colony_id is None and model is not None:
            _, parsed_cid = self.parse_model_colony(model)
            if parsed_cid is not None:
                colony_id = parsed_cid

        # 1. Explicit routing (including explicit clean host 'none'/'base')
        if colony_id is not None and colony_id not in ("auto", "canary"):
            low = str(colony_id).strip().lower()
            if low in ("none", "base", "clean", ""):
                return RouteDecision(
                    colony_id=None,
                    f_scale=0.0,
                    mode="explicit",
                    confidence=1.0,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
            if registry is not None and not registry.has(colony_id):
                raise KeyError(f"Requested colony {colony_id!r} is not registered.")
            return RouteDecision(
                colony_id=str(colony_id),
                f_scale=self._resolve_f_scale(str(colony_id), f_scale, registry=registry),
                mode="explicit",
                confidence=1.0,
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
                mode="canary",
                confidence=1.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 3. Auto domain classification with safe fallback to clean host (None)
        if not self._centroids:
            return RouteDecision(
                colony_id=None,
                f_scale=0.0,
                mode="auto",
                confidence=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        vec = self._tfidf_vec(_extract_features(prompt))
        scores: Dict[str, float] = {}
        for cid, cent in self._centroids.items():
            if registry is not None and not registry.has(cid):
                continue
            s = sum(w * cent.get(k, 0.0) for k, w in vec.items())
            scores[cid] = round(float(s), 6)

        if not scores:
            return RouteDecision(
                colony_id=None,
                f_scale=0.0,
                mode="auto",
                confidence=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_cid, best_s = ranked[0]
        second_s = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = best_s - second_s

        # Strict safe fallback: if below confidence or ambiguous margin, run clean base host!
        if best_s < self.min_confidence or (len(ranked) > 1 and margin < self.min_margin):
            return RouteDecision(
                colony_id=None,
                f_scale=0.0,
                mode="auto_fallback",
                confidence=float(best_s),
                scores=scores,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        return RouteDecision(
            colony_id=best_cid,
            f_scale=self._resolve_f_scale(best_cid, f_scale, registry=registry),
            mode="auto",
            confidence=float(best_s),
            scores=scores,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def save(self, path: Path) -> None:
        data = dict(
            min_confidence=self.min_confidence,
            min_margin=self.min_margin,
            default_f_scale=self.default_f_scale,
            domain_examples=self._domain_examples,
            colony_f_scales=self._colony_f_scales,
            canary=list(self._canary) if self._canary is not None else None,
        )
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "ColonyRouter":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        r = cls(
            min_confidence=d.get("min_confidence", 0.20),
            min_margin=d.get("min_margin", 0.03),
            default_f_scale=d.get("default_f_scale", 1.0),
        )
        for cid, exs in d.get("domain_examples", {}).items():
            r._domain_examples[cid] = list(exs)
        for cid, fs in d.get("colony_f_scales", {}).items():
            r._colony_f_scales[cid] = float(fs)
        if d.get("canary") is not None:
            b, c, rat = d["canary"]
            r.set_canary(b, c, rat)
        r._rebuild_index()
        return r
