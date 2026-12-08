"""The host batch: row 0 is the host alone, rows 1..B are the worlds (§7.2).

Every row reads the same task token by token with a static KV cache; the pre-hook of each chosen
down_proj hands the eco rows' activations to the world and adds its perturbation. The host alone
runs in the same batch, so its verdict is computed with exactly the numerics of the worlds.

On CUDA a whole tick - the worlds' decision, the forward with its hooks and everything after it - is one CUDA
Graph (§17.11): the loop only writes the token, its position and the phase, and replays it. A task never waits for
the device either (§17.12): the verdict, the payoff and the payment are computed on it, the end of the answer is seen
one tick late (the GPU always has the next tick queued, and a tick after every world has finished changes nothing),
and what the task leaves for the record is copied out asynchronously and read later, while the next task runs.
"""
import torch
try:
    from transformers import StaticCache
except ImportError:  # older transformers without StaticCache (unit tests on tiny() do not instantiate BatchCache)
    class StaticCache:  # type: ignore[no-redef]
        pass

from .tasks import verdict

Q = 2147483647  # the verdict's hashes: two polynomial hashes modulo the Mersenne prime 2^31 - 1
BASES = (131, 137)
_TABLES = {}  # the verdict's tables per tokenizer, shared by the hosts of one process


class BatchCache(StaticCache):
    """Finished rows write zeros into the cache (their tokens no longer matter)."""

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        mask = self.active[:, None, None, None]
        return super().update(torch.where(mask, key_states, 0.), torch.where(mask, value_states, 0.),
                              layer_idx, cache_kwargs)


def encode(tok, prompt):
    """A task's prompt as the host reads it, under the chat template."""
    out = tok.apply_chat_template([dict(role="user", content=prompt)], tokenize=True, add_generation_prompt=True)
    if not isinstance(out, list):
        if hasattr(out, "get") and "input_ids" in out:
            out = out["input_ids"]
        elif hasattr(out, "ids"):
            out = list(out.ids)
        else:
            out = list(out)
    return out


def cache_length(tok, tasks, max_new):
    """The static cache a stream needs: its longest prompt plus the answer, rounded up to 32. Every forward attends
    over the whole cache, so a cache sized to the stream instead of a fixed 512 is a cheaper forward (§17.11)."""
    longest = max(len(encode(tok, t["prompt"])) for t in tasks)
    return -(-(longest + max_new) // 32) * 32


def text_hash(s):
    """The two hashes of a text and its length in characters: H(a + b) = H(a) * base^len(b) + H(b)."""
    out = []
    for p in BASES:
        h = 0
        for ch in s:
            h = (h * p + ord(ch)) % Q
        out.append(h)
    return out[0], out[1], len(s)


def _pinned(t):
    """An asynchronous copy of a device tensor (or a dict of them) to pinned host memory."""
    if isinstance(t, dict):
        return {k: _pinned(v) for k, v in t.items()}
    if t.device.type != "cuda":
        return t.clone()
    out = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
    out.copy_(t, non_blocking=True)
    return out


def _upload(values, dev, dtype=torch.long):
    """A small host list on the device without waiting for it: from pinned memory, asynchronously."""
    t = torch.tensor(values, dtype=dtype)
    if dev.type != "cuda":
        return t
    return t.pin_memory().to(dev, non_blocking=True)


class Pending:
    """What a task leaves for its record, on its way to the host's memory. result() waits only for this task's
    copies - by then the device is busy with the next one."""

    def __init__(self, host, task, tensors, paid):
        self.host, self.task, self.paid = host, task, paid
        self.cpu = _pinned(tensors)
        self.event = None
        if host.dev.type == "cuda":
            self.event = torch.cuda.Event()
            self.event.record()
        self._result = None

    def ready(self):
        return self.event is None or self.event.query()

    def result(self):
        if self._result is not None:
            return self._result
        if self.event is not None:
            self.event.synchronize()
        host, task, c = self.host, self.task, self.cpu
        B = host.world.B
        stops = set(host.stops_list)
        texts = []
        for row in c["out"].tolist():
            kept = []
            for n in row:
                if n < 0 or n in stops:
                    break
                kept.append(n)
            texts.append(host.tok.decode(kept, skip_special_tokens=True).strip())
        rec = dict(texts_all=texts, margin_all=c["margin"].tolist(),
                   extra={k: v for k, v in c.items() if k not in ("out", "ok", "margin", "payoff")})
        if "ok" in c:
            ok = [bool(v) for v in c["ok"].tolist()]
            if host.verify:  # the device's verdict against the text's (§17.12)
                cpu = [verdict(t, task["answer"]) for t in texts]
                if cpu != ok:
                    raise AssertionError(f"device verdict {ok} != text verdict {cpu} for {texts!r}")
            base, worlds, twins = ok[0], ok[1:B + 1], ok[B + 1:]
            rec |= dict(task=task.get("id"), family=task.get("family"), answer=task["answer"], base=texts[0],
                        base_ok=base, texts=texts[1:B + 1], ok=worlds, vs_host=[int(v) - int(base) for v in worlds])
            if self.paid:
                rec["payoff"] = c["payoff"].tolist()
            if host.world.twins:
                rec |= dict(twin_texts=texts[B + 1:], twin_ok=twins)
        self._result = rec
        return rec


class Host:
    def __init__(self, model, tokenizer, world, max_len=512, capture=None, verify=False):
        self.model = model.eval().requires_grad_(False)
        self.tok, self.world = tokenizer, world
        self.rows = 1 + world.B * (2 if world.twins else 1)
        self.dev = model.device
        self.max_len = max_len
        self.capture = self.dev.type == "cuda" if capture is None else capture
        # verify: also judge every answer as text on the host and fail if the device's verdict differs
        self.verify = verify
        self.graph = None
        self.token = torch.zeros(self.rows, 1, dtype=torch.long, device=self.dev)
        self.position = torch.zeros(1, dtype=torch.long, device=self.dev)
        self.cache = BatchCache(config=model.config, batch_size=self.rows, max_cache_len=max_len,
                                device=self.dev, dtype=model.dtype)
        self.active = torch.ones(self.rows, dtype=torch.bool, device=self.dev)
        self.cache.active = self.active
        eos = model.generation_config.eos_token_id
        self.stops_list = list(eos) if isinstance(eos, (list, tuple)) else [eos]
        self.stops = torch.tensor(self.stops_list, device=self.dev)
        self.vocab = model.config.vocab_size
        # whether any row still answers, per generation tick, read one tick late (§17.12)
        self._flags = [torch.zeros(1, dtype=torch.bool, pin_memory=self.dev.type == "cuda") for _ in range(2)]
        self.handles = []
        self.bypass, self._prefix, self.prefix_kv = False, None, None
        # several hosts may hang on one model (the probe's branches, §17.11): only the enabled one's hooks act, and a
        # graph is captured with its own hooks alone
        self.enabled = True
        for li, layer in enumerate(world.g.layers):
            def hook(module, inputs, li=li):
                if self.bypass or not self.enabled:  # the shared prefix, read by the host alone (§17.10)
                    return None
                if self.world.fused:  # the round and the bound in two launches, in place (§17.11)
                    self.world.hook(li, inputs[0])
                    return None
                h = inputs[0]
                d = self.world.perturb(li, h[1:, -1])
                h = h.clone()
                h[1:, -1] += d.to(h.dtype)
                return (h,)
            self.handles.append(model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(hook))

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def forward(self):
        return self.model(input_ids=self.token, past_key_values=self.cache, use_cache=True,
                          cache_position=self.position).logits[:, -1]

    def tick(self):
        """One tick with the token, its position and the phase already in their buffers: the worlds decide, the host
        reads the token with their hooks, and everything after the forward happens. Returns the logits."""
        self.world.begin()
        logits = self.forward()
        self.world.after_forward()
        return logits

    def _capture(self):
        """One graph for the whole tick (§17.11). Warming it up runs a tick, so the world is put back as it was."""
        before = self.world.state()
        stream = torch.cuda.Stream(device=self.dev)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.tick()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.logits = self.tick()
        self.world.restore(before)

    def prefix(self):
        """The tokens every task begins with: what two different prompts share under the chat template."""
        if self._prefix is None:
            a, b = self.encode("a"), self.encode("b")
            n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            self._prefix = a[:n]
        return self._prefix

    def _prefill(self):
        """Reads the shared prefix once, all rows at once, with no world acting, and keeps its cache (§17.10)."""
        P = len(self.prefix())
        self.cache.reset()
        self.active.fill_(True)
        self.bypass = True
        try:
            ids = torch.tensor(self.prefix(), device=self.dev).expand(self.rows, P)
            self.model(input_ids=ids, past_key_values=self.cache, use_cache=True,
                       cache_position=torch.arange(P, device=self.dev))
        finally:
            self.bypass = False
        self.prefix_kv = [(k[:, :, :P].clone(), v[:, :, :P].clone())
                          for k, v in zip(self.cache.key_cache, self.cache.value_cache)]

    def encode(self, prompt):
        return encode(self.tok, prompt)

    def contrast(self, task):
        """Token ids of the current and the archived value, for the preference of §17.4; None if not a table."""
        if "archived" not in task:
            return None
        cur = self.tok.encode(task["answer"], add_special_tokens=False)
        arch = self.tok.encode(task["archived"], add_special_tokens=False)
        k = next((n for n, (x, y) in enumerate(zip(cur, arch)) if x != y), None)
        return None if k is None else (cur, arch, k)

    # --- the verdict on the device (§17.12) --------------------------------------------------------------------------
    def tables(self):
        """Per token id: whether its text is only whitespace, and the hashes and lengths of its text whole, without
        leading whitespace, without trailing whitespace and without both; and the powers of the hash bases."""
        key = (id(self.tok), self.vocab, str(self.dev))
        if key not in _TABLES:
            n = len(self.tok) if hasattr(self.tok, "__len__") else self.vocab
            n = min(n, self.vocab)
            ids = [[i] for i in range(n)]
            if hasattr(self.tok, "batch_decode"):
                texts = self.tok.batch_decode(ids, skip_special_tokens=True)
            else:
                texts = [self.tok.decode(i, skip_special_tokens=True) for i in ids]
            texts += [""] * (self.vocab - n)  # rows of the embedding no token names read as nothing
            ws = torch.tensor([t.strip() == "" for t in texts])
            h = torch.tensor([[text_hash(v) for v in (t, t.lstrip(), t.rstrip(), t.strip())] for t in texts])
            longest = int(h[:, :, 2].max())
            pw = torch.ones(longest + 1, 2, dtype=torch.long)
            for j, p in enumerate(BASES):
                for m in range(1, longest + 1):
                    pw[m, j] = pw[m - 1, j] * p % Q
            _TABLES[key] = (ws.to(self.dev), h.to(self.dev), pw.to(self.dev))
        return _TABLES[key]

    def judge(self, out, answer):
        """The verdict of §7.4 for every row, on the device: the text before the first stop, stripped, is exactly the
        answer. The stripped text is hashed by composing the tokens from the first with any non-whitespace to the last
        (the first without its leading whitespace, the last without its trailing); out (rows, max_new), -1 unwritten;
        answer: its (hash, hash, length) on the device."""
        ws, H, PW = self.tables()
        R, K = out.shape
        stop = (out < 0) | (out[..., None] == self.stops).any(-1)
        valid = (~stop).long().cumprod(1).bool()
        ids = out.clamp(0, self.vocab - 1)
        content = valid & ~ws[ids]
        pos = torch.arange(K, device=self.dev)
        has = content.any(1)
        f = torch.where(content, pos, K).min(1).values
        last = torch.where(content, pos, -1).max(1).values
        h1 = torch.zeros(R, dtype=torch.long, device=self.dev)
        h2, n = torch.zeros_like(h1), torch.zeros_like(h1)
        for k in range(K):
            first, end = f == k, last == k
            variant = torch.where(first & end, 3, torch.where(first, 1, torch.where(end, 2, 0)))
            e = H[ids[:, k], variant]
            inc = has & (k >= f) & (k <= last)
            h1 = torch.where(inc, (h1 * PW[e[:, 2], 0] + e[:, 0]) % Q, h1)
            h2 = torch.where(inc, (h2 * PW[e[:, 2], 1] + e[:, 1]) % Q, h2)
            n = torch.where(inc, n + e[:, 2], n)
        return has & (h1 == answer[0]) & (h2 == answer[1]) & (n == answer[2])

    # --- a task ---------------------------------------------------------------------------------------------------
    @torch.inference_mode()
    def launch(self, task, max_new=8, on_tick=None, pay=True, meanwhile=None, fetch=None, force=False):
        """One task for every row (row 0: the host alone), without waiting for the device: the ticks are queued, the
        verdict judged and, if pay, the worlds paid counterfactually on it (§7.2: against each world's twin or the
        host alone). meanwhile() runs once the prompt's ticks are queued (the device has ~a second of work); fetch()
        returns device tensors to keep with the task's record. self.margin holds, per row, logit(current) -
        logit(archived) at the first position where the two values differ, for rows whose answer so far is their
        common prefix (NaN otherwise). on_tick(t) runs after each tick is queued. force: the two values' common prefix
        is read after the prompt, as if every row had answered it, so that every row has the margin at its first
        generated token (SPEC-COLONIA-HUESPED §17; the answer then is not a free one, and is not judged)."""
        ids = self.encode(task["prompt"])
        contrast = self.contrast(task)
        if force:
            if contrast is None:
                raise ValueError("a forced margin needs a table task")
            ids = ids + contrast[0][:contrast[2]]
            pay = False
        T = len(ids)
        if T + max_new > self.max_len:
            raise ValueError("Task longer than the cache")
        w = self.world
        self.active.fill_(True)
        w.running = self.active[1:w.B + 1]
        if w.twins:
            w.twin_running = self.active[w.B + 1:]
        if self.capture and self.graph is None:
            self.token.zero_()
            self.position.zero_()
            self._capture()
        # the shared prefix (§17.10): read once, then every task starts from its cache at its first own token
        P = len(self.prefix()) if w.ph.system_prefix == "cached" else 0
        start = P if 0 < P < T and ids[:P] == self.prefix() else 0
        if start and self.prefix_kv is None:
            self._prefill()
        self.active.fill_(True)
        self.cache.reset()
        if start:
            for (k, v), (pk, pv) in zip(zip(self.cache.key_cache, self.cache.value_cache), self.prefix_kv):
                k[:, :, :start].copy_(pk)
                v[:, :, :start].copy_(pv)
        out = torch.full((self.rows, max_new), -1, device=self.dev, dtype=torch.long)
        prompt = _upload(ids, self.dev)
        answer = _upload(text_hash(task["answer"]), self.dev) if task.get("answer") is not None and not force             else None
        if contrast is not None:
            cur, arch, kc = contrast
            if force:  # the prefix was read with the prompt: the values differ at the first generated token
                cur, arch, kc = cur[kc:], arch[kc:], 0
            prefix_ids = _upload(cur[:kc], self.dev)
        self.token[:, 0] = prompt[start]
        self.margin = torch.full((self.rows,), float("nan"), device=self.dev)
        w.published.zero_()  # weight published to the shared state and norm of what was read, over this task
        w.heard.zero_()
        late = []  # (event, flag) of the generation ticks: whether any row still answered after it
        for t in range(start, T + max_new - 1):
            if t == T - 1 and meanwhile is not None:
                meanwhile()
            w.phase = -1. if t < T else 1.
            w.phase_buf.fill_(w.phase)
            self.position.fill_(t)
            if self.graph is not None:
                self.graph.replay()
                logits = self.logits
            else:
                logits = self.tick()
            if on_tick is not None:
                on_tick(t)
            if t < T - 1:
                self.token[:, 0] = prompt[t + 1]
                continue
            col = t - (T - 1)
            if contrast is not None and col == kc:
                same = (out[:, :kc] == prefix_ids).all(1) if kc else self.active.clone()
                pref = logits[:, cur[kc]].float() - logits[:, arch[kc]].float()
                self.margin = torch.where(same & self.active, pref, self.margin)
            nxt = logits.argmax(1)
            out[:, col] = torch.where(self.active, nxt, out[:, col])
            done = torch.isin(nxt, self.stops) | (col == max_new - 1)
            self.active &= ~done
            self.token[:, 0] = nxt
            if self.dev.type != "cuda":
                if not bool(self.active.any()):
                    break
                continue
            # one tick late: this tick is queued, so waiting for the one before never leaves the device idle; a tick
            # queued after every row finished is a no-op (World.after_forward)
            flag = self._flags[col % 2]
            flag.copy_(self.active.any().view(1), non_blocking=True)
            event = torch.cuda.Event()
            event.record()
            late.append((event, flag))
            if len(late) >= 2:
                late[-2][0].synchronize()
                if not bool(late[-2][1][0]):
                    break
        B = w.B
        tensors = dict(out=out, margin=self.margin)
        if answer is not None:
            ok = self.judge(out, answer)
            tensors["ok"] = ok
            if pay:
                okf = ok.long()
                reference = okf[B + 1:] if w.twins else okf[:1].expand(B)
                payoff = okf[1:B + 1] - reference
                w.end_task(payoff)
                tensors["payoff"] = payoff
        elif pay:
            raise ValueError("a task without an answer cannot be paid")
        tensors["published"], tensors["heard"] = w.published, w.heard
        if fetch is not None:
            tensors |= fetch()
        return Pending(self, task, tensors, pay and answer is not None)

    def run(self, task, max_new=8, on_tick=None):
        """One task for every row, unpaid; returns the texts per row (row 0: host alone), waiting for them."""
        return self.launch(task, max_new, on_tick=on_tick, pay=False).result()["texts_all"]

    def step(self, task, max_new=8, on_tick=None):
        """Run a task, pay the worlds counterfactually and return the record of the task, waiting for it. The payoff
        is against each world's twin or against the host alone (§7.2); both are recorded."""
        rec = self.launch(task, max_new, on_tick=on_tick).result()
        return {k: v for k, v in rec.items() if k not in ("texts_all", "margin_all", "extra")}
