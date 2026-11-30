"""deletion@1 with SFT (SPEC-EDICION-PESOS 15.3, WE7): learns which weights of gate_proj to DELETE, as a method program
(SPEC-INVESTIGACION-EXTERNA 8) run by the host's executor under a training profile - never a worker of its own.

    inputs/job.json       its parameters (phase, backend, layers, bounds, init_fraction, epochs, batch, max_length,
                          learning_rate, beta {start, end}, forward, holdout), its seed and limits
    inputs/dataset.jsonl  the dataset's rows: system, user parts, the memory calls and the answer
    JUNIOR_BASE           the start's checkpoint, read-only
    JUNIOR_CHECKPOINT     where it keeps its logits and step to go on from (the same job only)
    out/                  phase "capacity": capacity.json; phase "train": modules.json, each module's indices (I64) and
                          report.json; out/result.json saying its format and products

What it learns: one logit per weight of gate_proj in the layers it is given (the host checks they are past the circuit's).
A weight is deleted where its logit is below zero.

  TWO FORWARD PASSES, the recipe's choice (`forward`). "soft", the published method (Deletion Tuning): each weight times
  sigmoid(beta * logit), beta rising linearly from beta.start to beta.end so the mask hardens as it trains. "hard": the
  mask as it will be served (0 or 1), the gradient passing through that sigmoid (a straight-through estimator). A soft
  mask trains one model and serves another unless beta ends high (a kept weight scaled by 0.6 in training is served at
  1): whichever is chosen, what is MEASURED is the hard mask, and the report says the gap between the two.

  ITS START IS WANDA, PER OUTPUT ROW. |W_ij| * ||X_j|| on the training data itself, compared within each output neuron
  (each row of W), as Wanda does: `init_fraction` of each row's weights start below zero.

  IT STAYS WITHIN ITS BOUNDS. After every step the logits are projected onto the bounds it was given - per module and in
  total, as the host counts them (over the modules it deletes from): where more is deleted than allowed, the deletions
  nearest zero are taken back. Its mask is never past its bounds when the host imports it; the host checks all the same.

  THE MASK IS CHOSEN ON ROWS KEPT APART. A share of the rows (`holdout`, by the seed) is never trained on: at the start and
  at the end of each epoch the hard mask's loss on them is measured (and, training soft, the soft one's: their gap), and
  the mask kept is the one with the lowest hard loss. With no row kept apart, the last one. report.json says each measure,
  the mask chosen and the loss with nothing deleted.

Two backends:
  fake       the harness's imitation: pure Python, deterministic. The "model" is the base's gate_proj matrices; a row's
             inputs are vectors drawn from its answer, one per word; the loss is how much deleting changes the module's
             output on them (||(W * (1 - m)) x||^2), so the gradient keeps what matters - the contract and the arithmetic of
             the mask tested, not a language model.
  qwenputer  torch on the training GPU: the base loaded, every weight frozen, the mask applied to each target gate_proj in
             its forward, the loss the SFT loss on the answer's tokens only. Not yet run on the real machine: its GPU
             execution waits for the GPU isolation test.
"""
import hashlib
import json
import math
import os
import struct
import sys
from array import array

INPUTS, OUT = "inputs", "out"
CHECKPOINT = os.environ.get("JUNIOR_CHECKPOINT") or "checkpoint"
# What a deletion taken back by the projection becomes: kept, at the edge.
EDGE = 1e-6


def read_safetensors(data):
    n = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + n].decode("utf8"))
    header.pop("__metadata__", None)
    return {name: (e["dtype"], list(e["shape"]), data[8 + n + e["data_offsets"][0]:8 + n + e["data_offsets"][1]]) for name, e in header.items()}


def write_indices(path, indices):
    data = array("q", indices).tobytes()
    h = json.dumps({"indices": {"dtype": "I64", "shape": [len(indices)], "data_offsets": [0, len(data)]}}, separators=(",", ":"))
    while (8 + len(h.encode("utf8"))) % 8:
        h += " "
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h.encode("utf8"))) + h.encode("utf8") + data)


def bf16_value(bits):
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def module_name(layer):
    return "model.layers.%d.mlp.gate_proj" % layer


def rows_of():
    with open(os.path.join(INPUTS, "dataset.jsonl"), encoding="utf8") as f:
        return [json.loads(l) for l in f if l.strip()]


def split_rows(rows, share, seed):
    """The rows trained on and the rows kept apart: floor(share * n) of them, chosen by the seed and each row's id. Both in
    the order of that key, never the file's: the same job gives the same sums, batches and mask whatever the order its rows
    came in. Never all of them kept apart."""
    key = lambda i: (hashlib.sha256((str(seed) + "#" + str(rows[i].get("id", i))).encode("utf8")).hexdigest(), i)
    order = sorted(range(len(rows)), key=key)
    k = min(int(math.floor(share * len(rows))), len(rows) - 1) if share > 0 else 0
    return [rows[i] for i in order[max(0, k):]], [rows[i] for i in order[:max(0, k)]]


def emit(products):
    with open(os.path.join(OUT, "result.json"), "w") as f:
        json.dump(products, f, sort_keys=True)


def save_checkpoint(state):
    os.makedirs(CHECKPOINT, exist_ok=True)
    tmp = os.path.join(CHECKPOINT, "state.json.tmp")
    with open(tmp, "w") as f:
        json.dump(state, f)
    os.replace(tmp, os.path.join(CHECKPOINT, "state.json"))


def load_checkpoint():
    p = os.path.join(CHECKPOINT, "state.json")
    return json.load(open(p)) if os.path.exists(p) else None


def write_mask(indices_by_module, report):
    """Each module's deleted indices, sorted; modules.json; and report.json, what the training measured."""
    listed, products = [], ["modules.json", "report.json"]
    for i, (name, idx) in enumerate(sorted(indices_by_module.items())):
        if not idx:
            continue
        f = "m%d.safetensors" % i
        write_indices(os.path.join(OUT, f), idx)
        listed.append({"module": name, "file": f, "deleted": len(idx)})
        products.append(f)
    with open(os.path.join(OUT, "modules.json"), "w") as f:
        json.dump(listed, f)
    with open(os.path.join(OUT, "report.json"), "w") as f:
        json.dump({**report, "deleted": {m["module"]: m["deleted"] for m in listed}}, f, sort_keys=True)
    emit({"format": "mask@1", "products": products})


def centred(scores, fraction):
    """log(score) shifted so that `fraction` of them start below zero (ties broken by index: deterministic)."""
    logs = [math.log(s + 1e-12) for s in scores]
    k = int(math.floor(fraction * len(logs)))
    order = sorted(range(len(logs)), key=lambda i: (logs[i], i))
    if k <= 0:
        cut = logs[order[0]] - 1.0
        return [v - cut for v in logs]
    if k >= len(logs):
        cut = logs[order[-1]] + 1.0
        return [v - cut for v in logs]
    cut = 0.5 * (logs[order[k - 1]] + logs[order[k]])
    out = [v - cut for v in logs]
    # A tie at the cut: the first k by order below zero, the rest above.
    for r, i in enumerate(order):
        if r < k and out[i] >= 0:
            out[i] = -1e-9
        elif r >= k and out[i] < 0:
            out[i] = 1e-9
    return out


def wanda_rows(scores, dout, din, fraction):
    """Wanda's start: the scores compared within each output row, `fraction` of each row below zero."""
    out = []
    for i in range(dout):
        out.extend(centred(scores[i * din:(i + 1) * din], fraction))
    return out


def take_back(logits, excess):
    """The `excess` deletions nearest zero taken back (ties by index): kept, at the edge."""
    negatives = sorted((k for k, s in enumerate(logits) if s < 0), key=lambda k: (-logits[k], k))
    for k in negatives[:excess]:
        logits[k] = EDGE


def project(logits_by_module, bounds):
    """The logits onto their bounds, as the host counts them: per module, deleted / entries; in total, over the modules
    that delete anything. In place."""
    for s in logits_by_module.values():
        deleted = sum(1 for v in s if v < 0)
        allowed = int(math.floor(bounds["per_module"]["max_fraction"] * len(s)))
        if deleted > allowed:
            take_back(s, deleted - allowed)
    while True:
        deleting = {n: s for n, s in logits_by_module.items() if any(v < 0 for v in s)}
        deleted = sum(sum(1 for v in s if v < 0) for s in deleting.values())
        allowed = int(math.floor(bounds["total"]["max_fraction"] * sum(len(s) for s in deleting.values())))
        if deleted <= allowed:
            return
        # Across modules, the deletions nearest zero: one module's list at a time would not find them.
        flat = sorted(((-s[k], n, k) for n, s in deleting.items() for k in range(len(s)) if s[k] < 0))
        for _, n, k in flat[:deleted - allowed]:
            logits_by_module[n][k] = EDGE
        # A module left with nothing deleted no longer counts in the total: counted again.


# --- fake ---------------------------------------------------------------------------------------------------------------

def fake_vector(text, dim):
    out, seed = [], hashlib.sha256(text.encode("utf8")).digest()
    while len(out) < dim:
        seed = hashlib.sha256(seed).digest()
        out.extend((b - 127.5) / 127.5 for b in seed)
    return out[:dim]


def fake_base_modules(layers):
    base = os.environ["JUNIOR_BASE"]
    tensors = {}
    for f in sorted(os.listdir(base)):
        if f.endswith(".safetensors"):
            tensors.update(read_safetensors(open(os.path.join(base, f), "rb").read()))
    mods = {}
    for layer in layers:
        name = module_name(layer)
        dtype, shape, data = tensors[name + ".weight"]
        if dtype != "BF16" or len(shape) != 2:
            raise SystemExit(name + " is not a bf16 matrix")
        bits = array("H")
        bits.frombytes(data)
        mods[name] = (shape, [bf16_value(b) for b in bits])
    return mods


def fake_inputs(rows, din, max_length):
    """A row's inputs to a module: one vector per word of its answer (at most max_length)."""
    out = []
    for r in rows:
        words = (r.get("answer") or "").split()[:max_length] or [""]
        out.append([fake_vector(r.get("id", "") + "#" + str(t) + "#" + w, din) for t, w in enumerate(words)])
    return out


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def fake_loss(mods, logits, rows, max_length, beta=None):
    """The imitation's loss on rows: the mean over their vectors of ||(W * (1 - m)) x||^2, summed over modules - of the HARD
    mask, or with `beta` of the soft one, sigmoid(beta * logit)."""
    total, n = 0.0, 0
    for name, ((dout, din), W) in mods.items():
        s = logits[name]
        gone = [(1.0 if v < 0 else 0.0) if beta is None else 1.0 - sigmoid(beta * v) for v in s]
        for xs in fake_inputs(rows, din, max_length):
            for x in xs:
                n += 1
                for i in range(dout):
                    e = sum(W[i * din + j] * gone[i * din + j] * x[j] for j in range(din))
                    total += e * e
    return total / max(1, n)


def fake_train(job, rows):
    p = job["parameters"]
    mods = fake_base_modules(p["layers"])
    train, held = split_rows(rows, p.get("holdout", 0.0), job["seed"])
    soft = p.get("forward", "soft") == "soft"
    state = load_checkpoint()
    if state is None or state.get("job") != job["job"]:
        logits = {}
        for name, ((dout, din), W) in mods.items():
            # Wanda on the training data: the sum of squares of each input channel.
            sumsq = [0.0] * din
            for xs in fake_inputs(train, din, p["max_length"]):
                for x in xs:
                    for j in range(din):
                        sumsq[j] += x[j] * x[j]
            scores = [abs(W[i * din + j]) * math.sqrt(sumsq[j]) for i in range(dout) for j in range(din)]
            logits[name] = wanda_rows(scores, dout, din, p["init_fraction"])
        project(logits, p["bounds"])
        state = {"job": job["job"], "step": 0, "logits": logits, "best": None, "history": []}
        if held:
            state["history"].append({"epoch": 0, "held_out_loss": fake_loss(mods, logits, held, p["max_length"]),
                                     **({"held_out_loss_soft": fake_loss(mods, logits, held, p["max_length"], p["beta"]["start"])} if soft else {})})
            state["best"] = {"epoch": 0, "loss": state["history"][0]["held_out_loss"], "logits": {n: list(s) for n, s in logits.items()}}
    batches = [train[i:i + p["batch"]] for i in range(0, len(train), p["batch"])]
    total = p["epochs"] * len(batches)
    while state["step"] < total:
        t = state["step"]
        beta = p["beta"]["start"] + (p["beta"]["end"] - p["beta"]["start"]) * (t / max(1, total - 1))
        batch = batches[t % len(batches)]
        for name, ((dout, din), W) in mods.items():
            s = state["logits"][name]
            grad = [0.0] * len(s)
            n = 0
            # The sigmoid's slope, where the gradient passes; what is deleted in the forward pass: softly, or as served.
            slope = [beta * sigmoid(beta * v) * (1.0 - sigmoid(beta * v)) for v in s]
            gone = [1.0 - sigmoid(beta * v) for v in s] if soft else [1.0 if v < 0 else 0.0 for v in s]
            for xs in fake_inputs(batch, din, p["max_length"]):
                for x in xs:
                    n += 1
                    e = [sum(W[i * din + j] * gone[i * din + j] * x[j] for j in range(din)) for i in range(dout)]
                    for i in range(dout):
                        for j in range(din):
                            k = i * din + j
                            # d||e||^2/dm = -2 e_i W_ij x_j, through the sigmoid's slope
                            grad[k] += -2.0 * e[i] * W[k] * x[j] * slope[k]
            state["logits"][name] = [v - p["learning_rate"] * g / max(1, n) for v, g in zip(s, grad)]
        project(state["logits"], p["bounds"])
        state["step"] = t + 1
        if state["step"] % len(batches) == 0 or state["step"] == total:
            epoch = state["step"] // len(batches)
            if held:
                loss = fake_loss(mods, state["logits"], held, p["max_length"])
                state["history"].append({"epoch": epoch, "held_out_loss": loss, **({"held_out_loss_soft": fake_loss(mods, state["logits"], held, p["max_length"], beta)} if soft else {})})
                if loss < state["best"]["loss"]:
                    state["best"] = {"epoch": epoch, "loss": loss, "logits": {n: list(s) for n, s in state["logits"].items()}}
            save_checkpoint(state)
    chosen = state["best"]["logits"] if held else state["logits"]
    write_mask({n: [k for k, v in enumerate(s) if v < 0] for n, s in chosen.items()},
               {"forward": "soft" if soft else "hard", "train_rows": len(train), "held_out_rows": len(held), "history": state["history"],
                "chosen_epoch": state["best"]["epoch"] if held else p["epochs"], "held_out_loss_nothing_deleted": 0.0 if held else None})


def fake_capacity(job, rows):
    p = job["parameters"]
    mods = fake_base_modules(p["layers"])
    weights = sum(shape[0] * shape[1] for shape, _ in mods.values())
    # A logit in fp32 per weight and the optimizer's two moments: 12 bytes each.
    with open(os.path.join(OUT, "capacity.json"), "w") as f:
        json.dump({"state": "fits", "peak_bytes": 12 * weights, "weights": weights}, f)
    emit({"format": "capacity@1", "products": ["capacity.json"]})


# --- qwenputer (torch; not yet run on the real machine) -----------------------------------------------------------------

def qwen_setup(job):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    p = job["parameters"]
    torch.manual_seed(job["seed"])
    base = os.environ["JUNIOR_BASE"]
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16).cuda()
    for prm in model.parameters():
        prm.requires_grad_(False)
    targets = {}
    for layer in p["layers"]:
        name = module_name(layer)
        targets[name] = model.get_submodule(name)
    return torch, tok, model, targets


def encode(tok, row, max_length):
    """The row as the junior is asked it, and the answer's tokens: the loss on the answer only."""
    msgs = [{"role": "system", "content": row.get("system", "")}, {"role": "user", "content": "\n\n".join(row.get("user") or [])}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    answer = tok(row.get("answer", ""), add_special_tokens=False)["input_ids"]
    ids = (prompt + answer)[:max_length]
    labels = ([-100] * len(prompt) + answer)[:max_length]
    return ids, labels


def qwen_wanda(torch, tok, model, targets, rows, p):
    """Wanda's start, per output row, on the GPU: each row's log scores shifted so `init_fraction` of it starts below zero."""
    sums = {n: None for n in targets}
    hooks = []
    for n, mod in targets.items():
        def pre(_m, inp, n=n):
            x = inp[0].detach().double().reshape(-1, inp[0].shape[-1])
            s = (x * x).sum(dim=0)
            sums[n] = s if sums[n] is None else sums[n] + s
        hooks.append(mod.register_forward_pre_hook(pre))
    try:
        with torch.no_grad():
            for r in rows:
                ids, _ = encode(tok, r, p["max_length"])
                model(input_ids=torch.tensor([ids], device="cuda"))
    finally:
        for h in hooks:
            h.remove()
    logits = {}
    for n, mod in targets.items():
        logs = (mod.weight.detach().double().abs() * sums[n].sqrt().unsqueeze(0) + 1e-12).log()
        din = logs.shape[1]
        k = int(math.floor(p["init_fraction"] * din))
        ordered = logs.sort(dim=1).values
        if k <= 0:
            cut = ordered[:, :1] - 1.0
        elif k >= din:
            cut = ordered[:, -1:] + 1.0
        else:
            cut = 0.5 * (ordered[:, k - 1:k] + ordered[:, k:k + 1])
        logits[n] = (logs - cut).float()
    return logits


def qwen_project(torch, S, bounds):
    """The same projection as `project`, on tensors: per module, then in total over the modules that delete anything."""
    def take_back(values, excess):
        # The `excess` negatives nearest zero: those above the (count - excess)-th smallest.
        cut = values.kthvalue(values.numel() - excess + 1).values
        return cut
    with torch.no_grad():
        for s in S.values():
            neg = s < 0
            deleted, allowed = int(neg.sum()), int(math.floor(bounds["per_module"]["max_fraction"] * s.numel()))
            if deleted > allowed:
                s[neg & (s >= take_back(s[neg], deleted - allowed))] = EDGE
        for _ in range(len(S) + 1):
            deleting = [s for s in S.values() if bool((s < 0).any())]
            deleted = sum(int((s < 0).sum()) for s in deleting)
            allowed = int(math.floor(bounds["total"]["max_fraction"] * sum(s.numel() for s in deleting)))
            if deleted <= allowed:
                return
            cut = take_back(torch.cat([s[s < 0] for s in deleting]), deleted - allowed)
            for s in deleting:
                s[(s < 0) & (s >= cut)] = EDGE


def qwen_masked(torch, targets, S, beta, mode):
    """Each target's forward with its mask. `mode`: "soft", sigmoid(beta * logit); "hard", the mask as served with its
    gradient through that sigmoid; "served", the hard mask alone (to measure). Returns what puts the forwards back."""
    originals = {n: mod.forward for n, mod in targets.items()}
    for n, mod in targets.items():
        W = mod.weight

        def fwd(x, n=n, W=W):
            hard = (S[n] >= 0).to(torch.float32)
            if mode == "served":
                m = hard
            elif mode == "soft":
                m = torch.sigmoid(beta["v"] * S[n])
            else:
                soft = torch.sigmoid(beta["v"] * S[n])
                m = hard + soft - soft.detach()
            return torch.nn.functional.linear(x, W * m.to(W.dtype), None)
        mod.forward = fwd

    def restore():
        for n, mod in targets.items():
            mod.forward = originals[n]
    return restore


def qwen_loss(torch, tok, model, rows, max_length):
    total = 0.0
    with torch.no_grad():
        for r in rows:
            ids, labels = encode(tok, r, max_length)
            total += float(model(input_ids=torch.tensor([ids], device="cuda"), labels=torch.tensor([labels], device="cuda")).loss)
    return total / max(1, len(rows))


def qwen_train(job, rows):
    torch, tok, model, targets = qwen_setup(job)
    p = job["parameters"]
    train, held = split_rows(rows, p.get("holdout", 0.0), job["seed"])
    mode = "soft" if p.get("forward", "soft") == "soft" else "hard"
    nothing = qwen_loss(torch, tok, model, held, p["max_length"]) if held else None
    state = load_checkpoint()
    if state is None or state.get("job") != job["job"]:
        S = {n: s.cuda() for n, s in qwen_wanda(torch, tok, model, targets, train, p).items()}
        qwen_project(torch, S, p["bounds"])
        state = {"job": job["job"], "step": 0, "best": None, "history": []}
        fresh = True
    else:
        S = {n: torch.load(os.path.join(CHECKPOINT, "m%d.pt" % i)).cuda() for i, n in enumerate(sorted(targets))}
        fresh = False
    for s in S.values():
        s.requires_grad_(True)
    opt = torch.optim.Adam(list(S.values()), lr=p["learning_rate"])
    beta = {"v": p["beta"]["start"]}

    def held_out(how="served"):
        restore = qwen_masked(torch, targets, S, beta, how)
        try:
            return qwen_loss(torch, tok, model, held, p["max_length"])
        finally:
            restore()

    def keep(epoch):
        """The state kept: the logits as they are, and the best ones where they are these."""
        os.makedirs(CHECKPOINT, exist_ok=True)
        for i, n in enumerate(sorted(S)):
            torch.save(S[n].detach().cpu(), os.path.join(CHECKPOINT, "m%d.pt" % i))
        if held:
            loss = held_out()
            state["history"].append({"epoch": epoch, "held_out_loss": loss, **({"held_out_loss_soft": held_out("soft")} if mode == "soft" else {})})
            if state["best"] is None or loss < state["best"]["loss"]:
                state["best"] = {"epoch": epoch, "loss": loss}
                for i, n in enumerate(sorted(S)):
                    torch.save(S[n].detach().cpu(), os.path.join(CHECKPOINT, "best%d.pt" % i))
        save_checkpoint(state)

    if fresh:
        keep(0)
    batches = [train[i:i + p["batch"]] for i in range(0, len(train), p["batch"])]
    total = p["epochs"] * len(batches)
    while state["step"] < total:
        t = state["step"]
        beta["v"] = p["beta"]["start"] + (p["beta"]["end"] - p["beta"]["start"]) * (t / max(1, total - 1))
        restore = qwen_masked(torch, targets, S, beta, mode)
        try:
            opt.zero_grad()
            for r in batches[t % len(batches)]:
                ids, labels = encode(tok, r, p["max_length"])
                out = model(input_ids=torch.tensor([ids], device="cuda"), labels=torch.tensor([labels], device="cuda"))
                (out.loss / len(batches[t % len(batches)])).backward()
            opt.step()
        finally:
            restore()
        qwen_project(torch, S, p["bounds"])
        state["step"] = t + 1
        # Kept at the end of each epoch: a job stopped goes on from its last epoch, never from a step half an epoch old.
        if state["step"] % len(batches) == 0 or state["step"] == total:
            keep(state["step"] // len(batches))
    chosen = {n: torch.load(os.path.join(CHECKPOINT, "best%d.pt" % i)) for i, n in enumerate(sorted(S))} if held else {n: s.detach().cpu() for n, s in S.items()}
    write_mask({n: torch.nonzero(s.flatten() < 0).flatten().tolist() for n, s in chosen.items()},
               {"forward": mode, "train_rows": len(train), "held_out_rows": len(held), "history": state["history"],
                "chosen_epoch": state["best"]["epoch"] if held else p["epochs"], "held_out_loss_nothing_deleted": nothing})


def qwen_capacity(job, rows):
    """One step on the longest row, its peak measured: what the run would need."""
    import torch
    torch.cuda.reset_peak_memory_stats()
    torch_, tok, model, targets = qwen_setup(job)
    p = job["parameters"]
    S = {n: torch.zeros_like(mod.weight, dtype=torch.float32, requires_grad=True) for n, mod in targets.items()}
    longest = max(rows, key=lambda r: len(r.get("answer", "")))
    ids, labels = encode(tok, longest, p["max_length"])
    qwen_masked(torch, targets, S, {"v": 1.0}, "soft" if p.get("forward", "soft") == "soft" else "hard")
    out = model(input_ids=torch.tensor([ids], device="cuda"), labels=torch.tensor([labels], device="cuda"))
    out.loss.backward()
    peak = int(torch.cuda.max_memory_allocated())
    total = torch.cuda.get_device_properties(0).total_memory
    # The optimizer's two moments per logit, not yet allocated by one backward.
    need = peak + 8 * sum(s.numel() for s in S.values())
    with open(os.path.join(OUT, "capacity.json"), "w") as f:
        json.dump({"state": "fits" if need < total else "does_not_fit", "peak_bytes": need, "device_bytes": int(total),
                   **({} if need < total else {"reason": "peak %d bytes, more than the %d of the GPU" % (need, total)})}, f)
    emit({"format": "capacity@1", "products": ["capacity.json"]})


def main():
    job = json.load(open(os.path.join(INPUTS, "job.json")))
    p = job["parameters"]
    rows = rows_of()
    if not rows:
        raise SystemExit("an empty dataset")
    os.makedirs(OUT, exist_ok=True)
    fake = p["backend"] == "fake"
    if p["phase"] == "capacity":
        (fake_capacity if fake else qwen_capacity)(job, rows)
    else:
        (fake_train if fake else qwen_train)(job, rows)


if __name__ == "__main__":
    main()
