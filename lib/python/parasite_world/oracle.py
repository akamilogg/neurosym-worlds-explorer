"""EP0, the channel's ceiling (§14): can a perturbation within the bound make the host answer right?

For each task the host alone fails, a perturbation of every chosen down_proj input at every position
is optimised by gradient (a diagnostic oracle, never the method) with the world's bound: at position t
and layer l, ||Delta|| <= beta * ||h_t,l||. Greedy decoding is exact under teacher forcing: the answer is
produced iff every answer position's argmax is its target token (and the last one a stop). The same
check with random directions of the same norms is control C3 at the same occupancy.
"""
import torch
import torch.nn.functional as F


class Channel:
    def __init__(self, model, layers):
        self.model, self.layers = model, list(layers)
        self.v, self.beta, self.handles = None, 0., []
        for li, layer in enumerate(self.layers):
            def hook(module, inputs, li=li):
                if self.v is None:
                    return None
                h = inputs[0]
                d = self.v[:, li]
                u = d / d.norm(dim=-1, keepdim=True).clamp_min(1.)
                delta = self.beta * h.detach().float().norm(dim=-1, keepdim=True)[0] * u
                return (h + delta[None].to(h.dtype),)
            self.handles.append(model.model.layers[layer].mlp.down_proj.register_forward_pre_hook(hook))

    def close(self):
        for h in self.handles:
            h.remove()

    def logits(self, full):
        return self.model(input_ids=full[None]).logits[0].float()


def answers(logits, T, target, stops):
    """Greedy produces exactly target (ending in a stop) iff every position's argmax agrees."""
    pred = logits[T - 1:T - 1 + len(target)].argmax(-1)
    ok = pred[:-1].eq(target[:-1]).all() & torch.isin(pred[-1:], stops).all()
    return bool(ok)


def ceiling(model, tok, tasks, layers, betas, steps=60, lr=.05, seed=0, log=print):
    dev = model.device
    eos = model.generation_config.eos_token_id
    stops = torch.tensor(eos if isinstance(eos, (list, tuple)) else [eos], device=dev)
    ch = Channel(model, layers)
    H = model.config.intermediate_size
    g = torch.Generator(device=dev).manual_seed(seed)
    rows = []
    try:
        for task in tasks:
            ids = tok.apply_chat_template([dict(role="user", content=task["prompt"])], tokenize=True,
                                          add_generation_prompt=True)
            target = tok.encode(task["answer"], add_special_tokens=False) + [int(stops[0])]
            full = torch.tensor(ids + target, device=dev)
            tgt = torch.tensor(target, device=dev)
            T = len(ids)
            ch.v = None
            with torch.no_grad():
                base = answers(ch.logits(full), T, tgt, stops)
            row = dict(task=task["id"], family=task["family"], base=base, beta={})
            if base:
                rows.append(row)
                continue
            for beta in betas:
                ch.beta = beta
                v = (torch.randn(len(full), len(layers), H, device=dev, generator=g) * 1e-3).requires_grad_(True)
                opt = torch.optim.Adam([v], lr=lr)
                rescued, used = False, 0
                for step in range(steps):
                    ch.v = v
                    logits = ch.logits(full)
                    if answers(logits.detach(), T, tgt, stops):
                        rescued, used = True, step
                        break
                    loss = F.cross_entropy(logits[T - 1:T - 1 + len(target)], tgt)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                else:
                    with torch.no_grad():
                        rescued = answers(ch.logits(full), T, tgt, stops)
                    used = steps
                with torch.no_grad():
                    n = v.detach().norm(dim=-1, keepdim=True).clamp_max(1.)
                    z = torch.randn(v.shape, device=dev, generator=g)
                    ch.v = z / z.norm(dim=-1, keepdim=True) * n
                    noise = answers(ch.logits(full), T, tgt, stops)
                    occupancy = float(n.mean())
                row["beta"][str(beta)] = dict(rescued=rescued, steps=used, noise=noise, occupancy=occupancy)
            log(task["id"], row["beta"])
            rows.append(row)
    finally:
        ch.v = None
        ch.close()
    failed = [r for r in rows if not r["base"]]
    summary = dict(tasks=len(rows), base_correct=len(rows) - len(failed), failed=len(failed), beta={})
    for beta in betas:
        b = [r["beta"][str(beta)] for r in failed]
        summary["beta"][str(beta)] = dict(rescued=sum(x["rescued"] for x in b), noise=sum(x["noise"] for x in b),
                                          fraction=sum(x["rescued"] for x in b) / max(1, len(b)))
    return summary, rows
