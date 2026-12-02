"""The divergence of a world's free generation from the host alone's, and its first-order attribution
(SPEC-PARASITOS-RECIPROCIDAD §13.2).

A world's verdict differs from the host's only if their generations differ; k* is the first step where they part. Up to
k* both read the same text (the prompt and the host's tokens before k*); at k* the world's write turned the chosen token
from the host's y0 to its own yw. The divergence margin d = logit(yw) - logit(y0), read by the host alone in that
context, is negative for the host and positive for the world. Its G (as P0's, §7.1): sum over the written positions of
beta * ||h_{l,t}|| * dd/dh_{l,t}, on the down_proj input of the colony's layers; a write w shifts d by f * sum_l w_l . G_l
at first order. The host alone gets the gradient; the parasites' writes never do.
"""
import torch


def first_divergence(t0, tw, eos):
    """The first step where two generations (uncut token lists) part, each read up to its first end token included;
    None if they are the same."""
    def upto(t):
        for i, v in enumerate(t):
            if v in eos:
                return t[:i + 1]
        return t
    a, b = upto(list(t0)), upto(list(tw))
    for k in range(min(len(a), len(b))):
        if a[k] != b[k]:
            return k
    return None if len(a) == len(b) else min(len(a), len(b))


def divergence_G(model, layers, beta, ids, start, pairs):
    """For one context (ids, the prompt and the host's tokens before k*) and n token pairs (yw, y0): the host alone's
    d = logit(yw) - logit(y0) at the last position, (n,), and its G, (n, L, H) float32, from position `start`."""
    dev = next(model.parameters()).device
    n, T, H = len(pairs), len(ids), model.config.intermediate_size
    deltas = [torch.zeros(n, T, H, device=dev, requires_grad=True) for _ in layers]
    hs = [None] * len(layers)
    handles = []
    for i, li in enumerate(layers):
        def hook(module, inputs, i=i):
            hs[i] = inputs[0].detach().float()
            return (inputs[0] + deltas[i].to(inputs[0].dtype),)
        handles.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))
    try:
        with torch.enable_grad():
            hid = model.model(input_ids=torch.tensor([ids] * n, device=dev)).last_hidden_state[:, -1]
            lg = model.lm_head(hid).float()
            a = torch.tensor([p[0] for p in pairs], device=dev)
            b = torch.tensor([p[1] for p in pairs], device=dev)
            r = torch.arange(n, device=dev)
            d = lg[r, a] - lg[r, b]
            g = torch.autograd.grad(d.sum(), deltas)
    finally:
        for h in handles:
            h.remove()
    G = torch.stack([(beta * hs[i][:, start:].norm(dim=2, keepdim=True) * g[i][:, start:]).sum(1)
                     for i in range(len(layers))], 1)  # (n, L, H)
    return d.detach(), G


@torch.no_grad()
def written_logits(model, writer, ids, start, D, F):
    """The last position's logits of each row of D written on the context ids, (R, vocab) float32."""
    dev = D.device
    writer.arm(D, F, start)
    try:
        hid = model.model(input_ids=torch.tensor([ids] * D.shape[0], device=dev)).last_hidden_state[:, -1]
    finally:
        writer.disarm()
    return model.lm_head(hid).float()
