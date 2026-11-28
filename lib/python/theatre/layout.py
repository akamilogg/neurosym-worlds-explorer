"""A map of the substrate for the eye: every node a point in the plane.

Each layer is a ring, the earliest innermost. Within its ring a neuron sits by what it writes: the two principal
components of its down_proj column, its direction in the residual stream. Neurons that write alike sit close, so
a cluster of parasites on the map is a cluster in function, not an accident of indices.
"""
import torch


@torch.no_grad()
def positions(model, layers, inner=.18, fill=.8):
    """(nodes, 2) float32 in [-1, 1]^2, node l*H + i of the substrate for layer slot l and neuron i."""
    layers = list(layers)
    L = len(layers)
    width = (1 - inner) / L
    out = []
    for slot, layer in enumerate(layers):
        cols = model.model.layers[layer].mlp.down_proj.weight.float().T  # (H, D): what each neuron writes
        cols = cols - cols.mean(0)
        u, s, _ = torch.linalg.svd(cols, full_matrices=False)
        pc = u[:, :2] * s[:2]
        pc = pc * torch.sign(pc[pc.abs().argmax(0), torch.arange(2)])  # a fixed sign, for a stable map
        angle = torch.atan2(pc[:, 1], pc[:, 0])
        mag = pc.norm(dim=1)
        rank = mag.argsort().argsort().float() / max(1, len(mag) - 1)  # spread evenly across the ring's width
        radius = inner + (slot + (1 - fill) / 2 + fill * rank) * width
        out.append(torch.stack([radius * torch.cos(angle), radius * torch.sin(angle)], 1))
    return torch.cat(out).cpu().contiguous()


def ring(layers, inner=.18):
    """Each layer's ring radii (inner, outer), for drawing guides."""
    L = len(list(layers))
    width = (1 - inner) / L
    return [(inner + l * width, inner + (l + 1) * width) for l in range(L)]

