"""The substrate: the host's MLP neurons and the conductances between them (§4.1)."""
import hashlib

import torch


class Substrate:
    """Nodes are the inputs of down_proj in a contiguous range of layers; each keeps its k strongest
    forward and k strongest backward neighbours by |W_gate[l+1] W_down[l]| + |W_up[l+1] W_down[l]|."""

    def __init__(self, model, layers, k=8):
        layers = list(layers)
        if not layers or layers != list(range(layers[0], layers[0] + len(layers))):
            raise ValueError("Expected a contiguous ascending range of layers")
        blocks = model.model.layers
        if layers[0] < 0 or layers[-1] >= len(blocks):
            raise ValueError("Layer out of range")
        H = model.config.intermediate_size
        if not 1 <= k <= H:
            raise ValueError("Invalid neighbour count")
        self.layers, self.H, self.L, self.k = layers, H, len(layers), k
        self.nodes = self.L * H
        dev = blocks[0].mlp.down_proj.weight.device
        nbr = torch.full((self.nodes, 2 * k), -1, dtype=torch.long, device=dev)
        w = torch.zeros(self.nodes, 2 * k, device=dev)
        with torch.no_grad():
            for a in range(self.L - 1):
                down = blocks[layers[a]].mlp.down_proj.weight.float()
                nxt = blocks[layers[a + 1]].mlp
                m = (nxt.gate_proj.weight.float() @ down).abs() + (nxt.up_proj.weight.float() @ down).abs()
                fv, fi = m.topk(k, dim=0)
                nbr[a * H:(a + 1) * H, :k] = fi.T + (a + 1) * H
                w[a * H:(a + 1) * H, :k] = fv.T
                bv, bi = m.topk(k, dim=1)
                nbr[(a + 1) * H:(a + 2) * H, k:] = bi + a * H
                w[(a + 1) * H:(a + 2) * H, k:] = bv
                del m
        own = torch.arange(self.nodes, device=dev)[:, None].expand_as(nbr)
        self.valid = nbr >= 0
        self.nbr = torch.where(self.valid, nbr, own)
        w = w * self.valid
        self.w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
        self.layer_of = torch.arange(self.nodes, device=dev) // H
        depth = max(1, len(blocks) - 1)
        self.depth = (torch.tensor(layers, device=dev, dtype=torch.float32) / depth)[self.layer_of]
        digest = hashlib.sha256()
        digest.update(repr((layers, H, k)).encode())
        digest.update(self.nbr.cpu().numpy().tobytes())
        digest.update(self.w.cpu().numpy().tobytes())
        self.hash = digest.hexdigest()

    FIELDS = ("layers", "H", "L", "k", "nodes", "nbr", "valid", "w", "layer_of", "depth", "hash")

    def save(self, path):
        """The graph alone, for worlds that live on it without the host (SPEC-MUNDO-COLONIAS §4.2)."""
        torch.save({f: (getattr(self, f).cpu() if torch.is_tensor(getattr(self, f)) else getattr(self, f))
                    for f in self.FIELDS}, path)

    @classmethod
    def load(cls, path, device):
        """A substrate saved with save(), without loading the model it was extracted from."""
        saved = torch.load(path, weights_only=False)
        sub = cls.__new__(cls)
        for f in cls.FIELDS:
            v = saved[f]
            setattr(sub, f, v.to(device) if torch.is_tensor(v) else v)
        return sub
