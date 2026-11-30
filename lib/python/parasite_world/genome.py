"""Operators generated from a species seed and a code (SPEC-ECOSISTEMA-PARASITOS §6.2, §17.5).

No individual owns weights. Its network is W(s, c) = W0 + U diag(c) V, framed by sign-and-scale
diagonals that a counter-based hash derives from the species seed s, applied without materialising
W. `materialized` builds the same network explicitly; it exists only to check the generated path.
The same code, framed by its species, also addresses the shared state: which slots it writes and reads.
"""
import math

import torch

P, HIDDEN, OUT, K1, K2, MSG = 21, 16, 18, 32, 32, 4
SLOTS = 32  # the shared state's capacity; a world uses physics.shared_slots of them
CODE = K1 + K2
MASK32 = 0xFFFFFFFF


def mix32(x):
    """A 32-bit integer mixer on int64 tensors (deterministic on every device)."""
    x = x & MASK32
    x = (((x >> 16) ^ x) * 0x45D9F3B) & MASK32
    x = (((x >> 16) ^ x) * 0x45D9F3B) & MASK32
    return (x >> 16) ^ x


def unit(key, salt, n):
    """n uniforms in [0, 1) per key, a pure function of (key, salt, index)."""
    idx = torch.arange(n, device=key.device, dtype=torch.int64)
    return mix32(mix32(key)[..., None] ^ mix32(idx + salt * 1000003)).double().div(2.0**32).float()


def signed_scale(seed, salt, n):
    u, v = unit(seed, 2 * salt, n), unit(seed, 2 * salt + 1, n)
    return torch.where(u < .5, -1., 1.) * (.5 + v)


class Generator:
    """Bases shared by the world; a species frames them, a code combines them."""

    def __init__(self, seed, device, p=P, out=OUT):
        """p perceptions in, out outputs: the parasite world's by default; another world (SPEC-MUNDO-COLONIAS) may
        perceive and act otherwise with the same kind of genome."""
        g = torch.Generator().manual_seed(seed)
        self.p, self.out = p, out

        def r(*shape, fan):
            return (torch.randn(*shape, generator=g) / math.sqrt(fan)).to(device)
        self.W1, self.V1, self.U1 = r(HIDDEN, p, fan=p), r(K1, p, fan=p), r(HIDDEN, K1, fan=K1)
        self.W2, self.V2, self.U2 = r(out, HIDDEN, fan=HIDDEN), r(K2, HIDDEN, fan=HIDDEN), r(out, K2, fan=K2)
        # write and read projections of the code over the shared state's slots (§17.5); x3 so that codes of
        # the usual size already prefer some slots
        self.KW, self.KQ = 3 * r(SLOTS, CODE, fan=CODE), 3 * r(SLOTS, CODE, fan=CODE)

    def forward(self, x, species, code):
        x = x * signed_scale(species, 1, self.p)
        z = x @ self.W1.T + ((x @ self.V1.T) * code[:, :K1]) @ self.U1.T
        h = torch.tanh(z * signed_scale(species, 2, HIDDEN))
        z = h @ self.W2.T + ((h @ self.V2.T) * code[:, K1:]) @ self.U2.T
        return z * signed_scale(species, 3, self.out)

    def materialized(self, x, species, code):
        """The same network with each individual's matrices built explicitly (reference only)."""
        w1 = (self.W1 + torch.einsum("hk,mk,kp->mhp", self.U1, code[:, :K1], self.V1)) * signed_scale(species, 1, self.p)[:, None]
        h = torch.tanh(torch.einsum("mhp,mp->mh", w1, x) * signed_scale(species, 2, HIDDEN))
        w2 = self.W2 + torch.einsum("ok,mk,kh->moh", self.U2, code[:, K1:], self.V2)
        return torch.einsum("moh,mh->mo", w2, h) * signed_scale(species, 3, self.out)

    def keys(self, species, code):
        """Logits over the slots for writing and for reading: the code framed by its species, projected."""
        return ((code * signed_scale(species, 4, CODE)) @ self.KW.T,
                (code * signed_scale(species, 5, CODE)) @ self.KQ.T)
