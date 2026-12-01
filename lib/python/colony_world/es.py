"""The evolution strategy's two pieces shared by the P2a searches (SPEC-COLONIA-HUESPED §29.3).

midranks: centred ranks in [-0.5, 0.5] in which tied values share their mean rank. With argsort().argsort() ties were
broken by the sort's (unstable but systematic) order: when every candidate tied, the antithetic differences were not
zero and the centre took a step where the true gradient is nothing.
project: the centre back into the box the codes live in. A per-individual shift (B) is projected so that base + theta
stays in [-1, 1]; a common shift (A) is bounded to [-2, 2], beyond which every individual's code is clamped anyway.
"""
import torch


def midranks(x):
    """Centred ranks of x (1-D), ties sharing their mean rank: in [-0.5, 0.5], every tie at the same value."""
    below = (x[:, None] > x[None, :]).float().sum(1)
    tied = (x[:, None] == x[None, :]).float().sum(1)
    r = below + (tied - 1) / 2
    return r / max(len(x) - 1, 1) - .5


def project(theta, base):
    """The centre into the codes' box: per individual (theta like base) so base + theta is in [-1, 1]; a common shift
    (one row) within [-2, 2]."""
    if theta.shape == base.shape:
        return (base + theta).clamp(-1, 1) - base
    return theta.clamp(-2, 2)
