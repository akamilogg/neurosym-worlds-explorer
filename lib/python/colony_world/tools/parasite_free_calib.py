"""COMPOSICION §13.2, the calibration: does the free-generation margin of the host (parasite_free_margin.py) predict a
run's exact free verdicts (its judge) better than the forced surrogate? Per arm and part, the nets each predicts
against the exact free net, over worlds; and per (question, world) how many of the exact free damages and rescues
each predicts.
Usage: parasite_free_calib.py <free_margin_dir>/qwen.pt <run> <judge_dir>
"""
import json
import sys
from pathlib import Path

import torch

fm = torch.load(sys.argv[1], weights_only=False)["reserved"]
run, judge = Path(sys.argv[2]), Path(sys.argv[3])
W = torch.load(run / "writes.pt", weights_only=False)
V = torch.load(judge / "verdicts.pt", weights_only=False)
f = float(W["f"])
Wn = len(W["arm_of"])
Q = len(fm["right"])
LH = fm["G_free"][0].numel()
qw = W.get("qwrites")
Gf, Gc = fm["G_free"].float().view(Q, LH), fm["G_forced"].float().view(Q, LH)
sf, sc = torch.zeros(Q, Wn), torch.zeros(Q, Wn)
for q in range(Q):
    if qw is not None:
        wq = torch.zeros(Wn * LH).index_add_(0, qw["wid"] * LH + qw["node"], qw["A"][:, q].float()).view(Wn, LH)
    else:
        wq = W["writes"].float().view(Wn, LH)
    sf[q], sc[q] = f * wq @ Gf[q], f * wq @ Gc[q]
right0 = fm["right"]
v0 = V["free"][:, 0]
print(f"the host's free verdict here vs the judge's row 0: {int((right0 == v0).sum())}/{Q} agree")
mf, mc = fm["m_free"][:, None], fm["m_forced"][:, None]
pred_free = torch.where(right0[:, None], -((mf + sf) <= 0).float(), ((mf + sf) > 0).float())  # -1 damage, +1 rescue
pred_forced = ((mc + sc) > 0).float() - (mc > 0).float()
ex = V["free"][:, 1:].float() - v0[:, None].float()
exf = V["forced"][:, 1:]
ex_forced = (exf > 0).float() - (V["forced"][:, :1] > 0).float()
nt = 200
parts = {"tables": slice(0, nt), "outside": slice(nt, Q)}
for k, arm in enumerate(W["arms"]):
    c = (W["arm_of"] == k)
    row = []
    for pn, ps in parts.items():
        e, pf, pc = ex[ps][:, c].sum(0), pred_free[ps][:, c].sum(0), pred_forced[ps][:, c].sum(0)
        row.append(f"{pn}: exact free {float(e.mean()):+.1f}, free-sur {float(pf.mean()):+.1f}, forced-sur {float(pc.mean()):+.1f}")
    print(f"{arm}: " + " | ".join(row))
for pn, ps in parts.items():
    e, pf, pc = ex[ps], pred_free[ps], pred_forced[ps]
    for lab, val in (("damages", -1.), ("rescues", 1.)):
        n_e = int((e == val).sum())
        hit_f = int(((e == val) & (pf == val)).sum())
        hit_c = int(((e == val) & (pc == val)).sum())
        print(f"  {pn} exact free {lab} {n_e}: predicted by free-sur {hit_f} ({hit_f / max(n_e, 1):.2f}; it predicts "
              f"{int((pf == val).sum())} in all), by forced-sur {hit_c} ({hit_c / max(n_e, 1):.2f}; {int((pc == val).sum())})")
# over worlds: correlation of predicted and exact nets per part
for pn, ps in parts.items():
    e = ex[ps].sum(0)
    for lab, p in (("free-sur", pred_free[ps].sum(0)), ("forced-sur", pred_forced[ps].sum(0))):
        r = float(torch.corrcoef(torch.stack([e, p]))[0, 1])
        print(f"  {pn}: corr over the {Wn} worlds, exact free net vs {lab} net {r:+.2f}; mean abs error "
              f"{float((e - p).abs().mean()):.1f}")
