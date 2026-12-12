"""Keep only the champion world of a round*_champion.pt: ~37 MB -> ~2.5 MB, small enough to version in git.

The checkpoint of a Night holds all W parallel worlds and a 4096-species table. The loop, the evaluators and the serving
exporter only use world `world_j`, so this writes the same file format with W = 1, world_j = 0 and the species that world uses.
The colony is unchanged: the tool re-exports both files as `.colony` (fp32) and refuses to write unless every tensor is equal.
What is lost: the other worlds, i.e. the evolution itself cannot be continued from the slim file.

  python -m colony_world.tools.slim_champion runs/RUN/round1_champion.pt OUT/round1_champion.pt
"""
import argparse
import json
import tempfile
from pathlib import Path

import torch


def slim(ck):
    s, j = ck["colony_state"], int(ck["world_j"])
    N = int(s["cfg"]["n_max"])
    w = slice(j * N, (j + 1) * N)
    alive, spc = s["alive"][w], s["spc"][w]
    used = spc[alive].unique()
    S = max(len(used), int(s["cfg"]["species"]))
    new = torch.zeros_like(spc)
    new[alive] = torch.searchsorted(used, spc[alive])
    st = dict(cfg=dict(s["cfg"], W=1, s_max=S), tick=s["tick"], spc=new)
    for k in ("alive", "node", "code", "E", "age"):
        st[k] = s[k][w].clone()
    for k in ("W0", "U", "V"):
        st[k] = torch.zeros(S, *s[k].shape[1:], dtype=s[k].dtype)
        st[k][:len(used)] = s[k][used]
    return dict(ck, colony_state=st, world_j=0)


def bundle_tensors(ck, d):
    """The colony as the vLLM engine loads it: fp32 `.colony` tensors and the manifest fields that change its output."""
    from colony_serving import export_colony_bundle
    from colony_serving.bundle import load_colony_tensors
    from colony_world.colony_net import ColonyNet
    p = export_colony_bundle(Path(d), "x", colony=ColonyNet.from_state_dict(ck["colony_state"], device="cpu"),
                             world_j=int(ck["world_j"]), mu_x=ck["mu_x"], sd_x=ck["sd_x"], pca_bases=ck.get("pca_bases"),
                             f_scale=float(ck["f_scale"]), dtype=torch.float32)
    m = json.loads((Path(p) / "manifest.json").read_text(encoding="utf-8"))
    m.pop("created_at")
    return load_colony_tensors(p), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    ck = torch.load(a.src, map_location="cpu")
    new = slim(ck)
    with tempfile.TemporaryDirectory() as d:
        (t0, m0), (t1, m1) = bundle_tensors(ck, f"{d}/a"), bundle_tensors(new, f"{d}/b")
    assert m0 == m1 and t0.keys() == t1.keys() and all(torch.equal(t0[k], t1[k]) for k in t0), "the slim colony differs"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new, a.out)
    print(f"{a.out}: {a.src.stat().st_size / 1e6:.1f} -> {a.out.stat().st_size / 1e6:.1f} MB, {m0['n_alive']} neurons, "
          f"{len(t0)} tensors identical")


if __name__ == "__main__":
    main()
