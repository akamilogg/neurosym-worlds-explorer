"""Match the norm of the projected write per layer and unit of down_proj input norm."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from colony_world.tools.vector_scale_trials import VEC, digest


def match(vectors, weights):
    """weights maps layer index to W_down. All vectors are in sparse pre-projection coordinates."""
    layers = list(range(len(weights)))
    profiles = {name: dict(pre=[], post=[], multiplier=[]) for name in vectors}
    fitted = {name: dict(union=[], constant=[]) for name in [*vectors, "mix"]}
    for li in layers:
        w = weights[li]
        sparse = {name: (v["union"][li].long(), v["constant"][li].float()) for name, v in vectors.items()}
        post = {name: (w[:, u] @ x).norm() for name, (u, x) in sparse.items()}
        target = post["A100d"] * 3
        assert target > 0
        for name, (u, x) in sparse.items():
            assert post[name] > 0 and u.unique().numel() == len(u)
            gain = target / post[name]
            profiles[name]["pre"].append(float(x.norm()) * 4)
            profiles[name]["post"].append(float(post[name]) * 4)
            profiles[name]["multiplier"].append(float(gain))
            fitted[name]["union"].append(u.clone())
            fitted[name]["constant"].append(x * gain)
        # Sum the two equal-norm A writes, then project back to the same radius.
        dense = w.new_zeros(w.shape[1])
        for name in ("A100d", "A101d"):
            dense.index_add_(0, fitted[name]["union"][li], fitted[name]["constant"][li])
        u = dense.nonzero().view(-1)
        gain = target / (w[:, u] @ dense[u]).norm()
        fitted["mix"]["union"].append(u)
        fitted["mix"]["constant"].append(dense[u] * gain)
        for v in fitted.values():
            assert torch.isclose((w[:, v["union"][li]] @ v["constant"][li]).norm(), target, rtol=2e-5)
    return fitted, profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="runs/.models/qwen15", type=Path)
    parser.add_argument("--out", default="runs/refit-dec12", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    src = VEC.parent / "rescates-vs-maestro" / "colonias"
    files = {f.stem.removeprefix("vector_"): f for f in sorted(src.glob("vector_*.pt"))}
    assert sorted(files) == ["A100d", "A101d", "B100d", "B101d"]
    files["R8"] = VEC / "constant_vectors_stack12n.pt"
    vecs = {k: torch.load(f, weights_only=True, map_location="cpu") for k, f in files.items()}
    for v in vecs.values():
        assert v.get("layers", list(range(28))) == list(range(28))
    with safe_open(args.model / "model.safetensors", framework="pt", device="cpu") as f:
        weights = {li: f.get_tensor(f"model.layers.{li}.mlp.down_proj.weight").float() for li in range(28)}
        fitted, profiles = match(vecs, weights)
    stats = dict(inputs={k: digest(v) for k, v in files.items()}, profiles=profiles, models={})
    for k, v in fitted.items():
        name = "fit_match_" + k
        path = args.out / (name + ".pt")
        torch.save(v, path)
        stats["models"][name] = dict(sha256=digest(path), pre=[4*float(x.norm()) for x in v["constant"]])
        print(k, "mean pre % matched", sum(stats["models"][name]["pre"]) / 28)
    (args.out / "matched.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
