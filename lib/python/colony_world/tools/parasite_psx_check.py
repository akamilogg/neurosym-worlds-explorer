"""Checks parasite_judge.exact_one_shared (one prefill) against exact_one (two) on real writes: the forced margins'
largest difference, the forced and free verdicts' agreement, and the time of each.
Usage: parasite_psx_check.py [--run runs/parasite-ps1-sqrtn2] [--n 40]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

root = str(Path(__file__).resolve().parents[4])  # the repository
sys.path.insert(0, os.path.join(root, "lib", "python"))
from colony_world.host_link import Conduits  # noqa: E402
from colony_world.tools.host_b1 import Writer  # noqa: E402
from colony_world.tools.parasite_judge import exact_one, exact_one_shared  # noqa: E402
from colony_world.tools.parasite_p0 import pools  # noqa: E402
from parasite_world.host import Host, cache_length  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(root, "runs", "parasite-ps1-sqrtn2"))
    ap.add_argument("--b1", default=os.path.join(root, "runs", "colony-host-b1"))
    ap.add_argument("--n", type=int, default=40, help="questions, half tables and half outside")
    ap.add_argument("--rows", type=int, default=48)
    a = ap.parse_args()
    b1 = json.load(open(os.path.join(a.b1, "b1.json")))["args"]
    beta = json.load(open(os.path.join(b1["p0"], "p0.json")))["args"]["beta"]
    W = torch.load(Path(a.run) / "writes.pt", weights_only=False)
    dev = torch.device("cuda")
    from parasite_world.__main__ import load
    model, tok = load(Path(root) / "runs" / ".models" / "qwen05", torch.float32)
    H = model.config.intermediate_size
    lo, hi = (int(x) for x in W["layers"].split(":"))
    P = pools(b1)
    tasks = P["life tables"][:a.n // 2] + P["life outside"][::max(1, len(P["life outside"]) // (a.n // 2))][:a.n // 2]
    plain = Host(model, tok, Conduits([0], H, [dict(mode="none")], dev),
                 max_len=cache_length(tok, tasks, 10), capture=False)
    plain.close()
    Pf = len(plain.prefix())
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    w = W["writes"].float().to(dev)[:a.rows]
    D = torch.cat([torch.zeros(1, w.shape[1], H, device=dev), w])
    F = torch.full((len(D),), float(W["f"]), device=dev)
    F[0] = 0.
    writer = Writer(model, list(range(lo, hi)), beta)
    res = {}
    for name, fn in (("two prefills", exact_one), ("one prefill", exact_one_shared)):
        torch.cuda.synchronize()
        t0 = time.time()
        fo, fr = zip(*(fn(model, tok, plain, writer, Pf, eos, t, D, F, 8) for t in tasks))
        torch.cuda.synchronize()
        res[name] = (torch.stack(fo), torch.stack(fr), time.time() - t0)
        print(f"{name}: {res[name][2]:.1f}s for {len(tasks)} questions x {len(D)} rows", flush=True)
    (f1, v1, _), (f2, v2, _) = res["two prefills"], res["one prefill"]
    print(f"forced margin: max |diff| {float((f1 - f2).abs().max()):.2e}, sign agreement "
          f"{float(((f1 > 0) == (f2 > 0)).float().mean()):.4f}; free verdict agreement {float((v1 == v2).float().mean()):.4f}")
    lens = [len(plain.encode(t["prompt"])) for t in tasks]
    print(f"prompt tokens: mean {sum(lens) / len(lens):.0f}, max {max(lens)}; common prefix {Pf}")


if __name__ == "__main__":
    main()
