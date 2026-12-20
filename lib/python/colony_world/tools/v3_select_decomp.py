#!/usr/bin/env python3
"""Where the selector colony loses (SPEC-MOLE-COLONIA-SELECTORA.md section 9). CPU only, reads stored files.

1. Per expert, on the fresh questions: host failures it fixes and host successes it breaks
   (table of `v3_router_probe.py --phase table --set fresh`).
2. For the selector colony s44 (records of `v3_mole_colony_select.py --phase eval`): of the host failures that some
   expert fixes, how many raise the alarm and how many get a correct pick.

The table and the records come from different GPU runs, so a few answers differ by GPU noise: counts are approximate.
Usage: python -m colony_world.tools.v3_select_decomp --runs-dir runs
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--select-dir", default=None, help="directory containing records[_repN] (default: <runs-dir>/v3-mole-select)")
    ap.add_argument("--arm", default="select_s44")
    ap.add_argument("--reps", nargs="+", default=["records_rep1", "records_rep2"])
    a = ap.parse_args()
    select_dir = a.select_dir or os.path.join(a.runs_dir, "v3-mole-select")
    T, cols = {}, {}
    for f in sorted(glob.glob(os.path.join(a.runs_dir, "v3-router-probe", "table_fresh", "*.pt"))):
        if os.path.basename(f) == "C.pt":
            continue
        t = torch.load(f, weights_only=False)
        ok = {k: torch.as_tensor(v).bool() for k, v in t["ok"].items()}
        for k, v in ok.items():
            cols.setdefault(k, []).append(v)
        for i, q in enumerate(t["ids"]):
            T[q] = {k: bool(v[i]) for k, v in ok.items()}
    cols = {k: torch.cat(v) for k, v in cols.items()}
    h, E = cols["host_a"], sum(1 for k in cols if k.startswith("e") and k[1:].isdigit())
    ex = torch.stack([cols[f"e{k}"] for k in range(E)], 1)
    print(f"fresh table: {len(h)} questions, host_a ok {int(h.sum())}, host failures {int((~h).sum())}")
    for k in range(E):
        print(f"  e{k}: fixes {int((~h & ex[:, k]).sum())}  breaks {int((h & ~ex[:, k]).sum())}")
    print(f"  any expert fixes {int((~h & ex.any(1)).sum())} | host_b fixes {int((~h & cols['host_b']).sum())}")
    for rep in a.reps:
        S = dict(fixable=0, no_alarm=0, alarm=0, alarm_ok=0, kept_draft=0, wrong_alt=0, alarms=0, alarms_host_ok=0, damaged=0)
        own_rescues = own_damages = 0
        has_choice = True
        has_draft_ok = None
        for f in sorted(glob.glob(os.path.join(select_dir, rep, "*.json"))):
            if os.path.basename(f) == "C.json":
                continue
            with open(f, encoding="utf-8") as fh:
                r = json.load(fh)
            s = r["arms"][a.arm]
            has_choice &= "choice" in s
            arm_has_draft = "draft_ok" in s
            has_draft_ok = arm_has_draft if has_draft_ok is None else (has_draft_ok and arm_has_draft)
            for i, q in enumerate(r["ids"]):
                if q not in T:
                    continue
                t, al, ok = T[q], bool(s["triggered"][i]), bool(s["ok"][i])
                draft_ok_i = bool(s["draft_ok"][i]) if arm_has_draft else bool(t["host_a"])
                c = s["choice"][i] if "choice" in s else None
                S["alarms"] += al
                if arm_has_draft:
                    own_rescues += int((not draft_ok_i) and ok)
                    own_damages += int(draft_ok_i and (not ok))
                if not draft_ok_i and any(t[f"e{k}"] for k in range(E)):
                    S["fixable"] += 1
                    if not al:
                        S["no_alarm"] += 1
                    else:
                        S["alarm"] += 1
                        S["alarm_ok"] += ok
                        S["kept_draft"] += c == 0
                        S["wrong_alt"] += (c is not None and c > 0 and not ok)
                if al and draft_ok_i:
                    S["alarms_host_ok"] += 1
                    S["damaged"] += not ok
        extra = f" own_rescues={own_rescues} own_damages={own_damages} (draft=own)" if has_draft_ok else ""
        print(f"{rep} {a.arm}: " + " ".join(f"{k}={v}" for k, v in S.items()) + extra + ("" if has_choice else " (no choice recorded)"))


if __name__ == "__main__":
    main()
