import math, torch
from pathlib import Path

d = torch.load("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer/runs/colony-v3/off_manifold_duel/stage2_duel_full.pt", map_location="cpu", weights_only=False)
its = d["items"]
res = d["results"]
N = len(its)

print("=== PER-COLONY BREAKDOWN ===")
for nm in ("ev16_gate_L2_t0", "ev16_sp_t0", "rnd16_gate_L2_t0", "rnd16_sp_t0"):
    r = res[nm]
    tot_h = sum(sum(row) for row in r["oks_nm"])
    nz = [(c, v) for c, v in zip(r["colony_names"], r["per_colony_solved"]) if v > 0]
    # First 6 = real evolved/transplanted; last 10 = mutated/chimeras
    first6_qs = sum(any(r["oks_nm"][q][:6]) for q in range(N))
    last10_qs = sum(any(r["oks_nm"][q][6:]) for q in range(N))
    print(f"{nm:18s}: uniq={r['solved_count']:2d}/64 | tot_hits={tot_h:2d}/1024 ({100*tot_h/1024:.2f}%) | first6={first6_qs} last10={last10_qs} | nonzero={nz}")

print("\n=== THERMAL HIT RATES ===")
for nm in ("th_t075", "th_t100", "th_t120", "th_mixed"):
    r = res[nm]
    tot_h = sum(sum(row) for row in r["oks_nm"])
    h16 = sum(sum(row[:16]) for row in r["oks_nm"])
    print(f"{nm:12s}: uniq@16={r['pass_at_k'][15]:2d}/64 (hits@16={h16:2d}/1024={100*h16/1024:.2f}%) | uniq@96={r['solved_count']:2d}/64 (tot_hits={tot_h:3d}/6144={100*tot_h/6144:.2f}%)")

print("\n=== CHECK: WHY DID ev03..ev05 & rnd03..rnd05 TAKE ~18s (vs ~45s) & GET HIGH HITS? ===")
for nm in ("ev16_gate_L2_t0", "rnd16_gate_L2_t0"):
    r = res[nm]
    for m, cname in enumerate(r["colony_names"]):
        lens = [len(r["tids_nm"][q][m]) for q in range(N)]
        mean_l = sum(lens) / N
        print(f"  {nm} {cname:16s}: solved={r['per_colony_solved'][m]} | mean_toks={mean_l:.1f}")

print("\n=== COLONY_ONLY_UNIQUE (q=31, 0/384 across all thermal!) ===")
q = 31
print("ID:", its[q].get("id"), "| Answer:", its[q].get("answer"))
print("Prompt:", str(its[q].get("prompt", ""))[:400])
for nm in ("ev16_gate_L2_t0", "ev16_sp_t0", "rnd16_gate_L2_t0"):
    r = res[nm]
    for m, ok in enumerate(r["oks_nm"][q]):
        if ok:
            print(f"  SOLVED BY {nm} -> {r['colony_names'][m]} (len={len(r['tids_nm'][q][m])}):")
            print("   ", r["txts_nm"][q][m][:500].replace("\n", " "))

# Exact binomial test: Evolved-16 L=2 (13/1024 hits, 9/64 unique) vs Random-16 L=2 (4/1024 hits, 4/64 unique)
ev_m = res["ev16_gate_L2_t0"]["solved_mask"]
rn_m = res["rnd16_gate_L2_t0"]["solved_mask"]
ev_only = sum(e and not r for e, r in zip(ev_m, rn_m))
rn_only = sum(r and not e for e, r in zip(ev_m, rn_m))
both_er = sum(e and r for e, r in zip(ev_m, rn_m))
# Exact two-sided McNemar binomial p
k_min = min(ev_only, rn_only)
n_disc = ev_only + rn_only
p_mcn = sum(math.comb(n_disc, k) for k in range(k_min + 1)) * 2.0 / (2 ** n_disc) if n_disc > 0 else 1.0
print(f"\nEvolved-16 L=2 vs Random-16 L=2: ev_only={ev_only}, rnd_only={rn_only}, both={both_er}, McNemar p={p_mcn:.4f}")
