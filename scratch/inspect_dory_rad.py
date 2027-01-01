import sys, torch
sys.path.insert(0, "/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer/lib/python")
from colony_world.benchmarks import verify_answers_batch

d = torch.load("/mnt/d/AntigravityWorkspace/neurosym-worlds-explorer/runs/dory2-colony/radiography_201.pt", map_location="cpu", weights_only=False)
its, txts, end = d["items"], d["txts"], d["ended"]
oks = [bool(v) for v in verify_answers_batch(txts, [it["answer"] for it in its], "math_boxed")]

trn = [i for i in range(len(its)) if (not oks[i]) and ((not end[i]) or ("</think>" not in txts[i]))]
wrg = [i for i in range(len(its)) if (not oks[i]) and end[i] and ("</think>" in txts[i])]
sol = [i for i in range(len(its)) if oks[i]]

# Check how many TRUNCATED traces ALREADY found the exact right answer somewhere inside <think>!!
ans_found_in_think = 0
for i in trn:
    ans = str(its[i]["answer"]).strip()
    if ans and len(ans) >= 2 and ans in txts[i]:
        ans_found_in_think += 1
print(f"SOLVED={len(sol)} | REAL_WRONG={len(wrg)} | TRUNC_THINK={len(trn)}")
print(f"  Of {len(trn)} TRUNC_THINK traces, exact answer string appears inside unfinished <think> in {ans_found_in_think}/{len(trn)}!")

for i in trn[:2] + [j for j in trn if its[j]["source"] == "aime24"][:3]:
    t = txts[i]
    w_cnt = sum(t.lower().count(k) for k in ("wait", "recheck", "double check", "let me check", "check again", "hold on"))
    ans = str(its[i]["answer"]).strip()
    has_a = ans in t
    print(f"\n=== [{i}] {its[i]['uid']} ans={ans!r} in_think={has_a} len={len(d['tids'][i])} doubt_phrases={w_cnt} ===")
    print("  MID :", t[len(t)//2 : len(t)//2 + 320].replace("\n", " "))
    print("  TAIL:", t[-320:].replace("\n", " "))
