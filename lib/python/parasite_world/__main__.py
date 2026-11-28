"""python -m parasite_world {calibrate,oracle,life} <checkpoint> ..."""
import argparse
import json
from dataclasses import fields
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .oracle import answers, ceiling
from .tasks import FAMILIES, stream
from .world import ARMS, Physics


def load(path, dtype):
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, local_files_only=True,
                                                 attn_implementation="eager")
    return model.to("cuda" if torch.cuda.is_available() else "cpu").eval().requires_grad_(False), tok


def layer_range(text, depth):
    lo, hi = (int(x) for x in text.split(":")) if text else (0, depth)
    return list(range(lo, hi))


def physics_from(sets, worlds=None):
    """--set key=value for every world, or key=v1,v2,... one value per world (§17.11): a Physics, or a list of them
    when some parameter differs between worlds."""
    types = {f.name: f.type for f in fields(Physics)}
    parsed = {}
    for item in sets or []:
        key, value = item.split("=", 1)
        if key not in types:
            raise SystemExit(f"Unknown physics parameter {key}")
        kind = types[key]
        cast = (lambda v: v) if kind in (str, "str") else int if kind in (int, "int") else float
        parsed[key] = [cast(v) for v in value.split(",")]
    per_world = {k: v for k, v in parsed.items() if len(v) > 1}
    if per_world and worlds is None:
        raise SystemExit("one value per world needs to know the worlds")
    for k, v in per_world.items():
        if len(v) != worlds:
            raise SystemExit(f"{k}: {len(v)} values for {worlds} worlds")
    phs = []
    for b in range(worlds if per_world else 1):
        p = Physics()
        for k, v in parsed.items():
            setattr(p, k, v[b] if len(v) > 1 else v[0])
        phs.append(p)
    return phs if per_world else phs[0]


def main():
    ap = argparse.ArgumentParser(prog="parasite_world")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="the host alone on life tasks, per family (§7.4)")
    c.add_argument("checkpoint", type=Path)
    c.add_argument("--families", default=",".join(FAMILIES))
    c.add_argument("--tasks", type=int, default=40, help="per family")
    o = sub.add_parser("oracle", help="EP0: the channel's ceiling")
    o.add_argument("checkpoint", type=Path)
    o.add_argument("out", type=Path)
    o.add_argument("--families", default="archived4,linear")
    o.add_argument("--tasks", type=int, default=30, help="life tasks scanned per family")
    o.add_argument("--layers", default="")
    o.add_argument("--betas", default="0.05,0.1,0.25,0.5")
    o.add_argument("--steps", type=int, default=60)
    l = sub.add_parser("life", help="EP2: worlds over the life stream")
    l.add_argument("checkpoint", type=Path)
    l.add_argument("out", type=Path)
    l.add_argument("--arms", default="verdict,c2,c3,c6")
    l.add_argument("--families", default="archived4,linear")
    l.add_argument("--tasks", type=int, default=300)
    l.add_argument("--layers", default="")
    l.add_argument("--k", type=int, default=8)
    l.add_argument("--seed", type=int, default=11)
    l.add_argument("--snapshot-every", type=int, default=100)
    l.add_argument("--max-new", type=int, default=8)
    l.add_argument("--set", action="append", help="physics override, key=value, or key=v1,v2,... one value per world")
    l.add_argument("--payoff", choices=("twin", "host"), default="twin",
                   help="counterfactual of §7.2: each world's noise twin (default) or the host alone")
    l.add_argument("--modes", default="delayed",
                   help="§17.5, one per arm or one for all: delayed, shared, shared_silent, shared_shuffled")
    q = sub.add_parser("probe", help="§17.5: read the shared state, nothing, or another world's, from one state")
    q.add_argument("checkpoint", type=Path)
    q.add_argument("out", type=Path)
    q.add_argument("--families", default="archived4,archived8")
    q.add_argument("--warm", type=int, default=50, help="life tasks before the first probe")
    q.add_argument("--tasks", type=int, default=200, help="probe tasks")
    q.add_argument("--worlds", type=int, default=4)
    q.add_argument("--layers", default="")
    q.add_argument("--k", type=int, default=8)
    q.add_argument("--seed", type=int, default=11)
    q.add_argument("--max-new", type=int, default=8)
    q.add_argument("--payoff", choices=("twin", "host"), default="twin")
    q.add_argument("--resume", action="store_true", help="go on from the last checkpoint in out")
    q.add_argument("--checkpoint-every", type=int, default=100)
    q.add_argument("--set", action="append", help="physics override, key=value, or key=v1,v2,... one value per world")
    u = sub.add_parser("audit", help="§17.6: does publishing pay the species that publishes, when it helps the host?")
    u.add_argument("checkpoint", type=Path)
    u.add_argument("out", type=Path)
    u.add_argument("--families", default="archived4,archived8")
    u.add_argument("--warm", type=int, default=50, help="life tasks before the first audit")
    u.add_argument("--tasks", type=int, default=150, help="audit tasks")
    u.add_argument("--worlds", type=int, default=4)
    u.add_argument("--per-task", type=int, default=4, help="species silenced per task, one branch each")
    u.add_argument("--layers", default="")
    u.add_argument("--k", type=int, default=8)
    u.add_argument("--seed", type=int, default=11)
    u.add_argument("--max-new", type=int, default=8)
    u.add_argument("--payoff", choices=("twin", "host"), default="twin")
    u.add_argument("--set", action="append", help="physics override, key=value, or key=v1,v2,... one value per world")
    a = ap.parse_args()

    if a.cmd == "calibrate":
        model, tok = load(a.checkpoint, torch.bfloat16)
        eos = model.generation_config.eos_token_id
        stops = torch.tensor(eos if isinstance(eos, list) else [eos], device=model.device)
        for fam in a.families.split(","):
            ok = 0
            for task in stream("life", [fam], a.tasks):
                ids = tok.apply_chat_template([dict(role="user", content=task["prompt"])], tokenize=True,
                                              add_generation_prompt=True)
                target = tok.encode(task["answer"], add_special_tokens=False) + [int(stops[0])]
                full = torch.tensor(ids + target, device=model.device)
                with torch.no_grad():
                    ok += answers(model(input_ids=full[None]).logits[0].float(), len(ids),
                                  torch.tensor(target, device=model.device), stops)
            print(json.dumps(dict(family=fam, tasks=a.tasks, correct=ok, accuracy=ok / a.tasks)), flush=True)
    elif a.cmd == "oracle":
        model, tok = load(a.checkpoint, torch.float32)
        a.out.mkdir(parents=True, exist_ok=False)
        tasks = stream("life", a.families.split(","), a.tasks * len(a.families.split(",")))
        layers = layer_range(a.layers, model.config.num_hidden_layers)
        betas = [float(x) for x in a.betas.split(",")]
        summary, rows = ceiling(model, tok, tasks, layers, betas, steps=a.steps,
                                log=lambda *x: print(*x, flush=True))
        summary |= dict(layers=layers, betas=betas, steps=a.steps, families=a.families.split(","))
        (a.out / "oracle.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    elif a.cmd == "audit":
        model, tok = load(a.checkpoint, torch.bfloat16)
        from .audit import audit
        summary = audit(model, tok, a.checkpoint, a.out, a.families.split(","), a.warm, a.tasks,
                        layer_range(a.layers, model.config.num_hidden_layers), physics_from(a.set, a.worlds), a.seed,
                        worlds=a.worlds, per_task=a.per_task, k=a.k, max_new=a.max_new, payoff=a.payoff,
                        log=lambda *x: print(*x, flush=True))
        print(json.dumps(summary, indent=2))
    elif a.cmd == "probe":
        model, tok = load(a.checkpoint, torch.bfloat16)
        from .probe import probe
        summary = probe(model, tok, a.checkpoint, a.out, a.families.split(","), a.warm, a.tasks,
                        layer_range(a.layers, model.config.num_hidden_layers), physics_from(a.set, a.worlds), a.seed,
                        worlds=a.worlds, k=a.k, max_new=a.max_new, payoff=a.payoff,
                        log=lambda *x: print(*x, flush=True), resume=a.resume, checkpoint_every=a.checkpoint_every)
        print(json.dumps(summary, indent=2))
    else:
        arms = a.arms.split(",")
        for arm in arms:
            if arm not in ARMS:
                raise SystemExit(f"Unknown arm {arm}; known {sorted(ARMS)}")
        model, tok = load(a.checkpoint, torch.bfloat16)
        from .life import live
        summary = live(model, tok, a.checkpoint, a.out, arms, a.tasks, a.families.split(","),
                       layer_range(a.layers, model.config.num_hidden_layers), physics_from(a.set, len(arms)), a.seed,
                       k=a.k, snapshot_every=a.snapshot_every, max_new=a.max_new,
                       log=lambda *x: print(*x, flush=True), payoff=a.payoff,
                       modes=a.modes.split(",") if "," in a.modes else a.modes)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
