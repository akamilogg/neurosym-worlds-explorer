"""Black-box acceptance & unit tests for M1 `draft_ok`/`draft_n` instrumentation and reporting."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from colony_serving import TwoOrganSymbiontBundle  # noqa: E402
from colony_world.tools import v3_mole_colony_select as msel  # noqa: E402
from colony_world.tools import v3_select_decomp as decomp  # noqa: E402
from colony_world.v3 import (  # noqa: E402
    ContrastiveSensoryRetina,
    MultilayerContrastiveRetina,
    SeedCodeColonyConfig,
    SeedCodeSymbiontColony,
    compress_concept_seq,
    fit_multilayer_compressor,
    fit_multilayer_passing_manifold,
)


def _export_deterministic_colony(bdir: Path, bundle_id: str, *, seed: int = 7) -> None:
    """Export a real TwoOrganSymbiontBundle whose trigger/commit are controlled deterministically via proprio[:, 0]."""
    torch.manual_seed(seed)
    layers = [12, 18, 22]
    D_raw, D_comp, Q, M = 16, 8, 8, 4
    raw_by_l = {li: [torch.randn(4, D_raw) for _ in range(Q)] for li in layers}
    comp = fit_multilayer_compressor(raw_by_l, proj_dim=D_comp)
    comp_seqs = {li: [compress_concept_seq(x, comp[li]) for x in raw_by_l[li]] for li in layers}
    man = fit_multilayer_passing_manifold(comp_seqs, concept_dim=4)
    s1_d = dict(
        max_tok=64,
        ok=[(i % 2 == 0) for i in range(Q)],
        proprio=[torch.randn(4, 5) for _ in range(Q)],
        comp_by_l=comp_seqs,
    )
    s2_d = {
        i: dict(
            ok=[((i + m) % 2 == 0) for m in range(M - 1)],
            proprio=[torch.randn(4, 5) for _ in range(M - 1)],
            comp_by_l={
                li: [compress_concept_seq(torch.randn(4, D_raw), comp[li]) for _ in range(M - 1)]
                for li in layers
            },
        )
        for i in range(Q)
    }
    core = MultilayerContrastiveRetina(layers, lam_trig=10.0, lam_rank=10.0, subspace_dim=2).fit(
        {"dom": s1_d}, {"dom": s2_d}, ["dom"], k_alt=M - 1,
    )
    retina = ContrastiveSensoryRetina(layers, man, core)
    col = SeedCodeSymbiontColony(
        layers,
        cfg=SeedCodeColonyConfig(inheritance="epigenetic_0.5", n_agents=6, code_dim=4, d_slot=retina.d_slot, seed=seed),
    )
    # Trigger iff mean entropy (Xg[:, 2]) > 0.5; commit picks lowest-entropy candidate (highest Xgc[:, 22]).
    for net in (col.trigger_net, col.commit_net):
        net.W0_out.zero_()
        net.U_out.zero_()
        net.b_out.zero_()
        net.w_lin.zero_()
        net.w_lin_birth.zero_()
    col.trigger_net.w_lin[2] = 10.0
    col.tau_trigger = 5.0
    col.commit_net.w_lin[22] = 10.0
    col.commit_net.margin_raw.fill_(-10.0)
    col.delta_override = 0.0

    TwoOrganSymbiontBundle.export(
        bdir,
        bundle_id,
        col,
        L=28,
        H=64,
        d_model=D_raw,
        chunk_size=6,
        capture_prompt_end=True,
        use_birth_seed=True,
        delib_short_max_tokens=0,
        delib_max_tokens=64,
        k_alt=msel.N_EXP + msel.N_SAMP,
        temp=msel.TEMP,
        compressor=comp,
        retina=retina,
        domain_tags=["gsm8k_std"],
    )


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


class TestMoleSelectInstrumentation(unittest.TestCase):
    def test_01_phase_eval_records_own_draft_ok_and_n_distinct_from_host(self):
        """`phase_eval` records `draft_ok`/`draft_n` from each adaptive arm's own Stage-1 draft, leaving host_a/b untouched."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs = root / "runs"
            out = runs / "v3-mole-select"
            out.mkdir(parents=True, exist_ok=True)
            _export_deterministic_colony(out / "select.colony", "select_test", seed=11)
            _export_deterministic_colony(runs / "v3-e1-retina" / "symbiont_e1_univ7_pruned3.colony", "e1_test", seed=12)

            fresh = {
                "gsm8k_std": [
                    {"id": f"g{i}", "prompt": f"Q{i}", "answer": "42", "verifier": "boxed", "max_new_tokens": 64}
                    for i in range(4)
                ],
                "C": [
                    {"id": f"c{i}", "prompt": f"C{i}", "answer": "YES", "verifier": "exact", "max_new_tokens": 32}
                    for i in range(2)
                ],
            }

            class _FakeTok:
                def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                    return msgs[-1]["content"]

                def encode(self, txt, add_special_tokens=False):
                    # Encode domain + index deterministically in prompt token IDs
                    return [ord(c) for c in txt]

                def convert_tokens_to_ids(self, tok_str):
                    return 999

            class _FakeLoRARequest:
                def __init__(self, name, lora_int_id, path):
                    self.name = name
                    self.lora_int_id = lora_int_id
                    self.path = path

            class _FakeVLLMEngine:
                def __init__(self, *a, **kw):
                    self.tok = kw.get("tok") or a[2]
                    self.s1_calls = {"gsm8k_std": 0, "C": 0}
                    self.stage2_lora_names = []

                def acquire(self):
                    pass

                def release(self):
                    pass

                def enable_concept_tap(self, *a, **kw):
                    pass

                def generate_routed(self, prompts, routes, n=1, temperature=0.0, lora_requests=None, **kw):
                    # Identify domain by prompt length/prefix encoded via ord('Q') vs ord('C')
                    is_c = bool(prompts and prompts[0][0][0] == ord("C"))
                    dom = "C" if is_c else "gsm8k_std"
                    outs, cs, prs = [], [], []

                    def _row(tok_len: int, text: str, ent: float):
                        out_ids = list(range(1, tok_len + 1))
                        c = {li: torch.ones(4, 16) * 0.25 for li in (12, 18, 22)}
                        pr = torch.zeros(4, 5)
                        pr[:, 0] = float(ent)
                        return [(out_ids, True, text)], c, [pr]

                    # Stage-2 expert batch (greedy with lora_requests) or Stage-2 sampling batch (temperature > 0)
                    if lora_requests is not None:
                        self.stage2_lora_names.append([lr.name for lr in lora_requests])
                        # Flagged gsm8k_std questions in select are q0, q1, q2 (4 experts each = 12 prompts)
                        for idx in range(len(prompts)):
                            qi = idx // msel.N_EXP
                            ei = idx % msel.N_EXP
                            if qi == 0 and ei == 0:
                                r = _row(14, "\\boxed{42}", ent=0.0)   # q0: expert 0 rescues (lowest entropy -> chosen)
                            else:
                                r = _row(15, "\\boxed{99}", ent=4.0)
                            outs.append(r[0]); cs.append(r[1]); prs.append(r[2])
                        return outs, cs, prs

                    if float(temperature) > 0.0:
                        # Either select Stage-2 samples (3 per flagged q) or e1_plain Stage-2 (7 per flagged q)
                        if len(prompts) == 9:
                            # select samples for q0, q1, q2
                            for idx in range(len(prompts)):
                                qi = idx // msel.N_SAMP
                                si = idx % msel.N_SAMP
                                if qi == 1 and si == 0:
                                    r = _row(16, "\\boxed{99}", ent=0.0)  # q1: sample 0 damages (lowest entropy -> chosen)
                                else:
                                    r = _row(17, "\\boxed{42}", ent=4.0)
                                outs.append(r[0]); cs.append(r[1]); prs.append(r[2])
                        else:
                            # e1_plain Stage 2 (1 flagged question -> 7 samples): alt 0 rescues with lowest entropy
                            for idx in range(len(prompts)):
                                r = _row(18, "\\boxed{42}" if idx == 0 else "\\boxed{99}", ent=0.0 if idx == 0 else 4.0)
                                outs.append(r[0]); cs.append(r[1]); prs.append(r[2])
                        return outs, cs, prs

                    # Stage-1 greedy pass: 0=host_a, 1=select, 2=e1_plain, 3=host_b
                    arm_idx = self.s1_calls[dom]
                    self.s1_calls[dom] += 1
                    if dom == "gsm8k_std":
                        specs = {
                            0: [("42", 10, 0.0), ("42", 10, 0.0), ("42", 10, 0.0), ("42", 10, 0.0)],   # host_a: 4/4
                            1: [("99", 3, 2.0), ("42", 5, 2.0), ("99", 7, 2.0), ("42", 9, 0.0)],      # select draft: [F, T, F, T], trig [T, T, T, F]
                            2: [("42", 4, 0.0), ("99", 6, 2.0), ("99", 8, 0.0), ("42", 10, 0.0)],     # e1 draft: [T, F, F, T], trig [F, T, F, F]
                            3: [("99", 11, 0.0), ("99", 11, 0.0), ("99", 11, 0.0), ("99", 11, 0.0)],  # host_b: 0/4
                        }[arm_idx]
                        for ans, ntok, ent in specs:
                            r = _row(ntok, f"\\boxed{{{ans}}}", ent=ent)
                            outs.append(r[0]); cs.append(r[1]); prs.append(r[2])
                    else:
                        specs = {
                            0: [("YES", 8, 0.0), ("YES", 8, 0.0)],   # host_a: 2/2
                            1: [("YES", 2, 0.0), ("NO", 4, 0.0)],    # select draft: [T, F], 0 triggers
                            2: [("NO", 3, 0.0), ("YES", 5, 0.0)],    # e1 draft: [F, T], 0 triggers
                            3: [("NO", 9, 0.0), ("NO", 9, 0.0)],     # host_b: 0/2
                        }[arm_idx]
                        for ans, ntok, ent in specs:
                            r = _row(ntok, ans, ent=ent)
                            outs.append(r[0]); cs.append(r[1]); prs.append(r[2])
                    return outs, cs, prs

            with (
                mock.patch("vllm.lora.request.LoRARequest", _FakeLoRARequest),
                mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=_FakeTok()),
                mock.patch.object(msel, "_experts", return_value={k: f"exp_{k}" for k in range(msel.N_EXP)}),
                mock.patch("colony_world.tools.v3_fresh_eval.build_fresh", return_value=fresh),
                mock.patch("colony_world.vllm_colony_engine.ColonyVLLMEngine", _FakeVLLMEngine),
            ):
                args = SimpleNamespace(runs_dir=str(runs), limit=0, rep=0, seeds=[44])
                with contextlib.redirect_stdout(io.StringIO()):
                    msel.phase_eval(args, out)

            rec_g = json.loads((out / "records" / "gsm8k_std.json").read_text(encoding="utf-8"))
            rec_c = json.loads((out / "records" / "C.json").read_text(encoding="utf-8"))

            for rec in (rec_g, rec_c):
                self.assertNotIn("draft_ok", rec["arms"]["host_a"])
                self.assertNotIn("draft_n", rec["arms"]["host_a"])
                self.assertNotIn("draft_ok", rec["arms"]["host_b"])
                self.assertNotIn("draft_n", rec["arms"]["host_b"])

            sel_g = rec_g["arms"]["select"]
            self.assertEqual(sel_g["draft_ok"], [False, True, False, True])
            self.assertEqual(sel_g["draft_n"], [3, 5, 7, 9])
            self.assertEqual(sel_g["triggered"], [True, True, True, False])
            self.assertEqual(sel_g["choice"], [1, 5, 0, -1])
            self.assertEqual(sel_g["ok"], [True, False, False, True])
            self.assertEqual(sel_g["n"], [14, 16, 7, 9])
            self.assertEqual(sel_g["overrides"], 2)

            e1_g = rec_g["arms"]["e1_plain"]
            self.assertEqual(e1_g["draft_ok"], [True, False, False, True])
            self.assertEqual(e1_g["draft_n"], [4, 6, 8, 10])
            self.assertEqual(e1_g["triggered"], [False, True, False, False])
            self.assertEqual(e1_g["ok"], [True, True, False, True])

            self.assertEqual(rec_c["arms"]["select"]["draft_ok"], [True, False])
            self.assertEqual(rec_c["arms"]["select"]["draft_n"], [2, 4])
            self.assertEqual(rec_c["arms"]["select"]["triggered"], [False, False])
            self.assertEqual(rec_c["arms"]["e1_plain"]["draft_ok"], [False, True])
            self.assertEqual(rec_c["arms"]["e1_plain"]["draft_n"], [3, 5])

    def test_02_phase_report_legacy_and_new_json(self):
        """`phase_report` handles both legacy JSONs (no `draft_ok`) and new JSONs (with `draft_ok`, `choice`, `C`)."""
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            # 1) Legacy JSONs (no draft_ok)
            _write_json(out / "records" / "gsm8k_std.json", {
                "ids": ["q0", "q1", "q2"],
                "arms": {
                    "host_a": {"ok": [True, False, False], "n": [10, 10, 10]},
                    "select": {"ok": [True, True, False], "n": [10, 12, 12], "triggered": [False, True, True], "overrides": 1, "choice": [-1, 1, 0]},
                    "e1_plain": {"ok": [True, False, False], "n": [10, 10, 10], "triggered": [False, False, True], "overrides": 0, "choice": [-1, -1, 0]},
                    "host_b": {"ok": [True, False, False], "n": [10, 10, 10]},
                },
            })
            buf_leg = io.StringIO()
            with contextlib.redirect_stdout(buf_leg):
                msel.phase_report(SimpleNamespace(limit=0), out)
            txt_leg = buf_leg.getvalue()
            self.assertIn("select    vs host_a: +1/-0 net +1", txt_leg)
            self.assertNotIn("vs own draft_ok:", txt_leg)

            # 2) New JSONs with `draft_ok` differing from `host_a` + control C
            _write_json(out / "records" / "gsm8k_std.json", {
                "ids": ["q0", "q1", "q2", "q3"],
                "arms": {
                    "host_a": {"ok": [True, True, True, True], "n": [10, 10, 10, 10]},
                    "select": {
                        "ok": [True, False, False, True],
                        "draft_ok": [False, True, False, True],
                        "draft_n": [3, 5, 7, 9],
                        "n": [14, 16, 7, 9],
                        "triggered": [True, True, True, False],
                        "overrides": 2,
                        "choice": [1, 5, 0, -1],
                    },
                    "e1_plain": {
                        "ok": [True, True, False, True],
                        "draft_ok": [True, False, False, True],
                        "draft_n": [4, 6, 8, 10],
                        "n": [4, 18, 8, 10],
                        "triggered": [False, True, False, False],
                        "overrides": 1,
                        "choice": [-1, 1, -1, -1],
                    },
                    "host_b": {"ok": [False, False, False, False], "n": [11, 11, 11, 11]},
                },
            })
            _write_json(out / "records" / "C.json", {
                "ids": ["c0", "c1"],
                "arms": {
                    "host_a": {"ok": [True, True], "n": [5, 5]},
                    "select": {"ok": [True, False], "draft_ok": [True, False], "draft_n": [2, 4], "n": [2, 4], "triggered": [False, False], "overrides": 0, "choice": [-1, -1]},
                    "e1_plain": {"ok": [False, True], "draft_ok": [False, True], "draft_n": [3, 5], "n": [3, 5], "triggered": [False, False], "overrides": 0, "choice": [-1, -1]},
                    "host_b": {"ok": [False, False], "n": [6, 6]},
                },
            })
            buf_new = io.StringIO()
            with contextlib.redirect_stdout(buf_new):
                msel.phase_report(SimpleNamespace(limit=0), out)
            txt_new = buf_new.getvalue()
            self.assertIn("select    vs host_a: +0/-2 net -2", txt_new)
            self.assertIn(
                "vs own draft_ok: +1/-1 net +0 ratio 1.00 p=1.0000 | C +0/-0 net +0 | "
                "decisions kept_draft_ok=0 kept_draft_bad=1 changed_ok=1 changed_bad=1",
                txt_new,
            )
            self.assertIn("own draft per domain gsm8k_std:+1/-1", txt_new)
            self.assertIn("vs own draft_ok: +1/-0 net +1 ratio 1.00", txt_new)

    def test_03_phase_report_reps_legacy_and_new_json(self):
        """`phase_report_reps` supports legacy `records_rep1` (host_a fallback) and new `draft_ok` records across reps."""
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            # Legacy rep1 only
            _write_json(out / "records_rep1" / "gsm8k_std.json", {
                "ids": ["q0", "q1", "q2"],
                "arms": {
                    "host_a": {"ok": [False, True, False], "n": [10, 10, 10]},
                    "select_s44": {"ok": [True, False, False], "n": [12, 12, 10], "triggered": [True, True, False], "overrides": 2, "choice": [2, 6, -1]},
                    "host_b": {"ok": [False, True, False], "n": [10, 10, 10]},
                },
            })
            buf_leg = io.StringIO()
            with contextlib.redirect_stdout(buf_leg):
                msel.phase_report_reps(SimpleNamespace(), out)
            txt_leg = buf_leg.getvalue()
            self.assertIn("select_s44    vs host_a: +1/-1 net +0", txt_leg)
            self.assertIn("rescues    by chosen candidate: expert=1", txt_leg)
            self.assertIn("damages    by chosen candidate: sample=1", txt_leg)
            self.assertNotIn("vs draft_ok:", txt_leg)

            # New rep0 (`records`) + rep1 (`records_rep1`) with `draft_ok` differing from `host_a`
            _write_json(out / "records" / "gsm8k_std.json", {
                "ids": ["q0", "q1", "q2", "q3"],
                "arms": {
                    "host_a": {"ok": [True, True, False, True], "n": [10, 10, 10, 10]},
                    "select_s44": {
                        "ok": [True, True, True, False],
                        "draft_ok": [False, False, True, True],
                        "draft_n": [4, 4, 4, 4],
                        "n": [12, 12, 4, 12],
                        "triggered": [True, True, True, True],
                        "overrides": 3,
                        "choice": [1, 6, 0, 2],
                    },
                    "host_b": {"ok": [True, True, False, True], "n": [10, 10, 10, 10]},
                },
            })
            _write_json(out / "records" / "C.json", {
                "ids": ["c0", "c1"],
                "arms": {
                    "host_a": {"ok": [True, True], "n": [5, 5]},
                    "select_s44": {"ok": [True, False], "draft_ok": [True, False], "draft_n": [3, 3], "n": [3, 3], "triggered": [False, False], "overrides": 0, "choice": [-1, -1]},
                    "host_b": {"ok": [True, True], "n": [5, 5]},
                },
            })
            _write_json(out / "records_rep1" / "gsm8k_std.json", {
                "ids": ["q0", "q1", "q2"],
                "arms": {
                    "host_a": {"ok": [True, True, True], "n": [10, 10, 10]},
                    "select_s44": {
                        "ok": [True, True, True],
                        "draft_ok": [False, False, True],
                        "draft_n": [4, 4, 4],
                        "n": [12, 12, 4],
                        "triggered": [True, True, False],
                        "overrides": 2,
                        "choice": [1, 5, -1],
                    },
                    "host_b": {"ok": [True, True, True], "n": [10, 10, 10]},
                },
            })
            buf_new = io.StringIO()
            with contextlib.redirect_stdout(buf_new):
                msel.phase_report_reps(SimpleNamespace(), out)
            txt_new = buf_new.getvalue()
            self.assertIn("select_s44    vs draft_ok: +2/-1 net +1 ratio 2.00 p=1.0000 C_alarms=0 C_damages=0", txt_new)
            self.assertIn("own-draft decisions: kept_draft_ok=1 kept_draft_bad=0 changed_ok=2 changed_bad=1", txt_new)
            self.assertIn("rescues    by chosen candidate: expert=1 sample=1", txt_new)
            self.assertIn("damages    by chosen candidate: expert=1", txt_new)
            self.assertIn("per domain (own draft) gsm8k_std:+2/-1", txt_new)
            self.assertIn("select_s44    vs draft_ok: +2/-0 net +2 ratio 2.00", txt_new)
            self.assertIn("select vs draft_ok     n=2 net mean +1.5", txt_new)

    def test_04_select_decomp_legacy_and_new_select_dir(self):
        """`v3_select_decomp` supports legacy fallback to `host_a` and new `draft_ok` records via `--select-dir`."""
        with tempfile.TemporaryDirectory() as td:
            runs = Path(td) / "runs"
            tbl_dir = runs / "v3-router-probe" / "table_fresh"
            tbl_dir.mkdir(parents=True, exist_ok=True)
            # Table has 4 questions: q0, q1 host_a=True; q2, q3 host_a=False (fixable by e0)
            torch.save({
                "ids": ["q0", "q1", "q2", "q3"],
                "ok": {
                    "host_a": torch.tensor([True, True, False, False]),
                    "e0": torch.tensor([False, True, True, True]),
                    "e1": torch.tensor([False, False, False, False]),
                    "host_b": torch.tensor([True, True, True, False]),
                },
            }, tbl_dir / "gsm8k_std.pt")
            # Control table C.pt must be skipped
            torch.save({
                "ids": ["c0"],
                "ok": {"host_a": torch.tensor([True]), "e0": torch.tensor([False]), "e1": torch.tensor([False]), "host_b": torch.tensor([True])},
            }, tbl_dir / "C.pt")

            # 1) Legacy records in default `<runs>/v3-mole-select/records_rep1` (no `draft_ok`)
            _write_json(runs / "v3-mole-select" / "records_rep1" / "gsm8k_std.json", {
                "ids": ["q0", "q1", "q2", "q3"],
                "arms": {
                    "select_s44": {
                        "ok": [False, True, True, False],
                        "triggered": [True, False, True, False],
                        "choice": [1, -1, 1, -1],
                    },
                },
            })
            buf_leg = io.StringIO()
            with mock.patch.object(sys, "argv", ["v3_select_decomp", "--runs-dir", str(runs), "--reps", "records_rep1"]):
                with contextlib.redirect_stdout(buf_leg):
                    decomp.main()
            txt_leg = buf_leg.getvalue()
            self.assertIn("fresh table: 4 questions, host_a ok 2, host failures 2", txt_leg)
            self.assertIn(
                "records_rep1 select_s44: fixable=2 no_alarm=1 alarm=1 alarm_ok=1 kept_draft=0 wrong_alt=0 alarms=2 alarms_host_ok=1 damaged=1",
                txt_leg,
            )
            self.assertNotIn("(draft=own)", txt_leg)

            # 2) New records in custom `--select-dir` with `draft_ok` != table `host_a` (and C.json skipped, plus rep2 without choice)
            custom_dir = Path(td) / "custom_select"
            # q0: draft_ok=False (fixable by e0=False? No, e0=False -> not fixable), final ok=True -> own_rescue=1
            # q1: draft_ok=False (fixable since e0=True), alarm=True, choice=0 (kept_draft), ok=False -> fixable=1, alarm=1, kept_draft=1
            # q2: draft_ok=True, alarm=True, choice=1, ok=False -> alarms_host_ok=1, damaged=1, own_damage=1
            # q3: draft_ok=False (fixable since e0=True), alarm=True, choice=1, ok=True -> fixable=1, alarm=1, alarm_ok=1, own_rescue=1
            _write_json(custom_dir / "records_rep1" / "gsm8k_std.json", {
                "ids": ["q0", "q1", "q2", "q3"],
                "arms": {
                    "select_s44": {
                        "ok": [True, False, False, True],
                        "draft_ok": [False, False, True, False],
                        "triggered": [True, True, True, True],
                        "choice": [5, 0, 1, 1],
                    },
                },
            })
            _write_json(custom_dir / "records_rep1" / "C.json", {
                "ids": ["c0"],
                "arms": {"select_s44": {"ok": [False], "draft_ok": [True], "triggered": [True], "choice": [1]}},
            })
            _write_json(custom_dir / "records_rep2" / "gsm8k_std.json", {
                "ids": ["q0", "q1", "q2", "q3"],
                "arms": {
                    "select_s44": {
                        "ok": [True, True, True, False],
                        "draft_ok": [False, False, True, False],
                        "triggered": [True, True, False, False],
                    },
                },
            })
            buf_new = io.StringIO()
            with mock.patch.object(
                sys,
                "argv",
                ["v3_select_decomp", "--runs-dir", str(runs), "--select-dir", str(custom_dir), "--reps", "records_rep1", "records_rep2"],
            ):
                with contextlib.redirect_stdout(buf_new):
                    decomp.main()
            txt_new = buf_new.getvalue()
            self.assertIn(
                "records_rep1 select_s44: fixable=2 no_alarm=0 alarm=2 alarm_ok=1 kept_draft=1 wrong_alt=0 "
                "alarms=4 alarms_host_ok=1 damaged=1 own_rescues=2 own_damages=1 (draft=own)",
                txt_new,
            )
            self.assertIn(
                "records_rep2 select_s44: fixable=2 no_alarm=1 alarm=1 alarm_ok=1 kept_draft=0 wrong_alt=0 "
                "alarms=2 alarms_host_ok=0 damaged=0 own_rescues=2 own_damages=0 (draft=own) (no choice recorded)",
                txt_new,
            )


if __name__ == "__main__":
    unittest.main()
