"""Unit, exact Day/Night parity, causality, and high-rank conditional rescue tests for Colony Physics v3."""
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from colony_serving import (  # noqa: E402
    ARCH_V3_SSM_GRAPH,
    SERVING_MODE_CAPABILITY,
    SERVING_MODE_EFFICIENCY,
    ColonyBatchMetadata,
    ColonyRegistry,
    V3SSMGraphOp,
    export_v3_bundle,
    export_vector_bundle,
    load_colony_manifest,
)
from colony_serving.fused import get_fused  # noqa: E402
from colony_world.v3 import (  # noqa: E402
    ColonyNetV3,
    ColonyV3Config,
    ColonyV3ResidualHook,
    causal_ssm_scan,
    compute_proprio_from_logits,
    effective_rank,
    mean_pairwise_cosine,
)


class _TinyLayer(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.eye_(self.proj.weight)

    def forward(self, x: torch.Tensor):
        # Return tuple like HF DecoderLayer `(hidden_states,)`
        return (x + 0.05 * torch.tanh(self.proj(x)),)


class _TinyTransformer(nn.Module):
    def __init__(self, L: int = 4, d_model: int = 64, vocab: int = 32):
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": d_model, "num_hidden_layers": L})()
        self.model = nn.Module()
        self.model.embed = nn.Embedding(vocab, d_model)
        self.model.layers = nn.ModuleList([_TinyLayer(d_model) for _ in range(L)])
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor):
        h = self.model.embed(input_ids)
        for lay in self.model.layers:
            h = lay(h)[0]
        logits = self.lm_head(h)
        return type("Out", (), {"logits": logits, "last_hidden": h})()


class TestColonyV3(unittest.TestCase):
    def test_01_causal_ssm_scan_prefill_equals_step_by_step(self):
        torch.manual_seed(0)
        rhos = (0.0, 0.5, 0.85, 0.96)
        x = torch.randn(2, 7, 32)
        full, st_full = causal_ssm_scan(x, rhos, state=None)

        st = None
        outs = []
        for t in range(7):
            o_t, st = causal_ssm_scan(x[:, t:t + 1, :], rhos, state=st)
            outs.append(o_t)
        stream = torch.cat(outs, dim=1)
        self.assertTrue(torch.allclose(full, stream, atol=1e-6))
        self.assertTrue(torch.allclose(st_full, st, atol=1e-6))

    def test_02_day_hook_matches_night_forward_exact(self):
        """Prove live `ColonyV3ResidualHook` (prefill + 3 decode steps) matches `ColonyNetV3.forward_worlds()` <1e-4."""
        torch.manual_seed(7)
        L, D, P = 4, 64, 16
        model = _TinyTransformer(L=L, d_model=D, vocab=24)
        model.eval()

        cfg = ColonyV3Config(
            W=2, N=20, init_alive=16, patch_size=P, global_dim=8,
            hidden_dim=8, key_dim=4, msg_dim=8, write_rank=2,
            comm_decay=0.7, beta=0.05, f_scale=1.0, seed=11,
        )
        col = ColonyNetV3(L=L, d_model=D, cfg=cfg, device="cpu")
        basis = torch.linalg.qr(torch.randn(L, D, 8))[0]
        col.set_global_basis(basis)

        # Prompt of length 3 + 2 decode steps (total 5 tokens; armed starting at pos=2 = last prompt token!)
        toks = torch.tensor([[1, 4, 9, 2, 7]])
        # First, run cleanly WITH hook and record pre-hook layer outputs + post-hook deltas + causal proprioception
        hook = ColonyV3ResidualHook.from_colony(model, col, world_j=0)

        # Instrument model layers BEFORE hook? Easier: hook modifies output in-place on layer output,
        # so for exact 1-step parity check, we check prefill(0..2) + decode(3) + decode(4) where
        # each step's layer input h_in_l is recorded right before hook modifies it!
        raw_h_per_step = []   # list of (L, D) raw layer outputs BEFORE colony delta
        applied_deltas = []   # list of (L, D) actual colony deltas added by hook
        u_props_used = []

        # Wrap hook cleanly: run live prefill + 2 decode steps on independent 1-token inputs (stateless tiny layer)
        # Note: `_TinyLayer` has no KV attention, so `model(toks[:, :3])` + `model(toks[:, 3:4])` + `model(toks[:, 4:5])`
        # produces the exact same sequence as a KV-cached decode!
        hook.arm(start_pos=2)

        # Capture exact raw layer outputs & hook outputs using a tiny spy wrapper
        # Actually, let's capture the pre-colony `h` for each forward pass by comparing against unhooked `_TinyLayer`
        # sequentially step by step!
        step_inputs = [toks[:, :3], toks[:, 3:4], toks[:, 4:5]]
        ssm_state = [None] * L
        H_ssm_trace = []
        hn_trace = []
        u_trace = []
        live_last_hidden = []

        # Helper to compute exact pre-delta `h` at each layer for the current step given hooked `h` flow
        # Even cleaner: hook runs AFTER layer `li`, so record `h_before` with a pre-registered hook BEFORE ColonyV3ResidualHook!
        hook.close()
        cap_before = {}
        cap_after = {}
        pre_handles = []
        for li in range(L):
            def _make_cap_b(li=li):
                def _cb(mod, args, out):
                    cap_before[li] = out[0].detach().clone()
                    return out
                return _cb
            pre_handles.append(model.model.layers[li].register_forward_hook(_make_cap_b()))

        hook = ColonyV3ResidualHook.from_colony(model, col, world_j=0)

        post_handles = []
        for li in range(L):
            def _make_cap_a(li=li):
                def _ca(mod, args, out):
                    cap_after[li] = out[0].detach().clone()
                    return out
                return _ca
            post_handles.append(model.model.layers[li].register_forward_hook(_make_cap_a()))

        hook.arm(start_pos=2)
        prev_logits = None
        gen_step = 0
        for s_i, inp_s in enumerate(step_inputs):
            cap_before.clear()
            cap_after.clear()
            with torch.no_grad():
                out_s = model(inp_s)

            # Update our reference SSM scan on exact pre-delta `cap_before[li]`
            H_step_layers = []
            hn_layers = []
            delta_layers = []
            for li in range(L):
                hb = cap_before[li]   # (1, T_s, D)
                ha = cap_after[li]    # (1, T_s, D)
                ssm_l, ssm_state[li] = causal_ssm_scan(hb, cfg.ssm_rhos, ssm_state[li])
                # Armed position is the LAST token of this forward (`pos=2` in prefill, `pos=0` in decode!)
                H_step_layers.append(ssm_l[0, -1])                # (M, D)
                hn_layers.append(hb[0, -1].float().norm())
                delta_layers.append((ha[0, -1] - hb[0, -1]).float())

            if prev_logits is None:
                u_step = torch.zeros(3)
            else:
                u_step = compute_proprio_from_logits(prev_logits, gen_step)[0]
            prev_logits = out_s.logits[:, -1, :].detach()
            gen_step += 1

            H_ssm_trace.append(torch.stack(H_step_layers, dim=0))  # (L, M, D)
            hn_trace.append(torch.stack(hn_layers, dim=0))         # (L,)
            u_trace.append(u_step)
            applied_deltas.append(torch.stack(delta_layers, dim=0))

        for h in pre_handles + post_handles:
            h.remove()
        hook.close()

        H_ssm_t = torch.stack(H_ssm_trace, dim=0)     # (3, L, M, D)
        U_prop_t = torch.stack(u_trace, dim=0)        # (3, 3)
        hn_t = torch.stack(hn_trace, dim=0)           # (3, L)
        seq_ids = torch.tensor([0, 0, 0], dtype=torch.long)
        live_dh = torch.stack(applied_deltas, dim=0)  # (3, L, D)

        with torch.no_grad():
            night_dh, _ = col.forward_worlds(
                H_ssm_t, U_prop_t, h_norm=hn_t, seq_ids=seq_ids, world_indices=[0],
            )
        max_err = float((live_dh - night_dh[0]).abs().max().item())
        self.assertLess(max_err, 1e-4, f"Day/Night residual delta mismatch: max_err={max_err}")
        self.assertGreater(float(live_dh.abs().max().item()), 1e-5, "Sanity: hook wrote non-zero residual deltas")

    def test_03_communication_causality_and_self_exclusion(self):
        torch.manual_seed(3)
        L, D, P = 4, 64, 16
        cfg = ColonyV3Config(W=1, N=4, init_alive=1, patch_size=P, global_dim=4, comm_decay=0.7, seed=3)
        col = ColonyNetV3(L=L, d_model=D, cfg=cfg, device="cpu")

        # Test A: Single isolated individual -> self-exclusion forces r_i == 0 exactly!
        H = torch.randn(3, L, len(cfg.ssm_rhos), D)
        U = torch.rand(3, 3)
        with torch.no_grad():
            _, aux_one = col.forward_worlds(H, U, return_aux=True)
        self.assertTrue(torch.allclose(aux_one["r_i"], torch.zeros_like(aux_one["r_i"]), atol=1e-7))

        # Test B: Place emitter at layer 3, listener at layer 0 -> within single step (seq_ids=None),
        # layer 0 listener MUST receive 0 from layer 3 emitter (strict intra-token causality!),
        # whereas layer 3 listener MUST receive non-zero from layer 0 emitter!
        with torch.no_grad():
            col.alive[:2] = True
            col.layer[0] = 0
            col.layer[1] = 3
            _, aux_causal = col.forward_worlds(H[:1], U[:1], seq_ids=None, return_aux=True)
        r_l0 = aux_causal["r_i"][0]  # (1, Dm)
        r_l3 = aux_causal["r_i"][1]  # (1, Dm)
        self.assertTrue(torch.allclose(r_l0, torch.zeros_like(r_l0), atol=1e-7), "Layer 0 saw future layer 3!")
        self.assertGreater(float(r_l3.abs().max().item()), 1e-4, "Layer 3 did not receive upstream layer 0 signal!")

        # Test C: Across consecutive tokens of the SAME sequence (seq_ids=[0, 0]), layer 0 at t=1
        # DOES receive the inter-token recurrent memory from layer 3 at t=0!
        with torch.no_grad():
            _, aux_inter = col.forward_worlds(H[:2], U[:2], seq_ids=torch.tensor([0, 0]), return_aux=True)
        self.assertTrue(torch.allclose(aux_inter["r_i"][0, 0], torch.zeros(cfg.msg_dim), atol=1e-7))
        self.assertGreater(float(aux_inter["r_i"][0, 1].abs().max().item()), 1e-4, "Inter-token memory failed!")

        # Test D: comm_mode="cut" silences all communication cleanly
        with torch.no_grad():
            _, aux_cut = col.forward_worlds(H[:2], U[:2], seq_ids=torch.tensor([0, 0]), comm_mode_override="cut", return_aux=True)
        self.assertTrue(torch.allclose(aux_cut["r_i"], torch.zeros_like(aux_cut["r_i"]), atol=1e-7))

    def test_04_orthogonal_high_rank_fork_rescue_and_silence(self):
        """Synthetic high-rank test mirroring gsm8k_std (24 orthogonal forks + 24 safe ok tokens).

        Any rank-1 static vector is mathematically unable to rescue 24 orthogonal forks simultaneously.
        ColonyNetV3 MUST achieve high rescue rate, high effective rank (`erank >= 6`), low pairwise cosine,
        zero damages on safe tokens, and lower gate activity on safe tokens than on failing forks!
        """
        torch.manual_seed(17)
        L, D, P = 4, 64, 16
        n_fail, n_safe = 24, 24
        S = n_fail + n_safe

        # Build 24 mutually orthogonal state-gradient pairs in R^(L*D) = R^256
        Q_mat = torch.linalg.qr(torch.randn(L * D, n_fail))[0].T  # (24, 256) orthonormal rows!
        G_fail = Q_mat.view(n_fail, L, D) * 3.5                   # each orthogonal fork needs its own direction!
        # Context signature in SSM state encodes which orthogonal fork we are in (with realistic noise)
        H_fail_inst = Q_mat.view(n_fail, L, D) * 4.0 + 0.15 * torch.randn(n_fail, L, D)
        H_safe_inst = 0.4 * torch.randn(n_safe, L, D)
        G_safe = torch.randn(n_safe, L, D) * 1.5

        H_inst = torch.cat([H_fail_inst, H_safe_inst], dim=0)
        G_res = torch.cat([G_fail, G_safe], dim=0)

        # Build 4-scale SSM tensor (M=4) where medium/slow scales carry cleaner signal on forks
        H_ssm = torch.stack([
            H_inst,
            0.8 * H_inst + 0.2 * torch.randn_like(H_inst),
            1.1 * H_inst,
            0.9 * H_inst,
        ], dim=2)  # (S, L, 4, D)

        # Realistic host proprioception mirroring our gsm8k_std diagnostic (6x entropy, 13x tighter gap on forks!)
        U_fail = torch.stack([
            torch.full((n_fail,), 0.72),
            torch.full((n_fail,), 0.55),
            torch.linspace(0.05, 0.30, n_fail),
        ], dim=1)
        U_safe = torch.stack([
            torch.full((n_safe,), 0.14),
            torch.full((n_safe,), 0.01),
            torch.linspace(0.05, 0.90, n_safe),
        ], dim=1)
        U_prop = torch.cat([U_fail, U_safe], dim=0)

        m0 = torch.cat([torch.full((n_fail,), -0.4), torch.full((n_safe,), 3.0)], dim=0)
        ok_mask = (m0 > 0)
        h_norm = torch.ones(S, L) * 15.0

        cfg = ColonyV3Config(
            W=4, N=48, init_alive=40, patch_size=P, global_dim=16,
            hidden_dim=16, key_dim=8, msg_dim=16, write_rank=4,
            gate_bias=-1.5, beta=0.05, lr=0.06, episode=2,
            silence_cost=0.05, recomb_every=40, seed=17,
        )
        col = ColonyNetV3(L=L, d_model=D, cfg=cfg, device="cpu")
        col.fit_contrastive_global_basis(H_ssm, m0, G_res=G_res)
        Z_glob = col.compute_global_z(H_ssm)

        st = None
        for _ in range(100):
            st = col.sleep_tick(H_ssm, U_prop, G_res, m0, h_norm, Z_glob=Z_glob, ok_mask=ok_mask)

        assert st is not None
        self.assertGreaterEqual(st["best_flips"], 18.0, f"Expected >=18/24 orthogonal rescues, got {st}")
        self.assertEqual(st["best_dams"], 0.0, f"Unexpected damages on safe tokens: {st}")
        self.assertGreaterEqual(st["erank_fail"], 6.0, f"Writes collapsed toward low rank! {st}")
        self.assertLess(st["cos_fail"], 0.35, f"Writes collapsed toward constant vector! {st}")
        self.assertLess(st["gate_safe"], st["gate_fail"], f"Did not learn silence on safe tokens! {st}")

    def test_05_checkpoint_roundtrip(self):
        cfg = ColonyV3Config(W=4, N=16, init_alive=12, patch_size=16, global_dim=4, seed=5)
        col = ColonyNetV3(L=4, d_model=64, cfg=cfg, device="cpu")
        with tempfile.TemporaryDirectory() as td:
            p = str(Path(td) / "champ_v3.pt")
            col.save_checkpoint(p, world_j=0, metrics={"erank": 12.5})
            ck = torch.load(p, map_location="cpu", weights_only=False)
            self.assertEqual(ck["arch"], "v3_ssm_graph")
            self.assertEqual(ck["snapshot"]["n_alive"], 12)
            self.assertAlmostEqual(ck["metrics"]["erank"], 12.5)

    def test_06_v3_ssm_graph_serving_op_bidirectional_and_down_proj(self):
        """Verify `V3SSMGraphOp` bundle export, down_proj sparse actuation, and bi-directional comm (L0->L3 & L3->L0 t+1)."""
        torch.manual_seed(19)
        L, H, D = 4, 128, 64
        P_r, P_m = 16, 16
        M_sc, Dh, Dk, Dm, R = 4, 12, 6, 8, 2
        in_dim = P_r + P_m + 1
        comm_out = 2 * Dk + Dm + 1
        act_in = Dh + Dm

        # Place individual 0 at layer 0 and individual 1 at layer 3 -> test early->late (same tok) AND late->early (next tok)!
        layer = torch.tensor([0, 3], dtype=torch.long)
        res_patch = torch.tensor([0, 2], dtype=torch.long)
        mlp_patch = torch.tensor([1, 5], dtype=torch.long)
        w_ssm = torch.randn(2, M_sc) * 0.3
        w_sense = torch.randn(2, Dh, in_dim) * 0.5
        b_sense = torch.zeros(2, Dh)
        w_comm = torch.randn(2, comm_out, Dh) * 0.8
        b_comm = torch.zeros(2, comm_out)
        w_act = torch.randn(2, R + 1, act_in) * 0.8
        b_act = torch.zeros(2, R + 1)
        write_dict = torch.randn(2, R, P_m)

        with tempfile.TemporaryDirectory() as td:
            b_live = export_v3_bundle(
                Path(td) / "v3_live.colony", "v3_live",
                L=L, H=H, d_model=D, layer=layer, res_patch=res_patch, mlp_patch=mlp_patch,
                w_ssm=w_ssm, w_sense=w_sense, b_sense=b_sense, w_comm=w_comm, b_comm=b_comm,
                w_act=w_act, b_act=b_act, write_dict=write_dict,
                res_patch_size=P_r, mlp_patch_size=P_m, key_dim=Dk, msg_dim=Dm, write_rank=R,
                comm_decay=0.7, comm_mode="live", gate_bias=0.0, beta=0.05, dtype=torch.float32,
            )
            b_cut = export_v3_bundle(
                Path(td) / "v3_cut.colony", "v3_cut",
                L=L, H=H, d_model=D, layer=layer, res_patch=res_patch, mlp_patch=mlp_patch,
                w_ssm=w_ssm, w_sense=w_sense, b_sense=b_sense, w_comm=w_comm, b_comm=b_comm,
                w_act=w_act, b_act=b_act, write_dict=write_dict,
                res_patch_size=P_r, mlp_patch_size=P_m, key_dim=Dk, msg_dim=Dm, write_rank=R,
                comm_decay=0.7, comm_mode="cut", gate_bias=0.0, beta=0.05, dtype=torch.float32,
            )
            # Also register a Mode 1 efficiency vector in the SAME registry to prove dual-mode coexistence!
            b_eff = export_vector_bundle(
                Path(td) / "eff.colony", "eff",
                union=[torch.tensor([0, 1])] * L, constant=[torch.tensor([0.5, -0.5])] * L,
                L=L, H=H, d_model=D,
            )

            m = load_colony_manifest(b_live)
            self.assertEqual(m["arch"], ARCH_V3_SSM_GRAPH)
            self.assertEqual(m["serving_mode"], SERVING_MODE_CAPABILITY)

            reg = ColonyRegistry(device="cpu", host_L=L, host_H=H, host_d_model=D)
            reg.register(b_live)
            reg.register(b_cut)
            reg.register(b_eff)
            self.assertEqual(reg.list_by_mode(SERVING_MODE_CAPABILITY), ["v3_live", "v3_cut"])
            self.assertEqual(reg.list_by_mode(SERVING_MODE_EFFICIENCY), ["eff"])

            op_live = reg.get_op("v3_live")
            op_cut = reg.get_op("v3_cut")
            self.assertIsInstance(op_live, V3SSMGraphOp)
            self.assertIsNone(get_fused(op_live))

            def _run_2_tokens(op):
                st = op.init_request_state()
                req_states = {"r0": st}
                out_l0, out_l3 = [], []
                for step_i in range(2):
                    meta = ColonyBatchMetadata.from_dense_batch(
                        1, 1, [op.colony_id], ["r0"], [1.0], [0], device=torch.device("cpu"), is_decode=(step_i > 0)
                    )
                    grp = meta.build_token_groups(torch.device("cpu"))[op.colony_id]
                    sc = op.begin_step(1, group=grp, meta=meta, req_states=req_states)
                    h_in = torch.randn(1, D, generator=torch.Generator().manual_seed(100 + step_i))
                    x_in = torch.randn(1, H, generator=torch.Generator().manual_seed(200 + step_i))
                    for li in range(L):
                        op.on_layer_pre(li, h_in, sc)
                        res = op.on_mlp_down_proj_pre(li, x_in, grp.tok_indices, meta, sc, req_states)
                        if li == 0:
                            out_l0.append(res[1].clone())
                        elif li == 3:
                            out_l3.append(res[1].clone())
                return out_l0, out_l3

            l0_live, l3_live = _run_2_tokens(op_live)
            l0_cut, l3_cut = _run_2_tokens(op_cut)

            # Token 0, layer 0: no upstream emitters yet -> live == cut!
            self.assertTrue(torch.allclose(l0_live[0], l0_cut[0], atol=1e-6))
            # Token 0, layer 3: early layer 0 signaled late layer 3 -> live != cut!
            self.assertGreater(float((l3_live[0] - l3_cut[0]).abs().max()), 1e-4, "L0->L3 same-token comm failed!")
            # Token 1, layer 0: late layer 3 from token 0 signaled early layer 0 on token 1 -> live != cut!
            self.assertGreater(float((l0_live[1] - l0_cut[1]).abs().max()), 1e-4, "L3->L0 next-token comm failed!")

    def test_07_evodevo_genome_dream_surrogate_and_concept_tap(self):
        """Verify compact Evo-Devo DNA development, bundle export, Dream Surrogate anti-damage penalty, and ConceptTap."""
        from colony_serving.vllm_plugin import ConceptTap
        from colony_world.v3 import (
            DreamScoreWeights,
            DreamSurrogateEvaluator,
            EvoDevoConfig,
            EvoDevoDeveloper,
        )

        # 1. Evo-Devo DNA compression (~50x smaller than raw 160K weights) + batched development parity + bundle export
        cfg_qwen = EvoDevoConfig(L=28, H=8960, D=1536, N=84, n_species=6)
        dev_qwen = EvoDevoDeveloper(cfg_qwen, device="cpu")
        self.assertLess(dev_qwen.dna_dim, 4000, f"Expected compact DNA <4000, got {dev_qwen.dna_dim}")

        cfg = EvoDevoConfig(L=4, H=128, D=64, N=12, n_species=4, P_r=16, P_m=16, K_r=4, K_m=4, K_w=4)
        dev = EvoDevoDeveloper(cfg, device="cpu")
        th0 = dev.init_dna(seed=7)
        th1 = dev.init_dna(seed=11)
        ph_single = dev.develop_batch(th0)
        ph_batch = dev.develop_batch(torch.stack([th0, th1], dim=0))
        for k in ph_single:
            self.assertTrue(torch.allclose(ph_single[k], ph_batch[k][0], atol=1e-6), f"Batch parity mismatch on {k}")

        child_sp = dev.crossover(th0, th1, gen=torch.Generator().manual_seed(3), mode="species")
        child_md = dev.crossover(th0, th1, gen=torch.Generator().manual_seed(5), mode="module")
        self.assertEqual(child_sp.shape, th0.shape)
        self.assertEqual(child_md.shape, th0.shape)
        self.assertFalse(torch.allclose(child_sp, th0))
        self.assertFalse(torch.allclose(child_md, th0))

        with tempfile.TemporaryDirectory() as td:
            bpath = dev.export_bundle(th0, Path(td) / "evodevo.colony", "evodevo_0")
            m = load_colony_manifest(bpath)
            self.assertEqual(m["arch"], ARCH_V3_SSM_GRAPH)
            self.assertEqual(m["serving_mode"], SERVING_MODE_CAPABILITY)
            reg = ColonyRegistry(device="cpu", host_L=cfg.L, host_H=cfg.H, host_d_model=cfg.D)
            reg.register(bpath)
            self.assertIsInstance(reg.get_op("evodevo_0"), V3SSMGraphOp)

        # 2. Dream Surrogate anti-damage penalty strictly prefers quiet/safe genome over noisy indiscriminate genome!
        torch.manual_seed(21)
        Q, T, D_c = 6, 4, 16
        c_host = torch.nn.functional.normalize(torch.randn(Q, T, D_c), dim=-1)
        pool = dict(
            h_ssm=torch.randn(Q, T, cfg.N, cfg.M_sc, cfg.P_r, dtype=torch.bfloat16),
            x_mlp=torch.randn(Q, T, cfg.N, cfg.P_m, dtype=torch.bfloat16),
            h_nrm=torch.full((Q, T, cfg.L), 10.0),
            c_host=c_host,
            beat_mask=torch.ones(Q, T, dtype=torch.bool),
            kinds=["fail", "fail", "ok", "ok", "c", "c"],
            fail_refs=[
                (0, torch.nn.functional.normalize(torch.randn(T, D_c), dim=-1), c_host[0], 0.0),
                (1, torch.nn.functional.normalize(torch.randn(T, D_c), dim=-1), c_host[1], 0.0),
            ],
            W_dream=torch.eye(D_c),
            P_ind=torch.randn(cfg.N, cfg.P_m, D_c) * 0.2,
        )
        ev = DreamSurrogateEvaluator(pool, dev, gate_bias=-2.0, beta=0.05, device="cpu")
        # Construct silent DNA vs loud indiscriminate DNA
        blk_silent = dev.unpack(th0)
        blk_silent["layer_gate_bias"] = torch.full((cfg.L,), -8.0)
        th_silent = dev.pack(blk_silent)

        blk_loud = dev.unpack(th0)
        blk_loud["layer_gate_bias"] = torch.full((cfg.L,), +4.0)
        th_loud = dev.pack(blk_loud)

        out = ev.evaluate_population(torch.stack([th_silent, th_loud], dim=0), weights=DreamScoreWeights())
        self.assertGreater(float(out["act_ok"][1]), float(out["act_ok"][0]) + 1e-3)
        self.assertGreater(float(out["drift_ok"][1]), float(out["drift_ok"][0]) + 1e-4)
        self.assertGreater(
            float(out["score"][0]), float(out["score"][1]),
            f"Anti-damage DreamSurrogate failed to penalize indiscriminate noisy seed: {out}",
        )

        # 3. ConceptTap zero-extra-pass chunk pooling parity (including trailing sliver merge)
        tap = ConceptTap(layer_idx=2, chunk_size=4)
        vecs = torch.arange(1, 10, dtype=torch.float32).unsqueeze(1).expand(9, 8)  # 9 decode tokens -> 2 chunks (4 + 5)
        for t in range(9):
            meta = ColonyBatchMetadata(
                token_colony_ids=[None],
                token_req_ids=["req_a"],
                token_active=torch.tensor([True]),
                token_f_scales=torch.tensor([0.0]),
                req_is_decode={"req_a": True},
                req_last_tok_idx={"req_a": 0},
                all_active=True,
            )
            tap.record(meta, vecs[t:t + 1])
        popped = tap.pop(["req_a", "missing"])
        self.assertIsNone(popped["missing"])
        c_a = popped["req_a"]
        self.assertEqual(tuple(c_a.shape), (2, 8))
        # Chunk 0 = mean(1..4)=2.5; Chunk 1 = mean(5..8)=6.5 merged with 1 trailing token (9) -> mean(5..9)=7.0!
        self.assertAlmostEqual(float(c_a[0, 0].item()), 2.5, places=2)
        self.assertAlmostEqual(float(c_a[1, 0].item()), 7.0, places=2)

    def test_08_living_critic_organ_and_closed_loop(self):
        """Verify Two-Organ LivingCriticColony: passing-manifold Dream surprise, ColBERT consensus, and anti-damage evolution."""
        from colony_world.v3 import (
            CriticOrganConfig,
            DIM_COMMIT,
            DIM_SINGLE,
            LivingCriticColony,
            auroc_score,
            extract_cross_candidate_features,
            extract_single_features,
            fit_passing_manifold,
        )

        torch.manual_seed(31)
        D = 32
        # Build synthetic passing manifold (smooth coherent conceptual evolution) vs failing chaotic trajectories
        A_true = torch.eye(D) * 0.92 + torch.randn(D, D) * 0.04
        pass_seqs = []
        for _ in range(40):
            c = [torch.randn(D)]
            for _ in range(7):
                c.append(c[-1] @ A_true.T + 0.08 * torch.randn(D))
            pass_seqs.append(torch.stack(c, dim=0))
        manifold = fit_passing_manifold(pass_seqs, concept_dim=16, ridge_lam=2.0)
        self.assertGreater(manifold["cos_dream"], 0.85)

        # Build 120 synthetic questions (90 pass-draft, 30 fail-draft, M=4 candidates each)
        Q, M = 120, 4
        X_s = torch.zeros(Q, DIM_SINGLE)
        X_cm = torch.zeros(Q, M, DIM_COMMIT)
        y_ok = torch.zeros(Q, M, dtype=torch.bool)

        for qi in range(Q):
            draft_pass = (qi < 90)
            # True coherent conclusion cluster for this question
            target_dir = torch.nn.functional.normalize(torch.randn(D), dim=-1)
            sf_list = []
            c_list = []
            for m in range(M):
                is_right = draft_pass if m == 0 else (True if (not draft_pass and m >= 2) else (draft_pass and m != 1))
                y_ok[qi, m] = is_right
                if is_right:
                    pr = torch.stack([
                        torch.full((24,), 0.15) + 0.05 * torch.rand(24),
                        torch.full((24,), 6.0) + 0.5 * torch.rand(24),
                        torch.full((24,), 0.10) + 0.05 * torch.rand(24),
                    ], dim=1)
                    # Smooth coherent trajectory converging near target_dir
                    c = [torch.randn(D) * 0.3 + target_dir]
                    for _ in range(5):
                        c.append(c[-1] @ A_true.T + 0.05 * torch.randn(D) + 0.3 * target_dir)
                    c_t = torch.stack(c, dim=0)
                else:
                    pr = torch.stack([
                        torch.full((24,), 1.10) + 0.25 * torch.rand(24),
                        torch.full((24,), 0.45) + 0.20 * torch.rand(24),
                        torch.full((24,), 0.90) + 0.25 * torch.rand(24),
                    ], dim=1)
                    # Chaotic off-manifold trajectory
                    c_t = torch.randn(6, D) * 1.5
                sf = extract_single_features(pr, c_t, manifold)
                sf_list.append(sf)
                c_list.append(c_t)
            sf_m = torch.stack(sf_list, dim=0)
            xc_m = extract_cross_candidate_features(sf_m, c_list)
            X_s[qi] = sf_m[0]
            X_cm[qi] = torch.cat([sf_m, xc_m], dim=-1)

        # Strict train/test split (80 train / 40 unseen test)
        tr_idx = torch.cat([torch.arange(0, 60), torch.arange(90, 110)])
        te_idx = torch.cat([torch.arange(60, 90), torch.arange(110, 120)])
        cfg = CriticOrganConfig(n_agents=8, target_trigger_rate=0.30, damage_mult=3.0, w_evo=32, gens=60, seed=31)
        critic = LivingCriticColony(manifold, cfg=cfg)
        tr_stats = critic.evolve(X_s[tr_idx], ~y_ok[tr_idx, 0], X_cm[tr_idx], y_ok[tr_idx], device="cpu")
        self.assertGreater(tr_stats["train_trigger_auroc"], 0.90)

        # Unseen generalization + save/load roundtrip
        with tempfile.TemporaryDirectory() as td:
            p = critic.save(Path(td) / "critic.pt", metrics=tr_stats)
            loaded = LivingCriticColony.load(p)
        pred = loaded.predict_closed_loop(X_s[te_idx], X_cm[te_idx])
        te_auroc = auroc_score(~y_ok[te_idx, 0], pred["risk"])
        chosen_ok = y_ok[te_idx].gather(1, pred["chosen_idx"][:, None]).squeeze(1)
        draft_ok = y_ok[te_idx, 0]
        resc = int(((~draft_ok) & chosen_ok).sum().item())
        brok = int((draft_ok & (~chosen_ok)).sum().item())
        self.assertGreater(te_auroc, 0.90)
        self.assertGreaterEqual(resc, 7, f"Expected >=7/10 rescues on unseen test, got {resc}r/{brok}b")
        self.assertEqual(brok, 0, f"Expected 0 breaks on unseen test, got {resc}r/{brok}b")

    def test_09_multilayer_concept_tap_and_two_organ_serving_bundle(self):
        """Verify dual-layer ConceptTap([1, 3]) + TwoOrganSymbiontBundle export/load with Mode 1 untouched."""
        from colony_serving import (
            ARCH_V3_TWO_ORGAN_SYMBIONT,
            SERVING_MODE_CAPABILITY,
            TwoOrganSymbiontBundle,
        )
        from colony_serving.vllm_plugin import ConceptTap
        from colony_world.v3 import (
            CriticOrganConfig,
            EvoDevoConfig,
            EvoDevoDeveloper,
            LivingCriticColony,
            extract_cross_candidate_features,
            extract_single_features,
            fit_passing_manifold,
        )

        # 1. Dual-layer ConceptTap capture + vLLM V1 `-<hex>` suffix pop parity
        tap = ConceptTap([1, 3], chunk_size=4)
        for t in range(5):
            meta = ColonyBatchMetadata(
                token_colony_ids=[None],
                token_req_ids=["col|none|0|10|rt1_0-deadbeef"],
                token_active=torch.tensor([True]),
                token_f_scales=torch.tensor([0.0]),
                req_is_decode={"col|none|0|10|rt1_0-deadbeef": True},
                req_last_tok_idx={"col|none|0|10|rt1_0-deadbeef": 0},
                all_active=True,
            )
            tap.record(meta, torch.full((1, 8), float(t + 1)), layer_i=1)
            tap.record(meta, torch.full((1, 8), float(10 * (t + 1))), layer_i=3)
        popped = tap.pop(["col|none|0|10|rt1_0"])
        d0 = popped["col|none|0|10|rt1_0"]
        self.assertEqual(set(d0.keys()), {1, 3})
        self.assertEqual(tuple(d0[1].shape), (1, 8))
        self.assertAlmostEqual(float(d0[1][0, 0].item()), 3.0, places=2)   # mean(1..5)=3.0
        self.assertAlmostEqual(float(d0[3][0, 0].item()), 30.0, places=2)  # mean(10..50)=30.0

        # 2. Dual-layer manifold + TwoOrganSymbiontBundle with Organ 2 `v3_ssm_graph` specialist
        torch.manual_seed(41)
        pass_l = [torch.randn(5, 16) for _ in range(10)]
        pass_m = [torch.randn(5, 16) for _ in range(10)]
        man = fit_passing_manifold(pass_l, pass_concepts_mid=pass_m, concept_dim=8)
        self.assertIn("mid", man)
        sf = extract_single_features(torch.rand(12, 3), pass_l[0], man, concepts_mid=pass_m[0])
        xc = extract_cross_candidate_features(sf.unsqueeze(0).expand(4, -1), pass_l[:4], concepts_mid_list=pass_m[:4])
        self.assertEqual(xc.shape, (4, 24))

        crit = LivingCriticColony(man, cfg=CriticOrganConfig(n_agents=4, w_evo=8, gens=5))
        ed = EvoDevoDeveloper(EvoDevoConfig(L=4, H=128, D=64, N=8, n_species=2, P_r=16, P_m=16, K_r=4, K_m=4, K_w=4))
        with tempfile.TemporaryDirectory() as td:
            o2_p = ed.export_bundle(ed.init_dna(seed=1), Path(td) / "sp0.colony", "sp0")
            b_dir = TwoOrganSymbiontBundle.export(
                Path(td) / "sym.colony", "sym_v3", crit,
                L=4, H=128, d_model=64, tap_layers=[1, 3], k_alt=7,
                organ2_bundles=[("sp0", o2_p)], organ2_pulses=3,
            )
            loaded = TwoOrganSymbiontBundle.load(b_dir)
            self.assertEqual(loaded.manifest["arch"], ARCH_V3_TWO_ORGAN_SYMBIONT)
            self.assertEqual(loaded.serving_mode, SERVING_MODE_CAPABILITY)
            self.assertEqual(loaded.tap_layers, [1, 3])
            self.assertEqual(len(loaded.organ2_paths), 1)
            self.assertTrue((loaded.organ2_paths[0][1] / "weights.safetensors").exists())

    def test_10_triton_sram_kernels_and_beat0_concept_tap(self):
        """Verify Beat-0 GPU slot-pool ConceptTap, Philox SRAM linear ES, and SRAM multi-agent Key-Query parity."""
        from colony_serving.vllm_plugin import ConceptTap
        from colony_world.v3.critic_organ import (
            CriticOrganConfig,
            DIM_COMMIT,
            DIM_SINGLE,
            LivingCriticColony,
            LivingSubOrganNet,
            fit_passing_manifold,
        )
        from colony_world.v3.triton_ops import (
            triton_sram_multiagent_eval,
            triton_sram_seed_grad_reduce,
            triton_sram_seed_linear_eval,
            triton_sram_seed_materialize_one,
        )

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Beat 0 + GPU Triton slot-pool ConceptTap on 5-token MCQ, 1-token MCQ, and 13-token CoT
        tap = ConceptTap([14, 27], chunk_size=6, capture_prompt_end=True)
        # Prefill step with 2 requests (r_mcq5 len 4, r_mcq1 len 3)
        meta_pre = ColonyBatchMetadata(
            token_colony_ids=[None] * 7,
            token_req_ids=["r_mcq5"] * 4 + ["r_mcq1"] * 3,
            token_active=torch.ones(7, dtype=torch.bool, device=dev),
            token_f_scales=torch.zeros(7, device=dev),
            req_is_decode={"r_mcq5": False, "r_mcq1": False},
            req_last_tok_idx={"r_mcq5": 3, "r_mcq1": 6},
            all_active=True,
        )
        h_pre = torch.arange(7, device=dev, dtype=torch.float16)[:, None].expand(7, 16).contiguous()
        tap.record(meta_pre, h_pre, layer_i=14)
        tap.record(meta_pre, h_pre * 10.0, layer_i=27)

        # Decode 5 tokens for r_mcq5 (values 10, 20, 30, 40, 50 -> mean 30) and 1 token for r_mcq1 (value 77)
        for step in range(5):
            rids = ["r_mcq5", "r_mcq1"] if step == 0 else ["r_mcq5"]
            meta_dec = ColonyBatchMetadata(
                token_colony_ids=[None] * len(rids),
                token_req_ids=rids,
                token_active=torch.ones(len(rids), dtype=torch.bool, device=dev),
                token_f_scales=torch.zeros(len(rids), device=dev),
                req_is_decode={r: True for r in rids},
                req_last_tok_idx={r: i for i, r in enumerate(rids)},
                all_active=True,
            )
            vals = [float(10 * (step + 1)), 77.0] if step == 0 else [float(10 * (step + 1))]
            h_dec = torch.tensor(vals, device=dev, dtype=torch.float16)[:, None].expand(len(rids), 16).contiguous()
            tap.record(meta_dec, h_dec, layer_i=14)
            tap.record(meta_dec, h_dec * 2.0, layer_i=27)

        popped = tap.pop(["r_mcq5", "r_mcq1"])
        # r_mcq5: Beat 0 = 3.0, Beat 1 = mean(10..50) = 30.0 -> K = 2 beats!
        self.assertEqual(tuple(popped["r_mcq5"][14].shape), (2, 16))
        self.assertAlmostEqual(float(popped["r_mcq5"][14][0, 0].item()), 3.0, places=2)
        self.assertAlmostEqual(float(popped["r_mcq5"][14][1, 0].item()), 30.0, places=2)
        self.assertAlmostEqual(float(popped["r_mcq5"][27][0, 0].item()), 30.0, places=2)
        self.assertAlmostEqual(float(popped["r_mcq5"][27][1, 0].item()), 60.0, places=2)
        # r_mcq1: Beat 0 = 6.0, Beat 1 = 77.0 -> NEVER merged into Beat 0!
        self.assertEqual(tuple(popped["r_mcq1"][14].shape), (2, 16))
        self.assertAlmostEqual(float(popped["r_mcq1"][14][0, 0].item()), 6.0, places=2)
        self.assertAlmostEqual(float(popped["r_mcq1"][14][1, 0].item()), 77.0, places=2)

        # 2. Philox SRAM linear eval + materialize_one + grad_reduce exact parity
        torch.manual_seed(123)
        B, D, W_half = 96, 82, 16
        X = torch.randn(B, D, device=dev)
        th = torch.randn(D + 2, device=dev) * 0.5
        sig, seed = 0.14, 777123
        sc, mar, l2m = triton_sram_seed_linear_eval(X, th, sig, seed, W_half)
        pop_rec = torch.stack(
            [triton_sram_seed_materialize_one(th, sig, seed, wi, W_half) for wi in range(2 * W_half)],
            dim=0,
        )
        sc_ref = pop_rec[:, :D] @ X.T + pop_rec[:, D:D + 1]
        mar_ref = torch.nn.functional.softplus(pop_rec[:, D + 1])
        l2_ref = pop_rec.pow(2).mean(dim=1)
        self.assertLess(float((sc - sc_ref).abs().max().item()), 1e-4)
        self.assertLess(float((mar - mar_ref).abs().max().item()), 1e-4)
        self.assertLess(float((l2m - l2_ref).abs().max().item()), 1e-4)

        # Verify grad_reduce matches exact Philox eps reconstructed from (pop_pos - pop_neg) / (2 * sig) (when unclamped)
        th_small = torch.zeros(D + 2, device=dev)
        eps_rec = torch.stack(
            [triton_sram_seed_materialize_one(th_small, 0.05, seed, wi, W_half) / 0.05 for wi in range(W_half)],
            dim=0,
        )
        diffs = torch.randn(W_half, device=dev)
        g_tri = triton_sram_seed_grad_reduce(diffs, seed, D + 2, 1.0 / float(W_half))
        g_ref = (diffs[:, None] * eps_rec).mean(dim=0)
        self.assertLess(float((g_tri - g_ref).abs().max().item()), 1e-4)

        # 3. SRAM-resident Multi-Agent Key-Query kernel vs eager PyTorch exact parity
        net = LivingSubOrganNet(in_dim=82, n_agents=16, h_dim=8, k_dim=4, m_dim=6)
        pop_ma = net.init_dna(W=16, seed=99, device=str(dev))
        sc_tri, m_tri = net.forward_worlds(pop_ma, X, use_triton=True)
        sc_eag, m_eag = net.forward_worlds(pop_ma, X, use_triton=False)
        self.assertLess(float((sc_tri - sc_eag).abs().max().item()), 1e-3)
        self.assertLess(float((m_tri - m_eag).abs().max().item()), 1e-5)

        # 4. End-to-end evolve() with commit_valid_mask + warm_start for BOTH lean and multi_agent
        pass_c = [torch.randn(4, 16) for _ in range(8)]
        man = fit_passing_manifold(pass_c, concept_dim=8)
        Xs = torch.randn(40, DIM_SINGLE)
        yf = torch.zeros(40, dtype=torch.bool)
        yf[:12] = True
        Xs[:12, 2] += 2.5
        Xcm = torch.randn(40, 4, DIM_COMMIT)
        yok = torch.zeros(40, 4, dtype=torch.bool)
        yok[12:, 0] = True
        yok[:12, 1] = True
        Xcm[:12, 1, 60] += 2.5
        cm_mask = torch.zeros(40, dtype=torch.bool)
        cm_mask[:22] = True
        for mode in ("lean", "multi_agent"):
            col = LivingCriticColony(man, cfg=CriticOrganConfig(arch_mode=mode, n_agents=16, w_evo=16, gens=12))
            st1 = col.evolve(Xs, yf, Xcm, yok, commit_valid_mask=cm_mask, device=str(dev))
            self.assertGreater(st1["train_trigger_auroc"], 0.75)
            st2 = col.evolve(Xs, yf, Xcm, yok, commit_valid_mask=cm_mask, warm_start=True, keep_norm_stats=True, device=str(dev))
            self.assertGreater(st2["train_trigger_auroc"], 0.75)

    def test_11_mobile_multilayer_colony_sram_and_mitosis(self):
        """Verify Triton SRAM parity for N=64 Mobile Colony (M=1 & M=8 lateral inhibition) AND real layer migration!"""
        from colony_world.v3 import (
            D_GLOB_COMMIT,
            D_GLOB_SINGLE,
            D_SLOT,
            MobileColonyConfig,
            MobileSubOrganNet,
            MobileSymbiontColony,
            T_BINS,
        )

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(77)

        # 1. Exact SRAM Triton vs PyTorch parity for BOTH M_set=1 (Organ 1A) and M_set=8 (Organ 1B lateral inhibition!)
        S = 7
        net1a = MobileSubOrganNet(S, D_GLOB_SINGLE, n_agents=64, h_dim=4, k_dim=4, m_dim=4, k_glob=8)
        pop1a = net1a.init_dna(W=16, seed=11, device=str(dev))
        Xs_a = torch.randn(48, S * T_BINS, D_SLOT, device=dev)
        Xg_a = torch.randn(48, D_GLOB_SINGLE, device=dev)
        sc_tri, m_tri, _ = net1a.forward_worlds(pop1a, Xs_a, Xg_a, M_set=1, use_triton=True)
        sc_ref, m_ref, _ = net1a.forward_worlds(pop1a, Xs_a, Xg_a, M_set=1, use_triton=False)
        self.assertLess(float((sc_tri - sc_ref).abs().max().item()), 1e-3)
        self.assertLess(float((m_tri - m_ref).abs().max().item()), 1e-5)

        net1b = MobileSubOrganNet(S, D_GLOB_COMMIT, n_agents=64, h_dim=4, k_dim=4, m_dim=4, k_glob=8)
        pop1b = net1b.init_dna(W=16, seed=13, device=str(dev))
        Q_t, M_t = 12, 8
        Xs_b = torch.randn(Q_t * M_t, S * T_BINS, D_SLOT, device=dev)
        Xg_b = torch.randn(Q_t * M_t, D_GLOB_COMMIT, device=dev)
        sc_tri_b, m_tri_b, _ = net1b.forward_worlds(pop1b, Xs_b, Xg_b, M_set=M_t, use_triton=True)
        sc_ref_b, m_ref_b, _ = net1b.forward_worlds(pop1b, Xs_b, Xg_b, M_set=M_t, use_triton=False)
        self.assertLess(float((sc_tri_b - sc_ref_b).abs().max().item()), 1e-3)
        self.assertLess(float((m_tri_b - m_ref_b).abs().max().item()), 1e-5)

        # 2. Planted-Signal Evolutionary Layer Migration Test:
        #    ONLY layer index 5 (host layer L24) carries the true failure/rescue signal; layers 0..4 & 6 are pure noise!
        #    Global proprioception is pure noise -> evolution MUST migrate living agents into layer L24!
        layers = [4, 8, 12, 16, 20, 24, 27]
        Q = 80
        M = 4
        Xs = torch.randn(Q, S * T_BINS, D_SLOT)
        Xg = torch.randn(Q, D_GLOB_SINGLE) * 0.1  # noise!
        yf = torch.zeros(Q, dtype=torch.bool)
        yf[:28] = True
        # Plant strong signal strictly in layer_idx=5 (slots 20..23 -> host layer 24)!
        Xs[:28, 5 * T_BINS:(5 + 1) * T_BINS, :4] += 3.0

        Xsc = torch.randn(Q, M, S * T_BINS, D_SLOT)
        Xgc = torch.randn(Q, M, D_GLOB_COMMIT) * 0.1
        yok = torch.zeros(Q, M, dtype=torch.bool)
        yok[28:, 0] = True
        yok[:28, 2] = True
        Xsc[:28, 2, 5 * T_BINS:(5 + 1) * T_BINS, 5:10] += 3.5

        cfg = MobileColonyConfig(
            n_agents=32, w_evo=64, gens=120, migrate_every=20, migrate_frac=0.25,
            sigma=0.16, lr=0.07, seed=42,
        )
        col = MobileSymbiontColony(layers, manifold={}, cfg=cfg)
        init_l24 = col.trigger_net.layer_census(layers)[24]  # uniform start (~4-5 out of 32)
        st = col.evolve(Xs, Xg, yf, Xsc, Xgc, yok, device=str(dev))
        final_l24 = st["trigger_layers"][24]
        self.assertGreater(st["train_trigger_auroc"], 0.90)
        # Verify living agents genuinely migrated into the planted rewarding layer L24 (strictly > initial uniform share!)
        self.assertGreater(
            final_l24, init_l24 + 3,
            f"Expected chemotactic migration to L24! init={init_l24} final={st['trigger_layers']}",
        )

    def test_12_seed_code_lamarckian_vs_darwinian_inheritance(self):
        """Verify procedural G(s,c) exact parity vs explicit materialization AND Lamarckian vs Darwinian (C5) replication."""
        from colony_world.v3 import (
            D_GLOB_COMMIT,
            D_GLOB_SINGLE,
            D_SLOT,
            ProceduralSeedCodeOrgan,
            SeedCodeColonyConfig,
            SeedCodeSymbiontColony,
            T_BINS,
        )

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(55)

        # 1. Exact parity between factorized procedural forward and explicit materialized weight matrices!
        S, Q, M = 7, 6, 4
        org = ProceduralSeedCodeOrgan(S, D_GLOB_COMMIT, n_agents=16, code_dim=16, seed=11, device=str(dev))
        Xs = torch.randn(Q * M, S * T_BINS, D_SLOT, device=dev)
        Xg = torch.randn(Q * M, D_GLOB_COMMIT, device=dev)
        sc_fac, dm_fac, v_fac = org.forward(Xs, Xg, M_set=M, materialize_ref=False)
        sc_mat, dm_mat, v_mat = org.forward(Xs, Xg, M_set=M, materialize_ref=True)
        self.assertLess(float((sc_fac - sc_mat).abs().max().item()), 1e-4)
        self.assertLess(float((v_fac - v_mat).abs().max().item()), 1e-4)
        self.assertAlmostEqual(float(dm_fac.item()), float(dm_mat.item()), places=5)

        # 2. Strict inheritance contract check:
        #    Darwinian C5 (`alpha=0.0`): daughter inherits parent.code_birth (NOT parent.code)!
        #    Lamarckian (`alpha=1.0`): daughter inherits parent.code (learned code encoded back to seed)!
        org_d = ProceduralSeedCodeOrgan(S, D_GLOB_SINGLE, n_agents=8, code_dim=16, seed=21, device="cpu")
        org_d.code_birth.fill_(0.0)
        org_d.code.fill_(0.9)  # strong simulated lifetime learning
        cred = torch.tensor([-5.0, -4.0, 0.0, 0.0, 0.0, 0.0, 4.0, 5.0])
        org_d.replicate_generation(cred, inherit_alpha=0.0, frac=0.25, mut_std=0.0, p_speciate=0.0, crossover_prob=0.0)
        # In Darwinian C5, BOTH survivors and offspring must remain at birth seed 0.0!
        self.assertLess(float(org_d.code_birth.abs().max().item()), 1e-6)
        self.assertLess(float(org_d.code.abs().max().item()), 1e-6)

        org_l = ProceduralSeedCodeOrgan(S, D_GLOB_SINGLE, n_agents=8, code_dim=16, seed=21, device="cpu")
        org_l.code_birth.fill_(0.0)
        org_l.code.fill_(0.9)
        org_l.replicate_generation(cred, inherit_alpha=1.0, frac=0.25, mut_std=0.0, p_speciate=0.0, crossover_prob=0.0)
        # In Lamarckian, BOTH survivors and offspring must consolidate learned 0.9 into `code_birth`!
        self.assertTrue(torch.allclose(org_l.code_birth, torch.full_like(org_l.code_birth, 0.9), atol=1e-6))

        # 3. End-to-end smoke across all 4 inheritance modes
        layers = [4, 8, 12, 14, 18, 22, 27]
        Qs = 40
        Xs_t = torch.randn(Qs, S * T_BINS, D_SLOT)
        Xg_t = torch.randn(Qs, D_GLOB_SINGLE)
        yf = torch.zeros(Qs, dtype=torch.bool)
        yf[:14] = True
        Xs_t[:14, 12:16, :4] += 2.5
        Xsc_t = torch.randn(Qs, M, S * T_BINS, D_SLOT)
        Xgc_t = torch.randn(Qs, M, D_GLOB_COMMIT)
        yok = torch.zeros(Qs, M, dtype=torch.bool)
        yok[14:, 0] = True
        yok[:14, 1] = True
        Xsc_t[:14, 1, 24:28, 5:10] += 3.0
        for mode in ("selection_c6", "darwinian_c5", "epigenetic_0.5", "lamarckian"):
            col = SeedCodeSymbiontColony(
                layers, cfg=SeedCodeColonyConfig(inheritance=mode, n_agents=16, n_generations=3, life_steps=8, seed=7)
            )
            st = col.evolve_generations(Xs_t, Xg_t, yf, Xsc_t, Xgc_t, yok, device=str(dev))
            self.assertEqual(st["inheritance"], mode)

    def test_13_epigenetic_pruned3_vllm_serving_bundle(self):
        """Verify end-to-end export/load of pruned3 G(s,c) epigenetic bundle + TwoOrganAdaptiveEngine + HTTP Mode-2."""
        import json as _json
        import threading
        import urllib.request
        from colony_serving import TwoOrganAdaptiveEngine, TwoOrganSymbiontBundle
        from colony_serving.registry import ColonyRegistry
        from colony_serving.router import ColonyRouter
        from colony_serving.server import ColonyHTTPServer
        from colony_world.v3 import (
            D_GLOB_COMMIT,
            D_GLOB_SINGLE,
            D_SLOT,
            SeedCodeColonyConfig,
            SeedCodeSymbiontColony,
            T_BINS,
            compress_concept_seq,
            fit_multilayer_compressor,
            fit_multilayer_passing_manifold,
        )

        torch.manual_seed(91)
        layers = [4, 8, 12, 14, 18, 22, 27]
        D_raw = 32
        raw_by_l = {li: [torch.randn(4, D_raw) for _ in range(10)] for li in layers}
        comp = fit_multilayer_compressor(raw_by_l, proj_dim=16)
        pass_comp = {li: [compress_concept_seq(c, comp[li]) for c in raw_by_l[li]] for li in layers}
        man = fit_multilayer_passing_manifold(pass_comp, concept_dim=8)

        col = SeedCodeSymbiontColony(
            layers, cfg=SeedCodeColonyConfig(inheritance="epigenetic_0.5", n_agents=32, code_dim=8, n_generations=2, life_steps=4, seed=9)
        )
        # Force deterministic pruning to top-3 layers (e.g. 1A=[14,12,4], 1B=[27,12,8]) -> active_layers=[4,8,12,14,27]
        col.trigger_net.layer_idx = torch.tensor([0, 2, 3] * 10 + [2, 3], dtype=torch.long)
        col.commit_net.layer_idx = torch.tensor([1, 2, 6] * 10 + [2, 6], dtype=torch.long)
        pr_info = col.prune_top_k_layers(3, 3)
        self.assertEqual(pr_info["active_layers"], [4, 8, 12, 14, 27])
        col.tau_trigger = 0.0

        # Export & reload via TwoOrganSymbiontBundle (must strip pruned layers 18, 22 from compressor & manifold!)
        with tempfile.TemporaryDirectory() as td:
            b_dir = TwoOrganSymbiontBundle.export(
                Path(td) / "epig_pruned3.colony", "epig_pruned3", col,
                L=28, H=128, d_model=D_raw, chunk_size=6,
                compressor=comp, manifold=man, k_alt=3, temp=0.75,
            )
            loaded = TwoOrganSymbiontBundle.load(b_dir)
            self.assertTrue(loaded.is_seed_code)
            self.assertEqual(loaded.tap_layers, [4, 8, 12, 14, 27])
            self.assertTrue(loaded.capture_prompt_end)
            self.assertTrue(loaded.use_birth_seed)
            self.assertEqual(loaded.delib_short_max_tokens, 24)
            self.assertEqual(sorted(loaded.critic.compressor.keys()), [4, 8, 12, 14, 27])
            self.assertEqual(sorted(loaded.critic.manifold.keys()), [4, 8, 12, 14, 27])

            # Bit-for-bit parity after save/load roundtrip
            Xs_t = torch.randn(4, len(layers) * T_BINS, D_SLOT)
            Xg_t = torch.randn(4, D_GLOB_SINGLE)
            r0, _ = col.score_trigger(Xs_t, Xg_t, use_birth_seed=True, device="cpu")
            r1, _ = loaded.critic.score_trigger(Xs_t, Xg_t, use_birth_seed=True, device="cpu")
            self.assertLess(float((r0 - r1).abs().max().item()), 1e-5)

            # Mock vLLM engine verifying:
            #   (a) enable_concept_tap gets ONLY pruned active_layers [4,8,12,14,27] + capture_prompt_end=True
            #   (b) short flagged reflex (<=24 tok) automatically receives DELIB_SUFFIX + delib_max_tokens in Stage 2!
            #   (c) long flagged CoT (>24 tok) keeps original prompt in Stage 2!
            class _MockTok:
                chat_template = None
                def encode(self, txt, add_special_tokens=False):
                    return [ord(c) % 250 for c in txt]
                def decode(self, ids, skip_special_tokens=True):
                    return "".join(chr(x) for x in ids)

            class _MockVLLM:
                def __init__(self):
                    self.tok = _MockTok()
                    self.tap_calls = []
                    self.gen_calls = []
                def acquire(self): pass
                def enable_concept_tap(self, layers_arg, chunk_size=12, capture_prompt_end=False):
                    self.tap_calls.append((list(layers_arg), chunk_size, capture_prompt_end))
                def generate_routed(self, prompts, routes, n=1, temperature=0.0, max_tokens=128, **kw):
                    self.gen_calls.append((prompts, temperature, max_tokens))
                    outs, cs, prs = [], [], []
                    for idx, (ids, _) in enumerate(prompts):
                        # First call = Stage 1: prompt 0 is short reflex (5 tok), prompt 1 is long CoT (35 tok)
                        if float(temperature) == 0.0:
                            toks = [1] * (5 if idx == 0 else 35)
                            txt = "Answer: B" if idx == 0 else "Step 1... \\boxed{42}"
                        else:
                            toks = [2] * 40
                            txt = "Reasoning... Answer: C"
                        outs.append([(toks, True, txt)])
                        cs.append({li: torch.randn(3, D_raw, dtype=torch.float16) for li in [4, 8, 12, 14, 27]})
                        prs.append([torch.rand(len(toks), 3, dtype=torch.float16)])
                    return outs, cs, prs

            mock_v = _MockVLLM()
            adapt = TwoOrganAdaptiveEngine(mock_v, loaded, device="cpu")
            # Force both prompts to trigger via low tau_override=-1e6 to test short-vs-long Stage 2 dispatch!
            outs, tel = adapt.generate_chat_adaptive(
                ["Short MCQ question?", "Long math problem?"],
                max_tokens=[128, 512], tau_override=-1e6,
            )
            self.assertEqual(mock_v.tap_calls[0], ([4, 8, 12, 14, 27], 6, True))
            self.assertEqual(tel["flagged"], 2)
            self.assertEqual(tel["deliberative_triggered"], 1)  # ONLY prompt 0 (5 tok <= 24) got deliberation!
            self.assertEqual(tel["per_prompt_mode"], ["system2_delib", "system2_cot"])
            # Verify Stage 2 prompt 0 got DELIB_SUFFIX (longer token id list) and max_tokens=192!
            s2_prompts, s2_temp, s2_mts = mock_v.gen_calls[1]
            self.assertGreater(len(s2_prompts[0][0]), len(mock_v.gen_calls[0][0][0][0]))
            self.assertEqual(len(s2_prompts[3][0]), len(mock_v.gen_calls[0][0][1][0]))
            self.assertEqual(s2_mts[0], 192)
            self.assertEqual(s2_mts[3], 512)

            # Verify HTTP POST /v1/chat/completions Mode 2 dispatch via ColonyHTTPServer
            reg = ColonyRegistry(device="cpu", host_L=28, host_H=128, host_d_model=D_raw, preload_cpu=False)
            srv = ColonyHTTPServer(("127.0.0.1", 0), reg, ColonyRouter(), engine=None, adaptive_engine=adapt, model_id="host")
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=_json.dumps({
                        "model": "host",
                        "serving_mode": "capability",
                        "messages": [{"role": "user", "content": "Short MCQ?"}],
                        "tau_override": 1e6,  # force clean System-1 pass
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    body = _json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["colony"]["serving_mode"], "capability")
                self.assertEqual(body["colony"]["mode"], "system1_pass")
                self.assertFalse(body["colony"]["triggered"])
                self.assertEqual(body["colony"]["active_tap_layers"], [4, 8, 12, 14, 27])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_14_hard_ood_verifiers(self):
        """Verify symbolic `math_boxed`, 10-way `mcq10`, and sandboxed `python_exec` verifiers."""
        import json as _json
        from colony_world.benchmarks import verify_answer, verify_answers_batch

        # 1. math_boxed (MATH-500 symbolic + numeric LaTeX equivalence)
        self.assertTrue(verify_answer(r"Therefore $\boxed{\left( 3, \frac{\pi}{2} \right)}$.", r"\left( 3, \frac{\pi}{2} \right)", "math_boxed"))
        self.assertTrue(verify_answer(r"So \boxed{(3, \dfrac{\pi}{2})}", r"\left( 3, \frac{\pi}{2} \right)", "math_boxed"))
        self.assertTrue(verify_answer(r"Result: \boxed{0.5}", r"\frac{1}{2}", "math_boxed"))
        self.assertFalse(verify_answer(r"Result: \boxed{0.6}", r"\frac{1}{2}", "math_boxed"))

        # 2. mcq10 (MMLU-Pro A-J)
        self.assertTrue(verify_answer("Short reasoning.\nAnswer: I", "I", "mcq10"))
        self.assertTrue(verify_answer("Therefore \\boxed{J}", "J", "mcq10"))
        self.assertFalse(verify_answer("Answer: B", "I", "mcq10"))

        # 3. python_exec (MBPP sandboxed unit tests + parallel batch)
        spec = _json.dumps({"setup": "", "tests": ["assert add2(2, 3) == 5", "assert add2(-1, 1) == 0"]})
        good = "Here is the code:\n```python\ndef add2(a, b):\n    return a + b\n```"
        bad = "```python\ndef add2(a, b):\n    return a - b\n```"
        res = verify_answers_batch([good, bad], [spec, spec], "python_exec")
        self.assertEqual(res, [True, False])

    def test_15_pluggable_sensory_retina_and_e1_vllm_serving(self):
        """Verify architecture-agnostic SensoryRetina registry (`contrastive_v1` & custom plugin) in vLLM serving."""
        import tempfile
        from colony_serving import TwoOrganAdaptiveEngine, TwoOrganSymbiontBundle
        from colony_world.v3 import (
            ContrastiveSensoryRetina,
            D_GLOB_COMMIT,
            D_GLOB_SINGLE,
            D_SLOT_E1,
            MultilayerContrastiveRetina,
            RETINA_REGISTRY,
            SeedCodeColonyConfig,
            SeedCodeSymbiontColony,
            SensoryRetina,
            T_BINS,
            compress_concept_seq,
            fit_multilayer_compressor,
            fit_multilayer_passing_manifold,
            register_retina,
        )

        torch.manual_seed(123)
        layers = [4, 8, 12, 18, 22]
        D_raw, D_comp, Q, M = 32, 16, 10, 4
        raw_by_l = {li: [torch.randn(5, D_raw) for _ in range(Q)] for li in layers}
        comp = fit_multilayer_compressor(raw_by_l, proj_dim=D_comp)
        comp_seqs = {li: [compress_concept_seq(x, comp[li]) for x in raw_by_l[li]] for li in layers}
        man = fit_multilayer_passing_manifold(comp_seqs, concept_dim=8)

        # Build synthetic s1/s2 harvest and fit MultilayerContrastiveRetina (`contrastive_v1`, d_slot=24)
        s1_d = dict(
            max_tok=128,
            ok=[(i % 2 == 0) for i in range(Q)],
            proprio=[torch.randn(5, 5) for _ in range(Q)],
            comp_by_l=comp_seqs,
        )
        s2_d = {
            i: dict(
                ok=[((i + m) % 2 == 0) for m in range(M - 1)],
                proprio=[torch.randn(5, 5) for _ in range(M - 1)],
                comp_by_l={li: [compress_concept_seq(torch.randn(5, D_raw), comp[li]) for _ in range(M - 1)] for li in layers},
            )
            for i in range(Q)
        }
        core = MultilayerContrastiveRetina(layers, lam_trig=10.0, lam_rank=10.0, subspace_dim=4).fit(
            {"domA": s1_d}, {"domA": s2_d}, ["domA"], k_alt=M - 1,
        )
        retina_e1 = ContrastiveSensoryRetina(layers, man, core)
        self.assertEqual(retina_e1.retina_type, "contrastive_v1")
        self.assertEqual(retina_e1.d_slot, D_SLOT_E1)

        # Attach retina to brain (`d_slot=24`), prune to top-3 layers, export & reload via TwoOrganSymbiontBundle!
        col = SeedCodeSymbiontColony(
            layers,
            cfg=SeedCodeColonyConfig(inheritance="epigenetic_0.5", n_agents=12, code_dim=8, d_slot=retina_e1.d_slot, seed=7),
        )
        col.trigger_net.layer_idx[:] = torch.tensor([0, 0, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4])
        col.commit_net.layer_idx[:] = torch.tensor([1, 1, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4])
        col.prune_top_k_layers(2, 2)  # trigger: {18, 22}, commit: {12, 22} -> active={12, 18, 22}
        act = set(col.active_layers())
        self.assertEqual(act, {12, 18, 22})

        with tempfile.TemporaryDirectory() as td:
            bdir = TwoOrganSymbiontBundle.export(
                Path(td) / "e1_univ.colony", "e1_test", col,
                L=28, H=128, d_model=D_raw, chunk_size=6,
                compressor=comp, retina=retina_e1, k_alt=M - 1,
            )
            loaded = TwoOrganSymbiontBundle.load(bdir)
            self.assertEqual(loaded.manifest["retina_type"], "contrastive_v1")
            self.assertEqual(loaded.manifest["d_slot"], D_SLOT_E1)
            self.assertEqual(loaded.tap_layers, [12, 18, 22])
            self.assertEqual(set(loaded.critic.get_retina().core.params.keys()), {12, 18, 22})

            # Bit-exact parity before vs after reload on active-layer features
            cd = {li: comp_seqs[li][0] for li in act}
            xs_before, xg_before = retina_e1.extract_single(s1_d["proprio"][0], cd, max_tokens=128)
            xs_after, xg_after = loaded.critic.get_retina().extract_single(s1_d["proprio"][0], cd, max_tokens=128)
            # Active layer slots must match bit-for-bit; pruned layers (4, 8) are cleanly zero-skipped!
            for idx_l, li in enumerate(layers):
                sl = slice(idx_l * T_BINS, (idx_l + 1) * T_BINS)
                if li in act:
                    self.assertLess(float((xs_before[sl] - xs_after[sl]).abs().max().item()), 1e-6)
            self.assertLess(float((xg_before - xg_after).abs().max().item()), 1e-6)

            # Verify TwoOrganAdaptiveEngine serves ContrastiveSensoryRetina with ZERO changes!
            class _MockTok:
                def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                    return msgs[-1]["content"]
                def encode(self, txt, add_special_tokens=False):
                    return [10] * max(2, len(txt.split()))

            class _MockVLLM:
                def __init__(self):
                    self.tok = _MockTok()
                    self.tap_calls = []
                def acquire(self): pass
                def register_colonies(self, specs): pass
                def enable_concept_tap(self, ls, chunk_size=12, capture_prompt_end=False):
                    self.tap_calls.append((list(ls), chunk_size, capture_prompt_end))
                def generate_routed(self, prompts, routes, n=1, temperature=0.0, max_tokens=128, **kw):
                    outs, cs, prs = [], [], []
                    for _ in prompts:
                        outs.append([([1, 2, 3, 4], True, "Answer: A")])
                        cs.append({li: torch.randn(4, D_raw) for li in [12, 18, 22]})
                        prs.append([torch.randn(4, 5)])
                    return outs, cs, prs

            adapt = TwoOrganAdaptiveEngine(_MockVLLM(), loaded, device="cpu")
            outs, tel = adapt.generate_chat_adaptive(["Test question?"], max_tokens=128, tau_override=-1e6)
            self.assertEqual(len(outs), 1)
            self.assertEqual(tel["retina_type"], "contrastive_v1")
            self.assertEqual(tel["flagged"], 1)

            # Verify extensibility: a brand-new custom retina (`d_slot=20`) registers & roundtrips cleanly!
            @register_retina("custom_test_v1")
            class _CustomRetina(SensoryRetina):
                def __init__(self, ls, scale=2.0):
                    super().__init__(ls, d_slot=20)
                    self.scale = float(scale)
                def extract_single(self, proprio, comp_by_layer, *, max_tokens=640):
                    return torch.full((len(self.layers) * T_BINS, 20), self.scale), torch.zeros(D_GLOB_SINGLE)
                def extract_commit(self, proprios, comp_list_by_layer, *, max_tokens=640):
                    return torch.full((len(proprios), len(self.layers) * T_BINS, 20), self.scale), torch.zeros(len(proprios), D_GLOB_COMMIT)
                def state_dict(self, active_layers=None):
                    return dict(retina_type=self.retina_type, layers=list(self.layers), scale=self.scale)
                @classmethod
                def from_state_dict(cls, st):
                    return cls(st["layers"], scale=st["scale"])

            try:
                col2 = SeedCodeSymbiontColony(
                    layers, cfg=SeedCodeColonyConfig(n_agents=8, code_dim=8, d_slot=20, seed=9),
                )
                bdir2 = TwoOrganSymbiontBundle.export(
                    Path(td) / "custom_ret.colony", "custom_test", col2,
                    L=28, H=128, d_model=D_raw, chunk_size=6,
                    compressor=comp, retina=_CustomRetina(layers, scale=3.5), k_alt=2,
                )
                loaded2 = TwoOrganSymbiontBundle.load(bdir2)
                self.assertEqual(loaded2.manifest["retina_type"], "custom_test_v1")
                self.assertEqual(loaded2.manifest["d_slot"], 20)
                xs2, _ = loaded2.critic.get_retina().extract_single(None, {})
                self.assertEqual(tuple(xs2.shape), (len(layers) * T_BINS, 20))
                self.assertAlmostEqual(float(xs2[0, 0].item()), 3.5, places=5)
            finally:
                RETINA_REGISTRY.pop("custom_test_v1", None)

    def test_16_teacher_beat_retina_plugin(self):
        """Verify `TeacherBeatRetina` (`teacher_beat_v1`) raw-d_model fit, localization t*, and registry roundtrip."""
        from colony_world.v3 import D_SLOT_7B, RETINA_REGISTRY, TeacherBeatRetina, load_retina_state

        self.assertIn("teacher_beat_v1", RETINA_REGISTRY)
        torch.manual_seed(31)
        layers = [14, 18, 22]
        Q, D_raw, K = 16, 48, 8
        raw_tr = {li: [torch.randn(K, D_raw) for _ in range(Q)] for li in layers}
        # Plant a strong derailment spike at generated beat index 3 (tensor idx 4) on failing traces!
        yf = torch.tensor([(i % 2 == 0) for i in range(Q)], dtype=torch.bool)
        bn, bd, bp = [], [], []
        for i in range(Q):
            d_v = torch.zeros(K - 1)
            if bool(yf[i].item()):
                for li in layers:
                    raw_tr[li][i][4, :8] += 4.0
                d_v[3] = 5.0
            bn.append(d_v + 0.5)
            bd.append(d_v)
            bp.append(d_v * 1.5)
        ret = TeacherBeatRetina(layers, lam_beat=5.0, lam_seq=5.0).fit(
            raw_tr, bn, bd, bp, yf, torch.zeros(Q, dtype=torch.long),
        )
        # Roundtrip via RETINA_REGISTRY
        ret2 = load_retina_state(ret.state_dict(active_layers=[14, 18, 22]))
        self.assertEqual(ret2.retina_type, "teacher_beat_v1")
        self.assertEqual(ret2.d_slot, D_SLOT_7B)

        # Must localize the planted derailment spike exactly at beat index 3!
        sample = {li: raw_tr[li][0] for li in layers}
        t_star, t_cut, pk, _ = ret2.localize_derailment_beat(sample, chunk_size=6, rollback_beats=1)
        self.assertEqual(t_star, 3)
        self.assertEqual(t_cut, 12)  # (3 - 1) * 6
        self.assertGreater(pk, 1.0)
        xs, xg = ret2.extract_single(torch.randn(10, 3), sample, max_tokens=128)
        self.assertEqual(tuple(xs.shape), (len(layers) * 4, D_SLOT_7B))

    def test_17_concept_bridge_retina_and_prefill_tap(self):
        """Verify `ConceptBridgeRetina` (`concept_bridge_7b_v1`) cross-model alignment & `ConceptTap` prefill chunks."""
        from colony_serving.vllm_plugin import ColonyBatchMetadata, ConceptTap, encode_colony_request_id
        from colony_world.v3 import (
            ConceptBridgeRetina,
            D_SLOT_BRIDGE,
            RETINA_REGISTRY,
            cross_model_concept_metrics,
            load_retina_state,
        )

        self.assertIn("concept_bridge_7b_v1", RETINA_REGISTRY)
        torch.manual_seed(71)
        layers = [14, 18, 22]
        Q, D15, D7, K = 24, 32, 64, 8
        # True shared latent conceptual dynamics linearly embedded into 1.5B (32-dim) and 7B (64-dim)!
        A15 = torch.randn(12, D15)
        A7 = torch.randn(12, D7)
        raw15 = {li: [] for li in layers}
        raw7 = {li: [] for li in layers}
        yf = torch.tensor([(i % 2 == 1) for i in range(Q)], dtype=torch.bool)
        for i in range(Q):
            lat = torch.randn(K, 12)
            for li in layers:
                h15 = lat @ A15 + 0.05 * torch.randn(K, D15)
                h7 = lat @ A7 + 0.05 * torch.randn(K, D7)
                if bool(yf[i].item()):
                    h7[4:] += 2.0 * torch.randn(K - 4, D7)  # conceptual divergence on failing traces!
                raw15[li].append(h15)
                raw7[li].append(h7)

        br = ConceptBridgeRetina(layers, concept_dim=12, lam_bridge=1.0, lam_dream=1.0, lam_probe=5.0).fit(
            raw15, raw7, yf, torch.zeros(Q, dtype=torch.long),
        )
        br2 = load_retina_state(br.state_dict(active_layers=layers))
        self.assertEqual(br2.retina_type, "concept_bridge_7b_v1")
        self.assertEqual(br2.d_slot, D_SLOT_BRIDGE)

        # Passing trace must align tightly in 7B space (`cos > 0.85`), failing trace must drift higher!
        cm_pass = cross_model_concept_metrics(br2.project_15b_to_7b(raw15[14][0], 14), br2.project_7b_native(raw7[14][0], 14))
        cm_fail = cross_model_concept_metrics(br2.project_15b_to_7b(raw15[14][1], 14), br2.project_7b_native(raw7[14][1], 14))
        self.assertGreater(cm_pass["mean_cos"], 0.85)
        self.assertGreater(cm_fail["mean_drift"], cm_pass["mean_drift"])

        xs, xg = br2.extract_single(torch.randn(10, 3), {li: raw15[li][0] for li in layers}, max_tokens=128)
        self.assertEqual(tuple(xs.shape), (len(layers) * 4, D_SLOT_BRIDGE))

        # Verify `ConceptTap(..., capture_prefill_chunks=True)` across a 2-step chunked prefill!
        tap = ConceptTap([14, 18], chunk_size=4, capture_prompt_end=True, capture_prefill_chunks=True)
        rid = encode_colony_request_id(None, 0.0, 4, "pf_test")  # prompt_len=5 -> Beat 0 at idx 4, gen starts at idx 5!
        h_full = torch.arange(13 * 8, dtype=torch.float32).view(13, 8)  # 5 prompt + 8 gen tokens (2 chunks of 4!)
        # Split prefill into chunk 1 (7 toks: 0..6) and chunk 2 (6 toks: 7..12)
        m1 = ColonyBatchMetadata(
            token_colony_ids=[None] * 7, token_active=[False] * 7, token_f_scales=[0.0] * 7,
            token_req_ids=[rid] * 7, req_is_decode={rid: False},
        )
        m2 = ColonyBatchMetadata(
            token_colony_ids=[None] * 6, token_active=[False] * 6, token_f_scales=[0.0] * 6,
            token_req_ids=[rid] * 6, req_is_decode={rid: False},
        )
        for li in [14, 18]:
            tap.record(m1, h_full[:7], layer_i=li)
            tap.record(m2, h_full[7:], layer_i=li)
        popped = tap.pop([rid])[rid][14].float()
        self.assertEqual(tuple(popped.shape), (3, 8))  # Beat 0 + 2 chunks of 4!
        self.assertLess(float((popped[0] - h_full[4]).abs().max().item()), 1e-3)
        self.assertLess(float((popped[1] - h_full[5:9].mean(dim=0)).abs().max().item()), 1e-2)
        self.assertLess(float((popped[2] - h_full[9:13].mean(dim=0)).abs().max().item()), 1e-2)

    def test_18_null_expert_moe_bundle_and_engine(self):
        """Verify Hito V3.3 NullExpertMoEBundle export/load, AdvantageRouter routing, and single-engine Mode 2A/2B."""
        import tempfile
        from colony_serving import (
            ARCH_V3_NULL_EXPERT_MOE,
            NullExpertMoEBundle,
            NullExpertMoEEngine,
        )

        torch.manual_seed(18)
        D = 16
        tap_layers = [14, 18, 22]
        # 2 orthogonal cluster centroids in R^16
        c0 = torch.zeros(D); c0[0] = 1.0
        c1 = torch.zeros(D); c1[1] = 1.0
        centroids = torch.stack([c0, c1], dim=0)

        # MTP-2 feature dim = 3 layers * 5 vectors * D + 2 eos flags = 15 * D + 2
        F_dim = len(tap_layers) * 5 * D + 2
        w = torch.zeros(F_dim)
        # Positive weight on L18 Beat-0 dim 1 (cluster 1 -> route!), negative weight on eos_in_6 (C -> stay null!)
        l18_b0_off = 5 * D
        w[l18_b0_off + 1] = 2.0
        w[-2] = -3.0
        router_dict = dict(
            mu=torch.zeros(F_dim),
            sd=torch.ones(F_dim),
            w=w,
            b=0.0,
            tau_glob=0.5,
            tau_by_k={0: 0.5, 1: 0.5},
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            e0 = td_p / "src_c0"; e0.mkdir(); (e0 / "adapter_config.json").write_text("{}", encoding="utf-8")
            e1 = td_p / "src_c1"; e1.mkdir(); (e1 / "adapter_config.json").write_text("{}", encoding="utf-8")
            bdir = td_p / "test.moe_colony"
            NullExpertMoEBundle.export(
                bdir,
                bundle_id="unit_moe",
                base_model="tiny/host",
                centroids=centroids,
                router_dict=router_dict,
                expert_adapter_dirs={0: e0, 1: e1},
                tap_layers=tap_layers,
                cluster_layer=18,
                chunk_size=6,
                router_mode="mtp2",
                use_per_cluster_tau=True,
                lora_r=8,
                d_model=D,
            )
            bundle = NullExpertMoEBundle.load(bdir)
            self.assertEqual(bundle.manifest["arch"], ARCH_V3_NULL_EXPERT_MOE)
            self.assertEqual(bundle.num_experts, 2)
            self.assertEqual(bundle.draft_tokens, 12)

            # Build a mock single vLLM engine supporting `lora_requests` & `ConceptTap`
            class _MockTok:
                def encode(self, text, add_special_tokens=False):
                    return [1, 2, 3]
                def decode(self, ids, skip_special_tokens=True):
                    return " ".join(str(x) for x in ids)

            class _MockEng:
                def __init__(self):
                    self.tok = _MockTok()
                    self.max_model_len = 512
                    self.calls = []
                def acquire(self):
                    return self
                def enable_concept_tap(self, layers, chunk_size=6, capture_prompt_end=True):
                    self.tap = (list(layers), chunk_size, capture_prompt_end)
                def generate_routed(
                    self, prompts, routes, n=1, temperature=0.0, top_p=1.0, max_tokens=64,
                    seed=0, eos_id=None, return_concepts=False, return_proprio=False,
                    logprobs_k=5, lora_requests=None,
                ):
                    self.calls.append((len(prompts), lora_requests))
                    outs, concepts = [], []
                    if len(self.calls) == 1:
                        # Pass 1 (12-tok Base draft for 3 prompts):
                        #   0: C-like trivial (3 toks, hit_eos=True, c0) -> Bucket 0 (early finish!)
                        #   1: Healthy long (12 toks, hit_eos=False, c0) -> Bucket 1 (Null-Expert continuation!)
                        #   2: Hard c1 (12 toks, hit_eos=False, c1) -> Bucket 2 (Expert c1 LoRARequest!)
                        outs = [
                            [([10, 11, 99], True, "C_ok")],
                            [(list(range(20, 32)), False, "draft1")],
                            [(list(range(40, 52)), False, "draft2")],
                        ]
                        c_0 = {li: c0.unsqueeze(0).repeat(2, 1) for li in tap_layers}
                        c_1 = {li: c0.unsqueeze(0).repeat(3, 1) for li in tap_layers}
                        c_2 = {li: c1.unsqueeze(0).repeat(3, 1) for li in tap_layers}
                        concepts = [c_0, c_1, c_2]
                    else:
                        # Pass 2: 2 requests (req 1 -> lora=None continuation, req 2 -> lora=moe_c1 from 0!)
                        outs = [
                            [([32, 33, 99], True, "cont1")],
                            [([70, 71, 72, 99], True, "exp1_ans")],
                        ]
                        concepts = [None, None]
                    return (outs, concepts) if return_concepts else outs

            eng = _MockEng()
            moe_eng = NullExpertMoEEngine(eng, bundle, device="cpu")
            # Avoid importing vllm.lora.request in CPU unit test by stubbing `_get_lora_request`
            moe_eng._get_lora_request = lambda ci: f"LORA_c{ci}"
            res, tel = moe_eng.generate_chat_moe(["qC", "qSafe", "qHard"], max_tokens=[16, 64, 64])

            self.assertEqual(tel["early_finished"], 1)  # C finished in Pass 1!
            self.assertEqual(tel["routed"], 1)          # Only qHard routed to Expert c1!
            self.assertEqual(tel["routed_mask"], [False, False, True])
            self.assertEqual(tel["k_star"], [0, 0, 1])
            # Pass 2 received EXACTLY 2 requests: `[None, "LORA_c1"]`!
            self.assertEqual(len(eng.calls), 2)
            self.assertEqual(eng.calls[1][1], [None, "LORA_c1"])
            # Check stitched Null-Expert continuation vs clean Expert c1 output!
            self.assertEqual(res[0][2], "C_ok")
            self.assertEqual(res[1][0], list(range(20, 32)) + [32, 33, 99])
            self.assertEqual(res[2][2], "exp1_ans")

    def test_19_concept_mole_end_to_end_and_cross_arch(self):
        """Verify End-to-End Concept-Gated Null-Expert MoLE across Qwen-like & Phi3-like architectures + lossless export."""
        import tempfile
        import torch.nn as nn
        from safetensors.torch import load_file
        from torch.utils.checkpoint import checkpoint as _ckpt
        from colony_serving import NullExpertMoEBundle
        from colony_world.v3 import (
            ConceptGatedRouter,
            ROUTER_TYPE_CONCEPT_MOLE_MLP,
            active_mole_gates,
            attach_concept_mole,
            discover_transformer_linear_targets,
            export_lossless_mole_adapters,
            mole_load_balance_loss,
            relative_tap_layers,
        )

        # 1. Relative tap layers across Qwen-1.5B (28L), Phi-3.5 (32L), Qwen-3B (36L)
        self.assertEqual(relative_tap_layers(28), [14, 18, 22])
        self.assertEqual(relative_tap_layers(32), [16, 21, 26])
        self.assertEqual(relative_tap_layers(36), [18, 23, 29])

        # 2. Auto-discovery across BOTH Qwen-style and Phi-3-style fused projections!
        class _QwenLayer(nn.Module):
            def __init__(self, d=16):
                super().__init__()
                self.self_attn = nn.Module()
                self.self_attn.q_proj = nn.Linear(d, d, bias=False)
                self.self_attn.k_proj = nn.Linear(d, d, bias=False)
                self.self_attn.v_proj = nn.Linear(d, d, bias=False)
                self.self_attn.o_proj = nn.Linear(d, d, bias=False)
                self.mlp = nn.Module()
                self.mlp.gate_proj = nn.Linear(d, d * 2, bias=False)
                self.mlp.up_proj = nn.Linear(d, d * 2, bias=False)
                self.mlp.down_proj = nn.Linear(d * 2, d, bias=False)
            def forward(self, x):
                return x + self.mlp.down_proj(torch.relu(self.mlp.up_proj(x)))

        class _Phi3Layer(nn.Module):
            def __init__(self, d=16):
                super().__init__()
                self.self_attn = nn.Module()
                self.self_attn.qkv_proj = nn.Linear(d, d * 3, bias=False)
                self.self_attn.o_proj = nn.Linear(d, d, bias=False)
                self.mlp = nn.Module()
                self.mlp.gate_up_proj = nn.Linear(d, d * 4, bias=False)
                self.mlp.down_proj = nn.Linear(d * 4, d, bias=False)
            def forward(self, x):
                qkv = self.self_attn.qkv_proj(x)
                attn_out = self.self_attn.o_proj(qkv[..., :x.shape[-1]])
                return x + 0.1 * attn_out + self.mlp.down_proj(torch.relu(self.mlp.gate_up_proj(x)))

        class _TinyCausalLM(nn.Module):
            def __init__(self, layer_cls, n_layers=4, d=16):
                super().__init__()
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([layer_cls(d) for _ in range(n_layers)])
            def forward(self, x, use_ckpt=False):
                for ly in self.model.layers:
                    x = _ckpt(ly, x, use_reentrant=False) if use_ckpt else ly(x)
                return x

        m_qwen = _TinyCausalLM(_QwenLayer, n_layers=4, d=16)
        m_phi3 = _TinyCausalLM(_Phi3Layer, n_layers=4, d=16)
        self.assertEqual(
            discover_transformer_linear_targets(m_qwen),
            ["down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj"],
        )
        self.assertEqual(
            discover_transformer_linear_targets(m_phi3),
            ["down_proj", "gate_up_proj", "o_proj", "qkv_proj"],
        )

        # 3. End-to-end joint gradient flow through `use_reentrant=False` gradient checkpointing
        #    AND emergent specialization + Null-Expert silence on `C` (ZERO K-Means!)
        torch.manual_seed(19)
        D = 16
        E = 2
        wrappers, targets = attach_concept_mole(m_phi3, num_experts=E, lora_r=4, lora_alpha=8, lora_dropout=0.0)
        self.assertEqual(len(wrappers), 4 * 4)  # 4 layers * 4 Phi-3 linear projections

        router = ConceptGatedRouter(d_model=D, num_experts=E, n_layers=3, n_flags=2, d_hidden=16, dropout=0.0)
        F_dim = 3 * 5 * D + 2

        # Synthetic 3-bucket world built through the EXACT `extract_early_router_features` pipeline:
        #   - Task A & Task B (RESCUED): distinct concept patterns, opposite target delta directions (+1 vs -1)
        #   - Control C (PASSING): eos_in_6=True pattern -> must learn g_0 > 0.90!
        from colony_serving.null_expert_moe import extract_early_router_features

        c_C = {li: torch.zeros(2, D) for li in [1, 2, 3]}
        c_A = {li: torch.zeros(3, D) for li in [1, 2, 3]}; c_A[1][0] = 3.0
        c_B = {li: torch.zeros(3, D) for li in [1, 2, 3]}; c_B[1][1] = 3.0
        f_A = extract_early_router_features(c_A, tap_layers=[1, 2, 3], mode="mtp2", eos_in_6=False, eos_in_12=False, d_model=D)
        f_B = extract_early_router_features(c_B, tap_layers=[1, 2, 3], mode="mtp2", eos_in_6=False, eos_in_12=False, d_model=D)
        f_C = extract_early_router_features(c_C, tap_layers=[1, 2, 3], mode="mtp2", eos_in_6=True, eos_in_12=True, d_model=D)
        x_in = torch.randn(2, 4, D, requires_grad=True)

        # Verify joint grad flow under `use_reentrant=False` checkpointing!
        _, pr0 = router(f_A)
        with active_mole_gates(pr0[1:]):
            y_ck = m_phi3(x_in, use_ckpt=True)
            loss_ck = (y_ck ** 2).mean()
            loss_ck.backward()
        self.assertIsNotNone(router.head.weight.grad)
        self.assertGreater(float(router.head.weight.grad.abs().sum().item()), 0.0)
        first_w = next(iter(wrappers.values()))
        self.assertEqual(first_w.lora_A[0].dtype, torch.float32)
        self.assertGreater(sum(float(p.grad.abs().sum().item()) for p in first_w.lora_B if p.grad is not None), 0.0)

        # Short joint training loop: Task A wants y -> +1, Task B wants y -> -1, C wants g_0 -> 1
        all_mole_p = [p for w in wrappers.values() for k in range(E) for p in w.expert_parameters(k)]
        opt = torch.optim.AdamW(list(router.parameters()) + all_mole_p, lr=3e-2)
        x_fix = torch.randn(1, 3, D)
        for step in range(45):
            opt.zero_grad(set_to_none=True)
            # Rescued Task A
            _, pA = router(f_A, temperature=0.8)
            with active_mole_gates(pA[1:]):
                yA = m_phi3(x_fix)
                lA = ((yA - 1.5) ** 2).mean() + 0.5 * torch.relu(pA[0] - 0.15)
            # Rescued Task B
            _, pB = router(f_B, temperature=0.8)
            with active_mole_gates(pB[1:]):
                yB = m_phi3(x_fix)
                lB = ((yB + 1.5) ** 2).mean() + 0.5 * torch.relu(pB[0] - 0.15)
            # Load balance over rescued + Null-Expert loss on C
            l_bal = 0.5 * mole_load_balance_loss(torch.stack([pA, pB], dim=0))
            _, pC = router(f_C, temperature=0.8)
            l_null = -2.0 * torch.log(pC[0].clamp(min=1e-6))
            tot_l = lA + lB + l_bal + l_null
            tot_l.backward()
            opt.step()

        router.eval()
        with torch.no_grad():
            _, pA_e = router(f_A)
            _, pB_e = router(f_B)
            _, pC_e = router(f_C)
        # C must stay firmly on Null-Expert 0 (`g_0 > 0.90`)!
        self.assertGreater(float(pC_e[0].item()), 0.90)
        # Task A & Task B must activate experts (`g_0 < 0.35`) and specialize to DIFFERENT experts!
        self.assertLess(float(pA_e[0].item()), 0.35)
        self.assertLess(float(pB_e[0].item()), 0.35)
        self.assertNotEqual(int(pA_e[1:].argmax().item()), int(pB_e[1:].argmax().item()))

        # 4. Lossless PEFT export (`0.0000` reconstruction error) + NullExpertMoEBundle roundtrip!
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            exp_dirs = export_lossless_mole_adapters(
                wrappers, "tiny/phi3", td_p / "adapters",
                target_modules=targets, num_experts=E, lora_r=4, lora_alpha=8,
            )
            sd0 = load_file(str(exp_dirs[0] / "adapter_model.safetensors"))
            sample_path, sample_wrap = next(iter(wrappers.items()))
            diff_A = (sd0[f"base_model.model.{sample_path}.lora_A.weight"] - sample_wrap.lora_A[0].detach().cpu()).abs().max().item()
            diff_B = (sd0[f"base_model.model.{sample_path}.lora_B.weight"] - sample_wrap.lora_B[0].detach().cpu()).abs().max().item()
            self.assertEqual(float(diff_A), 0.0)
            self.assertEqual(float(diff_B), 0.0)

            bdir = td_p / "mole_phi3.moe_colony"
            NullExpertMoEBundle.export(
                bdir,
                bundle_id="unit_concept_mole",
                base_model="tiny/phi3",
                centroids=None,
                router_dict=router.export_state(),
                expert_adapter_dirs=exp_dirs,
                tap_layers=[1, 2, 3],
                router_mode="mtp2",
                lora_r=4,
                d_model=D,
            )
            loaded = NullExpertMoEBundle.load(bdir)
            self.assertEqual(loaded.router["router_type"], ROUTER_TYPE_CONCEPT_MOLE_MLP)
            # Route batch using the exact same synthetic concepts: [C-like, Task A-like, Task B-like]
            ks, trigs, _ = loaded.route_batch([c_C, c_A, c_B], [3, 12, 12], [True, False, False])
            self.assertFalse(trigs[0])  # C stays on Null-Expert 0!
            self.assertTrue(trigs[1])   # Task A routes to its specialized expert!
            self.assertTrue(trigs[2])   # Task B routes to the OTHER specialized expert!
            self.assertNotEqual(ks[1], ks[2])


if __name__ == "__main__":
    unittest.main()
