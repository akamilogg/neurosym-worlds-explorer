"""Dual-use fast surrogate (Sleep + Fast-Day), 1-pass exact forced_steps, and live SinglePassColonyHook.

Accelerations implemented:
1. `fast_seq_trace`:
   - 1 forward pass per question on `pid + ref[:-1]` shared across all K answer steps (replaces K forwards).
   - Prunes backwards on unreachable steps (`m_k > margin_cutoff`, e.g. +8.0 where a 4% bounded write cannot flip),
     saving 2-3x backward compute with zero verdict loss.
   - Captures per-step own-neuron activations `X_step` and unsupervised per-layer residual PCA `Z_step` so every
     parasite across all 24 layers can perceive and act per generation step.
2. `forced_steps_exact`:
   - Replaces 8-step autoregressive decoding (`generate_rows`) with 1 teacher-forced prefill pass on `pid + ref[:-1]`.
   - Uses the exact equivalence `greedy_right <=> min_k m_k > 0` (~5x faster exact Day, Verify, and Judge).
3. `DualSurrogate` (for BOTH Sleep and Fast-Day):
   - Combines the exact whole-answer multi-step linear core `(m0, G)` with a closed-form quadratic trust-region
     calibration `(alpha_g, gamma_g, b_g)` fitted in <1 ms on a small stratified exact anchor slice (~24-40 questions).
   - Automatic trust-region gate: runs Fast-Day in <2s when calibrated anchor error is within tolerance, and flags
     an exact 1-pass refresh only when nonlinear curvature actually breaches the trust region.
   - Screens a fine 11-scale post-homeostasis grid in <0.1s so exact holdout `--verify` only checks `{0, top1, top2}`.
4. `SinglePassColonyHook`:
   - Runs a frozen `ColonyNet` (or stack) in ONE single forward pass of live Qwen: each layer reads live activations,
     updates the private causal bus `S` across layers, and injects per-step writes directly into `down_proj`.
"""
import math
import torch

from colony_world.colony_net import ColonyNet, density_preserving_scales
from colony_world.triton_ops import can_use_triton_layer_step, colony_layer_step_triton


def ref_tokens_of(tok, answer, im_end):
    return tok.encode(answer, add_special_tokens=False) + [im_end]


@torch.no_grad()
def forced_steps_exact(model, tok, plain, writer, task, D, F, start, im_end):
    """1-pass exact teacher-forced margins m_k (R, K) for all K answer steps of `task`.

    Under greedy decoding without whitespace ambiguity, `right = (m_k.min(dim=1).values > 0)` is
    100% equivalent to full autoregressive generation while being ~5x faster (1 prefill, 0 KV loop).
    Supports BOTH constant per-question writes D (R, L, H) and per-step writes D (R, K, L, H) where
    D[:, 0] is written on prompt tokens `start..len(pid)-1` and D[:, k] is written on answer step
    position `len(pid)-1+k` (enabling late-layer per-step digit dictation!).
    """
    dev = D.device
    R = D.shape[0]
    pid = plain.encode(task["prompt"])
    ref = ref_tokens_of(tok, task["answer"], im_end)
    ids = pid + ref[:-1]
    K = len(ref)
    if D.dim() == 3:
        writer.arm(D, F, start)
        try:
            o = model.model(input_ids=torch.tensor([ids] * R, device=dev))
            lg = model.lm_head(o.last_hidden_state[:, len(pid) - 1:]).float()  # (R, K, V)
        finally:
            writer.disarm()
    else:
        # Per-step writes D: (R, K, L, H) -> apply D[:, 0] on prompt[start:len(pid)] and D[:, k] at len(pid)-1+k
        assert D.dim() == 4 and D.shape[1] == K, f"Expected D (R, {K}, L, H), got {tuple(D.shape)}"
        T_len = len(ids)
        L = D.shape[2]
        beta = writer.beta
        handles = []
        # Map each token position t to step index k_pos[t]: 0 for prompt tokens, k for len(pid)-1+k
        k_pos = torch.zeros(T_len, dtype=torch.long, device=dev)
        for k_i in range(K):
            k_pos[len(pid) - 1 + k_i] = k_i
        # Re-use writer's target layer indices via a lightweight temporary per-step pre-hook
        layers_list = getattr(writer, "layers", list(range(L)))
        for i, li in enumerate(layers_list):
            D_l = D[:, :, i, :]  # (R, K, H)
            def hook(module, inputs, D_l=D_l):
                y = inputs[0].clone()
                seg = y[:, start:]
                h = seg.float()
                kp = k_pos[start:]  # (T_seg,)
                D_tok = D_l[:, kp, :]  # (R, T_seg, H)
                seg += ((F[:, None, None] * beta * h.norm(dim=2, keepdim=True)) * D_tok).to(y.dtype)
                return (y,)
            handles.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))
        try:
            o = model.model(input_ids=torch.tensor([ids] * R, device=dev))
            lg = model.lm_head(o.last_hidden_state[:, len(pid) - 1:]).float()  # (R, K, V)
        finally:
            for h_ in handles:
                h_.remove()
    rt = torch.tensor(ref, device=dev)
    right = lg.gather(2, rt[None, :, None].expand(R, -1, 1)).squeeze(2)
    lg.scatter_(2, rt[None, :, None].expand(R, -1, 1), -float("inf"))
    return (right - lg.max(2).values).cpu()


def fast_seq_trace(model, tok, plain, layers, beta, tasks, im_end, margin_cutoff=8.0,
                   pca_k=8, fit_pca_indices=None, log=None):
    """Fast whole-answer multi-step tracer: 1 forward per question + pruned backwards on reachable steps.

    Also captures per-step own-neuron activations `X_step` (N_steps, L*H) and residual stream at answer steps
    to build unsupervised per-layer PCA-`pca_k` features `Z_step` (N_steps, L, pca_k).
    """
    dev = next(model.parameters()).device
    L = len(layers)
    H = model.config.intermediate_size
    Pf = len(plain.prefix())
    prefix = plain.prefix()

    q_list, k_list, m_list, G_list, X_list, R_list = [], [], [], [], [], []
    pruned = 0
    total_steps = 0

    for qi, t in enumerate(tasks):
        pid = plain.encode(t["prompt"])
        start = Pf if 0 < Pf < len(pid) and pid[:Pf] == prefix else 0
        ref = ref_tokens_of(tok, t["answer"], im_end)
        ids = pid + ref[:-1]
        T_len = len(ids)
        K = len(ref)
        total_steps += K

        deltas = [torch.zeros(T_len, H, device=dev, requires_grad=True) for _ in layers]
        norms = [None] * L
        down_in = [None] * L
        handles = []
        for i, li in enumerate(layers):
            def hook(module, inputs, i=i):
                x = inputs[0]
                h = x[0].float()
                norms[i] = h.norm(dim=1).detach()
                down_in[i] = h.detach()
                return (x + deltas[i][None].to(x.dtype),)
            handles.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))

        try:
            with torch.enable_grad():
                o = model.model(input_ids=torch.tensor([ids], device=dev), output_hidden_states=(pca_k > 0))
                pos = torch.arange(len(pid) - 1, T_len, device=dev)
                lg = model.lm_head(o.last_hidden_state[0, pos]).float()  # (K, V)
                rt = torch.tensor(ref, device=dev)
                right_lg = lg.gather(1, rt[:, None]).squeeze(1)
                other_lg = lg.clone()
                other_lg.scatter_(1, rt[:, None], -float("inf"))
                ms = right_lg - other_lg.max(dim=1).values  # (K,)

                # Determine which steps are reachable (m_k <= margin_cutoff)
                active_ks = [k for k in range(K) if float(ms[k]) <= margin_cutoff]
                pruned += K - len(active_ks)
                step_Gs = [torch.zeros(L, H, dtype=torch.half) for _ in range(K)]
                for idx_k, k in enumerate(active_ks):
                    retain = idx_k < len(active_ks) - 1
                    g = torch.autograd.grad(ms[k], deltas, retain_graph=retain)
                    end_pos = len(pid) + k  # causal: positions start..len(pid)-1+k influence step k
                    Gk = torch.stack([
                        (beta * norms[i][start:end_pos, None] * g[i][start:end_pos]).sum(0)
                        for i in range(L)
                    ])
                    step_Gs[k] = Gk.half().cpu()

                # Capture per-step own-neuron activation X_step and residual stream R_step
                for k in range(K):
                    p_idx = len(pid) - 1 + k
                    xk = torch.cat([down_in[i][p_idx] for i in range(L)]).half().cpu()
                    q_list.append(qi)
                    k_list.append(k)
                    m_list.append(float(ms[k].detach().cpu()))
                    G_list.append(step_Gs[k])
                    X_list.append(xk)
                    if pca_k > 0:
                        rk = torch.stack([o.hidden_states[li + 1][0, p_idx].detach().half().cpu() for li in layers])
                        R_list.append(rk)
        finally:
            for h_ in handles:
                h_.remove()

        if log and (qi + 1) % 200 == 0:
            log(f"  fast_seq_trace: {qi + 1}/{len(tasks)} questions ({pruned}/{total_steps} steps pruned)")

    q_t = torch.tensor(q_list, dtype=torch.long)
    k_t = torch.tensor(k_list, dtype=torch.long)
    m_t = torch.tensor(m_list, dtype=torch.float32)
    G_t = torch.stack(G_list)  # (N_steps, L, H) half
    X_t = torch.stack(X_list)  # (N_steps, L*H) half

    off = torch.zeros(len(tasks) + 1, dtype=torch.long)
    off[1:] = torch.bincount(q_t, minlength=len(tasks)).cumsum(0)

    # Fit normalization & unsupervised PCA strictly on fit_pca_indices (development questions only, zero leak!)
    if fit_pca_indices is None:
        fit_mask = torch.ones(len(q_list), dtype=torch.bool)
    else:
        fit_set = set(fit_pca_indices)
        fit_mask = torch.tensor([q in fit_set for q in q_list], dtype=torch.bool)

    X_fit = X_t[fit_mask].float()
    mu_x = X_fit.mean(0)
    sd_x = X_fit.std(0).clamp_min(1e-6)
    X_norm = ((X_t.float() - mu_x) / sd_x).clamp(-3.0, 3.0).half()

    Z_norm, pca_bases = None, None
    if pca_k > 0 and R_list:
        R_t = torch.stack(R_list).float()  # (N_steps, L, d_model)
        Z_cols = []
        pca_bases = []
        for l_idx in range(L):
            Rf = R_t[fit_mask, l_idx]
            mu_r = Rf.mean(0)
            Rc = Rf - mu_r
            # Fast SVD on (N_fit, d_model)
            _, _, Vh = torch.linalg.svd(Rc, full_matrices=False)
            B = Vh[:pca_k].T  # (d_model, pca_k)
            proj_fit = Rc @ B
            sd_r = proj_fit.std(0).clamp_min(1e-6)
            z_all = (((R_t[:, l_idx] - mu_r) @ B) / sd_r).clamp(-3.0, 3.0)
            Z_cols.append(z_all)
            pca_bases.append(dict(mu=mu_r.half(), B=B.half(), sd=sd_r.half()))
        Z_norm = torch.stack(Z_cols, dim=1).half()  # (N_steps, L, pca_k)

    # Build dense padded seq_idx (Q, Kmax)
    Kmax = int((off[1:] - off[:-1]).max()) if len(tasks) else 0
    seq_idx = torch.full((len(tasks), Kmax), -1, dtype=torch.long)
    for qi in range(len(tasks)):
        r0, r1 = int(off[qi]), int(off[qi + 1])
        seq_idx[qi, :r1 - r0] = torch.arange(r0, r1)

    return dict(
        q=q_t, k=k_t, m0=m_t, G=G_t, off=off, seq_idx=seq_idx,
        X=X_norm, mu_x=mu_x.half(), sd_x=sd_x.half(),
        Z=Z_norm, pca_bases=pca_bases, pruned=pruned, total_steps=total_steps,
    )


class DualSurrogate:
    """Quadratic Trust-Region Whole-Answer Surrogate usable for BOTH Sleep and Fast-Day.

    Model per group g (or global):
        m_hat(w, s) = m0(s) + alpha_g * lin_shift(w, s) + gamma_g * norm2(w, s) + bias_g
    where:
        - `lin_shift(w, s) = f * <D(w, s), G(s)>` is the exact first-order prediction;
        - `norm2(w, s) = f^2 * mean_l ||D_l(w, s)||_2^2` captures systematic 2nd-order nonlinear damping/drift
          as the stacked write grows or enters late layers;
        - `(alpha_g, gamma_g, bias_g)` is fitted in closed-form ridge regression (<1 ms) from a small
          stratified exact anchor slice measured by 1-pass `forced_steps_exact`.

    Also computes a Trust-Region Gate (`gate_ok`, `median_gap`, `verdict_agree`) on the anchor slice so the
    caller knows automatically whether Fast-Day is trustworthy or an exact 1-pass Day refresh is needed.
    """

    def __init__(self, seq_idx, m0, G, f_scale=1.0, ridge_lam=1e-1):
        self.seq_idx = seq_idx        # (Q, Kmax)
        self.m0 = m0.float()          # (N_steps,)
        self.G = G                    # (N_steps, L*H) half/float
        self.f_scale = float(f_scale)
        self.ridge_lam = float(ridge_lam)
        # Default uncalibrated parameters = exact first-order linear surrogate (alpha=1, gamma=0, bias=0)
        self.params = {"__global__": (1.0, 0.0, 0.0)}
        self.gate_stats = {}

    def _fit_one(self, m0_a, lin_a, norm2_a, m_real_a):
        """Closed-form ridge fit of (alpha - 1, gamma, bias) predicting residual = (m_real - m0) - lin."""
        y = (m_real_a - m0_a - lin_a).reshape(-1).double()
        X = torch.stack([lin_a.reshape(-1), norm2_a.reshape(-1), torch.ones_like(lin_a.reshape(-1))], dim=1).double()
        A = X.T @ X + self.ridge_lam * torch.eye(3, dtype=torch.double, device=X.device)
        w = torch.linalg.solve(A, X.T @ y)
        alpha = float(1.0 + w[0])
        gamma = float(w[1])
        bias = float(w[2])
        # Clamp alpha to sane physical range [0.2, 2.0] to prevent degenerate extrapolation on tiny anchors
        alpha = max(0.2, min(2.0, alpha))
        return (alpha, gamma, bias)

    def calibrate_from_anchors(self, anchor_steps, lin_anchor, norm2_anchor, m_real_anchor,
                               step_group=None, gap_tol=1.0, agree_tol=0.92):
        """Fit quadratic trust-region parameters on exact anchor measurements and evaluate Trust-Region Gate.

        Args:
            anchor_steps:  (N_a,) step indices measured in exact 1-pass Qwen
            lin_anchor:    (W_a, N_a) first-order shift f * <D, G> on anchor steps
            norm2_anchor:  (W_a, N_a) mean-per-layer squared write norm f^2 * mean_l ||D_l||^2
            m_real_anchor: (W_a, N_a) exact real margins from `forced_steps_exact`
            step_group:    optional list/dict mapping group_name -> bool mask (N_a,)
        """
        m0_a = self.m0[anchor_steps].to(lin_anchor.device)[None, :].expand_as(lin_anchor)
        self.params["__global__"] = self._fit_one(m0_a, lin_anchor, norm2_anchor, m_real_anchor)

        if step_group:
            for g, mask in step_group.items():
                if int(mask.sum()) >= 8:
                    self.params[g] = self._fit_one(m0_a[:, mask], lin_anchor[:, mask],
                                                   norm2_anchor[:, mask], m_real_anchor[:, mask])

        # Evaluate calibrated predictions vs exact anchor margins (trust-region gate)
        pred_a = self.predict_margins(anchor_steps, lin_anchor, norm2_anchor, step_group=step_group)
        raw_a = m0_a + lin_anchor
        gap_cal = float((pred_a - m_real_anchor).abs().median())
        gap_lin = float((raw_a - m_real_anchor).abs().median())
        agree_cal = float(((pred_a > 0) == (m_real_anchor > 0)).float().mean())
        agree_lin = float(((raw_a > 0) == (m_real_anchor > 0)).float().mean())
        self.gate_stats = dict(
            median_gap_linear=gap_lin,
            median_gap_calibrated=gap_cal,
            step_agree_linear=agree_lin,
            step_agree_calibrated=agree_cal,
            gate_ok=(gap_cal <= gap_tol and agree_cal >= agree_tol),
            params=dict(self.params),
        )
        return self.gate_stats

    def predict_margins(self, step_ids, lin_shift, norm2, step_group=None):
        """Predict calibrated margins (W, N_s) usable directly by both Fast-Day and Sleep."""
        m0_s = self.m0[step_ids].to(lin_shift.device)[None, :].expand_as(lin_shift)
        a0, g0, b0 = self.params["__global__"]
        out = m0_s + a0 * lin_shift + g0 * norm2 + b0
        if step_group:
            for g, mask in step_group.items():
                if g in self.params and bool(mask.any()):
                    ag, gg, bg = self.params[g]
                    out[:, mask] = m0_s[:, mask] + ag * lin_shift[:, mask] + gg * norm2[:, mask] + bg
        return out

    def screen_scales(self, q_indices, lin_old, lin_new, norm2_fn, scales, group_masks=None):
        """Screen a fine grid of candidate scales `scales` (e.g. 11 scales 0.0..1.0) in <0.1s on GPU.

        Args:
            q_indices:  (Q_v,) holdout question indices
            lin_old:    (W, N_v) linear shift of frozen stack on holdout steps
            lin_new:    (W, N_v) linear shift of new night population on holdout steps
            norm2_fn:   callable(s) -> (c_w (W,), norm2_s (W, N_v)) applying post-homeostasis factor c_w(s)
            scales:     list of float candidate scales
            group_masks: optional dict group -> (Q_v,) bool tensor for balanced scoring

        Returns:
            scores: (W, len(scales)) balanced accuracy predicted by DualSurrogate
            top_scales: sorted unique set of top candidate scales to confirm in exact 1-pass Qwen
        """
        dev = lin_old.device
        S_rows = self.seq_idx[q_indices].to(dev)  # (Q_v, Kmax)
        ok = S_rows >= 0
        Sc = S_rows.clamp_min(0)
        flat_steps = S_rows[ok]
        # Map flat step indices back into 0..N_v-1
        uniq_steps, inv = torch.unique(flat_steps, return_inverse=True)
        W = lin_old.shape[0]
        scores = torch.zeros(W, len(scales), device=dev)

        for si, s_ in enumerate(scales):
            c_w, norm2_s = norm2_fn(s_)
            lin_tot = c_w[:, None] * (lin_old + s_ * lin_new)
            m_hat = self.predict_margins(uniq_steps, lin_tot, norm2_s)  # (W, N_v)
            # Reconstruct (W, Q_v, Kmax)
            mk = torch.full((W, len(q_indices), S_rows.shape[1]), 1e9, device=dev)
            mk[:, ok] = m_hat[:, inv]
            right = (mk.min(dim=2).values > 0).float()  # (W, Q_v)
            if group_masks:
                scores[:, si] = sum(right[:, gm].mean(dim=1) for gm in group_masks.values()) / len(group_masks)
            else:
                scores[:, si] = right.mean(dim=1)

        # Pick top-2 scales across worlds (+ always include 0.0 baseline)
        mean_sc = scores.mean(dim=0)
        top_idx = torch.topk(mean_sc, k=min(2, len(scales))).indices.tolist()
        top_scales = sorted({0.0} | {scales[i] for i in top_idx})
        return scores, top_scales


def prioritized_question_probs(seq_idx, seq_m, prio_temp=1.5, prio_floor=0.15):
    """Compute per-question sampling probabilities emphasizing questions near the |m|=0 decision boundary.

    Uses `min_k |m_k|` averaged across worlds (since verdicts flip only near 0).
    """
    ok = seq_idx >= 0
    Sc = seq_idx.clamp_min(0)
    mk = seq_m[:, Sc]  # (W, Q, Kmax)
    big = torch.full_like(mk, 1e9)
    min_abs = torch.where(ok.unsqueeze(0), mk.abs(), big).min(dim=2).values.mean(dim=0)  # (Q,)
    if prio_temp <= 0.0:
        return torch.full((len(min_abs),), 1.0 / max(1, len(min_abs)), device=seq_m.device)
    w = torch.exp(-min_abs / float(prio_temp)) + float(prio_floor)
    return w / w.sum().clamp_min(1e-12)


class SinglePassColonyHook:
    """Live single-pass execution of a frozen `ColonyNet` directly inside Qwen's forward pass!

    Unlike clean-perception `Stack.writes` (which requires 2 passes of Qwen), this hook executes in ONE forward pass:
    at each layer l = 0..L-1:
      1. Reads LIVE down_proj activations h_l (already reflecting upstream parasites' writes!).
      2. Standardized own-neuron activations drive layer-l parasites' emissions into the running causal bus S.
      3. Layer-l parasites read the causal bus S accumulated from layers 0..l-1 (strictly causal 1-hop skips!).
      4. Injects density-preserving scaled writes `f * beta * ||h_l|| * D_l` directly into `down_proj` per token!
    """

    def __init__(self, model, colony: ColonyNet, world_j: int, mu_x, sd_x, beta: float, layers=None,
                 f_scale: float = 1.0, start: int = 0, pca_bases=None):
        self.model = model
        self.colony = colony
        self.world_j = world_j
        self.dev = colony.dev
        self.L = colony.L
        self.H = colony.H
        self.C = colony.C
        self.Kg = colony.Kg if (pca_bases is not None and colony.Kg > 0) else 0
        self.beta = float(beta)
        self.f_scale = float(f_scale)
        self.start = start
        self.layers = list(range(self.L)) if layers is None else list(layers)
        self.mu_x = mu_x.float().to(self.dev).view(self.L, self.H)
        self.sd_x = sd_x.float().to(self.dev).view(self.L, self.H).clamp_min(1e-6)
        self.pca_bases = None
        if self.Kg > 0:
            self.pca_bases = [
                dict(
                    mu=pca_bases[i]["mu"].float().to(self.dev),
                    B=pca_bases[i]["B"].float().to(self.dev),
                    sd=pca_bases[i]["sd"].float().to(self.dev).clamp_min(1e-6),
                )
                for i in range(self.L)
            ]

        # Pre-extract per-layer frozen parasite weights for world_j (zero runtime overhead!)
        s = slice(world_j * colony.N, (world_j + 1) * colony.N)
        al = colony.alive[s]
        idx = torch.arange(world_j * colony.N, (world_j + 1) * colony.N, device=self.dev)[al]
        nd = colony.node[idx]
        lay = nd // self.H
        neu = nd % self.H
        sp = colony.spc[idx]
        cd = colony.code[idx]
        We = colony._effective_weights(sp, cd)  # (n, p_out, p_in)
        f_stat = torch.stack([
            torch.ones(len(idx), device=self.dev),
            colony.E[idx] / colony.cfg.threshold,
            colony.age[idx] / 50.0,
            lay.float() / float(self.L),
        ], dim=1)
        o_stat = torch.einsum("nop,np->no", We[:, :, :4], f_stat)
        wx = We[:, :, 4]
        wz = We[:, :, 5:5 + self.Kg] if self.Kg > 0 else None

        self.n_total = max(len(idx), 1)
        self.per_l_avg = max(self.n_total / float(self.L), 1.0)
        self.pre_global = 1.0 / math.sqrt(self.per_l_avg)

        self.by_layer = {}
        for l_i in range(self.L):
            m = lay == l_i
            if not bool(m.any()):
                self.by_layer[l_i] = None
                continue
            alpha = torch.tanh(o_stat[m, 0])
            p_emit = torch.sigmoid(o_stat[m, 2])
            if colony.cfg.diagnostic_split >= 0:
                if l_i < colony.cfg.diagnostic_split:
                    alpha = torch.zeros_like(alpha)
                else:
                    p_emit = torch.zeros_like(p_emit)
            neu_l = neu[m]
            u_neu, inv_neu = torch.unique(neu_l, return_inverse=True)
            self.by_layer[l_i] = dict(
                neu=neu_l,
                u_neu=u_neu,
                inv_neu=inv_neu,
                mu_l=self.mu_x[l_i, neu_l],
                inv_sd_l=1.0 / self.sd_x[l_i, neu_l],
                alpha=alpha,
                gamma0=o_stat[m, 1] + colony.cfg.gate_bias,
                wx_g=wx[m, 1],
                wz_g=(wz[m, 1] if wz is not None else None),
                p_emit=p_emit,
                u_read=o_stat[m, 4:4 + self.C],
                e0=o_stat[m, 4 + self.C:4 + 2 * self.C],
                wx_e=wx[m, 4 + self.C:4 + 2 * self.C],
                wz_e=(wz[m, 4 + self.C:4 + 2 * self.C] if wz is not None else None),
                relay=torch.tanh(o_stat[m, 4 + 2 * self.C:4 + 3 * self.C]),
            )

        self._bus_sum = None
        self._bus_cnt = None
        self._prev_s_in = [None] * self.L
        self._td_state = None
        self._layer_z = [None] * self.L
        self.handles = []
        self.armed = False

        for i, li in enumerate(self.layers):
            if self.Kg > 0:
                def z_hook(module, inputs, i=i):
                    if not self.armed:
                        return None
                    h_in = inputs[0].float()
                    b = self.pca_bases[i]
                    self._layer_z[i] = (((h_in - b["mu"]) @ b["B"]) / b["sd"]).clamp(-3.0, 3.0)
                    return None
                self.handles.append(model.model.layers[li].register_forward_pre_hook(z_hook))

            def hook(module, inputs, i=i):
                if not self.armed:
                    return None
                return self._layer_forward(i, inputs[0])
            self.handles.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))

    def _layer_forward(self, l_i, x):
        # x: (B, T, H)
        B, T, H = x.shape
        rho = self.colony.cfg.step_decay
        top_down = bool(getattr(self.colony.cfg, "top_down", False))
        cut = (self.colony.cfg.channel_mode == "cut")
        if l_i == 0:
            self._bus_sum = torch.zeros(B, T, self.C, device=x.device, dtype=torch.float32)
            self._bus_cnt = torch.zeros(1, device=x.device, dtype=torch.float32)
            if T > 1:
                self._prev_s_in = [None] * self.L
                self._td_state = None

        spec = self.by_layer[l_i]
        out_val = None
        if spec is not None:
            # Standardize live activations ONLY at occupied neurons: (B, T, n_l) — zero dense (B, T, H) fp32 copy!
            neu = spec["neu"]
            x_l = ((x[:, :, neu].float() - spec["mu_l"]) * spec["inv_sd_l"]).clamp(-3.0, 3.0)
            z_l = self._layer_z[l_i] if self.Kg > 0 else None

            # 1. Read incoming causal bus from layers 0..l_i-1: (B, T, C) + temporal / top-down recurrence
            s_in = torch.zeros_like(self._bus_sum) if cut else (self._bus_sum / (self._bus_cnt + 1.0).sqrt())
            if rho > 0.0 and not cut:
                if top_down:
                    if T == 1 and self._td_state is not None and self._td_state.shape[0] == B:
                        s_in = s_in + self._td_state
                else:
                    if T == 1 and self._prev_s_in[l_i] is not None and self._prev_s_in[l_i].shape[0] == B:
                        s_in = rho * self._prev_s_in[l_i] + s_in
                    self._prev_s_in[l_i] = s_in[:, -1:, :].detach()

            # 2. Compute actuator write a: (B, T, n_l)
            bus_dot = torch.einsum("btc,nc->btn", s_in, spec["u_read"])
            gamma_t = spec["gamma0"][None, None, :] + spec["wx_g"][None, None, :] * x_l + bus_dot
            if z_l is not None and spec["wz_g"] is not None:
                gamma_t = gamma_t + torch.einsum("btd,nd->btn", z_l, spec["wz_g"])
            gate = torch.sigmoid(gamma_t)
            a = spec["alpha"][None, None, :] * gate  # (B, T, n_l)

            # 3. Publish layer-l emissions into the running causal bus for layers > l_i (and next token top-down!)
            if not cut:
                e_base = spec["e0"][None, None, :, :] + x_l.unsqueeze(-1) * spec["wx_e"][None, None, :, :]
                if z_l is not None and spec["wz_e"] is not None:
                    e_base = e_base + torch.einsum("btd,ncd->btnc", z_l, spec["wz_e"])
                if self.colony.cfg.n_hops >= 2:
                    e_vec = torch.tanh(e_base + spec["relay"][None, None, :, :] * (x_l.unsqueeze(-1) * s_in.unsqueeze(2) + s_in.unsqueeze(2)))
                else:
                    e_vec = torch.tanh(e_base)
                self._bus_sum = self._bus_sum + torch.einsum("btnc,n->btc", e_vec, spec["p_emit"])
                self._bus_cnt = self._bus_cnt + spec["p_emit"].sum()

            # 4. Sparse norm + scatter ONLY on unique occupied neurons (~85 vs 4864: 57x smaller!)
            u_neu = spec["u_neu"]
            d_u = torch.zeros(B, T, len(u_neu), device=x.device, dtype=torch.float32)
            d_u.index_add_(2, spec["inv_neu"], a * self.pre_global)
            nrm_l = d_u.norm(dim=2, keepdim=True)
            cap = self.colony.cfg.layer_cap
            d_u = d_u * torch.where(nrm_l > cap, cap / nrm_l.clamp_min(1e-12), torch.ones_like(nrm_l))

            # Apply only on positions >= start (for 1-token decoding steps, T == 1 is always past start)
            if T == 1 or (isinstance(self.start, int) and self.start == 0):
                h_nrm = x.norm(dim=2, keepdim=True).float()
                delta_u = (self.f_scale * self.beta * h_nrm) * d_u
                y = x.clone()
                y.index_add_(2, u_neu, delta_u.to(x.dtype))
                out_val = (y,)
            elif isinstance(self.start, int):
                y = x.clone()
                if self.start < T:
                    h_nrm = x[:, self.start:].norm(dim=2, keepdim=True).float()
                    delta_u = (self.f_scale * self.beta * h_nrm) * d_u[:, self.start:]
                    y[:, self.start:].index_add_(2, u_neu, delta_u.to(x.dtype))
                out_val = (y,)
            else:
                pos_t = torch.arange(T, device=x.device)[None, :]
                mask = (pos_t >= self.start.to(x.device)[:, None]).unsqueeze(2).float()
                h_nrm = x.norm(dim=2, keepdim=True).float()
                delta_u = (self.f_scale * self.beta * h_nrm) * d_u * mask
                y = x.clone()
                y.index_add_(2, u_neu, delta_u.to(x.dtype))
                out_val = (y,)

        # End of last layer: latch complete L0..L-1 bus summary for next token's top-down input (`L_{L-1}(t-1) -> L0(t)`)
        if l_i == self.L - 1 and top_down and rho > 0.0 and not cut:
            s_end_last = (self._bus_sum[:, -1:, :] / (self._bus_cnt + 1.0).sqrt()).detach()
            if T == 1 and self._td_state is not None and self._td_state.shape[0] == B:
                self._td_state = rho * (self._td_state + s_end_last)
            else:
                self._td_state = rho * s_end_last

        return out_val

    def arm(self, start=0):
        self.start = start if isinstance(start, torch.Tensor) else int(start)
        self.armed = True
        self._prev_s_in = [None] * self.L
        self._td_state = None

    def disarm(self):
        self.armed = False

    def close(self):
        self.armed = False
        for h_ in self.handles:
            h_.remove()
        self.handles = []


class MultiColonySinglePassHook:
    """Execute a STACK of M consolidated V2 colonies in ONE live forward pass (with combined H1 layer cap).

    Each member in `members` is a dict:
        colony:    ColonyNet
        world_j:   int
        f_scale:   float
        mu_x:      (L*H,) tensor
        sd_x:      (L*H,) tensor
        pca_bases: optional list[dict(mu, B, sd)]

    Supports:
      - Batched free autoregressive `model.generate` (including KV-cache T==1 steps & per-row start tensor).
      - Detached execution during Day `k+1` tracing (`detach_writes=True`) so `autograd.grad` computes
        the EXACT local gradient G around the already-improved `Host + Stack[0..k-1]`!
      - Combined homeostasis safety cap across the sum of member writes at every layer, controlled by
        `stack_budget`: `'shared'` (fixed `layer_cap`, default), `'sqrt'` (`min(layer_cap * sqrt(R), stack_cap_max)`),
        or `'independent'` (each member keeps `layer_cap`; combined cap raised to `max(layer_cap, stack_cap_max)`).
    """

    def __init__(self, model, members: list, beta: float, layers=None, layer_cap: float = 1.0,
                 detach_writes: bool = False, use_triton: bool = True,
                 stack_budget: str = "shared", stack_cap_max: float = 2.5):
        if stack_budget not in ("shared", "sqrt", "independent"):
            raise ValueError(f"Unknown stack_budget: {stack_budget!r}")
        self.model = model
        self.beta = float(beta)
        self.layer_cap = float(layer_cap)
        self.stack_budget = str(stack_budget)
        self.stack_cap_max = float(stack_cap_max)
        self.eff_stack_cap = self.layer_cap
        self.detach_writes = bool(detach_writes)
        self.use_triton = bool(use_triton)
        self.armed = False
        self.start = 0
        self.handles = []
        # Optional read-only observer: sink(l_i, B, T, x_flat, union_neu, members, d_tot), called once per hooked
        # layer before the write, with members = [(member index, f_scale * capped d_m, pre-cap ||d_m||)] and d_tot
        # after the stack cap. None (default) costs nothing.
        self.sink = None

        if not members:
            self.L = model.config.num_hidden_layers
            self.layers = list(range(self.L)) if layers is None else list(layers)
            self.packed = []
            return

        col0 = members[0]["colony"]
        self.dev = col0.dev
        self.L = col0.L
        self.H = col0.H
        self.layers = list(range(self.L)) if layers is None else list(layers)

        self.packed = []
        for m_spec in members:
            col = m_spec["colony"]
            wj = int(m_spec["world_j"])
            f_sc = float(m_spec["f_scale"])
            if f_sc == 0.0:
                continue
            mu_x = m_spec["mu_x"].float().to(self.dev).view(self.L, self.H)
            sd_x = m_spec["sd_x"].float().to(self.dev).view(self.L, self.H).clamp_min(1e-6)
            pca_raw = m_spec.get("pca_bases")
            Kg = col.Kg if (pca_raw is not None and col.Kg > 0) else 0
            pca_bases = None
            if Kg > 0:
                pca_bases = []
                for i in range(self.L):
                    mu_i = pca_raw[i]["mu"].float().to(self.dev)
                    B_i = pca_raw[i]["B"].float().to(self.dev)
                    sd_i = pca_raw[i]["sd"].float().to(self.dev).clamp_min(1e-6)
                    B_scaled = (B_i / sd_i.unsqueeze(0)).contiguous()
                    mu_proj = (mu_i @ B_scaled).contiguous()
                    pca_bases.append(dict(mu=mu_i, B=B_i, sd=sd_i, B_scaled=B_scaled, mu_proj=mu_proj))
            s = slice(wj * col.N, (wj + 1) * col.N)
            al = col.alive[s]
            idx = torch.arange(wj * col.N, (wj + 1) * col.N, device=self.dev)[al]
            nd = col.node[idx]
            lay = nd // self.H
            neu = nd % self.H
            We = col._effective_weights(col.spc[idx], col.code[idx])
            f_stat = torch.stack([
                torch.ones(len(idx), device=self.dev),
                col.E[idx] / col.cfg.threshold,
                col.age[idx] / 50.0,
                lay.float() / float(self.L),
            ], dim=1)
            o_stat = torch.einsum("nop,np->no", We[:, :, :4], f_stat)
            wx = We[:, :, 4]
            wz = We[:, :, 5:5 + Kg] if Kg > 0 else None
            pre_g = 1.0 / math.sqrt(max(max(len(idx), 1) / float(self.L), 1.0))

            by_layer = {}
            for l_i in range(self.L):
                ml = (lay == l_i)
                if not bool(ml.any()):
                    by_layer[l_i] = None
                    continue
                alpha = torch.tanh(o_stat[ml, 0])
                p_emit = torch.sigmoid(o_stat[ml, 2])
                neu_l = neu[ml]
                u_neu, inv_neu = torch.unique(neu_l, return_inverse=True)
                u_read_l = o_stat[ml, 4:4 + col.C].contiguous()
                wz_g_l = (wz[ml, 1].contiguous() if wz is not None else None)
                wz_e_l = (wz[ml, 4 + col.C:4 + 2 * col.C].contiguous() if wz is not None else None)
                n_l = len(neu_l)
                by_layer[l_i] = dict(
                    neu=neu_l,
                    u_neu=u_neu,
                    inv_neu=inv_neu,
                    n_u=len(u_neu),
                    mu_l=mu_x[l_i, neu_l].contiguous(),
                    inv_sd_l=(1.0 / sd_x[l_i, neu_l]).contiguous(),
                    alpha=alpha,
                    alpha_pre=(alpha * pre_g).contiguous(),
                    gamma0=(o_stat[ml, 1] + col.cfg.gate_bias).contiguous(),
                    wx_g=wx[ml, 1].contiguous(),
                    wz_g=wz_g_l,
                    wz_g_T=(wz_g_l.T.contiguous() if wz_g_l is not None else None),
                    p_emit=p_emit.contiguous(),
                    p_emit_sum=float(p_emit.sum().item()),
                    u_read=u_read_l,
                    u_read_T=u_read_l.T.contiguous(),
                    e0=o_stat[ml, 4 + col.C:4 + 2 * col.C].contiguous(),
                    wx_e=wx[ml, 4 + col.C:4 + 2 * col.C].contiguous(),
                    wz_e=wz_e_l,
                    wz_e_T=(wz_e_l.reshape(n_l * col.C, Kg).T.contiguous() if wz_e_l is not None else None),
                    relay=torch.tanh(o_stat[ml, 4 + 2 * col.C:4 + 3 * col.C]).contiguous(),
                )
            self.packed.append(dict(
                C=col.C, Kg=Kg, f_scale=f_sc, pre_g=pre_g,
                n_hops=col.cfg.n_hops, step_decay=col.cfg.step_decay,
                top_down=bool(getattr(col.cfg, "top_down", False)),
                cut=(col.cfg.channel_mode == "cut"),
                mu_x=mu_x, sd_x=sd_x, pca_bases=pca_bases, by_layer=by_layer,
                bus_sum=None, bus_cnt=0.0, prev_s_in=[None] * self.L, td_state=None, layer_z=[None] * self.L,
                recorded_td=None, replay_td=None,
            ))

        self.has_recurrence = any((p["step_decay"] > 0.0 and not p["cut"]) for p in self.packed)
        self._recording_td = False

        n_act = max(len(self.packed), 1)
        if self.stack_budget == "sqrt":
            self.eff_stack_cap = min(self.layer_cap * math.sqrt(n_act), max(self.layer_cap, self.stack_cap_max))
        elif self.stack_budget == "independent":
            self.eff_stack_cap = max(self.layer_cap, self.stack_cap_max)
        else:
            self.eff_stack_cap = self.layer_cap

        # Precompute per-layer union of occupied neurons across stacked members (~85-170 vs 4864!)
        self.layer_union = []
        for l_i in range(self.L):
            parts = [p["by_layer"][l_i]["u_neu"] for p in self.packed if p["by_layer"][l_i] is not None]
            if not parts:
                self.layer_union.append(None)
                continue
            union_neu = torch.unique(torch.cat(parts))
            self.layer_union.append(union_neu)
            for p in self.packed:
                spec = p["by_layer"][l_i]
                if spec is not None:
                    spec["union_idx"] = torch.searchsorted(union_neu, spec["u_neu"])

        need_z = any(p["Kg"] > 0 for p in self.packed)
        for i, li in enumerate(self.layers):
            if need_z:
                def z_hook(module, inputs, i=i):
                    if not self.armed:
                        return None
                    h_in = inputs[0].detach().float()
                    for p in self.packed:
                        if p["Kg"] > 0:
                            b = p["pca_bases"][i]
                            p["layer_z"][i] = (h_in @ b["B_scaled"] - b["mu_proj"]).clamp(-3.0, 3.0)
                    return None
                self.handles.append(model.model.layers[li].register_forward_pre_hook(z_hook))

            def hook(module, inputs, i=i):
                if not self.armed or not self.packed:
                    return None
                return self._layer_forward(i, inputs[0])
            self.handles.append(model.model.layers[li].mlp.down_proj.register_forward_pre_hook(hook))

    def _layer_forward(self, l_i, x):
        B, T, _ = x.shape
        BT = B * T
        x_src = x.detach() if self.detach_writes else x
        x_flat = x_src.reshape(BT, -1)
        union_neu = self.layer_union[l_i]
        d_tot = (
            torch.zeros(BT, len(union_neu), device=x.device, dtype=torch.float32)
            if union_neu is not None else None
        )

        sink_members = [] if self.sink is not None else None
        for k_m, p in enumerate(self.packed):
            C = p["C"]
            if l_i == 0:
                p["bus_sum"] = torch.zeros(BT, C, device=x.device, dtype=torch.float32)
                p["bus_cnt"] = 0.0
                if T > 1:
                    p["prev_s_in"] = [None] * self.L
                    p["td_state"] = None
                if self._recording_td and p["step_decay"] > 0.0 and not p["cut"] and p["top_down"]:
                    if T == 1 and p["td_state"] is not None and p["td_state"].shape[0] == B:
                        p["recorded_td"].append(p["td_state"].detach().clone())
                    else:
                        p["recorded_td"].append(torch.zeros(B, T, C, device=x.device, dtype=torch.float32))
            spec = p["by_layer"][l_i]
            if spec is not None:
                z_l = p["layer_z"][l_i].reshape(BT, p["Kg"]) if p["Kg"] > 0 else None

                if p["cut"]:
                    s_in = torch.zeros(BT, C, device=x.device, dtype=torch.float32)
                else:
                    inv_den = 1.0 / math.sqrt(p["bus_cnt"] + 1.0)
                    s_in = p["bus_sum"] * inv_den
                if p["step_decay"] > 0.0 and not p["cut"]:
                    if p["top_down"]:
                        if T > 1 and p["replay_td"] is not None:
                            s_in = s_in + p["replay_td"].reshape(BT, C)
                        elif T == 1 and p["td_state"] is not None and p["td_state"].shape[0] == B:
                            s_in = s_in + p["td_state"].reshape(BT, C)
                    else:
                        if T > 1 and p["replay_td"] is not None:
                            s_in = p["step_decay"] * p["replay_td"][l_i].reshape(BT, C) + s_in
                        elif T == 1 and p["prev_s_in"][l_i] is not None and p["prev_s_in"][l_i].shape[0] == B:
                            s_in = p["step_decay"] * p["prev_s_in"][l_i].reshape(BT, C) + s_in
                        if self._recording_td:
                            if T == 1 and p["prev_s_in"][l_i] is not None and p["prev_s_in"][l_i].shape[0] == B:
                                p["recorded_td"][l_i].append(p["prev_s_in"][l_i].detach().clone())
                            else:
                                p["recorded_td"][l_i].append(torch.zeros(B, T, C, device=x.device, dtype=torch.float32))
                        p["prev_s_in"][l_i] = s_in.view(B, T, C)[:, -1:, :].detach()

                if self.use_triton and can_use_triton_layer_step(x_flat, C, p["Kg"]):
                    d_m = colony_layer_step_triton(
                        x_flat, z_l, s_in, p["bus_sum"], spec, C, p["Kg"], p["cut"], p["n_hops"],
                    )
                    if not p["cut"]:
                        p["bus_cnt"] += spec["p_emit_sum"]
                else:
                    x_l = ((x_flat[:, spec["neu"]].float() - spec["mu_l"]) * spec["inv_sd_l"]).clamp(-3.0, 3.0)
                    gamma_t = spec["gamma0"] + spec["wx_g"] * x_l + torch.mm(s_in, spec["u_read_T"])
                    if z_l is not None and spec["wz_g_T"] is not None:
                        gamma_t = gamma_t + torch.mm(z_l, spec["wz_g_T"])
                    a_pre = spec["alpha_pre"] * torch.sigmoid(gamma_t)

                    if not p["cut"]:
                        e_base = spec["e0"].unsqueeze(0) + x_l.unsqueeze(2) * spec["wx_e"].unsqueeze(0)
                        if z_l is not None and spec["wz_e_T"] is not None:
                            e_base = e_base + torch.mm(z_l, spec["wz_e_T"]).view(BT, -1, C)
                        if p["n_hops"] >= 2:
                            s_u = s_in.unsqueeze(1)
                            e_vec = torch.tanh(e_base + spec["relay"].unsqueeze(0) * (x_l.unsqueeze(2) * s_u + s_u))
                        else:
                            e_vec = torch.tanh(e_base)
                        p["bus_sum"] = p["bus_sum"] + torch.matmul(e_vec.transpose(1, 2), spec["p_emit"])
                        p["bus_cnt"] += spec["p_emit_sum"]

                    d_m = torch.zeros(BT, spec["n_u"], device=x.device, dtype=torch.float32)
                    d_m.index_add_(1, spec["inv_neu"], a_pre)
                nrm_m = d_m.norm(dim=1, keepdim=True)
                d_m = d_m * torch.where(nrm_m > self.layer_cap, self.layer_cap / nrm_m.clamp_min(1e-12), torch.ones_like(nrm_m))
                d_tot.index_add_(1, spec["union_idx"], p["f_scale"] * d_m)
                if sink_members is not None:
                    c_m = torch.zeros_like(d_tot)
                    c_m.index_add_(1, spec["union_idx"], p["f_scale"] * d_m)
                    sink_members.append((k_m, c_m, nrm_m[:, 0]))

            if l_i == self.L - 1 and p["top_down"] and p["step_decay"] > 0.0 and not p["cut"]:
                inv_end = 1.0 / math.sqrt(p["bus_cnt"] + 1.0)
                s_end_last = (p["bus_sum"].view(B, T, C)[:, -1:, :] * inv_end).detach()
                if T == 1 and p["td_state"] is not None and p["td_state"].shape[0] == B:
                    p["td_state"] = p["step_decay"] * (p["td_state"] + s_end_last)
                else:
                    p["td_state"] = p["step_decay"] * s_end_last

        if union_neu is None:
            return None

        # Combined post-H1 homeostasis cap across the sparse union (~85-170 floats vs 4864!)
        nrm_t = d_tot.norm(dim=1, keepdim=True)
        d_tot = d_tot * torch.where(
            nrm_t > self.eff_stack_cap,
            self.eff_stack_cap / nrm_t.clamp_min(1e-12),
            torch.ones_like(nrm_t),
        )
        if sink_members is not None:
            self.sink(l_i, B, T, x_flat, union_neu, sink_members, d_tot)

        use_inplace = (not torch.is_grad_enabled())
        if T == 1 or (isinstance(self.start, int) and self.start == 0):
            h_nrm = x_flat.norm(dim=1, keepdim=True).float()
            delta_u = ((self.beta * h_nrm) * d_tot).view(B, T, -1)
            if self.detach_writes:
                delta_u = delta_u.detach()
            if use_inplace:
                x.index_add_(2, union_neu, delta_u.to(x.dtype))
                return None
            y = x.clone()
            y.index_add_(2, union_neu, delta_u.to(x.dtype))
            return (y,)
        if isinstance(self.start, int):
            if self.start < T:
                d_tot3 = d_tot.view(B, T, -1)[:, self.start:]
                h_nrm = x_src[:, self.start:].norm(dim=2, keepdim=True).float()
                delta_u = (self.beta * h_nrm) * d_tot3
                if self.detach_writes:
                    delta_u = delta_u.detach()
                if use_inplace:
                    x[:, self.start:].index_add_(2, union_neu, delta_u.to(x.dtype))
                    return None
                y = x.clone()
                y[:, self.start:].index_add_(2, union_neu, delta_u.to(x.dtype))
                return (y,)
            return None
        pos_t = torch.arange(T, device=x.device)[None, :]
        mask = (pos_t >= self.start.to(x.device)[:, None]).unsqueeze(2).float()
        h_nrm = x_src.norm(dim=2, keepdim=True).float()
        delta_u = (self.beta * h_nrm) * d_tot.view(B, T, -1) * mask
        if self.detach_writes:
            delta_u = delta_u.detach()
        if use_inplace:
            x.index_add_(2, union_neu, delta_u.to(x.dtype))
            return None
        y = x.clone()
        y.index_add_(2, union_neu, delta_u.to(x.dtype))
        return (y,)

    def arm(self, start=0, record_td: bool = False, replay_td=None):
        self.start = start if isinstance(start, torch.Tensor) else int(start)
        self.armed = True
        self._recording_td = bool(record_td)
        for idx_p, p in enumerate(self.packed):
            p["prev_s_in"] = [None] * self.L
            p["td_state"] = None
            p["replay_td"] = (replay_td[idx_p] if replay_td is not None else None)
            if self._recording_td:
                p["recorded_td"] = ([] if p["top_down"] else [[] for _ in range(self.L)])
            else:
                p["recorded_td"] = None

    def get_recorded_td(self):
        """Return exact recorded per-token recurrence states for replay during parallel T>1 tracing."""
        out = []
        for p in self.packed:
            if p["recorded_td"] is None or p["step_decay"] <= 0.0 or p["cut"]:
                out.append(None)
            elif p["top_down"]:
                out.append(torch.cat(p["recorded_td"], dim=1) if p["recorded_td"] else None)
            else:
                out.append([torch.cat(chunks, dim=1) if chunks else None for chunks in p["recorded_td"]])
        return out

    def disarm(self):
        self.armed = False
        self._recording_td = False
        for p in self.packed:
            p["replay_td"] = None

    def close(self):
        self.armed = False
        for h_ in self.handles:
            h_.remove()
        self.handles = []
