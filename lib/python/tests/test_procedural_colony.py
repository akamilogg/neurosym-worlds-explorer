"""Procedural colony on a tiny random host, on the CPU."""
import torch
import transformers


from colony_world.v3.procedural_colony import ColonyHost, ProceduralColony


def tiny():
    torch.manual_seed(0)
    c = transformers.Qwen2Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4,
                                 num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=False, attn_implementation="sdpa")
    m = transformers.Qwen2ForCausalLM(c).eval().requires_grad_(False)
    return m, ColonyHost(m, concept_layer=5)


def colony(n=60, **k):
    return ProceduralColony(n, L=6, D=64, H=128, last_layer=4, device="cpu", **{"beta": .5, "seed": 1, **k})


ROWS = [[5, 9, 11, 30, 2, 7, 8, 21, 44, 3], [6, 1, 12, 13, 40, 41, 42]]


def test_host_alone_matches_transformers():
    m, h = tiny()
    x = h.concepts(ROWS[:1], [4])
    ref = m.model(input_ids=torch.tensor(ROWS[:1]), output_hidden_states=True).hidden_states[5]
    assert torch.allclose(x, ref, atol=1e-5)


def test_colony_acts_and_prompt_is_untouched():
    m, h = tiny()
    a = h.concepts(ROWS, [4, 3])
    h.colony = colony()
    b = h.concepts(ROWS, [4, 3])
    assert torch.allclose(a[0, :3], b[0, :3], atol=1e-6)
    assert (a[0, 3:] - b[0, 3:]).abs().max() > 1e-3


def test_padding_does_not_matter():
    m, h = tiny()
    h.colony = colony()
    both, one = h.concepts(ROWS, [4, 3]), h.concepts(ROWS[1:], [3])
    assert torch.allclose(both[1, :7], one[0], atol=1e-5)


def test_token_by_token_equals_whole_sequence():
    m, h = tiny()
    h.colony = colony()
    p = [ROWS[0][:4], ROWS[1][:3]]
    y = h.generate(p, 8, eos=96)
    for i, q in enumerate(p):
        z = [t for t in y[i].tolist()]
        full = q + z
        lg = m.lm_head(m.model.norm(h.concepts([full], [len(q)], upto=6)))[0]
        assert lg[len(q) - 1:len(full) - 1].argmax(-1).tolist() == z


def test_no_leak_from_the_future():
    m, h = tiny()
    h.colony = colony()
    a = h.concepts([ROWS[0]], [4])
    b = h.concepts([ROWS[0][:7] + [50, 51, 52]], [4])
    assert torch.allclose(a[0, :7], b[0, :7], atol=1e-5)


def test_code_gradient_matches_finite_differences():
    m, h = tiny()
    c = h.colony = colony(n=24)
    d = torch.randn(64)
    f = lambda: (h.concepts(ROWS[:1], [4])[0, 6] @ d)
    c.basis.W0_ssm.zero_(), c.basis.U_ssm.zero_()              # the time filter's own gradient is ignored by design
    # writes also change what later individuals read; reading is detached, so compare with a single writing layer
    c.layer_w[:] = 3
    c.layer_r.clamp_(max=3)
    c.refresh()
    c.code = c.code.clone().requires_grad_(True)
    g = torch.autograd.grad(f(), c.code)[0]
    v = torch.randn_like(g)
    base = c.code.detach()
    with torch.no_grad():
        c.code = base + 1e-3 * v
        c._cache.clear()
        up = f()
        c.code = base - 1e-3 * v
        c._cache.clear()
        dn = f()
    assert torch.allclose((up - dn) / 2e-3, (g * v).sum(), rtol=.03, atol=1e-3)


def test_reproduction_keeps_bridges_causal():
    c = colony(n=200)
    g = torch.Generator().manual_seed(0)
    for _ in range(5):
        c.code = (c.code + .1).clamp(-1, 1)
        r = c.reproduce(torch.randn(c.n), g)
    assert (c.layer_w >= c.layer_r).all() and c.layer_w.max() <= c.last and r["replaced"] == 50
    k = ProceduralColony.recombine([(c, torch.randn(c.n)), (colony(n=200, seed=3), torch.randn(200))], seed=9)
    assert k.n == 200 and (k.layer_w >= k.layer_r).all()


def test_neuron_off_vector_gating_parity_and_gradient():
    m, h = tiny()
    c = h.colony = colony(n=36, neuron_off=True)
    # Token-by-token must match whole-sequence exactly!
    p = [ROWS[0][:4], ROWS[1][:3]]
    y = h.generate(p, 8, eos=96)
    for i, q in enumerate(p):
        z = [t for t in y[i].tolist()]
        full = q + z
        lg = m.lm_head(m.model.norm(h.concepts([full], [len(q)], upto=6)))[0]
        assert lg[len(q) - 1:len(full) - 1].argmax(-1).tolist() == z
    # Finite-difference gradient check with per-neuron off gating active
    d = torch.randn(64)
    c.basis.W0_ssm.zero_(), c.basis.U_ssm.zero_()
    c.layer_w[:] = 3
    c.layer_r.clamp_(max=3)
    c.refresh()
    c.code = c.code.clone().requires_grad_(True)
    f = lambda: (h.concepts(ROWS[:1], [4])[0, 6] @ d)
    g = torch.autograd.grad(f(), c.code)[0]
    v = torch.randn_like(g)
    base = c.code.detach()
    with torch.no_grad():
        c.code = base + 1e-3 * v
        c._cache.clear()
        up = f()
        c.code = base - 1e-3 * v
        c._cache.clear()
        dn = f()
    assert torch.allclose((up - dn) / 2e-3, (g * v).sum(), rtol=.03, atol=1e-3)
    # Round-trip state_dict preserves neuron_off=True
    c2 = ProceduralColony.from_state(c.state_dict(), device="cpu")
    assert c2.neuron_off is True


def test_blacklist_activation_parity_and_gradient():
    """Blacklist mode (`u * a` starting near OFF) has exact token-by-token parity,
    stratified 100% patch coverage, exact finite-difference gradients, and state_dict roundtrip."""
    m, h = tiny()
    # 6 layers x 4 MLP patches = 24 patches; n=64 guarantees >=2 agents per patch!
    c = ProceduralColony(64, seed=11, L=6, D=64, H=128, last_layer=5, beta=0.0, neuron_off=True, blacklist=True, device="cpu")
    assert c.zones() == 24, f"Expected 100% stratified coverage (24 patches), got {c.zones()}"
    with torch.no_grad():
        c.birth.mul_(0.5)
        c.code.copy_(c.birth)
    c.refresh()
    h.colony = c
    p = [ROWS[0][:4], ROWS[1][:3]]
    y = h.generate(p, 8, eos=96)
    for i, q in enumerate(p):
        z = [t for t in y[i].tolist()]
        full = q + z
        lg = m.lm_head(m.model.norm(h.concepts([full], [len(q)], upto=6)))[0]
        assert lg[len(q) - 1:len(full) - 1].argmax(-1).tolist() == z
    # Empty layer edge case: move all writers out of layer 2 -> layer 2 must zero out on `on=1` and still match!
    with torch.no_grad():
        m2 = (c.layer_w == 2)
        c.layer_w[m2] = 3
        c.refresh()
    y2 = h.generate(p, 6, eos=96)
    for i, q in enumerate(p):
        z = [t for t in y2[i].tolist()]
        full = q + z
        lg = m.lm_head(m.model.norm(h.concepts([full], [len(q)], upto=6)))[0]
        assert lg[len(q) - 1:len(full) - 1].argmax(-1).tolist() == z
    # Finite-difference gradient check in blacklist mode
    d = torch.randn(64)
    c.basis.W0_ssm.zero_(), c.basis.U_ssm.zero_()
    c.layer_w[:] = 3
    c.layer_r.clamp_(max=3)
    c.refresh()
    c.code = c.code.clone().requires_grad_(True)
    f = lambda: (h.concepts(ROWS[:1], [4])[0, 6] @ d)
    g = torch.autograd.grad(f(), c.code)[0]
    v = torch.randn_like(g)
    base = c.code.detach()
    with torch.no_grad():
        c.code = base + 1e-3 * v
        c._cache.clear()
        up = f()
        c.code = base - 1e-3 * v
        c._cache.clear()
        dn = f()
    assert torch.allclose((up - dn) / 2e-3, (g * v).sum(), rtol=.03, atol=1e-3)
    c2 = ProceduralColony.from_state(c.state_dict(), device="cpu")
    assert c2.blacklist is True and c2.neuron_off is True


def test_transplant_preserves_genome_bridges_and_density():
    """Transplanting from small host (L=6, D=64, H=128) to larger host (L=8, D=128, H=256)
    preserves species/birth/code, basis_seed, beta, neuron_off, and causal bridge topology."""
    src = ProceduralColony(64, seed=5, L=6, D=64, H=128, last_layer=5, beta=0.06, basis_seed=42, neuron_off=True, device="cpu")
    with torch.no_grad():
        src.birth.uniform_(-0.9, 0.9)
        src.code.copy_(src.birth)
    src.refresh()
    dst = ProceduralColony.transplant(src, L=8, D=128, H=256, n_agents=128, seed=11, mut_std=0.0, device="cpu")
    assert dst.n == 128 and dst.L == 8 and dst.D == 128 and dst.H == 256
    assert dst.basis.seed == src.basis.seed and dst.beta == src.beta and dst.neuron_off is True
    assert (dst.layer_w >= dst.layer_r).all() and dst.layer_w.max() <= 7
    # Exact multiset preservation of species (every source individual appears exactly 2x!)
    src_sp = sorted(src.species.tolist() * 2)
    dst_sp = sorted(dst.species.tolist())
    assert src_sp == dst_sp, "Transplant altered evolved species!"
    # Exact preservation of code norm distribution (zero distortion when mut_std=0)
    assert abs(src.birth.float().norm(dim=-1).mean().item() - dst.birth.float().norm(dim=-1).mean().item()) < 1e-5
    # Bridge ratio preserved cleanly
    src_br = float((src.layer_w > src.layer_r).float().mean().item())
    dst_br = float((dst.layer_w > dst.layer_r).float().mean().item())
    assert abs(src_br - dst_br) < 0.05, f"Bridge ratio drifted: {src_br} vs {dst_br}"


def test_sensory_off_permutation_invariance_parity_and_gradient():
    """Sensory gating (`sensory_off=True`) with online plasticity `state['life']` and `state['u_ema']`:
    1. Exact token-by-token vs whole-sequence parity (including `life` and `u_ema` recurrence);
    2. Exact within-patch neuron-permutation equivariance (zero dependence on raw neuron index 0..31);
    3. Exact finite-difference gradient check on `code` (including `p_code`, `ctx_sig`, and `eta * h_life`);
    4. Exact `state_dict` and `transplant` preservation of `sensory_off=True`."""
    m, h = tiny()
    c = h.colony = colony(n=48, sensory_off=True, beta=0.35, seed=7)
    assert c.sensory_off is True and c.neuron_off is True
    # 1. Token-by-token vs whole-sequence parity
    p = [ROWS[0][:4], ROWS[1][:3]]
    y = h.generate(p, 8, eos=96)
    for i, q in enumerate(p):
        z = [t for t in y[i].tolist()]
        full = q + z
        lg = m.lm_head(m.model.norm(h.concepts([full], [len(q)], upto=6)))[0]
        assert lg[len(q) - 1:len(full) - 1].argmax(-1).tolist() == z
    # 2. Within-patch neuron permutation equivariance of `_write_sensory`
    B, T_, H = 2, 5, c.H
    g_rng = torch.Generator().manual_seed(123)
    ua = torch.randn(B, T_, H, generator=g_rng)
    un_a = torch.randn(B, T_, H, generator=g_rng)
    ue_a = torch.rand(B, T_, H, generator=g_rng)
    ids = c.writers[2]
    assert len(ids) > 0
    v = torch.zeros(B, T_, len(ids), 32)
    p_eff = torch.randn(B, T_, len(ids), 6, generator=g_rng)
    onm = torch.ones(B, T_)
    _, g1 = c._write_sensory(ua, v, p_eff, ids, onm, un_a, ue_a, frac_l=0.4)
    # Apply an independent random permutation inside EVERY 32-neuron patch!
    perm = torch.cat([p_idx * 32 + torch.randperm(32, generator=g_rng) for p_idx in range(c.nmp)])
    _, g2 = c._write_sensory(ua[..., perm], v, p_eff, ids, onm, un_a[..., perm], ue_a[..., perm], frac_l=0.4)
    assert torch.allclose(g1[..., perm], g2, atol=1e-6), f"Sensory gate is not permutation-equivariant! max diff={(g1[..., perm] - g2).abs().max()}"
    # 3. Finite-difference gradient check on `code` (exercises `p_code`, `ctx_sig`, `eta * h_life`, and `du`)
    d = torch.randn(64, generator=g_rng)
    c.basis.W0_ssm.zero_(), c.basis.U_ssm.zero_()
    c.layer_w[:] = 3
    c.layer_r.clamp_(max=3)
    c.refresh()
    c.code = c.code.clone().requires_grad_(True)
    f = lambda: (h.concepts(ROWS[:1], [4])[0, 8] @ d)
    g = torch.autograd.grad(f(), c.code)[0]
    assert g.abs().max() > 1e-5, "Zero gradient on sensory_off code!"
    v_dir = torch.randn_like(g)
    base = c.code.detach()
    with torch.no_grad():
        c.code = base + 1e-3 * v_dir
        c._cache.clear()
        up = f()
        c.code = base - 1e-3 * v_dir
        c._cache.clear()
        dn = f()
    assert torch.allclose((up - dn) / 2e-3, (g * v_dir).sum(), rtol=.03, atol=1e-3)
    # 4. State-dict & transplant round-trip
    c2 = ProceduralColony.from_state(c.state_dict(), device="cpu")
    assert c2.sensory_off is True and c2.neuron_off is True
    c_tr = ProceduralColony.transplant(c, L=8, D=128, H=256, n_agents=96, seed=9, device="cpu")
    assert c_tr.sensory_off is True and c_tr.neuron_off is True and c_tr.n == 96


if __name__ == "__main__":
    import traceback
    bad = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try:
                f()
                print("ok  ", k)
            except Exception:
                bad += 1
                print("FAIL", k)
                traceback.print_exc()
    raise SystemExit(bad)
