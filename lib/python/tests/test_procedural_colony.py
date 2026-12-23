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
