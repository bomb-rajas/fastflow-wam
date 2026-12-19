import torch

from fastflow_wam.primitives.attention import MHA, apply_rope, rope_cos_sin


def test_rope_dot_product_depends_only_on_relative_position():
    torch.manual_seed(0)
    q, k = torch.randn(8), torch.randn(8)

    def rot(v, pos):
        cos, sin = rope_cos_sin(torch.tensor([pos]), 8)
        return apply_rope(v[None, None, None, :], cos, sin)[0, 0, 0]

    a = rot(q, 5) @ rot(k, 2)  # offset 3
    b = rot(q, 10) @ rot(k, 7)  # offset 3, shifted absolute positions
    assert torch.allclose(a, b, atol=1e-5)
    assert not torch.allclose(rot(q, 5) @ rot(k, 4), a, atol=1e-3)


def test_kv_decode_matches_full_causal_forward():
    torch.manual_seed(0)
    m = MHA(dim=16, heads=4)
    x = torch.randn(2, 6, 16)
    full, _ = m(x)
    kv, steps = None, []
    for t in range(6):
        y, kv = m(x[:, t : t + 1], kv)
        steps.append(y)
    assert torch.allclose(torch.cat(steps, 1), full, atol=1e-5)


def test_chunked_prefill_then_decode_matches_full_forward():
    # Catches a causal mask that ignores the cache offset (query i must see keys j <= past + i).
    torch.manual_seed(1)
    m = MHA(dim=16, heads=4)
    x = torch.randn(2, 6, 16)
    full, _ = m(x)
    pre, kv = m(x[:, :3])
    rest, kv = m(x[:, 3:5], kv)
    last, kv = m(x[:, 5:], kv)
    assert torch.allclose(torch.cat([pre, rest, last], 1), full, atol=1e-5)
    assert kv[0].shape == (2, 4, 6, 4)
