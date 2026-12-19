import torch

from fastflow_wam.data.synthetic import make_dataset
from fastflow_wam.models.ar_head import ARTokenHead


def _batch(n=32, seed=0):
    d = make_dataset(n, seed=seed)
    return (torch.tensor(d["obs"]), torch.tensor(d["action"]),
            torch.tensor(d["mask"]), torch.tensor(d["emb_id"]))


def test_tokenize_roundtrip_error_within_half_bin_on_active_dims():
    head = ARTokenHead(obs_dim=4, H=4, D=7)
    torch.manual_seed(0)
    a = (torch.rand(64, 4, 7) * 2 - 1) * 1.4
    mask = torch.ones(64, 7, dtype=torch.bool)
    back = head.detokenize(head.tokenize(a, mask), mask)
    half_bin = (head.hi - head.lo) / head.n_bins / 2
    assert (back - a).abs().max() <= half_bin + 1e-6


def test_causal_logits_do_not_see_future_tokens():
    obs, act, mask, emb = _batch(4)
    head = ARTokenHead(obs_dim=4, H=4, D=7)
    ids = head.tokenize(act, mask)
    x = head.prefix_inputs(obs, emb, ids)
    base, _ = head._run(x, None)
    x2 = x.clone()
    x2[:, 10:] = torch.randn_like(x2[:, 10:])
    alt, _ = head._run(x2, None)
    assert torch.allclose(base[:, :10], alt[:, :10], atol=1e-6)
    assert not torch.allclose(base[:, 10:], alt[:, 10:], atol=1e-4)


def test_kv_cached_stepwise_logits_match_full_forward():
    obs, act, mask, emb = _batch(4)
    head = ARTokenHead(obs_dim=4, H=4, D=7)
    x = head.prefix_inputs(obs, emb, head.tokenize(act, mask))
    full, _ = head._run(x, None)
    caches, steps = None, []
    for j in range(x.shape[1]):
        lo, caches = head._run(x[:, j : j + 1], caches)
        steps.append(lo)
    assert torch.allclose(torch.cat(steps, 1), full, atol=1e-5)


def test_masked_dims_do_not_affect_loss():
    obs, act, mask, emb = _batch()
    head = ARTokenHead(obs_dim=4, H=4, D=7)
    torch.manual_seed(1)
    a = head.loss(obs, act, mask, emb).item()
    garbage = act.clone()
    garbage[:, :, 6][~mask[:, 6]] = 123.0
    torch.manual_seed(1)
    assert head.loss(obs, garbage, mask, emb).item() == a


def test_sample_shape_and_zero_on_masked_dims():
    obs, _, mask, emb = _batch(8)
    head = ARTokenHead(obs_dim=4, H=4, D=7)
    torch.manual_seed(0)
    out = head.sample(obs, mask, emb)
    assert out.shape == (8, 4, 7)
    m = mask[:, None, :].expand_as(out)
    assert torch.all(out[~m] == 0)


def test_tiny_training_reduces_held_out_loss():
    tr, ev = make_dataset(512, seed=0), make_dataset(256, seed=2)
    obs, act, mask, emb = [torch.tensor(tr[k]) for k in ("obs", "action", "mask", "emb_id")]
    eo, ea, em, ee = [torch.tensor(ev[k]) for k in ("obs", "action", "mask", "emb_id")]
    head = ARTokenHead(obs_dim=4, H=4, D=7)

    def held_out():
        torch.manual_seed(7)
        with torch.no_grad():
            return head.loss(eo, ea, em, ee).item()

    before = held_out()
    opt = torch.optim.Adam(head.parameters(), lr=2e-3)
    for _ in range(100):  # ~80 ms/step on this CPU, kept short for the 10 s test budget
        idx = torch.randint(0, 512, (64,))
        loss = head.loss(obs[idx], act[idx], mask[idx], emb[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    after = held_out()
    assert after < 0.9 * before, (before, after)
