import torch

from fastflow_wam.data.synthetic import make_dataset
from fastflow_wam.models.ddpm_head import DDPMHead


def _batch(n=32, seed=0):
    d = make_dataset(n, seed=seed)
    return (torch.tensor(d["obs"]), torch.tensor(d["action"]),
            torch.tensor(d["mask"]), torch.tensor(d["emb_id"]))


def test_alpha_bar_is_decreasing_in_unit_interval():
    ab = DDPMHead(obs_dim=4, H=4, D=7).abar
    assert torch.all(ab[1:] < ab[:-1]) and ab.min() > 0 and ab.max() < 1


def test_masked_dims_do_not_affect_loss():
    obs, act, mask, emb = _batch()
    head = DDPMHead(obs_dim=4, H=4, D=7)
    torch.manual_seed(1)
    a = head.loss(obs, act, mask, emb).item()
    garbage = act.clone()
    garbage[:, :, 6][~mask[:, 6]] = 123.0
    torch.manual_seed(1)
    assert head.loss(obs, garbage, mask, emb).item() == a


def test_same_seed_same_loss():
    obs, act, mask, emb = _batch(64)
    head = DDPMHead(obs_dim=4, H=4, D=7)
    vals = []
    for _ in range(2):
        torch.manual_seed(123)
        vals.append(head.loss(obs, act, mask, emb).item())
    assert vals[0] == vals[1]


def test_ddim_eta0_with_oracle_noise_recovers_x0():
    # With the true eps for every step, the deterministic DDIM update returns x0 exactly.
    torch.manual_seed(0)
    head = DDPMHead(obs_dim=4, H=4, D=7)
    B = 8
    obs, mask, emb = torch.randn(B, 4), torch.ones(B, 7, dtype=torch.bool), torch.zeros(B, dtype=torch.long)
    m = mask[:, None, :].float()
    x0 = torch.randn(B, 4, 7) * m
    torch.manual_seed(5)
    xT = torch.randn(B, 4, 7) * m  # the first draw sample() makes
    aT = head.abar[-1]
    eps = (xT - aT.sqrt() * x0) / (1 - aT).sqrt() * m
    head.net.forward = lambda x, t, o, e, mk: eps
    torch.manual_seed(5)
    out = head.sample(obs, mask, emb, steps=10, eta=0.0)
    assert torch.allclose(out, x0, atol=1e-4)


def test_sample_zero_on_masked_dims_and_shape():
    obs, _, mask, emb = _batch(8)
    head = DDPMHead(obs_dim=4, H=4, D=7)
    torch.manual_seed(0)
    out = head.sample(obs, mask, emb, steps=5)
    assert out.shape == (8, 4, 7)
    m = mask[:, None, :].expand_as(out)
    assert torch.all(out[~m] == 0)


def test_tiny_training_reduces_held_out_loss():
    tr, ev = make_dataset(512, seed=0), make_dataset(256, seed=2)
    obs, act, mask, emb = [torch.tensor(tr[k]) for k in ("obs", "action", "mask", "emb_id")]
    eo, ea, em, ee = [torch.tensor(ev[k]) for k in ("obs", "action", "mask", "emb_id")]
    head = DDPMHead(obs_dim=4, H=4, D=7)

    def held_out():
        torch.manual_seed(7)
        with torch.no_grad():
            return head.loss(eo, ea, em, ee).item()

    before = held_out()
    opt = torch.optim.Adam(head.parameters(), lr=2e-3)
    for _ in range(300):
        idx = torch.randint(0, 512, (128,))
        loss = head.loss(obs[idx], act[idx], mask[idx], emb[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    after = held_out()
    assert after < 0.85 * before, (before, after)
