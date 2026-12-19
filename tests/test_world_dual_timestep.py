import torch

from fastflow_wam.world.dual_timestep import JointWAMNet, dual_timestep_loss, sample_t

H, D, Z = 4, 7, 4


def _batch(n=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    obs = torch.randn(n, 4, generator=g)
    emb = torch.zeros(n, dtype=torch.long)  # embodiment 0: first 6 dims active
    mask = torch.arange(D)[None, :].expand(n, D) < 6
    act = torch.randn(n, H, D, generator=g) * mask[:, None, :]
    z1 = torch.randn(n, Z, generator=g)
    return obs, act, z1, mask, emb


def test_sample_t_range_and_endpoint_mass():
    torch.manual_seed(0)
    t = sample_t(20000, p_end=0.3)
    assert t.min() >= 0 and t.max() <= 1
    frac_end = ((t == 0) | (t == 1)).float().mean().item()
    assert abs(frac_end - 0.3) < 0.02


def test_action_and_latent_noise_levels_are_independent():
    torch.manual_seed(0)
    ta, tv = sample_t(20000), sample_t(20000)
    assert abs(torch.corrcoef(torch.stack([ta, tv]))[0, 1].item()) < 0.03


def test_inactive_action_dims_are_exactly_zero():
    torch.manual_seed(0)
    net = JointWAMNet(obs_dim=4, Z=Z, H=H, D=D)
    obs, act, z1, mask, emb = _batch()
    va, vz = net(act, torch.rand(32), z1, torch.rand(32), obs, emb, mask)
    assert va.shape == (32, H, D) and vz.shape == (32, Z)
    assert torch.all(va[..., 6] == 0)


def test_action_free_samples_contribute_no_action_loss_and_ignore_labels():
    obs, act, z1, mask, emb = _batch()
    net = JointWAMNet(obs_dim=4, Z=Z, H=H, D=D)
    free = torch.zeros(32, dtype=torch.bool)
    torch.manual_seed(3)
    total_a, la_a, lz_a = dual_timestep_loss(net, obs, act, z1, mask, emb, free)
    torch.manual_seed(3)
    total_b, la_b, lz_b = dual_timestep_loss(net, obs, act * 0 + 99.0, z1, mask, emb, free)
    assert la_a.item() == 0.0
    assert torch.allclose(total_a, lz_a) and torch.allclose(total_a, total_b)


def test_dual_timestep_loss_backprops_to_all_heads():
    obs, act, z1, mask, emb = _batch()
    net = JointWAMNet(obs_dim=4, Z=Z, H=H, D=D)
    total, la, lz = dual_timestep_loss(net, obs, act, z1, mask, emb, torch.ones(32, dtype=torch.bool))
    total.backward()
    assert net.a_out.weight.grad.abs().sum() > 0 and net.z_out.weight.grad.abs().sum() > 0


class _RecordTimes(torch.nn.Module):
    """Stands in for JointWAMNet: records the flow times it was called with and returns zero velocities."""

    def __init__(self):
        super().__init__()
        self.t = None

    def forward(self, a_t, t_a, z_t, t_v, obs, emb, mask):
        self.t = (t_a.clone(), t_v.clone())
        return torch.zeros_like(a_t), torch.zeros_like(z_t)


def test_tied_t_makes_action_and_video_times_equal():
    B, H, D, Z = 64, 4, 7, 4
    torch.manual_seed(0)
    obs, act, z1 = torch.randn(B, 3), torch.randn(B, H, D), torch.randn(B, Z)
    mask, emb, valid = torch.ones(B, D, dtype=torch.bool), torch.zeros(B, dtype=torch.long), torch.ones(B, dtype=torch.bool)
    net = _RecordTimes()
    dual_timestep_loss(net, obs, act, z1, mask, emb, valid, tied_t=True)
    assert torch.equal(net.t[0], net.t[1])
    dual_timestep_loss(net, obs, act, z1, mask, emb, valid)  # default: independent draws
    assert not torch.equal(net.t[0], net.t[1])


def test_tied_t_keeps_latent_time_for_action_free_samples():
    B, H, D, Z = 64, 4, 7, 4
    torch.manual_seed(0)
    obs, act, z1 = torch.randn(B, 3), torch.randn(B, H, D), torch.randn(B, Z)
    mask, emb, valid = torch.ones(B, D, dtype=torch.bool), torch.zeros(B, dtype=torch.long), torch.zeros(B, dtype=torch.bool)
    net = _RecordTimes()
    dual_timestep_loss(net, obs, act, z1, mask, emb, valid, tied_t=True)
    assert torch.all(net.t[0] == 0)  # no action loss, so the action stream is held at t_a = 0
    assert not torch.all(net.t[1] == 0)  # latent stream keeps the shared draw
