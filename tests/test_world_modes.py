import torch

from fastflow_wam.world import modes
from fastflow_wam.world.dual_timestep import JointWAMNet

H, D, Z = 4, 7, 4


class _StraightField(torch.nn.Module):
    """Exact OT field towards fixed targets: v = (c - x) / (1 - t). Euler integrates it exactly."""

    def __init__(self, c_a, c_z):
        super().__init__()
        self.c_a, self.c_z, self.H, self.D, self.Z = c_a, c_z, H, D, Z

    def forward(self, a_t, t_a, z_t, t_v, obs, emb, mask):
        va = (self.c_a - a_t) / (1 - t_a).clamp_min(1e-6)[:, None, None]
        vz = (self.c_z - z_t) / (1 - t_v).clamp_min(1e-6)[:, None]
        return va, vz


def _inputs(n=5):
    obs = torch.linspace(-1, 1, n * 4).reshape(n, 4)
    emb = torch.tensor([0, 1, 0, 1, 0][:n])
    mask = torch.arange(D)[None, :] < torch.where(emb == 0, 6, 7)[:, None]
    return obs, mask, emb


def test_euler_is_exact_on_straight_line_field():
    net = _StraightField(torch.full((2, H, D), 0.5), torch.full((2, Z), -1.0))
    obs, mask, emb = torch.zeros(2, 4), torch.ones(2, D, dtype=torch.bool), torch.zeros(2, dtype=torch.long)
    a, z = modes.euler(net, obs, mask, emb, 8, torch.zeros(2, H, D), torch.zeros(2, Z), ta=0.0, tv=0.0, move="az")
    assert torch.allclose(a, net.c_a, atol=1e-5) and torch.allclose(z, net.c_z, atol=1e-5)


def test_mode_outputs_have_shapes_and_zero_inactive_dims():
    torch.manual_seed(0)
    net = JointWAMNet(obs_dim=4, Z=Z, H=H, D=D)
    obs, mask, emb = _inputs()
    inactive = ~mask[:, None, :].expand(5, H, D)
    a = modes.mode_a_direct(net, obs, mask, emb, steps=3)
    a_b, z_b = modes.mode_b_joint(net, obs, mask, emb, steps=3)
    a_c, z_c = modes.mode_c_imagine_infer(net, obs, mask, emb, steps=3)
    z_d = modes.mode_d_forward(net, obs, a_c, mask, emb, steps=3)
    for x in (a, a_b, a_c):
        assert x.shape == (5, H, D) and torch.all(x[inactive] == 0)
    assert z_b.shape == z_c.shape == z_d.shape == (5, Z)


def test_modes_are_deterministic_under_seed():
    net = JointWAMNet(obs_dim=4, Z=Z, H=H, D=D)
    obs, mask, emb = _inputs()
    outs = []
    for _ in range(2):
        torch.manual_seed(7)
        outs.append(modes.mode_c_imagine_infer(net, obs, mask, emb, steps=4)[0])
    assert torch.equal(outs[0], outs[1])


def test_mode_c_action_stage_is_conditioned_on_imagined_latent():
    """Mode C = imagine z with the action stream fully noised, then read the action out with z clean."""
    net = JointWAMNet(obs_dim=4, Z=Z, H=H, D=D)
    obs, mask, emb = _inputs()
    torch.manual_seed(11)
    a_c, z_hat = modes.mode_c_imagine_infer(net, obs, mask, emb, steps=4)
    torch.manual_seed(11)
    a_noise = torch.randn(5, H, D) * mask[:, None, :]
    z_noise = torch.randn(5, Z)
    _, z_manual = modes.euler(net, obs, mask, emb, 4, a_noise, z_noise, ta=0.0, tv=0.0, move="z")
    a_manual, _ = modes.euler(net, obs, mask, emb, 4, torch.randn(5, H, D) * mask[:, None, :], z_hat,
                              ta=0.0, tv=1.0, move="a")
    assert torch.allclose(z_hat, z_manual, atol=1e-5)
    assert torch.allclose(a_c, a_manual, atol=1e-5)
