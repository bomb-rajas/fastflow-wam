"""World-action modes over one JointWAMNet checkpoint (see dual_timestep.py for the t convention: 0 = noise, 1 = clean).

A  direct_readout:      action ODE from noise; latent stream held as pure noise at t_v = 0 (no foresight).
B  joint_denoise:       action and latent ODEs integrated together from noise (both streams move).
C  imagine_then_infer:  imagine the future latent (action stream noised, t_a = 0), then read the action out
                        conditioned on that imagined latent clean (t_v = 1, inverse-dynamics style).
D  forward_dynamics:    action given clean (t_a = 1); integrate the latent stream from noise -> predicted future.
"""
import torch


@torch.no_grad()
def euler(net, obs, mask, emb, steps: int, a, z, *, ta: float, tv: float, move: str):
    """Euler flow integration over the streams named in `move` ('a', 'z' or 'az').

    A stream not in `move` is held at its fixed flow time (ta or tv) and is not updated.
    """
    B = obs.shape[0]
    dt = 1.0 / steps
    for i in range(steps):
        t = i * dt
        ta_v = torch.full((B,), t if "a" in move else ta, dtype=a.dtype, device=a.device)
        tv_v = torch.full((B,), t if "z" in move else tv, dtype=a.dtype, device=a.device)
        va, vz = net(a, ta_v, z, tv_v, obs, emb, mask)
        if "a" in move:
            a = a + dt * va
        if "z" in move:
            z = z + dt * vz
    return a, z


def _noise_action(net, B, mask, dtype, device):
    return torch.randn(B, net.H, net.D, dtype=dtype, device=device) * mask[:, None, :].to(dtype)


def _noise_latent(net, B, dtype, device):
    return torch.randn(B, net.Z, dtype=dtype, device=device)


@torch.no_grad()
def mode_a_direct(net, obs, mask, emb, steps: int = 16):
    B = obs.shape[0]
    a0 = _noise_action(net, B, mask, obs.dtype, obs.device)
    z0 = _noise_latent(net, B, obs.dtype, obs.device)
    a, _ = euler(net, obs, mask, emb, steps, a0, z0, ta=0.0, tv=0.0, move="a")
    return a


@torch.no_grad()
def mode_b_joint(net, obs, mask, emb, steps: int = 16):
    B = obs.shape[0]
    a0 = _noise_action(net, B, mask, obs.dtype, obs.device)
    z0 = _noise_latent(net, B, obs.dtype, obs.device)
    return euler(net, obs, mask, emb, steps, a0, z0, ta=0.0, tv=0.0, move="az")


@torch.no_grad()
def mode_c_imagine_infer(net, obs, mask, emb, steps: int = 16):
    B = obs.shape[0]
    a_noise = _noise_action(net, B, mask, obs.dtype, obs.device)
    z0 = _noise_latent(net, B, obs.dtype, obs.device)
    _, z_hat = euler(net, obs, mask, emb, steps, a_noise, z0, ta=0.0, tv=0.0, move="z")
    a0 = _noise_action(net, B, mask, obs.dtype, obs.device)
    a, _ = euler(net, obs, mask, emb, steps, a0, z_hat, ta=0.0, tv=1.0, move="a")
    return a, z_hat


@torch.no_grad()
def mode_d_forward(net, obs, act, mask, emb, steps: int = 16):
    """Predicted future latent for a candidate chunk `act` [B,H,D] (clean action stream)."""
    z0 = _noise_latent(net, obs.shape[0], obs.dtype, obs.device)
    _, z = euler(net, obs, mask, emb, steps, act, z0, ta=1.0, tv=0.0, move="z")
    return z
