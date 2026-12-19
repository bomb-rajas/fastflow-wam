import torch

from fastflow_wam.models.heads import FlowMatchingHead, fm_interpolate
from fastflow_wam.data.synthetic import make_dataset


def test_flow_target_is_x1_minus_x0():
    torch.manual_seed(0)
    x0 = torch.randn(16, 4, 7)
    x1 = torch.randn(16, 4, 7)
    t = torch.rand(16)
    x_t, u = fm_interpolate(x0, x1, t)
    assert torch.allclose(u, x1 - x0)
    t0 = torch.zeros(16)
    t1 = torch.ones(16)
    assert torch.allclose(fm_interpolate(x0, x1, t0)[0], x0)
    assert torch.allclose(fm_interpolate(x0, x1, t1)[0], x1)


def test_same_seed_same_loss():
    d = make_dataset(64, seed=0)
    args = [torch.tensor(d[k]) for k in ("obs", "action", "mask", "emb_id")]
    head = FlowMatchingHead(obs_dim=4, H=4, D=7)
    vals = []
    for _ in range(2):
        torch.manual_seed(123)
        vals.append(head.loss(*args).item())
    assert vals[0] == vals[1]


def _held_out_loss(head, ev):
    torch.manual_seed(7)  # fixed noise/time draws so before/after are comparable
    args = [torch.tensor(ev[k]) for k in ("obs", "action", "mask", "emb_id")]
    with torch.no_grad():
        return head.loss(*args).item()


def _train_300(head, tr):
    obs, act, mask, emb = [torch.tensor(tr[k]) for k in ("obs", "action", "mask", "emb_id")]
    opt = torch.optim.Adam(head.parameters(), lr=2e-3)
    for _ in range(300):
        idx = torch.randint(0, 512, (128,))
        loss = head.loss(obs[idx], act[idx], mask[idx], emb[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()


def test_tiny_training_reduces_held_out_loss_flow():
    # Only the flow head is checked by before/after margin. L2 is not: bimodal targets are symmetric
    # (+m/-m), so the MSE-optimal prediction is ~0, which an untrained head already outputs
    # (held-out loss 0.417 untrained vs 0.41-0.45 trained, floor ~0.398), so no margin is possible.
    tr, ev = make_dataset(512, seed=0), make_dataset(256, seed=2)
    head = FlowMatchingHead(obs_dim=4, H=4, D=7)
    torch.manual_seed(0)
    before = _held_out_loss(head, ev)
    _train_300(head, tr)
    after = _held_out_loss(head, ev)
    assert after < 0.85 * before, (before, after)  # measured: ~1.43 -> ~0.24 (ratio ~0.17)


def test_euler_from_exact_straight_velocity_lands_on_x1():
    d = make_dataset(16, seed=0)
    obs, mask, emb = (torch.tensor(d[k]) for k in ("obs", "mask", "emb_id"))
    m = mask[:, None, :].float()
    torch.manual_seed(5)
    x1 = torch.randn(16, 4, 7) * m
    head = FlowMatchingHead(obs_dim=4, H=4, D=7)
    torch.manual_seed(5)
    x0 = torch.randn(16, 4, 7) * m  # the same first draw that sample() makes
    head.net.forward = lambda x, t, o, e, mk: x1 - x0  # exact OT velocity, constant along the path
    torch.manual_seed(5)
    out = head.sample(obs, mask, emb, steps=16)
    assert torch.allclose(out, x1, atol=1e-5)
