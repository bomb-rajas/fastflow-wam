import torch

from fastflow_wam.models.heads import FlowMatchingHead, L2Head, fm_interpolate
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


def test_tiny_training_reduces_loss():
    d = make_dataset(512, seed=0)
    obs, act, mask, emb = [torch.tensor(d[k]) for k in ("obs", "action", "mask", "emb_id")]
    torch.manual_seed(0)
    # bimodal targets have a variance floor (~m^2), so this only checks that training lowers the loss
    for head in (FlowMatchingHead(obs_dim=4, H=4, D=7), L2Head(obs_dim=4, H=4, D=7)):
        opt = torch.optim.Adam(head.parameters(), lr=2e-3)
        losses = []
        for _ in range(300):
            idx = torch.randint(0, 512, (128,))
            loss = head.loss(obs[idx], act[idx], mask[idx], emb[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert sum(losses[-20:]) / 20 < 0.95 * sum(losses[:20]) / 20
