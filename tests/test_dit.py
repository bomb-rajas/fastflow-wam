import torch

from fastflow_wam.data.synthetic import make_dataset
from fastflow_wam.models.dit import DiTBlock, DiTFlowHead, DiTVelocity


def _batch(n=32, seed=0):
    d = make_dataset(n, seed=seed)
    return (torch.tensor(d["obs"]), torch.tensor(d["action"]),
            torch.tensor(d["mask"]), torch.tensor(d["emb_id"]))


def test_adaln_zero_block_is_identity_at_init():
    torch.manual_seed(0)
    blk = DiTBlock(dim=32, heads=4)
    x, c = torch.randn(3, 4, 32), torch.randn(3, 32)
    assert torch.allclose(blk(x, c), x)


def test_velocity_net_is_zero_at_init():
    obs, _, mask, emb = _batch(8)
    net = DiTVelocity(obs_dim=4, H=4, D=7)
    assert torch.all(net(torch.randn(8, 4, 7), torch.rand(8), obs, emb, mask) == 0)


def test_masked_dims_exact_zero_input_grad_and_zero_output():
    obs, _, mask, emb = _batch(16)
    net = DiTVelocity(obs_dim=4, H=4, D=7)
    torch.nn.init.normal_(net.out.weight, std=0.1)  # AdaLN-Zero leaves out at 0; need nonzero output
    x_t = torch.randn(16, 4, 7, requires_grad=True)
    t = torch.rand(16)
    out = net(x_t, t, obs, emb, mask)
    m = mask[:, None, :].expand_as(x_t)
    assert torch.all(out[~m] == 0)
    out.pow(2).sum().backward()
    assert torch.all(x_t.grad[~m] == 0)
    assert x_t.grad[m].abs().sum() > 0


def test_dit_flow_head_training_reduces_held_out_loss():
    tr, ev = make_dataset(512, seed=0), make_dataset(256, seed=2)
    obs, act, mask, emb = [torch.tensor(tr[k]) for k in ("obs", "action", "mask", "emb_id")]
    eo, ea, em, ee = [torch.tensor(ev[k]) for k in ("obs", "action", "mask", "emb_id")]
    head = DiTFlowHead(obs_dim=4, H=4, D=7)

    def held_out():
        torch.manual_seed(7)
        with torch.no_grad():
            return head.loss(eo, ea, em, ee).item()

    before = held_out()
    opt = torch.optim.Adam(head.parameters(), lr=2e-3)
    for _ in range(150):
        idx = torch.randint(0, 512, (128,))
        loss = head.loss(obs[idx], act[idx], mask[idx], emb[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    after = held_out()
    assert after < 0.85 * before, (before, after)
