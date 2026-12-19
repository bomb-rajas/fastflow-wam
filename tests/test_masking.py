import torch

from fastflow_wam.data.synthetic import make_dataset
from fastflow_wam.models.heads import FlowMatchingHead, L2Head


def _batch(n=32, seed=0):
    d = make_dataset(n, seed=seed)
    return (torch.tensor(d["obs"]), torch.tensor(d["action"]),
            torch.tensor(d["mask"]), torch.tensor(d["emb_id"]))


def test_flow_masked_dims_exact_zero_grad_on_action():
    obs, act, mask, emb = _batch()
    act = act.clone().requires_grad_(True)
    head = FlowMatchingHead(obs_dim=4, H=4, D=7)
    torch.manual_seed(0)
    head.loss(obs, act, mask, emb).backward()
    m = mask[:, None, :].expand_as(act)
    assert act.grad is not None
    assert torch.all(act.grad[~m] == 0)
    assert act.grad[m].abs().sum() > 0


def test_l2_masked_dims_exact_zero_grad_on_action_target():
    obs, act, mask, emb = _batch()
    act = act.clone().requires_grad_(True)
    head = L2Head(obs_dim=4, H=4, D=7)
    head.loss(obs, act, mask, emb).backward()
    m = mask[:, None, :].expand_as(act)
    assert torch.all(act.grad[~m] == 0)
    assert act.grad[m].abs().sum() > 0


def test_masked_dims_do_not_affect_loss():
    obs, act, mask, emb = _batch()
    head = FlowMatchingHead(obs_dim=4, H=4, D=7)
    torch.manual_seed(1)
    a = head.loss(obs, act, mask, emb).item()
    garbage = act.clone()
    garbage[:, :, 6][~mask[:, 6]] = 123.0  # emb-0 rows have dim 6 inactive
    torch.manual_seed(1)
    b = head.loss(obs, garbage, mask, emb).item()
    assert a == b


def test_sampled_actions_are_zero_on_masked_dims():
    obs, _, mask, emb = _batch(8)
    head = FlowMatchingHead(obs_dim=4, H=4, D=7)
    torch.manual_seed(0)
    out = head.sample(obs, mask, emb, steps=5)
    m = mask[:, None, :].expand_as(out)
    assert torch.all(out[~m] == 0)
