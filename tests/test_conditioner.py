import torch

from fastflow_wam.models.conditioner import EmbodimentConditioner


def test_output_differs_between_embodiment_ids_and_is_stable_for_same_id():
    torch.manual_seed(0)
    cond = EmbodimentConditioner(n_emb=2, dim=8)
    obs_emb = torch.randn(5, 8)
    ids0 = torch.zeros(5, dtype=torch.long)
    ids1 = torch.ones(5, dtype=torch.long)
    out0, out1 = cond(obs_emb, ids0), cond(obs_emb, ids1)
    assert not torch.allclose(out0, out1)
    assert torch.equal(out0, cond(obs_emb, ids0))
