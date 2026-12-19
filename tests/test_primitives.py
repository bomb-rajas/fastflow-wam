import torch

from fastflow_wam.primitives.embeddings import sinusoidal_embedding


def test_sinusoidal_embedding_shape_and_range():
    t = torch.tensor([0.0, 0.5, 1.0])
    e = sinusoidal_embedding(t, 16)
    assert e.shape == (3, 16)
    assert torch.all(e.abs() <= 1.0 + 1e-6)
