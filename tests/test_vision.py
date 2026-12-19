import numpy as np
import torch

from fastflow_wam.models.vision import ImageEncoder


def test_encoder_shape_and_uint8_matches_float():
    torch.manual_seed(0)
    enc = ImageEncoder(size=64, dim=128).eval()
    img = torch.randint(0, 256, (5, 3, 64, 64), dtype=torch.uint8)
    out = enc(img)
    assert out.shape == (5, 128)
    assert torch.allclose(out, enc(img.float() / 255.0), atol=1e-6)


def test_gradient_reaches_encoder_weights():
    torch.manual_seed(0)
    enc = ImageEncoder(size=64, dim=16)
    img = torch.randint(0, 256, (4, 3, 64, 64), dtype=torch.uint8)
    enc(img).pow(2).sum().backward()
    assert enc.net[0].weight.grad is not None and enc.net[0].weight.grad.abs().sum() > 0
