import torch
from torch import nn


class ImageEncoder(nn.Module):
    """Small conv encoder for square RGB frames: uint8 [B,3,S,S] (or float in [0,1]) -> [B,dim].

    4x4 stride-4 patchify stem (ViT-style), two stride-2 convs, then a linear map on the flattened spatial grid
    (position is kept, unlike global pooling).
    """

    def __init__(self, size: int = 64, dim: int = 128):
        super().__init__()
        if size % 16:
            raise ValueError("size must be a multiple of 16")
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, stride=4), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(128 * (size // 16) ** 2, dim),
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = img.float() / 255.0 if img.dtype == torch.uint8 else img
        return self.net(x)
