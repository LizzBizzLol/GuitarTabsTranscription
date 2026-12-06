"""Framewise Truncated U-Net followed by offline bidirectional Mamba-1."""

import torch
from torch import nn

from models import TruncatedFrequencyUNet


class TruncatedUNetMamba(nn.Module):
    """Map [B, T, 1, F] to [B, T, 6, 26] logits in string order 6 to 1."""

    def __init__(self, n_mels=256, channels=(32, 64, 128), pool_bins=8, *, mamba_class=None):
        super().__init__()
        self.backbone = TruncatedFrequencyUNet(n_mels, channels, pool_bins)
        self.feature_dim = self.backbone.heads[0].in_features
        if mamba_class is None:
            from .view_backend import view_mamba_class

            mamba_class = view_mamba_class()
        config = dict(d_model=self.feature_dim, d_state=16, d_conv=4, expand=2)
        self.forward_mamba = mamba_class(**config)
        self.reverse_mamba = mamba_class(**config)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        # Running statistics keep frames independent even in a training batch.
        # BatchNorm's affine parameters still participate in backpropagation.
        for layer in self.backbone.encoder.modules():
            if isinstance(layer, nn.BatchNorm1d):
                layer.eval()
        return self

    def encode_frames(self, x):
        """Extract one vector per frame, preserving batch and time order."""
        n_mels = self.backbone.n_mels
        if (not isinstance(x, torch.Tensor) or x.ndim != 4
                or x.shape[2:] != (1, n_mels) or x.shape[0] == 0 or x.shape[1] == 0):
            raise ValueError(f"Expected nonempty input [B, T, 1, {n_mels}]")
        batch, frames = x.shape[:2]
        _, skips = self.backbone._encode(x.reshape(batch * frames, 1, n_mels))
        features = torch.cat([
            self.backbone.flatten(pool(skip))
            for pool, skip in zip(self.backbone.feature_pools, skips)
        ], dim=1)
        return features.reshape(batch, frames, self.feature_dim)

    def forward(self, x):
        if isinstance(x, torch.Tensor) and x.ndim == 4 and x.shape[1] == 1:
            raise ValueError("Mamba requires at least two temporal frames (T >= 2)")
        features = self.encode_frames(x)
        forward = self.forward_mamba(features)
        reverse = self.reverse_mamba(features.flip(1)).flip(1)
        temporal = (forward + reverse) * 0.5
        return torch.stack([head(temporal) for head in self.backbone.heads], dim=-2)
