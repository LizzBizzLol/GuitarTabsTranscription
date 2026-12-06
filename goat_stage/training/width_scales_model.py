"""A common residual temporal branch with two widths and two inputs."""
import torch
from torch import nn

from models import TruncatedFrequencyUNet
from .truncated_unet_mamba import TruncatedUNetMamba
from .width_scales_protocol import CORE, MODEL, SCALES, WIDTHS, WINDOW


class WidthScalesMamba(TruncatedUNetMamba):
    name = MODEL

    def __init__(self, width, scale, *, mamba_class=None):
        nn.Module.__init__(self)
        if width not in WIDTHS or scale not in SCALES:
            raise ValueError('Unregistered Mamba width or feature set')
        self.backbone = TruncatedFrequencyUNet()
        self.feature_dim = self.backbone.heads[0].in_features
        self.deep_start = (32 + 64) * 8
        self.scale = scale
        self.width = width
        if mamba_class is None:
            from .view_backend import view_mamba_class
            mamba_class = view_mamba_class()
        self.project_in = (nn.Linear(self.feature_dim, width, bias=False)
                           if width != self.feature_dim else nn.Identity())
        config = dict(d_model=width, d_state=16, d_conv=4, expand=2)
        self.forward_mamba = mamba_class(**config)
        self.reverse_mamba = mamba_class(**config)
        self.project_out = (nn.Linear(width, self.feature_dim, bias=False)
                            if width != self.feature_dim else nn.Identity())
        self.train(self.training)

    def temporal_input(self, features):
        if self.scale == 'deep':
            shallow = torch.zeros_like(features[..., :self.deep_start])
            features = torch.cat((shallow, features[..., self.deep_start:]), dim=-1)
        return self.project_in(features)

    def forward(self, x):
        features = self.encode_frames(x)
        if features.shape[1] < 2:
            raise ValueError('Mamba requires at least two frames')
        sequence = self.temporal_input(features)
        forward = self.forward_mamba(sequence)
        reverse = self.reverse_mamba(sequence.flip(1)).flip(1)
        fused = features + self.project_out((forward + reverse) * .5)
        return torch.stack([head(fused) for head in self.backbone.heads], dim=-2)


class GuitarSetWidthScales(WidthScalesMamba):
    temporal = None  # The existing capture helper also supports encoder-only hooks.

    def forward(self, features):
        if features.ndim != 3 or features.shape[1:] != (WINDOW, 256):
            raise ValueError('Expected GuitarSet blocks [B, 33, 256]')
        scores = super().forward(features.unsqueeze(2))
        left = (WINDOW - CORE) // 2
        return scores.flip(2)[:, left:left + CORE]
