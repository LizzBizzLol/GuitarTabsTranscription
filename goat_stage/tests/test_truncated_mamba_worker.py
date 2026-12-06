import unittest
from importlib.util import find_spec

import torch
from torch import nn

from goat_stage.training.e2e_model import CORE, WINDOW
from goat_stage.training.gpu_worker import seed_all, tensor_digest
if find_spec('psutil') is None:
    raise unittest.SkipTest('GuitarSet worker tests use the WSL environment with psutil')
from goat_stage.training.truncated_mamba_worker import FixedBatchNorm, GuitarSetCombined, NAME
from goat_stage.training.truncated_unet_mamba import TruncatedUNetMamba


class IdentityMamba(nn.Module):
    def __init__(self, **config):
        super().__init__()

    def forward(self, features):
        return features


class GuitarSetAdapterTests(unittest.TestCase):
    def test_selected_frames_and_string_order(self):
        seed_all(42)
        model = GuitarSetCombined(mamba_class=IdentityMamba)
        x = torch.randn(2, WINDOW, 256)
        with torch.no_grad():
            raw = TruncatedUNetMamba.forward(model, x.unsqueeze(2))
            adapted = model(x)
        self.assertEqual(adapted.shape, (2, CORE, 6, 26))
        for target_string in range(6):
            torch.testing.assert_close(
                adapted[:, :, target_string], raw[:, 8:25, 5-target_string], rtol=0, atol=0)

    def test_identity_temporal_matches_pointwise_with_same_initialization(self):
        seed_all(43)
        original = FixedBatchNorm(NAME).train()
        seed_all(43)
        adapted = GuitarSetCombined(mamba_class=IdentityMamba).train()
        self.assertEqual(tensor_digest(original.backbone), tensor_digest(adapted.backbone))
        for model in (adapted, original):
            for layer in model.backbone.encoder.modules():
                if isinstance(layer, nn.BatchNorm1d):
                    self.assertFalse(layer.training)
                    self.assertTrue(layer.weight.requires_grad)
                    self.assertTrue(layer.bias.requires_grad)
        x = torch.randn(1, WINDOW, 256)
        with torch.no_grad():
            torch.testing.assert_close(adapted(x), original(x), rtol=1e-5, atol=2e-6)


if __name__ == '__main__':
    unittest.main()
