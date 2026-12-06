import unittest

import torch
from torch import nn

from goat_stage.training.width_scales_model import GuitarSetWidthScales, WidthScalesMamba
from goat_stage.training.width_scales_protocol import FITS, fit_key


class TemporalProbe(nn.Module):
    def __init__(self, d_model, **kwargs):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d_model))
        self.observed = None

    def forward(self, sequence):
        self.observed = sequence.detach().clone()
        return sequence.cumsum(dim=1) * self.scale


class WidthScalesTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_schedule_complete_and_compact_first(self):
        self.assertEqual(len({fit_key(*item) for item in FITS}), 60)
        self.assertEqual([item[1] for item in FITS], [128]*30+[1792]*30)

    def test_temporal_branch_excludes_only_early_coordinates(self):
        features = torch.randn(2, 8, 1792)
        altered = features.clone()
        altered[..., :768] += 19
        for width in (128, 1792):
            for scale in ('all', 'deep'):
                model = WidthScalesMamba(width, scale, mamba_class=TemporalProbe)
                before, after = (model.temporal_input(x) for x in (features, altered))
                self.assertEqual(before.shape, (2, 8, width))
                if scale == 'deep':
                    torch.testing.assert_close(before, after, rtol=0, atol=0)
                else:
                    self.assertFalse(torch.equal(before, after))
                if width == 1792:
                    torch.testing.assert_close(before[..., 768:], features[..., 768:], rtol=0, atol=0)

    def test_time_orientation_and_full_residual_for_all_variants(self):
        signal = torch.randn(2, 8, 1, 256)
        for width in (128, 1792):
            for scale in ('all', 'deep'):
                model = WidthScalesMamba(width, scale, mamba_class=TemporalProbe).train()
                captured = []
                handle = model.backbone.heads[0].register_forward_pre_hook(lambda _, args: captured.append(args[0].detach()))
                logits = model(signal)
                handle.remove()
                self.assertEqual(logits.shape, (2, 8, 6, 26))
                features = model.encode_frames(signal)
                temporal = model.temporal_input(features)
                torch.testing.assert_close(model.forward_mamba.observed, temporal)
                torch.testing.assert_close(model.reverse_mamba.observed, temporal.flip(1))
                correction = model.project_out((temporal.cumsum(1) + temporal.flip(1).cumsum(1).flip(1))*.5)
                torch.testing.assert_close(captured[0], features + correction)
                logits.square().mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_encoder_is_framewise_in_training(self):
        model = WidthScalesMamba(128, 'all', mamba_class=TemporalProbe).train()
        signal = torch.randn(1, 8, 1, 256)
        altered = signal.clone()
        altered[:, 4] += 10
        with torch.no_grad():
            output, changed = (model.encode_frames(x) for x in (signal, altered))
        torch.testing.assert_close(output[:, :4], changed[:, :4], rtol=0, atol=0)
        torch.testing.assert_close(output[:, 5:], changed[:, 5:], rtol=0, atol=0)
        self.assertFalse(torch.equal(output[:, 4], changed[:, 4]))

    def test_guitarset_alignment_and_string_order(self):
        model = GuitarSetWidthScales(128, 'deep', mamba_class=TemporalProbe)
        x = torch.randn(2, 33, 256)
        with torch.no_grad():
            raw = WidthScalesMamba.forward(model, x.unsqueeze(2))
            logits = model(x)
        torch.testing.assert_close(logits, raw[:, 8:25].flip(2), rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
