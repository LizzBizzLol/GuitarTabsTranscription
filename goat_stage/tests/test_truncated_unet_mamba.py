import unittest

import torch
from torch import nn

from goat_stage.training.truncated_unet_mamba import TruncatedUNetMamba


class SequenceProbe(nn.Module):
    """An observable temporal operation for tests without the WSL dependency."""

    def __init__(self, *, d_model, d_state, d_conv, expand):
        super().__init__()
        self.config = (d_model, d_state, d_conv, expand)
        self.scale = nn.Parameter(torch.ones(d_model))

    def forward(self, features):
        return features.cumsum(dim=1) * self.scale


class TruncatedUNetMambaTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = TruncatedUNetMamba(mamba_class=SequenceProbe)

    def capture_input(self, module, observed):
        def record(_, args):
            observed.append(args[0].detach().clone())

        self.addCleanup(module.register_forward_pre_hook(record).remove)

    def test_single_frame_matches_existing_truncated_unet_features(self):
        self.model.eval()
        frame = torch.randn(2, 1, 256)
        base_features = []
        self.capture_input(self.model.backbone.heads[0], base_features)
        with torch.no_grad():
            single_logits = self.model.backbone(frame)
            features = self.model.encode_frames(frame.unsqueeze(1))

        self.assertEqual(single_logits.shape, (2, 6, 26))
        self.assertEqual(features.shape, (2, 1, 1792))
        torch.testing.assert_close(features[:, 0], base_features[0], rtol=0, atol=0)

    def test_mamba_inputs_preserve_batch_and_time(self):
        self.model.eval()
        forward, reverse = [], []
        self.capture_input(self.model.forward_mamba, forward)
        self.capture_input(self.model.reverse_mamba, reverse)
        self.assertEqual(self.model.forward_mamba.config, (1792, 16, 4, 2))
        self.assertEqual(self.model.reverse_mamba.config, (1792, 16, 4, 2))

        with torch.no_grad():
            for frames in (2, 8, 11):
                with self.subTest(frames=frames):
                    x = torch.randn(2, frames, 1, 256)
                    expected = torch.cat([
                        self.model.encode_frames(x[:, time:time + 1])
                        for time in range(frames)
                    ], dim=1)
                    logits = self.model(x)
                    self.assertEqual(logits.shape, (2, frames, 6, 26))
                    self.assertEqual(forward[-1].shape, (2, frames, 1792))
                    torch.testing.assert_close(forward[-1], expected)
                    torch.testing.assert_close(reverse[-1], expected.flip(1))

    def test_frames_are_independent_before_mamba_in_both_modes(self):
        norms = [layer for layer in self.model.backbone.encoder.modules()
                 if isinstance(layer, nn.BatchNorm1d)]
        self.assertEqual(len(norms), 3)
        x = torch.randn(2, 8, 1, 256)
        changed = x.clone()
        changed[0, 3] += 20
        other_frames = torch.ones(2, 8, dtype=torch.bool)
        other_frames[0, 3] = False
        forward, reverse = [], []
        self.capture_input(self.model.forward_mamba, forward)
        self.capture_input(self.model.reverse_mamba, reverse)

        for training in (True, False, True):
            with self.subTest(training=training):
                self.model.train(training)
                self.assertEqual(self.model.forward_mamba.training, training)
                self.assertTrue(all(not norm.training for norm in norms))
                saved = [buffer.clone() for norm in norms for buffer in norm.buffers()]
                with torch.no_grad():
                    self.model(x)
                    self.model(changed)
                torch.testing.assert_close(forward[-2][other_frames], forward[-1][other_frames], rtol=0, atol=0)
                torch.testing.assert_close(reverse[-2][other_frames.flip(1)], reverse[-1][other_frames.flip(1)],
                                           rtol=0, atol=0)
                self.assertFalse(torch.equal(forward[-2][0, 3], forward[-1][0, 3]))
                for before, after in zip(saved, (buffer for norm in norms for buffer in norm.buffers())):
                    torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_six_heads_receive_aligned_temporal_features(self):
        with torch.no_grad():
            for index, head in enumerate(self.model.backbone.heads):
                head.weight.zero_()
                head.weight[index, 0] = 1
        heads = self.model.backbone.heads
        self.assertEqual(len({id(head.weight) for head in heads}), 6)
        self.assertTrue(all(head.out_features == 26 for head in heads))
        observed = []
        forward, reverse = [], []
        self.capture_input(self.model.forward_mamba, forward)
        self.capture_input(self.model.reverse_mamba, reverse)
        for head in heads:
            self.capture_input(head, observed)

        with torch.no_grad():
            logits = self.model(torch.randn(1, 8, 1, 256))
            expected = (forward[0].cumsum(1) + reverse[0].cumsum(1).flip(1)) * 0.5
            self.assertEqual(len(observed), 6)
            for index, (head, features) in enumerate(zip(heads, observed)):
                torch.testing.assert_close(features, expected, rtol=0, atol=0)
                torch.testing.assert_close(logits[:, :, index], head(expected))

    def test_backward_reaches_encoder_both_directions_and_all_heads(self):
        x = torch.randn(2, 8, 1, 256, requires_grad=True)
        self.model(x).square().mean().backward()
        groups = [self.model.backbone.encoder, self.model.forward_mamba,
                  self.model.reverse_mamba, *self.model.backbone.heads]
        for group in groups:
            for param in group.parameters():
                self.assertTrue(param.requires_grad)
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())
                self.assertGreater(param.grad.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_sequence_and_input_validation(self):
        with self.assertRaisesRegex(ValueError, "at least two temporal frames"):
            self.model(torch.zeros(1, 1, 1, 256))
        for shape in ((2, 8, 256), (0, 8, 1, 256), (2, 0, 1, 256), (2, 8, 2, 256), (2, 8, 1, 128)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "Expected nonempty input"):
                self.model(torch.zeros(shape))
        with self.assertRaisesRegex(ValueError, "finite floating-point"):
            self.model(torch.full((2, 8, 1, 256), torch.nan))

    def test_configurable_frequency_and_feature_width(self):
        model = TruncatedUNetMamba(n_mels=32, channels=(4, 8, 16), pool_bins=3, mamba_class=SequenceProbe)
        x = torch.randn(2, 5, 1, 32)
        self.assertEqual(model.feature_dim, 84)
        self.assertEqual(model.encode_frames(x).shape, (2, 5, 84))
        self.assertEqual(model(x).shape, (2, 5, 6, 26))


if __name__ == "__main__":
    unittest.main()
