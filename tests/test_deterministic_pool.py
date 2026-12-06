import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import unittest
import torch
from torch import nn
from models import TruncatedFrequencyUNet, _DeterministicAdaptiveAvgPool1d
from train_utils import GuitarTabLoss


class DeterministicPoolingTests(unittest.TestCase):
    def test_cpu_outputs_and_gradients(self):
        for width, bins in ((256, 8), (128, 8), (64, 8), (17, 5), (8, 3), (1, 1)):
            a = torch.randn(2, 3, width, dtype=torch.float64, requires_grad=True)
            b = a.detach().clone().requires_grad_()
            actual = _DeterministicAdaptiveAvgPool1d(bins)(a)
            expected = nn.AdaptiveAvgPool1d(bins)(b)
            torch.testing.assert_close(actual, expected)
            weights = torch.randn_like(actual)
            (actual * weights).sum().backward()
            (expected * weights).sum().backward()
            torch.testing.assert_close(a.grad, b.grad)

    def test_state_dict_compatibility(self):
        old = TruncatedFrequencyUNet()
        old.feature_pools = nn.ModuleList([nn.AdaptiveAvgPool1d(8) for _ in range(3)])
        new = TruncatedFrequencyUNet()
        new.load_state_dict(old.state_dict(), strict=True)
        self.assertEqual(sum(p.numel() for p in new.parameters()), 311196)
        old.eval(); new.eval()
        inputs = torch.randn(2, 1, 256)
        torch.testing.assert_close(new(inputs), old(inputs))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_strict_backward(self):
        previous = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            for width, bins in ((256, 8), (17, 5)):
                x = torch.randn(2, 3, width, device='cuda', requires_grad=True)
                _DeterministicAdaptiveAvgPool1d(bins)(x).square().sum().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
            model = TruncatedFrequencyUNet().cuda()
            loss = GuitarTabLoss().cuda()(model(torch.randn(2, 1, 256, device='cuda')),
                                          torch.randint(0, 26, (2, 6), device='cuda'))
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))
        finally:
            torch.use_deterministic_algorithms(previous, warn_only=warn_only)
