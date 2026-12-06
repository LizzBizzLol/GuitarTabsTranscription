import io
import unittest
import torch


class CheckpointMetadataTest(unittest.TestCase):
    def test_plain_version_is_weights_only_loadable(self):
        payload = {'identity': {'torch': str(torch.__version__)},
                   'model': {'weight': torch.ones(2)}, 'optimizer': {'state': {}}}
        stream = io.BytesIO()
        torch.save(payload, stream)
        stream.seek(0)
        restored = torch.load(stream, weights_only=True)
        self.assertIs(type(restored['identity']['torch']), str)
        self.assertTrue(torch.equal(restored['model']['weight'], payload['model']['weight']))
