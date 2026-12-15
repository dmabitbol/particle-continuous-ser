import unittest

import torch

from speech_emotion.models.baselines import BiLSTM


class BiLSTMTests(unittest.TestCase):
    def setUp(self):
        self.model = BiLSTM(feature_dim=4, projection_dim=8, hidden_size=5)
        self.x = torch.randn(2, 8, 4)
        self.lengths = torch.tensor([3, 6])
        self.valid = torch.arange(8) < self.lengths[:, None]

    def test_short_window_matches_unpadded_inference(self):
        self.model.eval()
        with torch.no_grad():
            alone = self.model(self.x[:1, :3], self.lengths[:1], self.valid[:1, :3])
            self.x[~self.valid] = 100
            together = self.model(self.x, self.lengths, self.valid)
        self.assertEqual(together.shape, (2, 8, 3))
        torch.testing.assert_close(together[:1, :3], alone)
        self.assertFalse(together[~self.valid].any())

    def test_no_gradient_on_padding(self):
        self.x.requires_grad_()
        self.model(self.x, self.lengths, self.valid).sum().backward()
        self.assertFalse(self.x.grad[~self.valid].any())
        self.assertTrue(self.x.grad[self.valid].isfinite().all())

    def test_reject_left_padding(self):
        with self.assertRaisesRegex(ValueError, "right padding"):
            self.model(self.x, self.lengths, self.valid.flip(1))
