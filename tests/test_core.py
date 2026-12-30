import unittest
from tempfile import TemporaryDirectory

import numpy as np
import torch

from d2jepa.cam import attribution, coverage20
from d2jepa.data import WindowData, check_manifest, synthetic, window_features
from d2jepa.evaluate import score
from d2jepa.model import D2JEPA, channels
from d2jepa.pretrain import sample_mask
from d2jepa.train import masked_bce


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        torch.set_num_threads(2)

    def test_transient_and_boundary(self):
        frames = np.full((16, 288, 512), 20, np.uint8)
        frames[4, :32, :32] = 75
        features = window_features(frames)
        self.assertEqual(features[0, 1:].sum(), 0)
        self.assertEqual(features[2, :, 0, 0].tolist(), [48, 55, 55])
        self.assertEqual(features[:, 1:, 1:].sum(), 0)

    def test_fold_isolation_and_history(self):
        with TemporaryDirectory() as tmp:
            synthetic(tmp)
            data = WindowData(tmp)
            pre, train, test = data.split(0)
            self.assertEqual(len(pre), 24)
            self.assertEqual(len(train), 27)
            self.assertEqual(len(test), 8)
            self.assertEqual(set(data.frame.iloc[train].fold), {1, 3, 4})
            self.assertFalse(data.frame.iloc[pre].augmented.any())
            # The shifted clip begins at frame 80, overlapping original window 3.
            self.assertEqual(data.links[8].tolist(), [-1, 0, 1, 2, 8])
            self.assertEqual(data.links[9].tolist(), [-1, -1, -1, -1, 9])
            bad = data.frame.copy()
            bad.loc[0, 'fold'] = 2
            with self.assertRaises(ValueError):
                check_manifest(bad)
            del data  # Release the memory-mapped file before Windows removes the fixture.

    def test_hidden_values_and_successor_differences_cannot_leak(self):
        x = torch.randint(256, (5, 8, 3, 9, 16), dtype=torch.uint8)
        mask = sample_mask(5, x.device)
        hidden = mask.repeat_interleave(3, 2).repeat_interleave(4, 3)
        altered = x.clone()
        altered.masked_fill_(hidden[:, :, None], 255)
        altered[:, 1:, 1:].masked_fill_(hidden[:, :-1, None], 254)
        torch.testing.assert_close(channels(x, True, mask), channels(altered, True, mask))

    def test_unknown_is_not_negative(self):
        logits = torch.zeros(2, 3, requires_grad=True)
        labels = torch.tensor([[1., 0., -1.], [-1., 1., 1.]])
        masked_bce(logits, labels).backward()
        self.assertEqual(logits.grad[0, 2].item(), 0)
        report = score(labels.numpy(), np.array([[.7, .2, .99], [.9, .9, .8]]))
        self.assertEqual(report.loc['FLASH', 'n'], 1)
        self.assertEqual(report.loc['MACRO', 'f1'], 1)

    def test_routing_padding_and_cam(self):
        m = D2JEPA().eval()
        self.assertEqual(sum(p.numel() for p in m.parameters()), 277302)
        x = torch.randint(256, (2, 5, 8, 3, 9, 16), dtype=torch.uint8)
        valid = torch.tensor([[False] * 4 + [True], [True] * 5])
        a, b = m.branch_logits(x, valid)
        y = m(x, valid)
        torch.testing.assert_close(y[:, [0, 2]], a[:, [0, 2]].sigmoid())
        torch.testing.assert_close(y[:, 1], b[:, 1].sigmoid())
        x[~valid] = 255
        torch.testing.assert_close(y, m(x, valid))
        with self.assertRaises(ValueError):
            m(x, ~valid)
        for task in ['ELM', 'MARFE']:
            maps = attribution(m, x[:1], valid[:1], task, [2, 4])
            self.assertEqual(maps.shape, (4, 9, 16))
            self.assertTrue(np.isfinite(maps).all())
        self.assertAlmostEqual(coverage20(np.ones((9, 16)), np.ones((9, 16))), .2)


if __name__ == '__main__':
    unittest.main()
