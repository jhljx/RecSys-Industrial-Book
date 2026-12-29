"""[MOCK] Check session boundaries, causal state and replay invariants."""
import unittest
import torch
from ch01_session.session import sessions, blocks
from replay import log


class SessionTest(unittest.TestCase):
    def test_timeout(self):
        episodes = list(sessions([(0, 1, 1), (1800, 2, 0)]))
        self.assertEqual(len(episodes), 2)
        self.assertEqual(list(blocks(episodes[1])), [((), 0, 0)])

    def test_prefix(self):
        data = [(1, 2, 1), (2, 3, -1), (3, 4, 1)]
        first, last = blocks(data, period=2, gamma=.5)
        self.assertEqual(first, ((), .5, .25))
        self.assertEqual(last, (tuple(data[:2]), 1, 0))

    def test_order(self):
        with self.assertRaises(ValueError):
            list(sessions([(1, 2, 0), (0, 2, 1)]))

    def test_replay(self):
        u, scores, slate, action, click, reward, _, discount, _ = log(100)
        self.assertTrue(torch.equal(u, log(100)[0]))
        self.assertFalse(torch.equal(u, log(500)[0]))
        self.assertTrue(torch.equal(action, slate[:, 0]))
        self.assertTrue((slate.sort(1).values.diff(dim=1) > 0).all())
        self.assertTrue(torch.equal(reward, 2 * click - 1))
        self.assertTrue(((discount == 0) | (discount == .9)).all())
