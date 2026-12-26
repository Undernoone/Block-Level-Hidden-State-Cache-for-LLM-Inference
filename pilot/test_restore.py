import os
import unittest
from unittest.mock import patch

import torch
import tailcache as tc


@unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
class Restore(unittest.TestCase):
    def setUp(self):
        tc.cache.clear()
        self.addCleanup(tc.cache.clear)
        env = patch.dict(os.environ, TAIL_MODE='on')
        env.start()
        self.addCleanup(env.stop)

    def check_layout(self, paged):
        shape = (8, 2, 16, 2, 8) if paged else (128, 2, 8)
        layers = [torch.randn(shape, device='cuda') for _ in range(2)]
        original = [t.clone() for t in layers]
        prompts = [list(range(17)), list(range(32))]
        old = torch.arange(49, device='cuda')
        states = torch.randn((49, 5), device='cuda')
        tc.run(lambda: states, prompts, [0, 0], [17, 32], old, layers, paged)
        for t in layers:
            t.zero_()
        new = torch.arange(64, 81, device='cuda')
        result = tc.run(lambda: self.fail('unexpected recompute'), prompts,
                        [16, 16], [1, 16], new, layers, paged)
        torch.testing.assert_close(result[[0,16]], states[[16,48]])
        src = torch.cat([old[16:17], old[33:]])
        for t, before in zip(layers, original):
            expected = torch.zeros_like(t)
            if paged:
                expected[new//16, :, new%16] = before[src//16, :, src%16]
            else:
                expected[new] = before[src]
            torch.testing.assert_close(t, expected, rtol=0, atol=0)
        # Missing earlier pages or incomplete prefill must go through the model.
        for prefix, count in [(0,17), (0,8)]:
            with patch.dict(os.environ, TAIL_MODE='on'):
                self.assertIsNone(tc.run(lambda: None, prompts[:1], [prefix], [count],
                                          old[:count], layers, paged))

    def test_paged(self):
        self.check_layout(True)

    def test_flat(self):
        self.check_layout(False)

    def test_eviction_and_full_key(self):
        layer = torch.randn((100, 1, 2), device='cuda')
        def call(prompt, answer):
            slots = torch.arange(2, device='cuda')
            return tc.run(lambda: answer, [prompt], [0], [2], slots, [layer], False)

        with patch.object(tc, 'limit', 2):
            for j in [1, 2]:
                call([j, 9], torch.full((2, 4), j, device='cuda'))
            self.assertEqual(call([1, 9], None)[-1, 0].item(), 1)
            call([3, 9], torch.full((2, 4), 3, device='cuda'))
            self.assertIsNone(call([2, 9], None))
            self.assertEqual(len(tc.cache), 2)

    def test_mixed_batch_falls_back(self):
        layers = [torch.randn((32, 1, 2), device='cuda')]
        args = ([[1, 2], [3, 4]], [0, 0], [2, 2],
                torch.arange(4, device='cuda'), layers, False)
        states = torch.randn((4, 6), device='cuda')
        tc.run(lambda: states, *args)
        args[0][1] = [1, 9]
        self.assertIsNone(tc.run(lambda: None, *args))
        self.assertEqual(len(tc.cache), 2)

    def test_disabled(self):
        with patch.dict(os.environ, TAIL_MODE='off'):
            self.assertEqual(tc.run(lambda: 42, [[1]], [0], [1],
                                    torch.tensor([1]), [torch.tensor([1])], False),42)
            self.assertFalse(tc.cache)


if __name__ == '__main__':
    unittest.main()

