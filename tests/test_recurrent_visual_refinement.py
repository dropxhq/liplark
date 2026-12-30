import unittest
from unittest.mock import patch

import torch
from torch import nn

from training.experiments.recurrent_visual_refinement import RecurrentVisualRefiner, smoke


class RecurrentVisualRefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_exact_initial_identity_all_arms(self):
        x = torch.randn(2, 11, 32)
        for depth, shared in [(1, True), (2, True), (4, True), (4, False)]:
            with self.subTest(depth=depth, shared=shared):
                m = RecurrentVisualRefiner(32, 16, depth=depth, shared=shared)
                self.assertTrue(torch.equal(m(x), x))
                self.assertEqual(m(x).shape, x.shape)

    def test_initial_identity_large_finite_half_features(self):
        x = torch.linspace(35000, 45000, 32).half().expand(1, 5, 32).contiguous()
        for shared in (True, False):
            with self.subTest(shared=shared):
                m = RecurrentVisualRefiner(32, 16, depth=4, shared=shared).half()
                self.assertTrue(torch.equal(m(x), x))

    def test_equal_parameter_count_shared_and_untied_depth_compute(self):
        a = RecurrentVisualRefiner(32, 16, depth=1)
        b = RecurrentVisualRefiner(32, 16, depth=4)
        c = RecurrentVisualRefiner(32, 16, depth=4, shared=False)
        count = lambda m: sum(p.numel() for p in m.parameters())
        self.assertEqual(count(a), count(b))
        self.assertEqual(count(c), 4 * count(b))
        self.assertEqual(len({id(p) for p in c.parameters()}), len(list(c.parameters())))
        with torch.no_grad():
            b.blocks[0].output_projection.weight.normal_(std=0.01)
            for block in c.blocks:
                block.load_state_dict(b.blocks[0].state_dict())
            x = torch.randn(1, 17, 32)
            calls = []
            handles = [block.register_forward_hook(lambda *args: calls.append(1)) for block in b.blocks]
            try:
                y = b(x)
                self.assertEqual(len(calls), 4)
            finally:
                for handle in handles:
                    handle.remove()
            self.assertTrue(torch.equal(y, c(x)))
            self.assertFalse(torch.equal(y, x))

    def test_keeps_independent_clips_and_feature_shape(self):
        m = RecurrentVisualRefiner(32, 16, depth=2)
        with torch.no_grad():
            m.blocks[0].output_projection.weight.normal_(std=0.01)
            x = torch.randn(2, 13, 32)
            y = m(x)
            self.assertEqual(y.shape, x.shape)
            torch.testing.assert_close(y, torch.cat([m(x[i:i + 1]) for i in range(2)]))
            short = torch.randn(1, 1, 32)
            self.assertEqual(m(short).shape, short.shape)

    def test_reject_invalid_dimensions(self):
        for kwargs in [{"depth": 0}, {"depth": 1.5}, {"kernel_size": 4}, {"bottleneck": 0},
                       {"feature_dim": 0}, {"residual_scale": 0}, {"shared": "yes"}]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    RecurrentVisualRefiner(**kwargs)
        m = RecurrentVisualRefiner(32, 16)
        for x in [torch.randn(5, 32), torch.randn(1, 0, 32),
                  torch.randn(1, 5, 31), torch.ones(1, 5, 32, dtype=torch.long)]:
            with self.assertRaises(ValueError):
                m(x)

    def test_weight_update_resume_and_frozen_head(self):
        torch.manual_seed(13)
        m = RecurrentVisualRefiner(32, 16, depth=4)
        head = nn.Linear(32, 8).requires_grad_(False)
        x = torch.randn(1, 8, 32)
        target = torch.randn(1, 8, 8)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        def update(model, optimizer):
            optimizer.zero_grad(set_to_none=True)
            loss = (head(model(x)) - target).square().mean()
            loss.backward()
            optimizer.step()
        original = m.blocks[0].output_projection.weight.detach().clone()
        update(m, opt)
        self.assertFalse(torch.equal(original, m.blocks[0].output_projection.weight))
        m2 = RecurrentVisualRefiner(32, 16, depth=4)
        opt2 = torch.optim.AdamW(m2.parameters(), lr=1e-3)
        import copy
        m2.load_state_dict(copy.deepcopy(m.state_dict()))
        opt2.load_state_dict(copy.deepcopy(opt.state_dict()))
        update(m, opt)
        update(m2, opt2)
        for p, q in zip(m.parameters(), m2.parameters()):
            torch.testing.assert_close(p, q, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in head.parameters()))

    def test_smoke_does_not_change_rng_and_ignores_default_device(self):
        rng = torch.random.get_rng_state().clone()
        with torch.device("meta"):
            result = smoke(depth=1, shared=True, steps=1)
        self.assertEqual(result["optimizer_steps"], 1)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_smoke_rejects_nonidentity(self):
        with patch.object(RecurrentVisualRefiner, "forward", lambda self, x: x + 1):
            with self.assertRaisesRegex(RuntimeError, "exact identity"):
                smoke(depth=1, shared=True, steps=1)

    def test_synthetic_ctc_train(self):
        for shared in (True, False):
            r = smoke(depth=4, shared=shared, steps=3)
            self.assertEqual(r["optimizer_steps"], 3)
            self.assertTrue(r["identity_at_initialization"])
            self.assertTrue(r["head_frozen"])
            self.assertTrue(r["synthetic_only"])
            self.assertEqual(len(r["losses"]), 3)


if __name__ == "__main__":
    unittest.main()
