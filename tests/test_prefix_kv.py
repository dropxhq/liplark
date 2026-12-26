import unittest
from training.evaluation.prefix_kv import PrefixCache
from training.evaluation.ctc_qwen_beam import search
from test_ctc_qwen_beam import mapper
from training.evaluation.ctc_prefix import IncrementalPrefixScorer
import math


class PrefixCacheTests(unittest.TestCase):
    def test_mutable_parent_fork_reorder_and_prune(self):
        calls = []
        def prefill():
            return [], ()
        def extend(parent, token):
            parent.append(token)
            calls.append(tuple(parent))
            return parent, tuple(parent)
        cache = PrefixCache(prefill, extend, lambda p: p.copy(), lambda lp, k: lp)
        self.assertEqual(cache((), 3), ())
        self.assertEqual(cache((2,), 3), (2,))
        self.assertEqual(cache((1,), 3), (1,))
        self.assertEqual(cache.previous[()][0], [])
        self.assertEqual(cache((1, 7), 3), (1, 7))
        self.assertEqual(cache((1, 8), 3), (1, 8))
        self.assertEqual(cache((2, 9), 3), (2, 9))
        self.assertEqual(cache.previous[(1,)][0], [1])
        self.assertEqual(cache((1, 7), 3), (1, 7))
        self.assertEqual(len(calls), 5)
        self.assertEqual(cache((2, 9, 0), 3), (2, 9, 0))
        self.assertNotIn((), cache.previous)
        with self.assertRaises(ValueError):
            cache((1, 9, 3), 3)

    def test_reference_beam_fusion_eos_and_unicode(self):
        m = mapper(b"\xe4", b"\xbd\xa0", "好".encode())
        scorer = IncrementalPrefixScorer([[math.log(.05), math.log(.45),
                                          math.log(.45), math.log(.05)]] * 4)
        def options(ids):
            if not ids:
                return [(0, math.log(.5)), (2, math.log(.4)), (99, math.log(.1))]
            if ids == (0,):
                return [(1, math.log(.8)), (99, math.log(.2))]
            return [(99, math.log(.9)), (2, math.log(.1))]
        for beta in (0., .1, .3):
            cache = PrefixCache(lambda: ([], options(())),
                                lambda p, t: (p + [t], options(tuple(p + [t]))),
                                list.copy, lambda lp, k: lp[:k])
            kw = dict(beta=beta, beam_width=4, candidate_k=3, max_steps=4)
            args = (m, scorer, {"你":1, "好":2, "<unk>":3}, {99})
            a, sa = search(lambda ids, k: options(ids)[:k], *args, **kw)
            b, sb = search(cache, *args, **kw)
            self.assertEqual((a, sa), (b, sb))
            self.assertTrue(b.finished)
