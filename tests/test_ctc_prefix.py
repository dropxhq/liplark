import itertools
import math
import unittest

from training.evaluation.ctc_prefix import prefix_scores


def collapse(path):
    return tuple(x for i, x in enumerate(path) if x != 0 and (i == 0 or x != path[i - 1]))


class PrefixTest(unittest.TestCase):
    def test_exhaustive_tiny_paths(self):
        probs = [[.2, .5, .3], [.6, .1, .3], [.1, .4, .5], [.25, .5, .25]]
        logs = [[math.log(x) for x in row] for row in probs]
        for length in range(5):
            for pref in itertools.product((1, 2), repeat=length):
                expected_prefix = expected_exact = 0.0
                for path in itertools.product(range(3), repeat=len(probs)):
                    p = math.prod(probs[t][k] for t, k in enumerate(path))
                    coll = collapse(path)
                    if coll[:length] == pref:
                        expected_prefix += p
                    if coll == pref:
                        expected_exact += p
                a, b = prefix_scores(logs, pref)
                self.assertAlmostEqual(math.exp(a), expected_prefix, places=12)
                self.assertAlmostEqual(math.exp(b), expected_exact, places=12)
                self.assertGreaterEqual(a + 1e-10, b)

    def test_repeat_requires_blank(self):
        logs = [[math.log(.5), math.log(.5)]] * 2
        self.assertEqual(prefix_scores(logs, [1, 1]), (-math.inf, -math.inf))

    def test_zero_frames(self):
        self.assertEqual(prefix_scores([], []), (0.0, 0.0))
        self.assertEqual(prefix_scores([], [1]), (-math.inf, -math.inf))

    def test_invalid_label(self):
        with self.assertRaises(ValueError):
            prefix_scores([[math.log(.5), math.log(.5)]], [0])


class IncrementalTest(unittest.TestCase):
    def test_incremental_matches_reference(self):
        from training.evaluation.ctc_prefix import IncrementalPrefixScorer
        logs = [[math.log(x) for x in row] for row in
                [[.2, .5, .3], [.6, .1, .3], [.1, .4, .5], [.25, .5, .25]]]
        scorer = IncrementalPrefixScorer(logs)
        for length in range(6):
            for pref in itertools.product((1, 2), repeat=length):
                state = scorer.append(scorer.root, pref)
                a, b = prefix_scores(logs, pref)
                self.assertAlmostEqual(math.exp(state.log_prefix), math.exp(a), places=12)
                self.assertAlmostEqual(math.exp(state.log_exact), math.exp(b), places=12)

    def test_beta_zero_and_eos(self):
        from training.evaluation.ctc_prefix import IncrementalPrefixScorer, fused_score
        scorer = IncrementalPrefixScorer([[math.log(.5), math.log(.5)]] * 2)
        state = scorer.extend(scorer.root, 1)
        self.assertEqual(fused_score(-2.0, state, 0), -2.0)
        self.assertAlmostEqual(fused_score(-2.0, state, .3, eos=True), -2.0 + .3 * state.log_exact)
        impossible = scorer.extend(state, 1)
        self.assertEqual(fused_score(-2.0, impossible, 0), -2.0)
        self.assertEqual(fused_score(-2.0, impossible, .3), -math.inf)

    def test_multi_label_append_and_state_owner(self):
        from training.evaluation.ctc_prefix import IncrementalPrefixScorer
        logs = [[math.log(1/3)] * 3] * 3
        scorer = IncrementalPrefixScorer(logs)
        state = scorer.append(scorer.root, [1, 2])
        self.assertEqual(state, scorer.extend(scorer.extend(scorer.root, 1), 2))
        other = IncrementalPrefixScorer(logs)
        with self.assertRaises(ValueError):
            other.extend(state, 1)
        with self.assertRaises(ValueError):
            scorer.extend(state, 3)
