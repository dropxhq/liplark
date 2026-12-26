import unittest
from training.evaluation.prefix_error_attribution import match,bins,summary

class AlignmentTest(unittest.TestCase):
    def test_deterministic_edit_counts(self):
        good,ops=match("你好世界","你坏世")
        self.assertEqual(good,{0,2})
        self.assertEqual(dict(ops),{"del":1,"sub":1})
        self.assertEqual(match("甲甲","甲")[0],{1})
        self.assertEqual(match("", "甲")[1]["ins"],1)
    def test_group_binning_and_pooled_denominator(self):
        rows=[dict(id=str(i),motion=i) for i in range(9)]
        self.assertEqual([len(b) for b in bins(rows,"motion")],[3,3,3])
        r=dict(n=3,combos={"000":1,"010":1,"111":1},
               ops={"ctc":{"sub":2},"beam0":{"sub":1},"fusion":{"del":2}})
        s=summary([r])
        self.assertAlmostEqual(s["all_wrong_percent"],100/3)
        self.assertAlmostEqual(s["ctc_and_fusion_wrong_percent"],200/3)
        self.assertAlmostEqual(s["cer"]["fusion"],200/3)
