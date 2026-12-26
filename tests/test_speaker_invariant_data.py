import unittest
from training.datasets.speaker_invariant_manifest import rank
from training.datasets.alignment_labels import frame_labels

def item(text,s,e):return dict(text=text,start_time=s,end_time=e)

class DataTests(unittest.TestCase):
    def test_rank_is_stable_and_purpose_scoped(self):
        x=[str(i) for i in range(20)]
        self.assertEqual(rank(x,"split"),rank(reversed(x),"split"))
        self.assertNotEqual(rank(x,"split"),rank(x,"clips"))
    def test_frame_centers_and_repeated_chars(self):
        r=frame_labels("好好。", [item("好",0,.08),item("好",.08,.16)],frames=5,fps=25,audio_seconds=.2)
        self.assertEqual(r["labels"],["好","好","好","好",None])
        self.assertEqual(r["valid_fraction"],1)
    def test_mask_bad_spans(self):
        r=frame_labels("甲乙丙丁",[item("甲",0,.08),item("乙",.04,.12),
             item("丙",.12,.12),item("丁",.16,.24)],frames=5,fps=25,audio_seconds=.2)
        self.assertEqual(r["valid_chars"],0)
        self.assertEqual(r["reasons"],{"overlap_or_nonmonotonic":2,"zero_or_negative_duration":1,"out_of_bounds":1})
    def test_mask_ambiguous_and_mismatch(self):
        r=frame_labels("你好啊",[item("你好",0,.08),item("啊",.08,.16)],frames=5,fps=25,audio_seconds=.2)
        self.assertEqual(r["valid_chars"],1)
        self.assertEqual(r["reasons"],{"multiple_characters_per_span":2})
        r=frame_labels("你好",[item("你",0,.08)],frames=5,fps=25,audio_seconds=.2)
        self.assertEqual(r["reasons"],{"transcript_mismatch":2})
    def test_short_span_not_fabricated(self):
        r=frame_labels("甲",[item("甲",.001,.005)],frames=2,fps=25,audio_seconds=.08)
        self.assertEqual(r["reasons"],{"no_frame_center":1})
