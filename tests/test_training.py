import io
import tempfile
import unittest
import wave
import zipfile
from pathlib import Path

from training.datasets.audio import read_pcm16_prefix
from training.evaluation.cer import corpus_metrics, edit_distance, normalize


class TrainingTests(unittest.TestCase):
    def test_normalization_and_distance(self):
        self.assertEqual(normalize("Ａ，你 好！"), "A你好")
        self.assertEqual(edit_distance("你好", "您好"), 1)
        self.assertEqual(edit_distance("", "你好"), 2)

    def test_corpus_weighted_and_empty(self):
        m = corpus_metrics([("你好", "您好"), ("再见", "再见")])
        self.assertEqual(m["cer_percent"], 25)
        self.assertEqual(m["exact"], 1)
        m = corpus_metrics([("", "你好")])
        self.assertIsNone(m["cer_percent"])
        self.assertEqual(m["empty_ref_nonempty"], 1)

    def test_pcm_prefix(self):
        b = io.BytesIO()
        with wave.open(b, "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            w.writeframes(bytes(range(12)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audio.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("audio.wav", b.getvalue())
            self.assertEqual(read_pcm16_prefix(path, max_frames=2), bytes(range(4)))


if __name__ == "__main__":
    unittest.main()
