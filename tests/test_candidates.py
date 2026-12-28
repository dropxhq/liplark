import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from models.cnvsrc import Recognizer
from runtime.service import Service
from runtime.utterance import recognize_segment


class CandidateTests(unittest.TestCase):
    def model(self, sequences):
        model = Recognizer.__new__(Recognizer)
        model.tokens = ["<blank>", "你", "好", "吗", "▁", "<eos>"]
        model.net = SimpleNamespace(encoder=lambda *_: ([None], None))
        model.search = Mock(return_value=[
            SimpleNamespace(yseq=torch.tensor([5, *ids, 5])) for ids in sequences
        ])
        return model

    def test_rank_dedup_limit_and_legacy(self):
        model = self.model([[], [1, 2], [4, 1, 2], [1], [2], [3]])
        self.assertEqual(model.candidates([0]), ["你好", "你", "好"])
        self.assertEqual(model([0]), "你好")
        self.assertEqual(self.model([])([0]), "")

    def test_one_search_and_one_final_with_session(self):
        model = self.model([[1, 2], [1], [1, 2, 3]])
        events = []

        def run(source, model, stop, cancel, emit, metrics):
            frames = ((i / 25, (np.zeros((8, 8)), i % 2)) for i in range(25))
            recognize_segment(frames, lambda x: x, model, stop, cancel, emit, metrics)

        def output(session, seq, kind, text, **extra):
            events.append((session, seq, kind, text, extra))

        service = Service(model, output, run)
        service.command("start", "s")
        service.thread.join(5)
        self.assertEqual(events, [
            ("s", 1, "final", "你好", {"alternatives": ["你", "你好吗"]}),
            ("s", 2, "idle", "", {}),
        ])
        model.search.assert_called_once()

    def test_empty_search_rejects_input(self):
        events = []
        frames = ((i / 25, (i, i % 2)) for i in range(10))
        recognize_segment(frames, lambda x: x, self.model([]), threading.Event(),
                          threading.Event(), lambda kind, _: events.append(kind), {})
        self.assertEqual(events, ["empty"])
