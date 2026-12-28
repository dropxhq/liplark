"""Legacy CNVSRC 2023 visual-only recognizer (research baseline)."""
import argparse
import sys
import numpy as np
import torch
import yaml

from runtime.paths import MODELS

class Recognizer:
    def __init__(self):
        root = MODELS / "cnv"
        weights = MODELS / "cnv-multi.pth"
        if not weights.is_file() or not root.is_dir():
            raise SystemExit("请先运行 ./setup-model.sh")
        sys.path.insert(0, str(root))
        from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E

        config = yaml.safe_load((root / "conf/test_cnvsrc-multi.yaml").read_text())
        units = (root / "spm/unigram/unigram5000_units.txt").read_text().splitlines()
        self.tokens = ["<blank>", *(line.split()[0] for line in units), "<eos>"]
        torch.set_num_threads(4)
        self.net = E2E(len(self.tokens), argparse.Namespace(**config["model"]["visual_backbone"]))
        self.net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.net.eval()
        from espnet.nets.batch_beam_search import BatchBeamSearch
        from espnet.nets.scorers.length_bonus import LengthBonus

        scorers = self.net.scorers()
        scorers["length_bonus"] = LengthBonus(len(self.tokens))
        self.search = BatchBeamSearch(
            beam_size=5, vocab_size=len(self.tokens),
            weights={"decoder": 0.7, "ctc": 0.3, "length_bonus": 0.0},
            scorers=scorers, sos=self.net.sos, eos=self.net.eos,
            token_list=self.tokens, pre_beam_score_key="decoder",
        ).eval()

    def __call__(self, frames):
        choices = self.candidates(frames)
        return choices[0] if choices else ""

    @torch.inference_mode()
    def candidates(self, frames):
        video = torch.from_numpy(np.stack(frames)).float().div_(255).sub_(0.421).div_(0.165)
        encoded, _ = self.net.encoder(video[None, :, None], None)
        choices = []
        for hypothesis in self.search(encoded[0]):
            ids = hypothesis.yseq[1:-1].tolist()
            pieces = [self.tokens[i] for i in ids if 0 < i < len(self.tokens) - 1]
            text = "".join(pieces).replace("▁", " ").replace("<unk>", "□").strip()
            if text and text not in choices:
                choices.append(text)
                if len(choices) == 3:
                    break
        return choices
