import unittest
import torch
from torch import nn
from models.av_asr import VideoProjector, VideoLoRALinear
import av_asr

class TestVideoProjector(unittest.TestCase):
    def test_legacy_import(self):
        self.assertIs(av_asr.VideoProjector, VideoProjector)
        self.assertIs(av_asr.VideoLoRALinear, VideoLoRALinear)

    def test_length_hidden_and_gradient(self):
        p=VideoProjector()
        x=torch.randn(1,25,768)
        y=p(x)
        self.assertEqual(y.shape,(1,13,1024))
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(p.out[-1].weight.grad).all())
    def test_invalid(self):
        with self.assertRaises(ValueError):VideoProjector()(torch.empty(1,0,768))
    def test_lora_audio_bypass(self):
        orig=nn.Linear(8,16); lora=VideoLoRALinear(orig,rank=2)
        x=torch.randn(1,5,8)
        want=orig(x)
        with torch.no_grad():lora.b.fill_(.123)
        self.assertTrue(torch.equal(lora(x),want))
        lora.active=True
        self.assertFalse(torch.equal(lora(x),want))
        lora(x).sum().backward()
        self.assertIsNone(orig.weight.grad)
        self.assertTrue(torch.isfinite(lora.a.grad).all())

if __name__=='__main__':unittest.main()
