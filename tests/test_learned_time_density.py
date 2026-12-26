import unittest,torch
from training.evaluation.learned_time_density import TimeDensity,adaptive_interpolate
from torch.nn import functional as F
class DensityTest(unittest.TestCase):
    def test_zero_initialization_and_gradient(self):
        torch.manual_seed(43)
        f=torch.randn(1,19,768);y=torch.randn(1,19,16);n=11
        h=TimeDensity()
        out=adaptive_interpolate(y,h(f),n)
        self.assertTrue(torch.equal(out,F.interpolate(y.transpose(1,2),size=n,mode="linear",align_corners=False).transpose(1,2)))
        out.square().mean().backward()
        self.assertGreater(float(h.net[-1].weight.grad.norm()),0.)
        self.assertTrue(torch.isfinite(h.net[-1].weight.grad).all())
