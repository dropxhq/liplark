import unittest
import torch
from training.experiments.cif_query import Count, integrate, CIFQueryBridge
class CIFQueryTests(unittest.TestCase):
 def test_mass_and_count(self):
  y=torch.randn(1,7,512);a=torch.tensor([[.4,.7,.2,.9,.3,.6,.1]])
  q,c,w=integrate(y,a)
  self.assertEqual(q.shape,(1,3,512))
  self.assertTrue(torch.allclose(w.sum(-1),torch.ones(3),atol=1e-5))
  self.assertTrue((c[1:]>c[:-1]).all())
 def test_matched_arms(self):
  c=Count();w=torch.randn(9,768);b=torch.randn(9);f=torch.randn(1,18,768)
  torch.manual_seed(10);a=CIFQueryBridge("A",c,w,b);torch.manual_seed(10);z=CIFQueryBridge("B",c,w,b)
  self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in z.parameters()))
  self.assertTrue(all(torch.equal(t,z.state_dict()[k]) for k,t in a.state_dict().items()))
  out=a(f);out2=z(f);self.assertEqual(out.shape,out2.shape)
  self.assertEqual(a.metrics["count"],z.metrics["count"]);self.assertEqual(z.metrics["memory"],18);self.assertEqual(a.metrics["memory"],a.metrics["count"])
  out2.square().mean().backward();self.assertTrue(z.cross.in_proj_weight.grad.abs().sum()>0);self.assertTrue(all(p.grad is None for p in z.count.parameters()))
if __name__=="__main__":unittest.main()
