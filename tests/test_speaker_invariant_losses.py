import unittest
import torch
from training.experiments.speaker_invariant_losses import (
    reverse_gradient,masked_stats,SpeakerAdversary,frame_ce)

class LossTests(unittest.TestCase):
    def test_reversal_only_changes_feature_gradient(self):
        x=torch.tensor([[1.,2.]],requires_grad=True)
        w=torch.tensor([[2.,3.]],requires_grad=True)
        y=(x*w).sum();y.backward()
        gx=x.grad.clone();gw=w.grad.clone()
        x.grad=None;w.grad=None
        z=(reverse_gradient(x,.25)*w).sum()
        self.assertEqual(float(y.detach()),float(z.detach()))
        z.backward()
        self.assertTrue(torch.equal(x.grad,-.25*gx))
        self.assertTrue(torch.equal(w.grad,gw))

    def test_masked_stats_ignore_padded_values(self):
        x=torch.tensor([[[1.,4.],[3.,4.],[float("nan"),float("nan")]]],requires_grad=True)
        valid=torch.tensor([[True,True,False]])
        z=masked_stats(x,valid)
        self.assertTrue(torch.allclose(z[0,:2],torch.tensor([2.,4.])))
        self.assertTrue(torch.isfinite(z).all())
        z.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.equal(x.grad[0,2],torch.zeros(2)))
        with self.assertRaises(ValueError):masked_stats(x,~torch.ones_like(valid))

    def test_adversary_gradients(self):
        torch.manual_seed(42)
        m=SpeakerAdversary(dim=3,hidden=4,speakers=2)
        x=torch.randn(2,5,3,requires_grad=True)
        mask=torch.tensor([[True,True,True,False,False],[True,True,True,True,True]])
        y=torch.tensor([0,1])
        # Compare normal classifier gradients at same model and features.
        loss=torch.nn.functional.cross_entropy(m.classifier(masked_stats(x,mask)),y)
        loss.backward()
        normal=x.grad.clone()
        params=[p.grad.clone() for p in m.parameters()]
        m.zero_grad();x.grad=None
        adv=torch.nn.functional.cross_entropy(m(x,mask,.5),y);adv.backward()
        self.assertTrue(torch.allclose(x.grad,-.5*normal))
        self.assertTrue(all(torch.allclose(p.grad,g) for p,g in zip(m.parameters(),params)))

    def test_frame_ce_and_empty_mask(self):
        x=torch.tensor([[[2.,0.],[0.,2.],[float("nan"),float("nan")]]],requires_grad=True)
        y=torch.tensor([[0,1,-100]])
        mask=torch.tensor([[True,True,False]])
        l,n=frame_ce(x,y,mask)
        self.assertEqual(n,2)
        self.assertTrue(torch.isfinite(l))
        l.backward()
        self.assertTrue(torch.equal(x.grad[0,2],torch.zeros(2)))
        x.grad=None
        l,n=frame_ce(x,y,torch.zeros_like(mask))
        self.assertEqual((float(l.detach()),n),(0.,0))
        l.backward()
        self.assertTrue(torch.equal(x.grad,torch.zeros_like(x)))
