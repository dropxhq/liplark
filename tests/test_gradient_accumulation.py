import unittest
import torch
from training.experiments.gradient_accumulation import AccumulationSchedule
class AccumulationTest(unittest.TestCase):
    def test_tail(self):
        s=AccumulationSchedule(5,2)
        self.assertEqual([s.scale(i) for i in range(5)],[.5,.5,.5,.5,1.])
        self.assertEqual([i for i in range(5) if s.ends(i)],[1,3,4])
        self.assertEqual(s.optimizer_steps,3)
        self.assertFalse(s.checkpoint_boundary(3))
        self.assertEqual(s.completed_updates(5),3)
    def test_actual_gradient_and_optimizer_equivalence(self):
        torch.manual_seed(1)
        a=torch.nn.Linear(3,2);b=torch.nn.Linear(3,2);b.load_state_dict(a.state_dict())
        x=torch.randn(5,3);y=torch.randn(5,2)
        oa=torch.optim.AdamW(a.parameters(),lr=.01);ob=torch.optim.AdamW(b.parameters(),lr=.01)
        s=AccumulationSchedule(len(x),2)
        for i in range(len(x)):
            if s.begins(i):oa.zero_grad(set_to_none=True);start,end=s.group(i);before=a.weight.detach().clone()
            (((a(x[i:i+1])-y[i:i+1])**2).mean()*s.scale(i)).backward()
            if not s.ends(i):self.assertTrue(torch.equal(before,a.weight))
            else:
                torch.nn.utils.clip_grad_norm_(a.parameters(),1.0);oa.step()
                ob.zero_grad(set_to_none=True);((b(x[start:end])-y[start:end])**2).mean().backward()
                torch.nn.utils.clip_grad_norm_(b.parameters(),1.0);ob.step()
                for pa,pb in zip(a.parameters(),b.parameters()):torch.testing.assert_close(pa,pb,atol=1e-7,rtol=1e-6)
        self.assertEqual(int(oa.state[a.weight]["step"]),3)
        self.assertEqual(int(ob.state[b.weight]["step"]),3)
    def test_resume(self):
        s=AccumulationSchedule(6336,4)
        self.assertEqual(s.completed_updates(6336),1584)
        self.assertEqual(s.completed_updates(32),8)
        with self.assertRaises(ValueError):s.completed_updates(33)
if __name__=="__main__":unittest.main()
