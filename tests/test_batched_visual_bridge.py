import torch
from training.experiments.batched_visual_bridge import BatchedVisualBridge,padded_contexts

def test_variable_length_bridge_outputs_and_gradients():
    torch.manual_seed(123)
    torch.set_num_threads(2)
    one=BatchedVisualBridge().eval()
    bat=BatchedVisualBridge().eval()
    bat.load_state_dict(one.state_dict())
    f=[torch.randn(1,n,768) for n in (7,25,80,130)]
    outputs=[one(x) for x in f]
    batched=bat.forward_batch(f)
    for a,b in zip(outputs,batched):
        torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-4)
    sum(o.square().mean() for o in outputs).backward()
    sum(o.square().mean() for o in batched).backward()
    for a,b in zip(one.parameters(),bat.parameters()):
        assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()
        torch.testing.assert_close(a.grad,b.grad,atol=2e-5,rtol=2e-3)

def test_padded_context_extracts_exact_last_tokens():
    c=[torch.arange(n*3).reshape(1,n,3).float() for n in (5,10,3)]
    x,mask,pos,row,col=padded_contexts(c,[3,2,2])
    assert mask.sum(1).tolist()==[5,10,3]
    assert row.tolist()==[0,0,0,1,1,2,2]
    assert col.tolist()==[2,3,4,8,9,1,2]
    assert torch.equal(x[row,col],torch.cat([c[0][0,-3:],c[1][0,-2:],c[2][0,-2:]]))
    assert pos[0,:5].tolist()==list(range(5))
