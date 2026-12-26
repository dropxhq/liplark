import math
import unittest
from training.evaluation.ctc_prefix import IncrementalPrefixScorer
from training.evaluation.ctc_qwen_beam import ByteLevelTokens, bytelevel_inverse, search

def mapper(*raw):
    forward = {v:k for k,v in bytelevel_inverse().items()}
    return ByteLevelTokens(dict(model=dict(type="BPE",vocab={
        "".join(forward[x] for x in r):i for i,r in enumerate(raw)
    }),decoder=dict(type="ByteLevel"),added_tokens=[]))

class BeamTest(unittest.TestCase):
    def test_partial_utf8_and_multichar_token(self):
        m=mapper(b"\xe4",b"\xbd\xa0","好呀".encode())
        text,pending=m.append("",b"",0)
        self.assertEqual((text,pending),("",b"\xe4"))
        text,pending=m.append(text,pending,1)
        self.assertEqual((text,pending),("你",b""))
        self.assertEqual(m.append(text,pending,2),("你好呀",b""))
        self.assertIsNone(m.append("",b"",1))

    def test_prefix_changes_qwen_ranking_and_beta_zero(self):
        m=mapper("你".encode(),"好".encode())
        s=IncrementalPrefixScorer([[math.log(x) for x in [.03,.1,.82,.05]]])
        def topk(ids,k):
            return [(0,math.log(.55)),(1,math.log(.44)),(99,math.log(.01))] if not ids else [(99,0.)]
        kw=dict(beam_width=2,candidate_k=3,max_steps=3)
        a,_=search(topk,m,s,{"你":1,"好":2,"<unk>":3},{99},beta=0,**kw)
        b,_=search(topk,m,s,{"你":1,"好":2,"<unk>":3},{99},beta=.3,**kw)
        self.assertEqual(a.text,"你")
        self.assertEqual(b.text,"好")
        self.assertTrue(a.finished and b.finished)
        self.assertEqual(b.tokens,(1,))

    def test_pending_eos_rejected_and_unknown_consumes_label(self):
        m=mapper(b"\xe4",b"\xbd\xa0")
        s=IncrementalPrefixScorer([[math.log(.5),math.log(.5)]])
        def topk(ids,k):
            return {():[(0,0.)],(0,):[(99,math.log(.9)),(1,math.log(.1))],(0,1):[(99,0.)]}[ids]
        b,c=search(topk,m,s,{"<unk>":1},{99},beta=.3,max_steps=3)
        self.assertTrue(b.finished)
        self.assertEqual(b.state.labels,(1,))
        self.assertEqual(c["pending_eos"],1)

    def test_punctuation_cannot_loop(self):
        m=mapper(b".",b" ")
        s=IncrementalPrefixScorer([[0.]])
        b,c=search(lambda ids,k:[(0,0.)],m,s,{"<unk>":1},{99},beta=0,max_steps=5)
        self.assertIsNone(b)
        self.assertEqual(c["invisible_limit"],1)
