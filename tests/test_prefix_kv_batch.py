import math
import unittest
from training.evaluation.prefix_kv_batch import BatchPrefixCache
from training.evaluation.ctc_qwen_beam import search
from training.evaluation.ctc_prefix import IncrementalPrefixScorer
from test_ctc_qwen_beam import mapper

class BatchTests(unittest.TestCase):
    def test_duplicate_parent_and_reorder(self):
        calls=[]
        def extend(cache,indices,tokens):
            calls.append((indices,tokens))
            result=[cache[i]+[t] for i,t in zip(indices,tokens)]
            return result,result
        p=BatchPrefixCache(lambda:([[]],[[]]),extend,lambda ids,lp,k:tuple(lp))
        self.assertEqual(p([()],4),{():()})
        self.assertEqual(p([(2,),(1,)],4),{(2,):(2,),(1,):(1,)})
        self.assertEqual(p([(1,7),(1,8),(2,9)],4),{(1,7):(1,7),(1,8):(1,8),(2,9):(2,9)})
        self.assertEqual(p([(2,9,0)],4),{(2,9,0):(2,9,0)})
        self.assertEqual(calls,[([0,0],[2,1]),([1,1,0],[7,8,9]),([2],[0])])
        with self.assertRaises(ValueError):
            p([(1,7,0,0)],4)
    def test_batch_search_matches_reference(self):
        m=mapper(b"\xe4",b"\xbd\xa0","好".encode())
        scorer=IncrementalPrefixScorer([[math.log(.05),math.log(.45),math.log(.45),math.log(.05)]]*4)
        def options(ids):
            if not ids:return [(0,math.log(.5)),(2,math.log(.4)),(99,math.log(.1))]
            if ids==(0,):return [(1,math.log(.8)),(99,math.log(.2))]
            return [(99,math.log(.9)),(2,math.log(.1))]
        for beta in (0.,.1,.3):
            def extend(cache,indices,tokens):
                state=[cache[i]+(t,) for i,t in zip(indices,tokens)]
                return state,[options(s) for s in state]
            p=BatchPrefixCache(lambda:([()],[options(())]),extend,lambda ids,lp,k:lp[:k])
            args=(m,scorer,{"你":1,"好":2,"<unk>":3},{99})
            kw=dict(beta=beta,beam_width=4,candidate_k=3,max_steps=4)
            a=search(lambda ids,k:options(ids)[:k],*args,**kw)
            b=search(None,*args,batch_topk=p,**kw)
            self.assertEqual(a,b)
            self.assertTrue(b[0].finished)
    def test_missing_prefix_fails_closed(self):
        m=mapper(b'a')
        scorer=IncrementalPrefixScorer([[math.log(.5), math.log(.5)]])
        with self.assertRaises(ValueError):
            search(None,m,scorer,{"<unk>":1},{99},beta=0.,batch_topk=lambda live,k:{})
