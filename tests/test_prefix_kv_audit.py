import copy
import unittest
from training.evaluation.prefix_kv_audit import CONFIG,checked_reference,differences,summarize_decisions

class AuditTests(unittest.TestCase):
    def test_token_order_and_probability_error(self):
        a=[(1,-.3),(3,-1.2),(2,-2.)]
        b=[(1,-.3001),(2,-1.2),(3,-2.)]
        s=summarize_decisions(a,b)
        self.assertTrue(s["set_equal"])
        self.assertFalse(s["order_equal"])
        self.assertAlmostEqual(s["max_common_logp_error"],.8)
        self.assertIsNone(summarize_decisions([(1,-2.)],[(2,-2.)])["max_common_logp_error"])

    def test_reference_identity_and_edit_check(self):
        r=dict(index=3,id="sample",condition="real",tag="test",ref="你好",qwen_pred="你好")
        a=dict(pred="你好",tokens=[1,2],finished=True,exhausted=False,
               incomplete_utf8=False,edits=0,stats={},seconds=2.0)
        v=dict(manifest_sha="hash",index=3,id="sample",condition="real",tag="test",
               n=2,config=CONFIG,native_greedy="你好",
               arms=[dict(a,beta=b) for b in CONFIG["beta"]])
        self.assertEqual(checked_reference("hash",r,v),v)
        alt=copy.deepcopy(v);alt["arms"][0]["edits"]=1
        with self.assertRaises(ValueError): checked_reference("hash",r,alt)
        alt=copy.deepcopy(v);alt["index"]=4
        with self.assertRaises(ValueError): checked_reference("hash",r,alt)
        self.assertEqual(differences(v["arms"][0],dict(v["arms"][0],seconds=.1)),[])
        self.assertEqual(differences(v["arms"][0],dict(v["arms"][0],tokens=[1])),["tokens"])
