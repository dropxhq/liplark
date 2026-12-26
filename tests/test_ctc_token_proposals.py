import math
import unittest
import numpy as np
from training.evaluation.ctc_prefix import IncrementalPrefixScorer
from training.evaluation.ctc_token_proposals import next_masses
class ProposalsTest(unittest.TestCase):
    def test_masses_match_reference_dp_including_repeats(self):
        p=np.array([[.2,.6,.2],[.5,.1,.4],[.25,.5,.25],[.5,.4,.1]])
        s=IncrementalPrefixScorer(np.log(p).tolist())
        for labels in [(),(1,),(1,1),(2,1),(1,2,1),(1,1,1)]:
            state=s.append(s.root,labels)
            masses=next_masses(p,state)
            exact=np.array([math.exp(s.extend(state,i).log_prefix) for i in [1,2]])
            if exact.sum()>0:
                np.testing.assert_allclose(masses[1:]/masses[1:].sum(),exact/exact.sum(),rtol=1e-12,atol=1e-12)
            else:self.assertEqual(masses.sum(),0.)
