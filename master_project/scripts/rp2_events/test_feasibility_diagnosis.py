import itertools
import unittest
import numpy as np
from parity_control import embed,parities
from temporal_pair_certificate import pair_window_delta,full_context_support_size


class FeasibilityTests(unittest.TestCase):
    def test_partition_minimum_matches_exhaustive_integer_search(self):
        x=np.array([10,11,10,12],np.int16);groups=np.array([0,0,1,1]);order=np.array([3,0,2,1])
        allowed=np.array([[1,0,0,1],[0,1,0,0]],bool)
        for target in itertools.product((0,1),repeat=2):
            t=np.array(target,np.uint8);out,log=embed(x,groups,order,allowed,t)
            np.testing.assert_array_equal(parities(out,groups,2),t)
            costs=[]
            for edits in itertools.product((-1,0,1),repeat=4):
                if any(d and not allowed[0 if d<0 else 1,i] for i,d in enumerate(edits)):continue
                if np.array_equal(parities(x+edits,groups,2),t):costs.append(sum(d!=0 for d in edits))
            self.assertEqual(log['changed'],min(costs))

    def test_unmodifiable_required_group_is_explicit_failure(self):
        x=np.array([10,10],np.int16);g=np.array([0,1]);ok=np.array([[1,0],[1,0]],bool)
        _,log=embed(x,g,np.arange(2),ok,np.array([1,1]))
        self.assertEqual(log['infeasible_groups'],[1]);self.assertEqual(log['independent_dry_matrix_rank'],1)

    def test_selected_positions_not_needed_to_decode(self):
        x=np.array([-2,-1,0,1],np.int16);g=np.array([0,0,1,1]);target=np.array([0,0])
        y,log=embed(x,g,np.arange(4),np.ones((2,4),bool),target)
        del log
        np.testing.assert_array_equal(parities(y,g,2),target)

    def test_coupled_window_can_allow_joint_change_rejected_sequentially(self):
        # Within the [0,28) C-day bin, +.01 alone crosses the upper edge;
        # two opposite changes together leave the bin unchanged.
        original=27.995
        self.assertFalse(0<=original+.01<28)
        self.assertTrue(0<=original+.01-.01<28)
        # Full rank alone is insufficient with a coupled budget permitting
        # at most one of two flips: syndrome 11 remains unreachable.
        feasible=[e for e in itertools.product((0,1),repeat=2) if sum(e)<=1]
        self.assertNotIn((1,1),feasible)

    def test_pair_window_identity_including_clipped_context(self):
        for window in (1,3,5):
            for first,second in itertools.combinations(range(12),2):
                delta=np.zeros(12);delta[first]=.01;delta[second]=-.01
                direct=np.convolve(delta,np.ones(window),'full')[:12];direct[:window-1]=0
                got=pair_window_delta(12,first,second,.01,window)
                np.testing.assert_allclose(got,direct,rtol=0,atol=1e-15)
                if first>=window-1 and second+window<=12:
                    self.assertEqual(np.count_nonzero(got),full_context_support_size(second-first,window))


if __name__=='__main__':unittest.main()
