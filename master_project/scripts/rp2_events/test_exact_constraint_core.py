import itertools
import unittest
import numpy as np
import exact_constraint_core as c


class ExactTests(unittest.TestCase):
    def test_majority_cost_exhaustive(self):
        words = np.array(list(itertools.product((0, 1), repeat=6)), np.uint8)
        for original in words:
            for message in itertools.product((0, 1), repeat=2):
                target, cost = c.majority_target(original, np.array(message))
                decoding = (words.reshape(-1, 2, 3).sum(axis=2) >= 2)
                eligible = np.all(decoding == message, axis=1)
                true_cost = np.count_nonzero(words[eligible] != original, axis=1).min()
                self.assertEqual(cost, true_cost)
                np.testing.assert_array_equal(target.reshape(2,3).sum(axis=1)>=2, message)

    def test_retry_resolves_one_pass_failure(self):
        # First positive step violates the upper bound; negative second step
        # makes room. This is the previous real example's mechanism.
        groups = np.array([0,1]); ok = np.array([[0,1],[1,0]],bool)
        matrix = np.array([[1,1]]); lo = np.array([-1]); hi = np.array([0])
        one,_ = c.greedy(3, groups, ok, matrix, lo, hi, retry=False)
        retry,_ = c.greedy(3, groups, ok, matrix, lo, hi)
        self.assertIsNone(one); np.testing.assert_array_equal(retry,[1,-1])

    def test_joint_deadlock_is_not_cured_by_retry(self):
        groups = np.array([0,1]); ok = np.array([[0,1],[1,0]],bool)
        matrix=np.array([[1,1]]); lo=hi=np.array([0])
        edits=c.assignments(2); _,valid=c.masks(edits,ok,matrix,lo,hi)
        costs,_=c.profiles(edits,groups,valid)
        self.assertEqual(costs[3],2)
        for reverse in (False,True):
            for plus in (False,True):
                self.assertIsNone(c.greedy(3,groups,ok,matrix,lo,hi,reverse,plus)[0])

    def test_composition_matches_full_enumeration(self):
        local=c.assignments(3); group=np.array([0,1,0]); allowed=np.ones((2,3),bool)
        matrix=np.ones((1,3),int)
        _,ok1=c.masks(local,allowed,matrix,np.array([0]),np.array([1]))
        _,ok2=c.masks(local,allowed,matrix,np.array([-1]),np.array([0]))
        first,_=c.profiles(local,group,ok1); second,_=c.profiles(local,group,ok2)
        # Every syndrome reachable in these examples; convert other profiles'
        # impossible sentinel to infinity before general composition.
        self.assertTrue((first<4).all() and (second<4).all())
        joint=c.assignments(6)
        valid=(joint[:,:3].sum(axis=1)>=0)&(joint[:,:3].sum(axis=1)<=1)
        valid&=(joint[:,3:].sum(axis=1)>=-1)&(joint[:,3:].sum(axis=1)<=0)
        full,_=c.profiles(joint,np.tile(group,2),valid)
        np.testing.assert_array_equal(full,c.xor_min_convolution(first,second))

    def test_impossible_and_zero_syndrome(self):
        edits=c.assignments(3); groups=np.arange(3)
        _,valid=c.masks(edits,np.zeros((2,3),bool),np.zeros((1,3),int),np.array([0]),np.array([0]))
        cost,choice=c.profiles(edits,groups,valid)
        self.assertEqual(cost[0],0); self.assertTrue((cost[1:]==4).all())
        self.assertTrue((choice[1:]==-1).all())


if __name__ == '__main__': unittest.main()
