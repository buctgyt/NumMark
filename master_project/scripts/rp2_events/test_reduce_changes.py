import unittest
import numpy as np
from reduce_changes import select_edits


class ReductionTests(unittest.TestCase):
    def test_minimum_edits_on_exhaustively_small_example(self):
        # Four coordinates, two bits. One best edit per bit suffices; low-gain
        # edits are deliberately listed first to catch selection by input order.
        x = np.array([100]*4, np.int16)
        bits = np.array([0, 0, 1, 1])
        base = np.zeros(4)
        scores = np.array([[.1, .9, -.1, -.9], [0., 0., 0., 0.]])
        out, log = select_edits(x, bits, base, scores, np.ones((2,4),bool), np.array([1.,-1.]), np.array([.4,.4]))
        self.assertEqual(log['changed'], 2)
        self.assertEqual(log['unmet_bits'], [])
        np.testing.assert_array_equal(out, [100,99,100,99])

    def test_infeasible_margin_is_not_silent_success(self):
        _, log = select_edits(np.array([100],np.int16), np.array([0]), np.array([0.]), np.array([[.2],[.1]]),
                              np.ones((2,1),bool), np.array([1.]), np.array([.3]))
        self.assertEqual(log['changed'], 1)
        self.assertEqual(log['unmet_bits'], [0])

    def test_alternative_direction_after_rejected_best_and_one_edit_only(self):
        calls=[]
        def accept(i,d,e):
            calls.append(d)
            return d == 1
        out,log=select_edits(np.array([100],np.int16),np.array([0]),np.array([0.]),np.array([[.9],[.8]]),
                             np.ones((2,1),bool),np.array([1.]),np.array([.5]),accept,np.zeros((2,1)))
        self.assertEqual(calls,[0,1]);self.assertEqual(out[0],101);self.assertEqual(log['changed'],1)

    def test_already_sufficient_host_gets_no_unnecessary_changes(self):
        out,log=select_edits(np.array([100],np.int16),np.array([0]),np.array([.8]),np.array([[.9],[.9]]),
                             np.ones((2,1),bool),np.array([1.]),np.array([.5]))
        self.assertEqual(log['changed'],0);self.assertEqual(out[0],100)


if __name__ == '__main__':unittest.main()
