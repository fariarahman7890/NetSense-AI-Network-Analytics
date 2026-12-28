import unittest
import numpy as np
from netsense import simulate, features, evaluate


class Network(unittest.TestCase):
    def test_future_does_not_change_features(self):
        x,_ = simulate()
        before = features(x)
        x[100:] = 0
        np.testing.assert_array_equal(features(x)[:69],before[:69])

    def test_alignment(self):
        x,_ = simulate()
        np.testing.assert_array_equal(features(x)[:,0], x[31:-1,0])

    def test_signal(self):
        result = evaluate(31)
        self.assertGreater(result['after_arrival']['recall'], .9)
        self.assertLess(result['ridge']['mae_ms'], result['persistence']['mae_ms'])
