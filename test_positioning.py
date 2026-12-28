import unittest
import numpy as np
from positioning import fingerprint, locate, experiment


class Localization(unittest.TestCase):
    def test_missing_signals(self):
        xy = np.array([[0,0], [10,5]])
        radio = fingerprint(xy)
        self.assertIsNone(locate(np.array([1]+[np.nan]*4), radio, xy))
        np.testing.assert_array_equal(locate(radio[1],radio,xy,1),xy[1])

    def test_paired_coverage(self):
        rows = experiment(2)
        self.assertEqual(rows[0]["valid"],360)
        for a,b in zip(rows[::2],rows[1::2]):
            self.assertEqual(a["valid"],b["valid"])
        self.assertEqual(sorted(r["valid"] for r in rows),[r["valid"] for r in rows[::-1]])
