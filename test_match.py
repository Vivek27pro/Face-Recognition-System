import unittest
import numpy as np
from match import compare, make_reference


class Comparison(unittest.TestCase):
    def test_scores(self):
        a, b = np.eye(128)[:2]
        ref = make_reference(np.array([a, a]))
        self.assertEqual(compare(a, ref)[1], 1)
        self.assertEqual(compare(b, ref)[0], "No match")

    def test_invalid(self):
        with self.assertRaises(ValueError):
            make_reference(np.zeros((2, 128)))
