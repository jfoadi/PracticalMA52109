###
## cluster_maker
## Test suite for cluster_agreement in evaluation.py
###

import unittest

import numpy as np

from cluster_maker.evaluation import cluster_agreement


class TestClusterAgreement(unittest.TestCase):

    def test_perfect_match_with_different_numbering(self):
        """Clusters equal to the true groups score 1, whatever the labels."""
        true_labels = np.array([0, 0, 1, 1, 2, 2])
        labels = np.array([2, 2, 0, 0, 1, 1])
        self.assertEqual(cluster_agreement(labels, true_labels), 1.0)

    def test_merged_groups(self):
        """Merging two equal groups leaves half of their points unmatched."""
        true_labels = np.array(["a", "a", "b", "b", "c", "c"])
        labels = np.array([0, 0, 0, 0, 1, 1])
        self.assertAlmostEqual(cluster_agreement(labels, true_labels), 4 / 6)

    def test_invalid_input(self):
        """Empty or mismatched label arrays raise a ValueError."""
        with self.assertRaises(ValueError):
            cluster_agreement(np.array([]), np.array([]))
        with self.assertRaises(ValueError):
            cluster_agreement(np.array([0, 1]), np.array([0, 1, 2]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
