###
## cluster_maker
## Test suite for mst_clustering in algorithms.py
###

import unittest

import numpy as np

from cluster_maker.algorithms import mst_clustering, minimum_spanning_tree


def make_lattice(rows, cols, shear=0.3, spread=0.08, n_points=60, seed=0):
    """Blobs on a sheared lattice with spacing 1, plus their true labels."""
    rng = np.random.default_rng(seed)
    points, labels = [], []
    for i in range(rows):
        for j in range(cols):
            centre = np.array([j + shear * i, i])
            points.append(centre + rng.normal(0, spread, (n_points, 2)))
            labels += [i * cols + j] * n_points
    return np.vstack(points), np.array(labels)


def same_partition(labels_a, labels_b):
    """True if two labellings group the points identically."""
    pairs = set(zip(labels_a, labels_b))
    return len(pairs) == len(set(labels_a)) == len(set(labels_b))


class TestMinimumSpanningTree(unittest.TestCase):

    def test_tree_size_and_length(self):
        """A tree on n points has n - 1 edges; a unit square's MST is 3."""
        X = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        edges, lengths = minimum_spanning_tree(X)
        self.assertEqual(edges.shape, (3, 2))
        self.assertAlmostEqual(lengths.sum(), 3.0)


class TestMstClustering(unittest.TestCase):

    def test_finds_lattice_clusters_automatically(self):
        """The number of clusters and the groups are recovered with no k."""
        X, truth = make_lattice(3, 4)
        labels, centroids = mst_clustering(X)
        self.assertEqual(len(centroids), 12)
        self.assertTrue(same_partition(labels, truth))

    def test_elongated_clusters(self):
        """Clusters stretched along one axis are kept whole."""
        X, truth = make_lattice(2, 3, spread=0.05)
        X[:, 1] *= 4  # stretch vertically; gaps stay wider than blobs
        labels, _ = mst_clustering(X)
        self.assertTrue(same_partition(labels, truth))

    def test_given_number_of_clusters(self):
        """A requested n_clusters is respected."""
        X, truth = make_lattice(2, 3)
        labels, centroids = mst_clustering(X, n_clusters=6)
        self.assertEqual(centroids.shape, (6, 2))
        self.assertTrue(same_partition(labels, truth))

    def test_outlier_is_absorbed(self):
        """A far-away point joins a cluster instead of forming its own."""
        X, _ = make_lattice(2, 2)
        X = np.vstack([X, [[10.0, 10.0]]])
        labels, _ = mst_clustering(X)
        self.assertEqual(labels.max() + 1, 4)

    def test_identical_points_give_one_cluster(self):
        """Data with no structure is returned as a single cluster."""
        labels, centroids = mst_clustering(np.ones((20, 2)))
        self.assertTrue(np.all(labels == 0))
        self.assertEqual(centroids.shape, (1, 2))

    def test_invalid_input(self):
        """Bad inputs raise clear errors."""
        X, _ = make_lattice(2, 2)
        with self.assertRaises(TypeError):
            mst_clustering(X.tolist())
        with self.assertRaises(ValueError):
            mst_clustering(np.arange(5.0))
        with self.assertRaises(ValueError):
            mst_clustering(X, n_clusters=0)
        with self.assertRaises(ValueError):
            mst_clustering(X, n_clusters=50)


if __name__ == "__main__":
    unittest.main(verbosity=2)
