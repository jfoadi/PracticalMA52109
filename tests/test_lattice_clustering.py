###
## cluster_maker - tests for the lattice clustering algorithms
## Evgenii Kondratenko - University of Bath
## December 2026
###

"""
Unit tests for auto_kmeans, robust_kmeans, affinity_propagation and
destretch_clustering in cluster_maker/algorithms.py, for
adjusted_rand_index in evaluation.py and for distort_clusters in
dataframe_builder.py.

The data are Gaussian blobs on a regular grid, the kind of pattern the
algorithms were written for, generated from a fixed seed; one test also
stretches the grid with a linear map.

Run from the project root:
    python -m unittest discover -s tests -v
"""

import os
import tempfile
import unittest

import matplotlib

matplotlib.use("Agg")  # no figure windows during tests

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker import (
    adjusted_rand_index,
    affinity_propagation,
    auto_kmeans,
    destretch_clustering,
    distort_clusters,
    robust_kmeans,
    run_clustering,
    simulate_data,
)


def make_grid(n_side: int = 3, spacing: float = 1.0, std: float = 0.1, n_per_blob: int = 40):
    """Blobs on an n_side x n_side square grid; returns (X, true_labels)."""
    rng = np.random.RandomState(0)
    centres = np.array([[i * spacing, j * spacing] for i in range(n_side) for j in range(n_side)])
    X = np.vstack([c + rng.normal(0.0, std, size=(n_per_blob, 2)) for c in centres])
    y = np.repeat(np.arange(len(centres)), n_per_blob)
    return X, y


def make_stretched_grid(stretch: float = 4.0, angle_deg: float = 30.0, spacing: float = 6.0):
    """3 x 4 grid of unit-std blobs built with simulate_data, then stretched along angle_deg."""
    centres = pd.DataFrame([[i * spacing, j * spacing] for i in range(3) for j in range(4)],
                           columns=["x", "y"])
    data = simulate_data(centres, n_points=960, cluster_std=1.0, random_state=0)
    a = np.radians(angle_deg)
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    stretch_map = rotation @ np.diag([stretch, 1.0]) @ rotation.T
    return data[["x", "y"]].to_numpy() @ stretch_map.T, data["true_cluster"].to_numpy()


class TestLatticeClustering(unittest.TestCase):
    """Tests that the new algorithms recover lattice patterns and fit the package."""

    def setUp(self):
        self.X, self.y = make_grid()

    # Detects: a wrong number of clusters or blobs merged/split on a 3 x 3 grid.
    # Why it matters: this is the task the algorithms exist for, and neither
    # method is told the number of clusters.
    def test_both_methods_recover_a_grid_without_being_given_k(self):
        for name, method in [("auto_kmeans", auto_kmeans), ("affinity_propagation", affinity_propagation)]:
            with self.subTest(method=name):
                labels, centroids = method(self.X)
                self.assertEqual(len(centroids), 9)
                self.assertAlmostEqual(adjusted_rand_index(self.y, labels), 1.0)

    # Detects: output that breaks the (labels, centroids) contract of kmeans.
    # Why it matters: compute_inertia, plot_clusters_2d and run_clustering
    # rely on labels 0..k-1 and on one centroid per cluster.
    def test_output_matches_the_kmeans_contract(self):
        labels, centroids = robust_kmeans(self.X, 9, random_state=1)
        self.assertEqual(labels.shape, (len(self.X),))
        np.testing.assert_array_equal(np.unique(labels), np.arange(9))
        for c in range(9):
            np.testing.assert_allclose(centroids[c], self.X[labels == c].mean(axis=0))

    # Detects: the preference parameter having no effect or the wrong sign.
    # Why it matters: it is the user's control over how many clusters
    # affinity propagation finds.
    def test_lower_preference_gives_fewer_clusters(self):
        _, default_centroids = affinity_propagation(self.X)
        _, coarse_centroids = affinity_propagation(self.X, preference=-50.0)
        self.assertLess(len(coarse_centroids), len(default_centroids))

    # Detects: a stretched grid clustered on raw coordinates, or a wrong
    # estimate of the stretch. Why it matters: blobs elongated by a shared
    # linear map are split or merged unless the stretch is undone first.
    def test_destretch_recovers_a_stretched_grid_and_its_stretch(self):
        X, y = make_stretched_grid(stretch=4.0)
        labels, centroids, info = destretch_clustering(X, return_info=True)
        self.assertEqual(len(centroids), 12)
        self.assertGreaterEqual(adjusted_rand_index(y, labels), 0.95)
        self.assertAlmostEqual(info["stretch"], 4.0, delta=0.4)
        raw_labels, _ = affinity_propagation(X)
        self.assertLess(adjusted_rand_index(y, raw_labels), adjusted_rand_index(y, labels))

    # Detects: spacing_factor or stretch applied wrongly (clusters not moved
    # closer, blobs squashed, wrong axis stretched) or a bad factor accepted.
    # Why it matters: the robustness experiment builds its harder data sets
    # with this function, so its results are only meaningful if it does
    # exactly what its docstring says.
    def test_distort_clusters_moves_clusters_closer_and_stretches(self):
        def means(data):
            return np.array([data[self.y == c].mean(axis=0) for c in range(9)])

        def spread(data, axis):
            return np.mean([data[self.y == c][:, axis].std() for c in range(9)])

        closer = distort_clusters(self.X, self.y, spacing_factor=0.5)
        original, moved = means(self.X), means(closer)
        for i, j in [(0, 1), (0, 4), (2, 8)]:
            self.assertAlmostEqual(np.linalg.norm(moved[i] - moved[j]),
                                   0.5 * np.linalg.norm(original[i] - original[j]))
        self.assertAlmostEqual(spread(closer, 0), spread(self.X, 0))
        self.assertAlmostEqual(spread(closer, 1), spread(self.X, 1))

        stretched = distort_clusters(self.X, self.y, stretch=3.0, angle_deg=0.0)
        self.assertAlmostEqual(spread(stretched, 0), 3.0 * spread(self.X, 0))
        self.assertAlmostEqual(spread(stretched, 1), spread(self.X, 1))

        with self.assertRaisesRegex(ValueError, "spacing_factor"):
            distort_clusters(self.X, self.y, spacing_factor=0.0)

    # Detects: invalid input accepted silently or with an unclear error.
    # Why it matters: the package raises TypeError for wrong types and
    # ValueError for wrong values, with the bad value in the message.
    def test_invalid_input_raises_clear_errors(self):
        with self.assertRaises(TypeError):
            auto_kmeans(self.X.tolist())
        X_nan = self.X.copy()
        X_nan[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "missing or infinite"):
            affinity_propagation(X_nan)
        with self.assertRaisesRegex(TypeError, "True"):
            robust_kmeans(self.X, True)
        with self.assertRaisesRegex(ValueError, "damping"):
            affinity_propagation(self.X, damping=1.0)

    # Detects: the new algorithm names missing from the high-level interface.
    # Why it matters: run_clustering is the package's main entry point.
    def test_run_clustering_accepts_the_new_algorithms(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "grid.csv")
            pd.DataFrame(self.X, columns=["x", "y"]).to_csv(path, index=False)
            for algorithm in ("auto_kmeans", "affinity_propagation", "destretch"):
                with self.subTest(algorithm=algorithm):
                    result = run_clustering(path, ["x", "y"], algorithm=algorithm, random_state=0)
                    self.assertEqual(len(result["centroids"]), 9)
                    plt.close(result["fig_cluster"])


if __name__ == "__main__":
    unittest.main()
