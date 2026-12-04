###
## cluster_maker
## Pavlo Shkuropatskyi - University of Bath
## December 2026
## Unit tests for Density Peaks regular-pattern clustering (Task 5)
###

import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker.algorithms import compute_density_peaks, density_peak_clustering
from cluster_maker.interface import run_clustering


class TestDensityPeakClustering(unittest.TestCase):
    """Verify accuracy, automatic k selection, edge cases, and package integration."""

    def tearDown(self) -> None:
        plt.close("all")

    def test_automatic_k_on_sheared_lattice(self) -> None:
        """Auto-detect k=9 on a sheared 3x3 lattice and recover exact cluster sizes."""
        rng = np.random.RandomState(7)
        a1 = np.array([1.0, 0.25])
        a2 = np.array([0.2, 1.0])
        centres = np.array([i * a1 + j * a2 for i in range(3) for j in range(3)])
        X = np.vstack([c + rng.normal(0.0, 0.08, size=(35, 2)) for c in centres])

        labels, centroids = density_peak_clustering(X, k=None)
        self.assertEqual(centroids.shape, (9, 2))
        self.assertEqual(labels.shape, (315,))
        np.testing.assert_array_equal(np.bincount(labels), np.full(9, 35))

    def test_outlier_resilience_and_explicit_k(self) -> None:
        """Isolated outliers must not inflate auto-detected k; explicit k=1 and k=n work."""
        rng = np.random.RandomState(11)
        centres = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]])
        clean = np.vstack([c + rng.normal(0.0, 0.1, size=(40, 2)) for c in centres])
        outliers = np.array([[8.0, 8.0], [-7.0, 6.0]])
        X = np.vstack([clean, outliers])

        labels, centroids = density_peak_clustering(X, k=None)
        self.assertEqual(centroids.shape[0], 4)
        self.assertEqual(len(np.unique(labels)), 4)

        l1, c1 = density_peak_clustering(clean[:10], k=1)
        self.assertTrue(np.all(l1 == 0))
        np.testing.assert_allclose(c1[0], clean[:10].mean(axis=0))

        ln, cn = density_peak_clustering(clean[:5], k=5)
        self.assertEqual(len(np.unique(ln)), 5)
        np.testing.assert_allclose(cn, clean[:5])

    def test_input_validation_errors(self) -> None:
        """Invalid inputs must raise clear TypeError or ValueError exceptions."""
        X_ok = np.array([[0.0, 0.0], [1.0, 1.0], [0.1, 0.1], [1.1, 1.1]])

        with self.assertRaises(TypeError):
            density_peak_clustering([[0.0, 0.0], [1.0, 1.0]])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            density_peak_clustering(X_ok, k=True)
        with self.assertRaises(ValueError):
            density_peak_clustering(np.array([1.0, 2.0, 3.0]))
        with self.assertRaises(ValueError):
            density_peak_clustering(np.array([[0.0, np.nan], [1.0, 1.0]]))
        with self.assertRaises(ValueError):
            density_peak_clustering(X_ok, k=0)
        with self.assertRaises(ValueError):
            density_peak_clustering(X_ok, k=10)
        with self.assertRaises(ValueError):
            compute_density_peaks(X_ok, cutoff_distance=-0.5)

    def test_interface_integration(self) -> None:
        """run_clustering supports algorithm='density_peaks' with k=None and rejects elbow."""
        rng = np.random.RandomState(3)
        X = np.vstack([
            rng.normal([0.0, 0.0], 0.05, size=(25, 2)),
            rng.normal([1.0, 0.0], 0.05, size=(25, 2)),
            rng.normal([0.5, 0.9], 0.05, size=(25, 2)),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            csv_in = Path(tmp) / "pattern.csv"
            csv_out = Path(tmp) / "labelled.csv"
            pd.DataFrame(X, columns=["X1", "X2"]).to_csv(csv_in, index=False)

            res = run_clustering(
                input_path=str(csv_in),
                feature_cols=["X1", "X2"],
                algorithm="density_peaks",
                k=None,
                standardise=False,
                output_path=str(csv_out),
            )
            self.assertEqual(res["centroids"].shape, (3, 2))
            self.assertGreater(res["metrics"]["silhouette"], 0.8)
            self.assertTrue(csv_out.is_file())

            with self.assertRaises(ValueError):
                run_clustering(
                    input_path=str(csv_in),
                    feature_cols=["X1", "X2"],
                    algorithm="density_peaks",
                    k=3,
                    compute_elbow=True,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)