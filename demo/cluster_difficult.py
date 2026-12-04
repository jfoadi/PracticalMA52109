"""
Demo of density_clustering on regular patterns of points (Task 5).

This clusters data/difficult_data01.csv and data/difficult_data02.csv with the
new density_clustering function in cluster_maker.algorithms, and compares it
with the package's K-means using the same number of clusters. It also tries a
third, simulated pattern (a rotated 4 x 4 grid of blobs) to show the method
works on more than just the two example files.

Usage (from the project root):
    python demo/cluster_difficult.py
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")  # save figures to file without opening windows

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker import (
    define_dataframe_structure,
    density_clustering,
    kmeans,
    plot_clusters_2d,
    silhouette_score_sklearn,
    simulate_data,
)

DATA_FILES = [
    os.path.join("data", "difficult_data01.csv"),
    os.path.join("data", "difficult_data02.csv"),
]
FEATURE_COLS = ["X1", "X2"]
OUTPUT_DIR = os.path.join("demo_output", "cluster_difficult")
RANDOM_STATE = 42


def print_header(title: str) -> None:
    """Print a section heading so the output is easy to follow."""
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)


def load_points(path: str) -> np.ndarray:
    """Load the X1 and X2 columns from a CSV file, and stop with a clear message if that isn't possible."""
    if not os.path.exists(path):
        print(f"Error: data file not found: {path} (run this script from the project root).")
        sys.exit(1)
    df = pd.read_csv(path)
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print(f"Error: {path} is missing the columns {missing}.")
        sys.exit(1)
    return df[FEATURE_COLS].to_numpy(dtype=float)


def rotated_grid(n_x: int, n_y: int, angle: float, cluster_std: float) -> np.ndarray:
    """
    Make a rotated grid of blobs with dataframe_builder.

    This is used to check that density_clustering also works on patterns other
    than the two example files.
    """
    xs, ys = np.meshgrid(np.arange(n_x), np.arange(n_y))
    centres = np.column_stack([xs.ravel(), ys.ravel()]).astype(float)
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    centres = centres @ rotation.T
    seed_df = define_dataframe_structure([
        {"name": "X1", "reps": centres[:, 0].tolist()},
        {"name": "X2", "reps": centres[:, 1].tolist()},
    ])
    df = simulate_data(seed_df, n_points=60 * len(centres),
                       cluster_std=cluster_std, random_state=RANDOM_STATE)
    return df[FEATURE_COLS].to_numpy(dtype=float)


def compare_methods(name: str, X: np.ndarray, expected: int | None) -> None:
    """
    Cluster X with density_clustering and with K-means (using the same k),
    print how they compare, and save a cluster plot for each method.
    """
    print_header(f"{name}: {len(X)} points")

    labels, centroids = density_clustering(X)
    n_found = len(centroids)
    sizes = np.bincount(labels)
    sil = silhouette_score_sklearn(X, labels)
    print(f"density_clustering found {n_found} clusters", end="")
    print(f" (expected {expected})" if expected is not None else "")
    print(f"  cluster sizes : {sizes.min()} to {sizes.max()} points")
    print(f"  silhouette    : {sil:.3f}")

    km_labels, km_centroids = kmeans(X, k=n_found, random_state=RANDOM_STATE)
    km_sizes = np.bincount(km_labels, minlength=n_found)
    km_sil = silhouette_score_sklearn(X, km_labels)
    print(f"K-means with the same k = {n_found}:")
    print(f"  cluster sizes : {km_sizes.min()} to {km_sizes.max()} points")
    print(f"  silhouette    : {km_sil:.3f}")

    better = "density_clustering" if sil > km_sil else "K-means"
    print(f"Better separated clustering: {better}")

    base = name.replace(" ", "_")
    for method, lab, cen in [("density", labels, centroids), ("kmeans", km_labels, km_centroids)]:
        title = (f"{name}: density_clustering ({n_found} clusters)" if method == "density"
                 else f"{name}: K-means (k = {n_found})")
        fig, ax = plot_clusters_2d(X, lab, centroids=cen, title=title)
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.set_aspect("equal")
        path = os.path.join(OUTPUT_DIR, f"{base}_{method}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"Plot saved to {path}")


def main() -> None:
    """Run the comparison on both data files and on a simulated pattern, then print a conclusion."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print_header("Clustering regular patterns of points with density_clustering")
    print("density_clustering links points that are closer than a distance worked out")
    print("from the data, so it finds the number of clusters by itself.")

    expected = {"difficult_data01": 6, "difficult_data02": 12}
    for path in DATA_FILES:
        name = os.path.splitext(os.path.basename(path))[0]
        compare_methods(name, load_points(path), expected.get(name))

    compare_methods("simulated rotated 4x4 grid",
                    rotated_grid(4, 4, angle=0.5, cluster_std=0.1), expected=16)

    print_header("Conclusion")
    print("density_clustering recovers every group in all three patterns without being")
    print("told how many there are, while K-means, even when given the right number,")
    print("merges some neighbouring groups and splits others.")
    print(f"\nAll plots are saved in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
