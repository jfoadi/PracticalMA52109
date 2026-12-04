###
## cluster_maker: demonstration of clustering for regularly patterned data
## MA52109 Practical - University of Bath
## December 2026
###

"""
Demonstration of ``auto_kmeans`` on the datasets ``difficult_data01.csv`` and
``difficult_data02.csv``.

For each dataset, ``auto_kmeans`` determines the number of clusters by
maximising the silhouette score and clusters the data with multi-start
k-means++. For comparison, the original single-start ``kmeans`` is run with the
same number of clusters. The cluster sizes and silhouette scores are printed,
and both partitions are plotted side by side.

Figures are saved to the ``demo_output`` directory in the project root.

Usage (from the project root)::

    python demo/cluster_difficult.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker.algorithms import auto_kmeans, kmeans
from cluster_maker.evaluation import silhouette_score_sklearn


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "demo_output"
DATASETS = ("difficult_data01.csv", "difficult_data02.csv")


def plot_comparison(X, results, title):
    """
    Plot several partitions of the same data side by side.

    Parameters
    ----------
    X : ndarray of shape (n_samples, 2)
        Point coordinates.
    results : list of tuple
        Each tuple contains a panel title, the labels and the centroids.
    title : str
        Overall title of the figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5.5))
    for ax, (panel_title, labels, centroids) in zip(axes, results):
        ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab20", s=10)
        ax.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=120,
                   color="black", label="Centroids")
        ax.set_title(panel_title)
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.set_aspect("equal")
        ax.legend(loc="upper right")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def main():
    """Cluster both datasets, print a summary and save the comparison figures."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for filename in DATASETS:
        X = pd.read_csv(PROJECT_ROOT / "data" / filename).to_numpy(dtype=float)

        labels, centroids = auto_kmeans(X, random_state=0)
        k = len(centroids)
        base_labels, base_centroids = kmeans(X, k=k, random_state=0)

        auto_score = silhouette_score_sklearn(X, labels)
        base_score = silhouette_score_sklearn(X, base_labels)

        print(f"\nDataset: {filename} ({X.shape[0]} points)")
        print(f"  Number of clusters selected by auto_kmeans: {k}")
        print(f"  auto_kmeans:         silhouette {auto_score:.3f}, "
              f"cluster sizes {sorted(np.bincount(labels, minlength=k).tolist())}")
        print(f"  single-start kmeans: silhouette {base_score:.3f}, "
              f"cluster sizes {sorted(np.bincount(base_labels, minlength=k).tolist())}")

        fig = plot_comparison(
            X,
            [(f"auto_kmeans (k = {k}, silhouette {auto_score:.3f})", labels, centroids),
             (f"Single-start kmeans (k = {k}, silhouette {base_score:.3f})",
              base_labels, base_centroids)],
            title=f"Clustering of {filename}",
        )
        path = OUTPUT_DIR / f"{Path(filename).stem}_clusters.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Figure saved to {path}")


if __name__ == "__main__":
    main()