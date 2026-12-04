### 
## cluster_maker: demo for proximity clustering
##
## Demonstrates proximity clustering using difficult_data01 and difficult_data02
###

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")  # save plots without halting execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker.algorithms import kmeans, proximity_clustering
from cluster_maker.evaluation import silhouette_score_sklearn

OUTPUT_DIR = os.path.join("demo_output", "difficult")
DATA_FILES = ["data/difficult_data01.csv", "data/difficult_data02.csv"]

def plot_side_by_side(X, km_labels, km_centroids, px_labels, px_centroids, name):
    """Plot K-means and proximity clustering results next to each other and save."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    panels = [
        (axes[0], km_labels, km_centroids, "K-means (k guessed)"),
        (axes[1], px_labels, px_centroids, "proximity_clustering (k found automatically)"),
    ]
    for ax, labels, centroids, title in panels:
        ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab20", s=8)
        ax.scatter(centroids[:, 0], centroids[:, 1], c="black", marker="x", s=60,
                   label="Centroids")
        ax.set_title(f"{title}\n{len(centroids)} clusters")
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.set_aspect("equal")
        ax.legend(loc="upper left")
    fig.suptitle(f"Dataset: {name}")
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"{name}_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Plot saved to: {path}")

def main() -> None:
    """Run both algorithms on each difficult dataset and report the results."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Clustering regular patterns of points\n" + "=" * 40)

    for path in DATA_FILES:
        try:
            df = pd.read_csv(path)
        except FileNotFoundError:
            print(f"Error: could not find {path}. Run this script from the project root.")
            continue

        X = df[["X1", "X2"]].to_numpy(dtype=float)
        name = os.path.splitext(os.path.basename(path))[0]
        print(f"\nDataset: {path} ({X.shape[0]} points)")

        # Our algorithm: number of clusters found automatically
        px_labels, px_centroids = proximity_clustering(X)
        k_found = len(px_centroids)
        print(f"  proximity_clustering found {k_found} clusters,"
              f" sizes: {np.bincount(px_labels).tolist()}")
        print(f"  silhouette score: {silhouette_score_sklearn(X, px_labels):.3f}")

        # Standard K-means with a typical guess of k = 4 (k is unknown in practice)
        km_labels, km_centroids = kmeans(X, k=4, random_state=0)
        print(f"  K-means with a guessed k = 4, silhouette: "
              f"{silhouette_score_sklearn(X, km_labels):.3f}")

        # Even with the right k, single-start K-means can merge/split groups
        km_true_labels, _ = kmeans(X, k=k_found, random_state=0)
        print(f"  K-means given the correct k = {k_found}, sizes: "
              f"{np.bincount(km_true_labels, minlength=k_found).tolist()}")

        plot_side_by_side(X, km_labels, km_centroids, px_labels, px_centroids, name)

    print("\nDone. proximity_clustering needs no k: it links points closer than a"
          " radius estimated from the data, so it adapts to any grid of compact groups.")


if __name__ == "__main__":
    main()