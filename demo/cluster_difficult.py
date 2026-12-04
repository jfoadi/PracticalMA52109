## MA52109 Practical - Task 5
##
## The files data/difficult_data01.csv and data/difficult_data02.csv contain
## groups of points arranged in regular patterns (a 2 x 3 and a 4 x 3 grid of
## elongated blobs). This script:
##   1. clusters each dataset with the new algorithm neighbour_clustering(), which
##      finds the number of clusters automatically;
##   2. for comparison, runs the package's K-means, both with the number of
##      clusters found by neighbour_clustering (an advantage K-means would not
##      normally have) and with a wrong guess of k;
##   3. prints the number and size of clusters and the silhouette scores;
##   4. plots the results side by side and saves the figure.
##
## Run from the project root with:
##     python demo/cluster_difficult.py
###

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cluster_maker.preprocessing import select_features
from cluster_maker.algorithms import neighbour_clustering, kmeans
from cluster_maker.evaluation import silhouette_score_sklearn

DATA_FILES = ["data/difficult_data01.csv", "data/difficult_data02.csv"]
OUTPUT_DIR = Path("demo_output")
RANDOM_STATE = 42


def scatter_clusters(ax, X, labels, centroids, title):
    """Scatter plot of 2D data coloured by cluster, with centroids."""
    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab20", s=8)
    ax.scatter(centroids[:, 0], centroids[:, 1], c="black", marker="x", s=60,
               label="Centroids")
    ax.set_title(title)
    ax.set_xlabel("X1")
    ax.set_ylabel("X2")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="upper right", fontsize=8)


if __name__ == "__main__":
    fig, axes = plt.subplots(len(DATA_FILES), 3, figsize=(15, 5 * len(DATA_FILES)))

    for row, path in enumerate(DATA_FILES):
        df = pd.read_csv(path)
        X = select_features(df, ["X1", "X2"]).to_numpy(dtype=float)

        # New algorithm: number of clusters found automatically
        labels, centroids = neighbour_clustering(X)
        k_found = centroids.shape[0]

        # K-means given the correct k (found above) and a wrong k
        km_labels, km_centroids = kmeans(X, k=k_found, random_state=RANDOM_STATE)
        k_wrong = max(2, k_found // 2)
        kw_labels, kw_centroids = kmeans(X, k=k_wrong, random_state=RANDOM_STATE)

        print(f"\n=== {path} ({X.shape[0]} points) ===")
        print(f"neighbour_clustering found {k_found} clusters")
        print(f"  cluster sizes: {np.bincount(labels).tolist()}")
        print(f"  silhouette: {silhouette_score_sklearn(X, labels):.3f}")
        print(f"K-means, k = {k_found} (k supplied by the user)")
        print(f"  cluster sizes: {np.bincount(km_labels, minlength=k_found).tolist()}")
        print(f"  silhouette: {silhouette_score_sklearn(X, km_labels):.3f}")
        print(f"K-means, k = {k_wrong} (wrong guess)")
        print(f"  silhouette: {silhouette_score_sklearn(X, kw_labels):.3f}")

        name = Path(path).name
        scatter_clusters(axes[row, 0], X, labels, centroids,
                         f"{name}: neighbour_clustering (k found = {k_found})")
        scatter_clusters(axes[row, 1], X, km_labels, km_centroids,
                         f"{name}: K-means, k = {k_found}")
        scatter_clusters(axes[row, 2], X, kw_labels, kw_centroids,
                         f"{name}: K-means, k = {k_wrong}")

    fig.tight_layout()
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / "cluster_difficult.png", dpi=150)
    print(f"\nFigure saved in {(OUTPUT_DIR / 'cluster_difficult.png').resolve()}")
    plt.show()