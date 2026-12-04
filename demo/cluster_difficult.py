"""
Demo: clustering regular patterns of blobs with mst_clustering.

Run from the project root:
    python demo/cluster_difficult.py

For data/difficult_data01.csv and data/difficult_data02.csv, the script
finds the clusters with mst_clustering (no number of clusters given) and
compares the result with cluster_maker's K-means given the same number of
clusters. A summary is printed, and one figure per dataset is saved to
demo_output/cluster_difficult/, showing:
  1. the minimum spanning tree, with the edges cut to form clusters in red;
  2. the K-means result;
  3. the mst_clustering result.
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from cluster_maker import (
    select_features,
    kmeans,
    mst_clustering,
    minimum_spanning_tree,
    core_distances,
    compute_inertia,
    silhouette_score_sklearn,
)

DATASETS = ["data/difficult_data01.csv", "data/difficult_data02.csv"]
FEATURES = ["X1", "X2"]
OUTPUT_DIR = os.path.join("demo_output", "cluster_difficult")
RANDOM_STATE = 42


def evaluate(X, labels, centroids):
    """Return the number of clusters, silhouette score and inertia."""
    return {
        "clusters": len(centroids),
        "silhouette": silhouette_score_sklearn(X, labels),
        "inertia": compute_inertia(X, labels, centroids),
        "sizes": np.bincount(labels),
    }


def draw_clusters(ax, X, labels, centroids, title):
    """Scatter the points coloured by cluster, with centroids marked."""
    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab20", vmin=0, vmax=19,
               s=8)
    ax.scatter(centroids[:, 0], centroids[:, 1], c="black", marker="x",
               s=60, label="Centroids")
    ax.set_title(title)


def draw_tree(ax, X, labels):
    """Draw the minimum spanning tree, highlighting edges between clusters."""
    # Same distances as mst_clustering uses by default
    edges, _ = minimum_spanning_tree(X, core_distances(X, 10))
    cut = labels[edges[:, 0]] != labels[edges[:, 1]]
    segments = X[edges]
    ax.add_collection(LineCollection(segments[~cut], colors="grey",
                                     linewidths=0.6))
    ax.add_collection(LineCollection(segments[cut], colors="red",
                                     linewidths=2, label="Cut edges"))
    ax.scatter(X[:, 0], X[:, 1], c="grey", s=3)
    ax.set_title(f"Minimum spanning tree: {cut.sum()} edges cut")


def plot_comparison(X, kmeans_result, mst_result, name, path):
    """Save the three-panel figure for one dataset."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 6), sharex=True,
                             sharey=True, layout="constrained")
    draw_tree(axes[0], X, mst_result[0])
    k = len(mst_result[1])
    draw_clusters(axes[1], X, *kmeans_result,
                  f"cluster_maker K-means (k = {k} given)")
    draw_clusters(axes[2], X, *mst_result,
                  f"mst_clustering ({k} clusters found automatically)")
    for ax in axes:
        ax.set_xlabel("X1")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
    axes[0].set_ylabel("X2")
    fig.suptitle(name, fontsize=14)
    fig.savefig(path, dpi=150)
    return fig


def run_dataset(path):
    """Cluster one dataset with both methods, print and plot the results."""
    X = select_features(pd.read_csv(path), FEATURES).to_numpy(dtype=float)
    mst_result = mst_clustering(X)
    k = len(mst_result[1])
    kmeans_result = kmeans(X, k=k, random_state=RANDOM_STATE)

    print(f"\n{path}: {len(X)} points")
    for method, result in (("mst_clustering", mst_result),
                           ("K-means", kmeans_result)):
        scores = evaluate(X, *result)
        sizes = ", ".join(str(s) for s in np.sort(scores["sizes"]))
        print(f"  {method:15s} clusters: {scores['clusters']:2d}   "
              f"silhouette: {scores['silhouette']:.3f}   "
              f"inertia: {scores['inertia']:.2f}")
        print(f"  {'':15s} cluster sizes: {sizes}")

    name = os.path.splitext(os.path.basename(path))[0]
    figure_path = os.path.join(OUTPUT_DIR, f"{name}.png")
    plot_comparison(X, kmeans_result, mst_result, name, figure_path)
    print(f"  Plot saved to {figure_path}")


def main():
    """Run the demo on both difficult datasets."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Clustering with mst_clustering (number of clusters found "
          "automatically)\ncompared with cluster_maker's K-means given the "
          "same number.")
    for path in DATASETS:
        try:
            run_dataset(path)
        except FileNotFoundError:
            print(f"\nSkipping {path}: file not found.", file=sys.stderr)
        except KeyError as err:
            print(f"\nSkipping {path}: {err.args[0]}", file=sys.stderr)

    # Display only after all results are computed and saved
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
