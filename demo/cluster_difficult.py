###
## cluster_maker: clustering regular patterns of points
## Hannah Cossins - University of Bath
## December 2026
##
## Demonstrates connectivity_clustering (cluster_maker.algorithms) on
## data/difficult_data01.csv and data/difficult_data02.csv, which contain
## regular grids of compact groups of points.
##
## For each dataset it:
##   1. runs the package's k-means with the correct number of clusters from
##      20 random starts, and counts how often it splits or merges groups;
##   2. runs connectivity_clustering, which finds the number of clusters by
##      itself and needs no random start;
##   3. saves side-by-side plots and prints a summary.
## It then checks robustness on new simulated grids (different sizes, scales,
## shapes and added noise) built with dataframe_builder.
##
## Run from the project root:   python demo/cluster_difficult.py
###

from __future__ import annotations

import os
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cluster_maker import (
    connectivity_clustering,
    kmeans,
    silhouette_score_sklearn,
    plot_clusters_2d,
    define_dataframe_structure,
    simulate_data,
)

OUTPUT_DIR = os.path.join("demo_output", "difficult")
DATASETS: List[Tuple[str, int]] = [            # (file, number of groups seen in a scatter plot)
    (os.path.join("data", "difficult_data01.csv"), 6),
    (os.path.join("data", "difficult_data02.csv"), 12),
]
N_KMEANS_STARTS = 20


def groups_kept_intact(labels: np.ndarray, reference: np.ndarray) -> bool:
    """
    True if every cluster in `labels` contains points from one reference group
    only and the number of clusters matches (no groups merged or split).
    """
    clusters = np.unique(labels)
    if clusters.size != np.unique(reference).size:
        return False
    return all(np.unique(reference[labels == c]).size == 1 for c in clusters)


def analyse_dataset(path: str, k_true: int) -> dict:
    """
    Compare k-means and connectivity_clustering on one dataset, save the plots,
    and return a summary of the results.
    """
    name = os.path.splitext(os.path.basename(path))[0]
    X = pd.read_csv(path).to_numpy(dtype=float)
    print(f"\n=== {name}: {X.shape[0]} points ===")

    conn_labels, conn_centroids = connectivity_clustering(X)
    k_found = conn_centroids.shape[0]
    print(f"connectivity_clustering found {k_found} clusters "
          f"(sizes: {', '.join(str(n) for n in np.bincount(conn_labels))})")

    # k-means, even when told the right k, from many random starts
    km_results = [kmeans(X, k=k_true, random_state=s) for s in range(N_KMEANS_STARTS)]
    km_ok = [groups_kept_intact(labels, conn_labels) for labels, _ in km_results]
    print(f"k-means with k = {k_true}: correct in {sum(km_ok)} of {N_KMEANS_STARTS} random starts")

    # Plot a typical failed k-means run next to the new method
    fail_idx = km_ok.index(False) if False in km_ok else 0
    km_labels, km_centroids = km_results[fail_idx]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, labels, centroids, title in [
        (axes[0], km_labels, km_centroids, f"k-means, k = {k_true} (random start {fail_idx})"),
        (axes[1], conn_labels, conn_centroids, f"connectivity_clustering: {k_found} clusters found"),
    ]:
        ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab20", s=10)
        ax.scatter(centroids[:, 0], centroids[:, 1], marker="x", c="black", s=60, label="centroids")
        ax.set_title(title)
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.set_aspect("equal")
        ax.legend(loc="upper left")
    fig.suptitle(f"{name}: k-means vs connectivity clustering")
    fig.tight_layout()
    path_cmp = os.path.join(OUTPUT_DIR, f"{name}_comparison.png")
    fig.savefig(path_cmp, dpi=150)
    plt.close(fig)

    # The package's own cluster plot for the new method
    fig, _ = plot_clusters_2d(X, conn_labels, centroids=conn_centroids,
                              title=f"{name}: connectivity_clustering")
    fig.savefig(os.path.join(OUTPUT_DIR, f"{name}_connectivity.png"), dpi=150)
    plt.close(fig)

    return {
        "dataset": name,
        "groups": k_true,
        "found": k_found,
        "k-means correct": f"{sum(km_ok)}/{N_KMEANS_STARTS}",
        "silhouette (new)": round(silhouette_score_sklearn(X, conn_labels), 3),
        "silhouette (k-means fail)": round(silhouette_score_sklearn(X, km_labels), 3),
    }


def robustness_check() -> pd.DataFrame:
    """
    Run connectivity_clustering on new simulated grids that differ from the
    two example files, and record whether it recovers every group.
    """
    print("\n=== Robustness on new simulated patterns ===")
    rng = np.random.RandomState(1)
    cases = [  # rows, cols, spread, scale, shear, noise points
        (3, 3, 0.09, 1.0, 0.0, 0),
        (5, 4, 0.10, 1.0, 0.3, 0),
        (2, 2, 0.12, 100.0, 0.0, 0),
        (4, 4, 0.09, 0.01, 0.0, 10),
        (1, 7, 0.09, 1.0, 0.0, 0),
        (6, 6, 0.12, 1.0, 0.0, 0),
    ]
    rows = []
    for n_rows, n_cols, spread, scale, shear, n_noise in cases:
        gx, gy = np.meshgrid(np.arange(n_cols), np.arange(n_rows))
        seed_df = define_dataframe_structure([
            {"name": "x", "reps": list(gx.ravel().astype(float))},
            {"name": "y", "reps": list(gy.ravel().astype(float))},
        ])
        data = simulate_data(seed_df, n_points=80 * n_rows * n_cols,
                             cluster_std=spread, random_state=2)
        X = data[["x", "y"]].to_numpy(dtype=float).copy()
        true = data["true_cluster"].to_numpy()
        X[:, 0] += shear * X[:, 1]
        X *= scale
        if n_noise:
            X = np.vstack([X, rng.uniform(X.min(axis=0), X.max(axis=0), size=(n_noise, 2))])

        labels, centroids = connectivity_clustering(X)
        labels = labels[: true.shape[0]]          # judge on the grid points only
        correct = sum(np.bincount(true[labels == c]).max() for c in np.unique(labels))
        rows.append({
            "pattern": f"{n_rows}x{n_cols} grid",
            "scale": scale,
            "shear": shear,
            "noise points": n_noise,
            "groups": n_rows * n_cols,
            "found": centroids.shape[0],
            "points correct (%)": round(100 * correct / true.shape[0], 1),
        })
    return pd.DataFrame(rows)


def main() -> None:
    """Run both demonstrations and print the summaries."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    summaries = []
    for path, k_true in DATASETS:
        if not os.path.exists(path):
            print(f"Error: cannot find {path}. Please run this script from the project root.")
            return
        summaries.append(analyse_dataset(path, k_true))

    print("\nSummary on the two datasets:")
    print(pd.DataFrame(summaries).to_string(index=False))

    robust = robustness_check()
    print(robust.to_string(index=False))
    robust.to_csv(os.path.join(OUTPUT_DIR, "robustness.csv"), index=False)

    print(f"\nOutputs saved in {OUTPUT_DIR}/:",
          "  - difficult_data01_comparison.png, difficult_data02_comparison.png",
          "  - difficult_data01_connectivity.png, difficult_data02_connectivity.png",
          "  - robustness.csv",
          sep="\n")


if __name__ == "__main__":
    main()