###
## cluster_maker: demonstration of auto_kmeans on difficult data
## MA52109 Practical - University of Bath
###

"""
Demonstration of the new function auto_kmeans() of cluster_maker.algorithms.

The files data/difficult_data01.csv and data/difficult_data02.csv contain 2D
points arranged in a regular pattern of compact groups, and the number of
groups is not given. Two things make them difficult for plain K-means:
    1. the number of clusters k must be known;
    2. kmeans() starts from random centroids, and with many groups it often
       gets stuck in a poor solution (one centroid shared by two groups, while
       another group is split in two).

auto_kmeans() tries many values of k, scores each clustering with the
silhouette score, and keeps the best one. For every file this script:
    - finds k with auto_kmeans() and shows the silhouette score for each k;
    - runs kmeans() many times, with the k found, to see how often it fails;
    - saves a figure with the three results side by side.

Run it from the project root with:
    python demo/cluster_difficult.py
or, to use other csv files with two numeric columns:
    python demo/cluster_difficult.py file1.csv file2.csv
The figures are saved in the folder demo_output/.
"""

from __future__ import annotations

import os
import sys
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cluster_maker import (
    auto_kmeans,
    compute_inertia,
    kmeans,
    select_features,
    silhouette_by_k,
)

OUTPUT_DIR = "demo_output"
DEFAULT_FILES = ["data/difficult_data01.csv", "data/difficult_data02.csv"]
K_MAX = 20                          # largest number of clusters tried
K_VALUES = list(range(2, K_MAX + 1))
N_STARTS = 20                       # runs of the plain kmeans() with different seeds
RANDOM_STATE = 0


def load_points(path: str) -> np.ndarray:
    """
    Read a csv file and return its columns as a NumPy array.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    TypeError
        If a column is not numeric.
    ValueError
        If the file does not have exactly 2 columns, has missing values, or
        has no more points than the largest k tried.
    """
    df = pd.read_csv(path)
    if df.shape[1] != 2:
        raise ValueError(f"expected 2 columns, found {df.shape[1]}")
    X = select_features(df, list(df.columns)).to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError("the file has missing or infinite values")
    if X.shape[0] <= K_MAX:
        raise ValueError(f"need more than {K_MAX} points, found {X.shape[0]}")
    return X


def draw_clusters(ax, X: np.ndarray, labels: np.ndarray, centroids: np.ndarray,
                  title: str) -> None:
    """Scatter plot of X coloured by cluster, with the centroids, on the axes ax."""
    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab20", s=6)
    ax.scatter(centroids[:, 0], centroids[:, 1], c="black", marker="x", s=60)
    ax.set_title(title)
    ax.set_xlabel("X1")
    ax.set_ylabel("X2")
    ax.grid(True)


def analyse(path: str) -> bool:
    """
    Cluster the points of one csv file, print the results and save a figure.

    Returns
    -------
    ok : bool
        False if the file could not be used (a message explains why).
    """
    try:
        X = load_points(path)
    except FileNotFoundError:
        print(f"Error: file not found: {path}")
        return False
    except (TypeError, ValueError, KeyError) as error:
        print(f"Error: cannot use {path}: {error}")
        return False

    print(f"\n=== {path}: {X.shape[0]} points ===")

    # 1. The new function: k chosen automatically
    scores = silhouette_by_k(X, K_VALUES, random_state=RANDOM_STATE)
    labels, centroids = auto_kmeans(X, k_max=K_MAX, random_state=RANDOM_STATE)
    k = centroids.shape[0]
    others = [j for j in K_VALUES if j != k]
    runner_up = others[0]
    for j in others:
        if scores[j] > scores[runner_up]:
            runner_up = j
    sizes = [int(np.sum(labels == c)) for c in range(k)]
    inertia = compute_inertia(X, labels, centroids)
    print(f"auto_kmeans chose k = {k} (silhouette {scores[k]:.3f}; the next best, "
          f"k = {runner_up}, has {scores[runner_up]:.3f}).")
    print(f"  Cluster sizes: {min(sizes)} to {max(sizes)} points. Inertia: {inertia:.3f}")

    # 2. Plain kmeans() with the same k and one random start: how often does it fail?
    failed_seed = None
    n_good = 0
    for seed in range(N_STARTS):
        plain_labels, plain_centroids = kmeans(X, k, random_state=seed)
        if compute_inertia(X, plain_labels, plain_centroids) <= 1.05 * inertia:
            n_good += 1
        elif failed_seed is None:
            failed_seed = seed
    print(f"Plain kmeans() with k = {k} found an equally good solution in "
          f"{n_good} of {N_STARTS} runs.")

    # 3. Figure: a failed plain run | silhouette against k | auto_kmeans
    seed = 0 if failed_seed is None else failed_seed
    plain_labels, plain_centroids = kmeans(X, k, random_state=seed)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
    draw_clusters(ax[0], X, plain_labels, plain_centroids,
                  f"kmeans(), one random start (seed {seed}), k = {k}")
    ax[1].plot(K_VALUES, [scores[j] for j in K_VALUES], "o-")
    ax[1].axvline(k, color="red", linestyle="--", label=f"best k = {k}")
    ax[1].set_title("Silhouette score for each k")
    ax[1].set_xlabel("Number of clusters (k)")
    ax[1].set_ylabel("Silhouette score")
    ax[1].legend()
    ax[1].grid(True)
    draw_clusters(ax[2], X, labels, centroids, f"auto_kmeans(), k = {k}")
    fig.suptitle(os.path.basename(path))
    fig.tight_layout()

    name = os.path.splitext(os.path.basename(path))[0]
    figure_path = os.path.join(OUTPUT_DIR, f"{name}_clustering.png")
    fig.savefig(figure_path, dpi=120)
    plt.close(fig)
    print(f"Figure saved: {figure_path}")
    return True


def main(args: List[str]) -> None:
    """Analyse the csv files given on the command line (or the two default files)."""
    paths = args if args else DEFAULT_FILES
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Clustering {len(paths)} file(s) with auto_kmeans (k from 2 to {K_MAX}) ...")
    n_ok = 0
    for path in paths:
        if analyse(path):
            n_ok += 1
    print(f"\nDone: {n_ok} of {len(paths)} file(s) analysed. Figures are in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main(sys.argv[1:])
