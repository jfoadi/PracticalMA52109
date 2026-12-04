###
## cluster_maker: cluster experiment
##
## EXPERIMENT : How does the dispersion of simulated two-dimensional data affect
## the area occupied by clusters identified using K-means.
##
## Method:
##   1. Fix three cluster centres (define_dataframe_structure).
##   2. For each value of cluster_std, simulate data (simulate_data),
##      repeated with several random seeds.
##   3. Cluster each dataset with cluster_maker's K-means (k = 3).
##   4. Measure the area of each cluster with scipy's ConvexHull and
##      average over clusters and repetitions.
##   5. Plot mean area against cluster_std, and show example clusterings.
###

from __future__ import annotations

import os
from typing import List

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")  # save plots without halting execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans

OUTPUT_DIR = os.path.join("demo_output", "experiment")
STD_VALUES = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0]   # dispersions tested
N_REPEATS = 10        # random datasets per dispersion value
N_POINTS = 300        # points per dataset
K = 3                 # number of clusters (= number of true centres)

def cluster_areas(X: np.ndarray, labels: np.ndarray) -> List[float]:
    # Compute the convex-hull area of each cluster.

    # Parameters
    # ----------
    # X : ndarray of shape (n_samples, 2)
    # labels : ndarray of shape (n_samples,)

    # Returns
    # -------
    # areas : list of float
        # One area per cluster. Clusters with fewer than 3 points have no
        # 2D hull and are skipped.

    # Notes
    # -----
    # For 2D points, scipy's ConvexHull stores the AREA in ``.volume``
    # (``.area`` is the perimeter in 2D).
    
    areas = []
    for cluster_id in np.unique(labels):
        points = X[labels == cluster_id]
        if len(points) >= 3:
            areas.append(ConvexHull(points).volume)
    return areas


def main() -> None:
    # Run the experiment, print a results table and save the plots.
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Three well-separated centres in 2D
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": [0.0, 10.0, 5.0]},
        {"name": "y", "reps": [0.0, 0.0, 9.0]},
    ])
    print("Cluster centres used for the simulation:")
    print(seed_df.to_string(), "\n")

    rows = []
    examples = {}  # one example dataset per dispersion, for plotting

    for std in STD_VALUES:
        areas_all = []
        for rep in range(N_REPEATS):
            data = simulate_data(seed_df, n_points=N_POINTS, cluster_std=std,
                                 random_state=rep)
            X = data[["x", "y"]].to_numpy()
            labels, centroids = kmeans(X, k=K, random_state=rep)
            areas_all.extend(cluster_areas(X, labels))
            if rep == 0:
                examples[std] = (X, labels, centroids)

        rows.append({
            "cluster_std": std,
            "mean_area": np.mean(areas_all),
            "std_area": np.std(areas_all),
        })
        print(f"cluster_std = {std:4.2f} -> mean cluster area = {np.mean(areas_all):8.2f}"
              f" (+/- {np.std(areas_all):.2f})")

    results = pd.DataFrame(rows)
    results_path = os.path.join(OUTPUT_DIR, "area_vs_dispersion.csv")
    results.to_csv(results_path, index=False)

    # Plot 1: mean area against dispersion (linear and log-log)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, log in zip(axes, (False, True)):
        ax.errorbar(results["cluster_std"], results["mean_area"],
                    yerr=results["std_area"], marker="o", capsize=4)
        ax.set_xlabel("Dispersion (cluster_std)")
        ax.set_ylabel("Mean convex-hull area per cluster")
        ax.grid(True, alpha=0.3)
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(STD_VALUES)
            ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_title("Log-log scale")
        else:
            ax.set_title("Cluster area vs dispersion")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "area_vs_dispersion.png"), dpi=150)
    plt.close(fig)

    # Plot 2: example clusterings with their convex hulls
    shown = [0.5, 1.5, 3.0, 5.0]
    fig, axes = plt.subplots(1, len(shown), figsize=(4 * len(shown), 4))
    for ax, std in zip(axes, shown):
        X, labels, centroids = examples[std]
        ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=8)
        for cluster_id in np.unique(labels):
            points = X[labels == cluster_id]
            if len(points) >= 3:
                hull = ConvexHull(points)
                vertices = np.append(hull.vertices, hull.vertices[0])  # close the polygon
                ax.plot(points[vertices, 0], points[vertices, 1], "k-", lw=1)
        ax.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="x", s=80)
        ax.set_title(f"cluster_std = {std}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.suptitle("K-means clusters and their convex hulls")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "example_hulls.png"), dpi=150)
    plt.close(fig)

    # Estimate the growth rate from the slope on a log-log scale
    small = results[results["cluster_std"] <= 1.5]
    slope = np.polyfit(np.log(small["cluster_std"]), np.log(small["mean_area"]), 1)[0]
    print(f"\nLog-log slope for well-separated clusters (std <= 1.5): {slope:.2f}")
    print("(A slope of about 2 means area grows like the square of the dispersion.)")
    print(f"\nResults saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()