###
## cluster_maker: computational experiment
## Hannah Cossins - University of Bath
## December 2026
##
## How does the dispersion of simulated 2D data affect the area occupied by
## the clusters that k-means identifies?
##
## Design
## - Data: three clusters with fixed centres, simulated with
##   dataframe_builder (define_dataframe_structure + simulate_data).
## - Independent variable: cluster_std (the dispersion), 14 values from 0.25 to 6.
## - Two regimes are compared: separated clusters (std below 10/6, where
##   clusters 10 apart are 6 standard deviations apart) and overlapping ones.
## - Repeats: 10 random seeds per dispersion value.
## - Clustering: cluster_maker's k-means with k = 3, on unstandardised data
##   so that areas stay in the original units. k-means is restarted
##   N_RESTARTS times and the lowest-inertia result kept, because a single
##   random start occasionally gets stuck merging two true clusters.
## - Response: area of the convex hull (scipy.spatial.ConvexHull) of each
##   k-means cluster. In 2D, ConvexHull.volume is the area
##   (ConvexHull.area is the perimeter).
##
## Run from the project root:   python demo/cluster_experiment.py
###

from __future__ import annotations

import os
from typing import List, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter
from scipy.spatial import ConvexHull

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans
from cluster_maker.evaluation import compute_inertia

OUTPUT_DIR = os.path.join("demo_output", "experiment")
DISPERSIONS = np.round(np.geomspace(0.25, 6.0, 14), 3)   # cluster_std values tested
N_REPEATS = 10
N_POINTS = 300
K = 3
N_RESTARTS = 5   # k-means restarts per run; the lowest-inertia result is kept
CENTRES = {"x": [0.0, 10.0, 5.0], "y": [0.0, 0.0, 8.66]}  # equilateral triangle, side 10
# Clusters start to touch when 3 standard deviations from each of two centres
# meet: 3*std + 3*std = 10, so std = 10 / 6.
OVERLAP_STD = 10.0 / 6.0


def best_kmeans(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    """
    Run cluster_maker's k-means N_RESTARTS times and keep the best result.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
    k : int
        Number of clusters.
    seed : int
        Base random seed; restart i uses seed * 100 + i.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
        Labels of the run with the lowest inertia.
    """
    best_labels, best_inertia = None, np.inf
    for i in range(N_RESTARTS):
        labels, centroids = kmeans(X, k=k, random_state=seed * 100 + i)
        inertia = compute_inertia(X, labels, centroids)
        if inertia < best_inertia:
            best_labels, best_inertia = labels, inertia
    return best_labels


def hull_areas(X: np.ndarray, labels: np.ndarray, k: int) -> List[float]:
    """
    Return the convex hull area of each cluster.

    Parameters
    ----------
    X : ndarray of shape (n_samples, 2)
    labels : ndarray of shape (n_samples,)
    k : int
        Number of clusters.

    Returns
    -------
    areas : list of float
        One area per cluster with at least 3 points (a hull needs 3).
    """
    areas = []
    for c in range(k):
        points = X[labels == c]
        if len(points) >= 3:
            areas.append(ConvexHull(points).volume)   # .volume is the area in 2D
    return areas


def run_experiment() -> pd.DataFrame:
    """
    Simulate data for every dispersion and seed, cluster it, and record hull areas.

    Returns
    -------
    results : pandas.DataFrame
        One row per (dispersion, seed) with the mean and total cluster area.
    """
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": CENTRES["x"]},
        {"name": "y", "reps": CENTRES["y"]},
    ])
    rows: List[Dict[str, float]] = []
    for std in DISPERSIONS:
        for seed in range(N_REPEATS):
            data = simulate_data(seed_df, n_points=N_POINTS, cluster_std=float(std), random_state=seed)
            X = data[["x", "y"]].to_numpy(dtype=float)
            labels = best_kmeans(X, K, seed)
            areas = hull_areas(X, labels, K)
            rows.append({"dispersion": float(std), "seed": seed,
                         "mean_area": float(np.mean(areas)), "total_area": float(np.sum(areas))})
    return pd.DataFrame(rows)


def plot_examples(seed_df: pd.DataFrame, dispersions: List[float]) -> plt.Figure:
    """
    Show the k-means clusters and their convex hulls at a few dispersion levels.
    """
    fig, axes = plt.subplots(1, len(dispersions), figsize=(4.2 * len(dispersions), 4.2),
                             sharex=True, sharey=True)
    for ax, std in zip(axes, dispersions):
        data = simulate_data(seed_df, n_points=N_POINTS, cluster_std=std, random_state=0)
        X = data[["x", "y"]].to_numpy(dtype=float)
        labels = best_kmeans(X, K, seed=0)
        ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=8, alpha=0.7)
        for c in range(K):
            points = X[labels == c]
            if len(points) >= 3:
                hull = ConvexHull(points)
                loop = np.append(hull.vertices, hull.vertices[0])
                ax.plot(points[loop, 0], points[loop, 1], color="black", linewidth=1)
        ax.set_title(f"cluster_std = {std}")
        ax.set_xlabel("x")
        ax.set_aspect("equal")
    axes[0].set_ylabel("y")
    fig.suptitle("k-means clusters (colours) and their convex hulls (black)")
    fig.tight_layout()
    return fig


def main() -> None:
    """Run the experiment, print a summary, and save the results and plots."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Running {len(DISPERSIONS)} dispersions x {N_REPEATS} repeats "
          f"({N_POINTS} points, k = {K}) ...")
    results = run_experiment()
    results.to_csv(os.path.join(OUTPUT_DIR, "experiment_results.csv"), index=False)

    summary = results.groupby("dispersion")["mean_area"].agg(["mean", "std"]).reset_index()

    # Growth rate in each regime: slope of log(area) against log(dispersion)
    separated = summary[summary["dispersion"] < OVERLAP_STD]
    overlapping = summary[summary["dispersion"] >= OVERLAP_STD]
    slope_sep = np.polyfit(np.log(separated["dispersion"]), np.log(separated["mean"]), 1)[0]
    slope_ovl = np.polyfit(np.log(overlapping["dispersion"]), np.log(overlapping["mean"]), 1)[0]

    print("\nMean convex hull area per cluster (over repeats):")
    print(f"{'cluster_std':>11}  {'mean area':>10}  {'std dev':>8}  regime")
    for _, row in summary.iterrows():
        regime = "separated" if row["dispersion"] < OVERLAP_STD else "overlapping"
        print(f"{row['dispersion']:>11.3f}  {row['mean']:>10.2f}  {row['std']:>8.2f}  {regime}")
    print(f"\nlog-log slope, separated clusters   (std < {OVERLAP_STD:.2f}): {slope_sep:.2f}")
    print(f"log-log slope, overlapping clusters (std >= {OVERLAP_STD:.2f}): {slope_ovl:.2f}")
    print("(A slope of 2 means area grows like dispersion squared.)")

    # Figure 1: area against dispersion, linear and log-log
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax in (ax1, ax2):
        ax.errorbar(summary["dispersion"], summary["mean"], yerr=summary["std"],
                    marker="o", capsize=3, label="mean hull area (± 1 s.d.)")
        ax.axvspan(OVERLAP_STD, summary["dispersion"].max() * 1.05, color="orange", alpha=0.12,
                   label="clusters overlap")
        ax.set_xlabel("Dispersion (cluster_std)")
        ax.set_ylabel("Mean convex hull area per cluster")
        ax.grid(True, alpha=0.3)
    ref = summary["mean"].iloc[0] * (summary["dispersion"] / summary["dispersion"].iloc[0]) ** 2
    ax2.plot(summary["dispersion"], ref, "--", color="grey", label="area ∝ dispersion² (reference)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks([0.25, 0.5, 1, 2, 4, 6])
    ax2.xaxis.set_major_formatter(ScalarFormatter())
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_title("Cluster area vs dispersion")
    ax2.set_title("Same data, log-log scale")
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "area_vs_dispersion.png"), dpi=150)
    plt.close(fig)

    # Figure 2: what the clusters and hulls look like
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": CENTRES["x"]},
        {"name": "y", "reps": CENTRES["y"]},
    ])
    fig = plot_examples(seed_df, [0.5, 1.5, 5.0])
    fig.savefig(os.path.join(OUTPUT_DIR, "example_hulls.png"), dpi=150)
    plt.close(fig)

    print(f"\nOutputs saved in {OUTPUT_DIR}/:",
          "  - experiment_results.csv   (every run)",
          "  - area_vs_dispersion.png   (main result)",
          "  - example_hulls.png        (clusters and hulls at 3 dispersions)",
          sep="\n")


if __name__ == "__main__":
    main()