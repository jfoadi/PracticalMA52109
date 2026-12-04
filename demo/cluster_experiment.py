###
## Pavlo Shkuropatskyi - University of Bath
## December 2026
## cluster_maker: computational experiment on dispersion vs cluster area (Task 4)
## Investigates how simulated 2D data dispersion (cluster_std) affects the
## convex hull area of clusters identified by K-means.
###

"""
Computational experiment: dispersion (sigma) vs K-means cluster area.

Uses cluster_maker.dataframe_builder, cluster_maker.algorithms.sklearn_kmeans,
and scipy.spatial.ConvexHull. Averages over multiple random seeds for stability
and saves all plots and tables to demo_output/dispersion_experiment/.

Usage (from the project root):
    python demo/cluster_experiment.py
"""

from __future__ import annotations

import os
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")  # Non-blocking backend for headless execution

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError

from cluster_maker.algorithms import sklearn_kmeans
from cluster_maker.data_exporter import export_to_csv
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.evaluation import silhouette_score_sklearn

OUTPUT_DIR = os.path.join("demo_output", "cluster_experiment")
N_POINTS = 300
K_CLUSTERS = 3
SIGMA_VALUES = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
SEEDS = [0, 1, 2, 3, 4]
EXAMPLE_SIGMAS = [0.5, 1.5, 3.5]

# Three well-separated 2D cluster centres arranged in an equilateral-like triangle
CLUSTER_SPECS = [
    {"name": "x", "reps": [0.0, 8.0, 4.0]},
    {"name": "y", "reps": [0.0, 0.0, 7.0]},
]


def cluster_hull_area(points: np.ndarray) -> float:
    """
    Return the 2D area of the convex hull enclosing `points`.

    In scipy.spatial.ConvexHull, `hull.volume` is the 2D area (and `hull.area`
    is the perimeter). Returns 0.0 if fewer than 3 non-collinear points exist.
    """
    if len(points) < 3:
        return 0.0
    try:
        return float(ConvexHull(points).volume)
    except QhullError:
        return 0.0


def run_single_trial(
    seed_df: pd.DataFrame,
    sigma: float,
    seed: int,
) -> Tuple[float, float, float]:
    """Simulate 2D data at dispersion `sigma`, run K-means, and measure hull areas."""
    df = simulate_data(
        seed_df,
        n_points=N_POINTS,
        cluster_std=sigma,
        random_state=seed,
    )
    X = df[["x", "y"]].to_numpy(dtype=float)
    labels, _ = sklearn_kmeans(X, k=K_CLUSTERS, random_state=seed)

    areas = [cluster_hull_area(X[labels == c]) for c in range(K_CLUSTERS)]
    sil = silhouette_score_sklearn(X, labels)
    return float(np.mean(areas)), float(np.sum(areas)), float(sil)


def plot_area_vs_dispersion(summary_df: pd.DataFrame, path: str) -> None:
    """Plot mean cluster area vs dispersion (with quadratic reference) and silhouette."""
    sigmas = summary_df["sigma"].to_numpy()
    mean_area = summary_df["mean_area_avg"].to_numpy()
    std_area = summary_df["mean_area_std"].to_numpy()
    sil_avg = summary_df["silhouette_avg"].to_numpy()

    # Fit a quadratic reference c * sigma^2 anchored to the low-overlap regime (first 3 points)
    c_quad = float(np.mean(mean_area[:3] / (sigmas[:3] ** 2)))
    quad_ref = c_quad * (sigmas ** 2)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left panel: Mean cluster convex hull area vs sigma
    ax = axes[0]
    ax.errorbar(
        sigmas,
        mean_area,
        yerr=std_area,
        fmt="o-",
        capsize=4,
        linewidth=2,
        label="Observed mean cluster area (±1 SD across seeds)",
    )
    ax.plot(
        sigmas,
        quad_ref,
        linestyle="--",
        color="tab:orange",
        linewidth=1.8,
        label=rf"Quadratic reference ($\propto \sigma^2$, low-overlap fit)",
    )
    ax.set_xlabel(r"Dispersion ($\sigma$ = cluster_std)")
    ax.set_ylabel("Mean cluster convex hull area")
    ax.set_title("Cluster Area vs Data Dispersion")
    ax.legend(fontsize=8.5)
    ax.grid(True, alpha=0.4)

    # Right panel: Silhouette score vs sigma (shows onset of cluster overlap)
    ax2 = axes[1]
    ax2.plot(sigmas, sil_avg, "s-", color="tab:green", linewidth=2)
    ax2.set_xlabel(r"Dispersion ($\sigma$ = cluster_std)")
    ax2.set_ylabel("Mean silhouette score")
    ax2.set_title("Cluster Separation vs Data Dispersion")
    ax2.set_ylim(0, 1.0)
    ax2.grid(True, alpha=0.4)

    fig.suptitle(
        f"Effect of Dispersion on K-means Cluster Area (k={K_CLUSTERS}, n={N_POINTS}, {len(SEEDS)} seeds)",
        fontsize=12, y=0.95
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_hull_snapshots(seed_df: pd.DataFrame, path: str) -> None:
    """Show 2D clusters and their convex hull polygons at low, medium, and high sigma."""
    fig, axes = plt.subplots(1, len(EXAMPLE_SIGMAS), figsize=(14, 4.5), sharex=True, sharey=True)
    cmap = plt.get_cmap("tab10")

    for ax, sigma in zip(axes, EXAMPLE_SIGMAS):
        df = simulate_data(seed_df, n_points=N_POINTS, cluster_std=sigma, random_state=42)
        X = df[["x", "y"]].to_numpy(dtype=float)
        labels, centroids = sklearn_kmeans(X, k=K_CLUSTERS, random_state=42)

        areas = []
        for c in range(K_CLUSTERS):
            pts = X[labels == c]
            colour = cmap(c)
            ax.scatter(pts[:, 0], pts[:, 1], s=14, alpha=0.75, color=colour)
            if len(pts) >= 3:
                hull = ConvexHull(pts)
                areas.append(hull.volume)
                hull_pts = np.append(hull.vertices, hull.vertices[0])
                ax.plot(pts[hull_pts, 0], pts[hull_pts, 1], color=colour, linewidth=2)
                ax.fill(pts[hull_pts, 0], pts[hull_pts, 1], color=colour, alpha=0.12)

        ax.scatter(centroids[:, 0], centroids[:, 1], c="black", marker="x", s=80, linewidths=2)
        ax.set_title(f"sigma = {sigma:.1f}\nmean hull area = {np.mean(areas):.2f}")
        ax.set_xlabel("x")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.35)

    axes[0].set_ylabel("y")
    fig.suptitle("K-means Clusters and Convex Hulls Across Dispersion Levels", fontsize=12, y=0.95)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run the cluster experiment, print a summary table, and save outputs."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    seed_df = define_dataframe_structure(CLUSTER_SPECS)

    print("=" * 68)
    print("Task 4 Experiment: Effect of Dispersion on K-means Cluster Area")
    print("=" * 68)
    print(f"Centres    : k = {K_CLUSTERS} clusters, n = {N_POINTS} points per trial")
    print(f"Replicates : {len(SEEDS)} random seeds per dispersion level")
    print(f"Outputs    : {OUTPUT_DIR}/\n")

    records: List[dict] = []
    for sigma in SIGMA_VALUES:
        trial_means, trial_totals, trial_sils = [], [], []
        for seed in SEEDS:
            m_area, t_area, sil = run_single_trial(seed_df, sigma, seed)
            trial_means.append(m_area)
            trial_totals.append(t_area)
            trial_sils.append(sil)

        records.append({
            "sigma": sigma,
            "mean_area_avg": np.mean(trial_means),
            "mean_area_std": np.std(trial_means),
            "total_area_avg": np.mean(trial_totals),
            "silhouette_avg": np.mean(trial_sils),
        })

    summary_df = pd.DataFrame(records)
    print(summary_df.round(3).to_string(index=False))

    csv_path = os.path.join(OUTPUT_DIR, "cluster_area_summary.csv")
    export_to_csv(summary_df.round(4), csv_path, delimiter=",", include_index=False)

    curve_path = os.path.join(OUTPUT_DIR, "area_vs_dispersion.png")
    plot_area_vs_dispersion(summary_df, curve_path)

    hulls_path = os.path.join(OUTPUT_DIR, "convex_hull_snapshots.png")
    plot_hull_snapshots(seed_df, hulls_path)

    print("\nSaved files:")
    print(f"  - {csv_path}")
    print(f"  - {curve_path}")
    print(f"  - {hulls_path}")


if __name__ == "__main__":
    main()