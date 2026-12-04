#PRASIDHEE HATHI 04/12/2026
# FUNCTIONS USED: 
# from cluster_maker.dataframe_builder uses funcs: define_dataframe_structure, simulate_data
# from cluster_maker.algorithms uses funcs: kmeans
# from scipy.spatial uses func:  ConvexHull

# no files from cluster_maker will be modified

from __future__ import annotations

from typing import List, Dict, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

# Use cluster_maker's K-means and synthetic 2D data generators without editing package files.
from cluster_maker.algorithms import kmeans
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data


def _hull_area_2d(points: np.ndarray) -> float:
    """
    Compute the 2D area of the convex hull for a set of (n, 2) points.
    In scipy.spatial.ConvexHull for 2D inputs, `.volume` returns the 2D area
    (while `.area` returns the perimeter). At least 3 non-collinear points
    are required to form a non-degenerate 2D hull.
    """
    # Fewer than 3 points cannot enclose a 2D polygon area.
    if points.shape[0] < 3:
        return 0.0
    try:
        hull = ConvexHull(points)
        # For 2D ConvexHull objects, `.volume` corresponds to area.
        return float(hull.volume)
    except Exception:
        # Collinear or duplicate points can trigger a Qhull error; treat area as 0.
        return 0.0


def run_dispersion_experiment(
    dispersions: List[float] | None = None,
    n_points_per_cluster: int = 80,
    k: int = 3,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Simulate 2D clusters across a range of dispersion levels (cluster_std),
    fit K-means, and measure the convex-hull area of each identified cluster.
    """
    # Default sweep from tight clusters (0.2) to wide, overlapping spread (3.0).
    if dispersions is None:
        dispersions = [0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

    # Define 3 well-separated 2D cluster centres using dataframe_builder.
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": [-6.0, 0.0, 6.0]},
        {"name": "y", "reps": [0.0, 5.0, 0.0]},
    ])
    n_true_clusters = len(seed_df)
    total_points = n_points_per_cluster * n_true_clusters

    rows: List[Dict[str, Any]] = []
    # Offset random_state per dispersion level so each run is reproducible yet distinct.
    for idx, std in enumerate(dispersions):
        # Simulate 2D points around the seed centres with the current spread (cluster_std).
        df = simulate_data(
            seed_df=seed_df,
            n_points=total_points,
            cluster_std=std,
            random_state=random_state + idx,
        )
        # Extract only the 2D feature coordinates for clustering and hull calculation.
        X = df[["x", "y"]].to_numpy(dtype=float)

        # Partition the 2D points into k clusters using cluster_maker's K-means.
        labels, centroids = kmeans(X, k=k, random_state=random_state + idx)

        # Measure each K-means cluster's convex-hull area separately.
        cluster_areas: List[float] = []
        for cluster_id in range(k):
            cluster_pts = X[labels == cluster_id]
            area = _hull_area_2d(cluster_pts)
            cluster_areas.append(area)
            rows.append({
                "dispersion": std,
                "cluster_id": cluster_id,
                "n_points": int(cluster_pts.shape[0]),
                "hull_area": area,
                "centroid_x": float(centroids[cluster_id, 0]),
                "centroid_y": float(centroids[cluster_id, 1]),
            })

    return pd.DataFrame(rows)


def plot_experiment_results(results: pd.DataFrame) -> plt.Figure:
    """
    Create a two-panel graphic showing:
    1) Mean and individual cluster convex-hull areas vs. dispersion (cluster_std).
    2) Total combined cluster area vs. dispersion (cluster_std).
    """
    # Aggregate across the k clusters at each dispersion level to get mean, SD, and total area.
    summary = (
        results.groupby("dispersion", as_index=False)
        .agg(
            mean_area=("hull_area", "mean"),
            std_area=("hull_area", "std"),
            total_area=("hull_area", "sum"),
        )
    )
    # Replace NaN standard deviation (if only 1 cluster existed) with 0.0.
    summary["std_area"] = summary["std_area"].fillna(0.0)

    # Create side-by-side subplots: per-cluster spread on the left, total area on the right.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left panel: individual cluster trajectories plus the mean across clusters.
    for cluster_id, grp in results.groupby("cluster_id"):
        ax1.plot(
            grp["dispersion"],
            grp["hull_area"],
            marker="o",
            linestyle="--",
            alpha=0.65,
            label=f"Cluster {cluster_id} area",
        )
    ax1.errorbar(
        summary["dispersion"],
        summary["mean_area"],
        yerr=summary["std_area"],
        fmt="-s",
        color="black",
        capsize=4,
        linewidth=2,
        label="Mean cluster area (±1 SD)",
    )
    ax1.set_title("Per-Cluster Convex Hull Area vs. Dispersion")
    ax1.set_xlabel("Simulated Dispersion (cluster_std)")
    ax1.set_ylabel("2D Convex Hull Area")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Right panel: total combined area summed across all K-means clusters.
    ax2.plot(
        summary["dispersion"],
        summary["total_area"],
        marker="o",
        linewidth=2,
        color="tab:purple",
    )
    ax2.set_title("Total K-Means Cluster Area vs. Dispersion")
    ax2.set_xlabel("Simulated Dispersion (cluster_std)")
    ax2.set_ylabel("Sum of 2D Convex Hull Areas")
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Effect of Data Dispersion on K-Means Cluster Area (2D)")
    fig.tight_layout()
    return fig


def main() -> None:
    # Run the experiment across seven dispersion values, print a summary table, and show plots.
    dispersions = [0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    results = run_dispersion_experiment(
        dispersions=dispersions,
        n_points_per_cluster=80,
        k=3,
        random_state=42,
    )

    summary = (
        results.groupby("dispersion", as_index=False)
        .agg(
            mean_area=("hull_area", "mean"),
            total_area=("hull_area", "sum"),
        )
    )
    print("\nSummary of 2D Convex Hull Areas by Dispersion (cluster_std):")
    print(summary.to_string(index=False))

    plot_experiment_results(results)
    # Block until the user closes the matplotlib window.
    plt.show()


if __name__ == "__main__":
    main()