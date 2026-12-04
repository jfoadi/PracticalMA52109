from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull, QhullError

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans

def compute_cluster_areas(X: np.ndarray, labels: np.ndarray, k: int) -> list[float]:
    # Calculate the 2D convex hull area for each K-means cluster
    areas: list[float] = []
    for cluster_id in range(k):
        cluster_points = X[labels == cluster_id]
        if len(cluster_points) < 3:
            areas.append(0.0)
            continue
        try:
            hull = ConvexHull(cluster_points)
            # this should give area although it is called hull.volume
            areas.append(float(hull.volume))
        except QhullError:
            areas.append(0.0)
    return areas


def run_experiment(
    dispersions: np.ndarray,
    n_points: int = 300,
    k: int = 3,
    random_state: int = 42,
) -> dict:
    # Run K-means across increasing cluster_std values and record hull areas.
    # Define the fixed (x, y) centre coordinates for our 3 synthetic clusters:
    # Cluster 0 at (0, 0), Cluster 1 at (8, 0), and Cluster 2 at (4, 7)
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": [0.0, 8.0, 4.0]},
        {"name": "y", "reps": [0.0, 0.0, 7.0]},
    ])

    mean_areas = []
    total_areas = []
    snapshots = {}
    snapshot_targets = {dispersions[0], dispersions[len(dispersions) // 2], dispersions[-1]}

# Loop through each standard deviation value in the experiment
    for std in dispersions:
        sim_df = simulate_data(
            seed_df,
            n_points=n_points,
            cluster_std=float(std),
            random_state=random_state,
        )
        # Extract just the x and y columns as a 2D NumPy array for clustering
        X = sim_df[["x", "y"]].to_numpy(dtype=float)
        labels, centroids = kmeans(X, k=k, random_state=random_state)

        areas = compute_cluster_areas(X, labels, k)
        mean_areas.append(np.mean(areas))
        total_areas.append(np.sum(areas))

        if std in snapshot_targets:
            snapshots[float(std)] = (X, labels, centroids)

    return {
        "dispersions": dispersions,
        "mean_areas": np.array(mean_areas),
        "total_areas": np.array(total_areas),
        "snapshots": snapshots,
        "k": k,
    }
def plot_results(results: dict, output_path: str) -> None:
    #Plot cluster area vs. dispersion alongside representative hull snapshots.
    dispersions = results["dispersions"]
    mean_areas = results["mean_areas"]
    total_areas = results["total_areas"]
    snapshots = results["snapshots"]
    k = results["k"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Top-left: Area vs. dispersion curve
    ax_curve = axes[0, 0]
    ax_curve.plot(dispersions, mean_areas, marker="o", label="Mean cluster area")
    ax_curve.plot(dispersions, total_areas, marker="s", linestyle="--", label="Total cluster area")
    ax_curve.set_xlabel("Dispersion (cluster_std)")
    ax_curve.set_ylabel("Convex Hull Area (2D)")
    ax_curve.set_title("K-Means Cluster Area vs. Data Dispersion")
    ax_curve.grid(True, alpha=0.3)
    ax_curve.legend()


    snapshot_axes = [axes[0, 1], axes[1, 0], axes[1, 1]]
    colours = ["tab:blue", "tab:orange", "tab:green"]

    for ax, (std, (X, labels, centroids)) in zip(snapshot_axes, sorted(snapshots.items())):
        for cluster_id in range(k):
            pts = X[labels == cluster_id]
            colour = colours[cluster_id % len(colours)]
            ax.scatter(pts[:, 0], pts[:, 1], s=15, alpha=0.65, color=colour, label=f"Cluster {cluster_id}")
            if len(pts) >= 3:
                try:
                    hull = ConvexHull(pts)
                    hull_vertices = np.append(hull.vertices, hull.vertices[0])
                    ax.plot(pts[hull_vertices, 0], pts[hull_vertices, 1], color=colour, linewidth=1.5)
                except QhullError:
                    pass
        ax.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="x", s=80, linewidths=2)
        ax.set_title(f"Dispersion cluster_std = {std:.2f}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.show()
    plt.close(fig)


def main() -> None:
    dispersions = np.linspace(0.2, 3.5, 12)
    results = run_experiment(dispersions=dispersions, n_points=300, k=3, random_state=42)

    print("Dispersion (cluster_std) | Mean Cluster Area | Total Cluster Area")
    print("-" * 64)
    for std, mean_a, tot_a in zip(
        results["dispersions"], results["mean_areas"], results["total_areas"]
    ):
        print(f"{std:24.2f} | {mean_a:17.3f} | {tot_a:18.3f}")

    output_path = os.path.join("demo_output", "cluster_experiment.png")
    plot_results(results, output_path=output_path)
    print(f"\nSaved experiment figure to {output_path}")


if __name__ == "__main__":
    main()