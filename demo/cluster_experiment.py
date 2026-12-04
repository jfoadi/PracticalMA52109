"""Study how simulated-data dispersion changes K-means cluster area.

Run from the project root:
    python demo/cluster_experiment.py

The experiment simulates two-dimensional data at several noise levels, clusters
each dataset with cluster_maker's K-means, and sums the ConvexHull area of each
identified cluster. It repeats each level with multiple random seeds.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from cluster_maker.algorithms import kmeans
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DISPERSIONS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5)
REPEATS = 8
N_POINTS = 360
N_CLUSTERS = 3


def total_cluster_hull_area(points: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Sum each cluster's 2D convex-hull area (degenerate hulls count as 0)."""
    total_area = 0.0
    for cluster_id in range(k):
        cluster_points = points[labels == cluster_id]
        if len(cluster_points) < 3:
            continue
        try:
            # In two dimensions scipy reports the hull area in the volume attribute.
            total_area += float(ConvexHull(cluster_points).volume)
        except QhullError:
            # Collinear points have no enclosed two-dimensional area.
            continue
    return total_area


def run_experiment() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return tested dispersions, mean summed area, and area standard deviation."""
    centres = define_dataframe_structure(
        [
            {"name": "x", "reps": [-6.0, 0.0, 6.0]},
            {"name": "y", "reps": [-4.0, 6.0, -4.0]},
        ]
    )

    mean_areas = []
    std_areas = []
    for dispersion in DISPERSIONS:
        areas = []
        for seed in range(REPEATS):
            data = simulate_data(
                centres,
                n_points=N_POINTS,
                cluster_std=dispersion,
                random_state=seed,
            )
            points = data[["x", "y"]].to_numpy(dtype=float)
            labels, _ = kmeans(
                points,
                k=N_CLUSTERS,
                random_state=seed,
            )
            areas.append(total_cluster_hull_area(points, labels, N_CLUSTERS))
        mean_areas.append(float(np.mean(areas)))
        std_areas.append(float(np.std(areas, ddof=1)))

    return (
        np.asarray(DISPERSIONS, dtype=float),
        np.asarray(mean_areas),
        np.asarray(std_areas),
    )


def main() -> None:
    dispersions, mean_areas, std_areas = run_experiment()

    print("Dispersion | Mean summed cluster area | Standard deviation")
    for dispersion, mean_area, std_area in zip(dispersions, mean_areas, std_areas):
        print(f"{dispersion:10.2f} | {mean_area:24.2f} | {std_area:18.2f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        dispersions,
        mean_areas,
        yerr=std_areas,
        marker="o",
        capsize=4,
        linewidth=2,
    )
    ax.set(
        title="Data dispersion and K-means cluster area",
        xlabel="Standard deviation of simulated noise",
        ylabel="Summed convex-hull area of K-means clusters",
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    output_path = Path(__file__).resolve().parent / "cluster_dispersion_experiment.png"
    fig.savefig(output_path, dpi=160)
    print(f"\nGraph saved to {output_path.relative_to(PROJECT_ROOT)}")
    if "agg" not in plt.get_backend().lower():
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

