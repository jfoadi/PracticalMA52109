###
## cluster_maker: K-means dispersion experiment
## November 2026
##
## This program investigates how data dispersion affects the total
## convex-hull area of clusters produced by K-means.
##
## The program performs the following operations:
## 1. Simulates data across a range of dispersion values and random seeds.
## 2. Calculates the summed convex-hull area for each simulation.
## 3. Plots the mean area trend and representative cluster hulls.
###

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull

from cluster_maker.algorithms import kmeans
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data


RANDOM_SEEDS = range(10)
N_POINTS = 300
N_CLUSTERS = 3
DISPERSIONS = np.array([0.3, 0.6, 0.9, 1.2, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0])


def cluster_hulls(X, labels):
    """Return convex hulls for clusters with at least three unique points."""
    hulls = {}
    for cluster_id in np.unique(labels):
        points = X[labels == cluster_id]
        if len(np.unique(points, axis=0)) >= 3:
            hulls[cluster_id] = (points, ConvexHull(points))
    return hulls


def run_experiment(seed_df):
    """Measure summed cluster-hull area for each dispersion and random seed."""
    areas = np.empty((len(DISPERSIONS), len(RANDOM_SEEDS)))

    for dispersion_index, dispersion in enumerate(DISPERSIONS):
        for seed_index, seed in enumerate(RANDOM_SEEDS):
            data = simulate_data(
                seed_df,
                n_points=N_POINTS,
                cluster_std=float(dispersion),
                random_state=seed,
            )
            X = data[["x", "y"]].to_numpy(dtype=float)
            labels, _ = kmeans(
                X,
                k=N_CLUSTERS,
                random_state=seed,
            )
            hulls = cluster_hulls(X, labels)
            areas[dispersion_index, seed_index] = sum(
                hull.volume for _, hull in hulls.values()
            )

    return areas


def plot_results(seed_df, areas):
    """Plot the mean area trend and example clustered data with hulls."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    area_ax = axes[0, 0]
    means = areas.mean(axis=1)
    stds = areas.std(axis=1, ddof=1)
    area_ax.errorbar(
        DISPERSIONS,
        means,
        yerr=stds,
        marker="o",
        capsize=4,
    )
    area_ax.set_xlabel("Data dispersion (standard deviation)")
    area_ax.set_ylabel("Sum of cluster convex-hull areas")
    area_ax.set_title("Mean area across 10 simulations (±1 SD)")
    area_ax.grid(True)

    example_indices = [0, len(DISPERSIONS) // 2, len(DISPERSIONS) - 1]
    example_axes = [axes[0, 1], axes[1, 0], axes[1, 1]]
    for dispersion_index, ax in zip(example_indices, example_axes):
        dispersion = float(DISPERSIONS[dispersion_index])
        data = simulate_data(
            seed_df,
            n_points=N_POINTS,
            cluster_std=dispersion,
            random_state=0,
        )
        X = data[["x", "y"]].to_numpy(dtype=float)
        labels, _ = kmeans(X, k=N_CLUSTERS, random_state=0)
        hulls = cluster_hulls(X, labels)

        ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=12, alpha=0.7)
        for points, hull in hulls.values():
            vertices = points[hull.vertices]
            vertices = np.vstack([vertices, vertices[0]])
            ax.plot(vertices[:, 0], vertices[:, 1], color="black", linewidth=1.2)

        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"Dispersion = {dispersion:.1f}")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Effect of data dispersion on K-means cluster area")
    fig.tight_layout()
    return fig


def main():
    seed_df = define_dataframe_structure(
        [
            {"name": "x", "reps": [-4.0, 4.0, 0.0]},
            {"name": "y", "reps": [0.0, 0.0, 6.0]},
        ]
    )
    areas = run_experiment(seed_df)

    print("Dispersion | Mean total hull area | Standard deviation")
    for dispersion, trial_areas in zip(DISPERSIONS, areas):
        print(
            f"{dispersion:9.1f} | {trial_areas.mean():20.2f} | "
            f"{trial_areas.std(ddof=1):18.2f}"
        )

    fig = plot_results(seed_df, areas)
    output_path = (
        Path(__file__).resolve().parents[1]
        / "demo_outputs"
        / "cluster_experiment.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved to {output_path}.")
    plt.show()


if __name__ == "__main__":
    main()
