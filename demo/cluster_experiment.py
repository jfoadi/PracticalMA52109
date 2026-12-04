"""Study how point dispersion affects the area of K-means cluster hulls."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from cluster_maker.algorithms import kmeans
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data


N_POINTS = 240
N_REPEATS = 12
DISPERSIONS = np.linspace(0.25, 2.0, 8)
K = 3


def make_centres():
    """Return three fixed centres so dispersion is the main changing factor."""
    return define_dataframe_structure(
        [
            {"name": "x", "reps": [-4.0, 0.0, 4.0]},
            {"name": "y", "reps": [0.0, 4.0, 0.0]},
        ]
    )


def total_cluster_hull_area(X: np.ndarray, labels: np.ndarray) -> float:
    """Sum the 2D convex-hull areas of clusters with enough points."""
    total_area = 0.0
    for cluster_id in np.unique(labels):
        points = X[labels == cluster_id]
        if len(points) < 3:
            continue
        try:
            # In two dimensions, ConvexHull.volume is the polygon area.
            total_area += float(ConvexHull(points).volume)
        except QhullError:
            # Fewer than three non-collinear points do not enclose an area.
            continue
    return total_area


def run_experiment() -> tuple[np.ndarray, np.ndarray]:
    """Return dispersion values and repeated measurements of total area."""
    centres = make_centres()
    areas = np.zeros((len(DISPERSIONS), N_REPEATS), dtype=float)

    for spread_index, dispersion in enumerate(DISPERSIONS):
        for repeat in range(N_REPEATS):
            seed = 1000 + spread_index * N_REPEATS + repeat
            data = simulate_data(
                centres,
                n_points=N_POINTS,
                cluster_std=float(dispersion),
                random_state=seed,
            )
            X = data[["x", "y"]].to_numpy(dtype=float)
            labels, _ = kmeans(X, k=K, random_state=seed)
            areas[spread_index, repeat] = total_cluster_hull_area(X, labels)

    return DISPERSIONS, areas


def plot_example(ax, dispersion: float, seed: int) -> None:
    """Draw a K-means result and the hull boundaries for one dataset."""
    data = simulate_data(
        make_centres(),
        n_points=N_POINTS,
        cluster_std=float(dispersion),
        random_state=seed,
    )
    X = data[["x", "y"]].to_numpy(dtype=float)
    labels, _ = kmeans(X, k=K, random_state=seed)
    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=12, alpha=0.65)

    for cluster_id in np.unique(labels):
        points = X[labels == cluster_id]
        if len(points) < 3:
            continue
        try:
            hull = ConvexHull(points)
        except QhullError:
            continue
        boundary = points[hull.vertices]
        boundary = np.vstack((boundary, boundary[0]))
        ax.plot(boundary[:, 0], boundary[:, 1], linewidth=1.5)

    ax.set_title(f"Spread = {dispersion:.2f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)


def main() -> None:
    dispersions, areas = run_experiment()
    means = areas.mean(axis=1)
    standard_deviations = areas.std(axis=1, ddof=1)

    print("Total area of the K-means cluster convex hulls (square units)")
    print("Spread   Mean area   Repeat-to-repeat SD")
    for dispersion, mean, std in zip(dispersions, means, standard_deviations):
        print(f"{dispersion:>5.2f}    {mean:>8.2f}    {std:>8.2f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    plot_example(axes[0], dispersions[0], seed=2026)
    axes[0].set_title(f"Low spread = {dispersions[0]:.2f}")
    plot_example(axes[1], dispersions[-1], seed=2026)
    axes[1].set_title(f"High spread = {dispersions[-1]:.2f}")

    axes[2].errorbar(
        dispersions,
        means,
        yerr=standard_deviations,
        marker="o",
        capsize=4,
    )
    axes[2].set_xlabel("Gaussian spread (standard deviation)")
    axes[2].set_ylabel("Sum of cluster hull areas")
    axes[2].set_title(f"Mean across {N_REPEATS} simulations (±1 SD)")
    axes[2].grid(alpha=0.3)

    fig.suptitle("How data dispersion changes K-means cluster area")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
