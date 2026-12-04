"""
Experiment: how does the spread of the data affect the area of K-means clusters? (Task 4)

I simulate 2D data around three fixed centres with dataframe_builder, trying
a range of standard deviations (how spread out each group is). Each dataset
is clustered with the K-means in cluster_maker, and the size of each cluster
is measured as the area of its convex hull (scipy.spatial.ConvexHull). Every
setting is repeated with several random seeds, so the results don't depend on
one lucky sample.

Usage (from the project root):
    python demo/cluster_experiment.py
"""

from __future__ import annotations

import os
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")  # save figures to file without opening windows

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

from cluster_maker import compute_inertia, define_dataframe_structure, kmeans, simulate_data

CENTRES = {"X1": [0.0, 6.0, 3.0], "X2": [0.0, 0.0, 5.0]}  # three fixed cluster centres
K = 3
N_POINTS = 300
STD_VALUES = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
N_REPEATS = 5        # independent datasets per standard deviation
N_RESTARTS = 10      # K-means runs per dataset; the lowest-inertia run is kept
EXAMPLE_STDS = [0.5, 1.5, 4.0]
SMALL_STD_MAX = 1.0  # spreads up to here: clusters clearly separated
LARGE_STD_MIN = 2.0  # spreads from here: clusters overlap
OUTPUT_DIR = os.path.join("demo_output", "cluster_experiment")


def simulate(cluster_std: float, seed: int) -> np.ndarray:
    """Make a 2D dataset of N_POINTS points around the three centres, with the given spread."""
    seed_df = define_dataframe_structure(
        [{"name": name, "reps": reps} for name, reps in CENTRES.items()]
    )
    df = simulate_data(seed_df, n_points=N_POINTS, cluster_std=cluster_std, random_state=seed)
    return df[list(CENTRES)].to_numpy(dtype=float)


def best_kmeans(X: np.ndarray, seed: int) -> np.ndarray:
    """
    Run the package's K-means several times and keep the labels from the run
    with the lowest inertia.

    A single run can get stuck with two centres in the same group, which then
    makes one cluster far too big. Keeping the best of several runs avoids this.
    """
    best_labels, best_inertia = None, np.inf
    for restart in range(N_RESTARTS):
        labels, centroids = kmeans(X, k=K, random_state=seed * 100 + restart)
        inertia = compute_inertia(X, labels, centroids)
        if inertia < best_inertia:
            best_labels, best_inertia = labels, inertia
    return best_labels


def hull_areas(X: np.ndarray, labels: np.ndarray) -> List[float]:
    """
    Work out the area of the convex hull around each cluster.

    In 2D, ConvexHull.volume gives the area inside the hull, while
    ConvexHull.area would actually give the perimeter. A cluster needs at least
    3 points to have a hull, so smaller ones are skipped.
    """
    areas = []
    for cluster_id in np.unique(labels):
        points = X[labels == cluster_id]
        if len(points) >= 3:
            areas.append(ConvexHull(points).volume)
    return areas


def run_experiment() -> pd.DataFrame:
    """
    Run the whole experiment for every spread in STD_VALUES.

    Returns
    -------
    results : pandas.DataFrame
        One row per standard deviation, with the mean and standard deviation
        (over repeats) of the average cluster hull area.
    """
    rows: List[Dict[str, float]] = []
    for std in STD_VALUES:
        mean_areas = [np.mean(hull_areas(X, best_kmeans(X, seed)))
                      for seed in range(N_REPEATS)
                      for X in [simulate(std, seed)]]
        rows.append({"cluster_std": std,
                     "mean_area": np.mean(mean_areas),
                     "sd_area": np.std(mean_areas)})
    return pd.DataFrame(rows)


def fit_power_law(results: pd.DataFrame, low: float, high: float):
    """
    Fit a straight line to log(area) against log(std), using spreads between low and high.

    The slope of the line is the power in area ~ std^slope, so a slope of 2
    means the area grows with the square of the spread.
    """
    subset = results[(results["cluster_std"] >= low) & (results["cluster_std"] <= high)]
    slope, intercept = np.polyfit(np.log(subset["cluster_std"]), np.log(subset["mean_area"]), 1)
    return slope, intercept


def plot_area_vs_std(results: pd.DataFrame, slope: float, intercept: float, path: str) -> None:
    """Plot the average hull area against the spread on log-log axes, with the fitted line for small spreads."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(results["cluster_std"], results["mean_area"], yerr=results["sd_area"],
                fmt="o", capsize=4, label=f"Mean cluster area ({N_REPEATS} datasets each)")
    std_grid = np.linspace(min(STD_VALUES), max(STD_VALUES), 100)
    ax.plot(std_grid, np.exp(intercept) * std_grid ** slope, "--",
            label=f"Small-spread fit: area ~ std^{slope:.2f} (extended)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Cluster standard deviation (dispersion)")
    ax.set_ylabel("Mean convex hull area of a K-means cluster")
    ax.set_title("Cluster area grows with dispersion")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_examples(path: str) -> None:
    """Draw an example dataset for a few spreads, with each K-means cluster and its convex hull."""
    fig, axes = plt.subplots(1, len(EXAMPLE_STDS), figsize=(5 * len(EXAMPLE_STDS), 5))
    for ax, std in zip(axes, EXAMPLE_STDS):
        X = simulate(std, seed=0)
        labels = best_kmeans(X, seed=0)
        ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=10)
        for cluster_id in np.unique(labels):
            points = X[labels == cluster_id]
            hull = ConvexHull(points)
            closed = np.append(hull.vertices, hull.vertices[0])
            ax.plot(points[closed, 0], points[closed, 1], "r-", linewidth=1)
        ax.set_title(f"std = {std}: mean hull area {np.mean(hull_areas(X, labels)):.1f}")
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.set_aspect("equal")
    fig.suptitle("K-means clusters (colours) and their convex hulls (red)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run the experiment, print the results table and findings, and save the plots."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 64)
    print("Experiment: dispersion of the data vs area of K-means clusters")
    print("=" * 64)
    print(f"{K} clusters, {N_POINTS} points, {N_REPEATS} datasets per spread, "
          f"best of {N_RESTARTS} K-means runs each.\n")

    results = run_experiment()
    print(results.round({"mean_area": 2, "sd_area": 2}).to_string(index=False))

    slope_small, intercept_small = fit_power_law(results, 0, SMALL_STD_MAX)
    slope_large, _ = fit_power_law(results, LARGE_STD_MIN, np.inf)
    print(f"\nSeparated clusters (std <= {SMALL_STD_MAX}): area ~ std^{slope_small:.2f}, "
          f"so doubling the spread multiplies the area by about {2 ** slope_small:.1f}")
    print(f"Overlapping clusters (std >= {LARGE_STD_MIN}): area ~ std^{slope_large:.2f}, "
          f"so doubling the spread multiplies the area by about {2 ** slope_large:.1f}")
    print("An area should scale like std^2 (factor 4). Growth slows once clusters overlap,")
    print("because K-means then has to split the shared cloud of points between clusters.")

    curve_path = os.path.join(OUTPUT_DIR, "area_vs_std.png")
    examples_path = os.path.join(OUTPUT_DIR, "example_hulls.png")
    plot_area_vs_std(results, slope_small, intercept_small, curve_path)
    plot_examples(examples_path)
    print("\nSaved plots:")
    print(f"  - {curve_path}")
    print(f"  - {examples_path}")
    print("See EXPLANATION.md (Task 4 section) for a discussion of the results.")


if __name__ == "__main__":
    main()
