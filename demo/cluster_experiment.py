###
## cluster_maker: computational experiment
## MA52109 Practical - University of Bath
###

"""
Experiment: how does the dispersion of simulated 2D data affect the area
occupied by the clusters found with K-means?

Design
------
1. Three clusters with fixed centres, 10 units apart, are simulated with
   cluster_maker.dataframe_builder. The dispersion is the standard deviation
   of the Gaussian noise around each centre (cluster_std).
2. The points are clustered with the K-means of cluster_maker (k = 3). K-means
   starts from random centroids, so it is run several times and the solution
   with the smallest inertia is kept.
3. The area of a cluster is the area of the convex hull of its points
   (scipy.spatial.ConvexHull). The measure is the mean area of the 3 clusters.
4. Steps 1-3 are repeated for several dispersions, with N_REPEATS new random
   datasets for each dispersion.

Run it from the project root with:
    python demo/cluster_experiment.py
The figures are saved in the folder demo_output/.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

from cluster_maker import (
    compute_inertia,
    define_dataframe_structure,
    kmeans,
    simulate_data,
)

OUTPUT_DIR = "demo_output"
CENTRES = [(0.0, 0.0), (10.0, 0.0), (5.0, 8.66)]   # cluster centres (x, y)
N_POINTS = 300                                     # points in each dataset
SIGMAS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]  # dispersions to test
N_REPEATS = 20                                     # datasets per dispersion
N_STARTS = 5                                       # K-means starts per dataset
EXAMPLE_SIGMAS = [0.5, 2.0, 4.0]                   # dispersions shown in figure 1

SEED_DF = define_dataframe_structure([
    {"name": "x", "reps": [c[0] for c in CENTRES]},
    {"name": "y", "reps": [c[1] for c in CENTRES]},
])


def make_data(sigma: float, seed: int) -> np.ndarray:
    """
    Simulate N_POINTS points around the centres with dispersion sigma.

    Returns
    -------
    X : ndarray of shape (N_POINTS, 2)
    """
    data = simulate_data(SEED_DF, n_points=N_POINTS, cluster_std=sigma,
                         random_state=seed)
    return data[["x", "y"]].to_numpy(dtype=float)


def best_kmeans(X: np.ndarray, k: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run the K-means of cluster_maker N_STARTS times and keep the best solution.

    A single start can get stuck in a poor solution (two centroids in the same
    cluster), so the solution with the smallest inertia is returned.

    Returns
    -------
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (k, n_features)
    """
    best = None
    for start in range(N_STARTS):
        labels, centroids = kmeans(X, k, random_state=seed * 100 + start)
        inertia = compute_inertia(X, labels, centroids)
        if best is None or inertia < best[0]:
            best = (inertia, labels, centroids)
    return best[1], best[2]


def cluster_areas(X: np.ndarray, labels: np.ndarray, k: int) -> List[float]:
    """
    Area of the convex hull of each cluster.

    For 2D points ConvexHull.volume is the area (ConvexHull.area is the
    perimeter).
    """
    return [float(ConvexHull(X[labels == c]).volume) for c in range(k)]


def run_experiment(k: int) -> Dict[float, List[float]]:
    """
    Run the experiment.

    Returns
    -------
    results : dict
        Maps each dispersion to the list of N_REPEATS mean cluster areas.
    """
    results: Dict[float, List[float]] = {}
    for i, sigma in enumerate(SIGMAS):
        areas = []
        for repeat in range(N_REPEATS):
            seed = 1000 * i + repeat            # a different dataset every time
            X = make_data(sigma, seed)
            labels, _ = best_kmeans(X, k, seed)
            areas.append(float(np.mean(cluster_areas(X, labels, k))))
        results[sigma] = areas
    return results


def plot_examples(k: int, path: str) -> None:
    """Figure 1: one dataset for each of the EXAMPLE_SIGMAS, with the hulls."""
    fig, ax = plt.subplots(1, len(EXAMPLE_SIGMAS), figsize=(15, 5))
    for i, sigma in enumerate(EXAMPLE_SIGMAS):
        X = make_data(sigma, seed=0)
        labels, _ = best_kmeans(X, k, seed=0)
        ax[i].scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=10)
        for c in range(k):
            points = X[labels == c]
            hull = ConvexHull(points)
            corners = list(hull.vertices) + [hull.vertices[0]]   # close the polygon
            ax[i].plot(points[corners, 0], points[corners, 1], "k-")
        mean_area = np.mean(cluster_areas(X, labels, k))
        ax[i].set_title(f"Dispersion {sigma}: mean cluster area {mean_area:.1f}")
        ax[i].set_xlabel("x")
        ax[i].set_ylabel("y")
        ax[i].set_xlim(-14, 24)
        ax[i].set_ylim(-14, 22)
        ax[i].grid(True)
    fig.suptitle("K-means clusters (colours) and their convex hulls (black)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_results(results: Dict[float, List[float]], path: str) -> None:
    """Figure 2: mean cluster area against dispersion, with a dispersion^2 curve."""
    sigmas = np.array(SIGMAS)
    means = np.array([np.mean(results[s]) for s in SIGMAS])
    reference = means[0] / sigmas[0] ** 2 * sigmas ** 2

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for sigma in SIGMAS:
        ax.scatter([sigma] * N_REPEATS, results[sigma], s=12, alpha=0.3,
                   color="grey")
    ax.scatter([], [], s=12, alpha=0.3, color="grey", label="one dataset")
    ax.plot(sigmas, means, "o-", label="mean of the datasets")
    ax.plot(sigmas, reference, "--",
            label=f"area proportional to dispersion$^2$ (fitted at {SIGMAS[0]})")
    ax.set_xlabel("Dispersion (standard deviation of each cluster)")
    ax.set_ylabel("Mean area of the K-means clusters")
    ax.set_title("Area occupied by K-means clusters against dispersion")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run the experiment, print the results and save the figures."""
    k = len(CENTRES)
    print(f"Experiment: {k} clusters, {N_POINTS} points, {N_REPEATS} datasets "
          f"for each of {len(SIGMAS)} dispersions.")
    print("Running (this takes a few seconds) ...")
    results = run_experiment(k)

    print("\n dispersion   mean area   std over datasets   area / dispersion^2")
    ratios = []
    for sigma in SIGMAS:
        mean, std = np.mean(results[sigma]), np.std(results[sigma])
        ratios.append(mean / sigma ** 2)
        print(f"   {sigma:5.1f}     {mean:9.1f}      {std:9.1f}          "
              f"{ratios[-1]:7.2f}")

    print(f"\nArea / dispersion^2 is {ratios[0]:.1f} at dispersion {SIGMAS[0]} "
          f"and {ratios[-1]:.1f} at dispersion {SIGMAS[-1]}.")
    if ratios[-1] < 0.8 * ratios[0]:
        print("The area grows like dispersion^2 for small dispersions, then more "
              "slowly: the clusters start to touch and K-means splits the "
              "overlapping points between them.")
    else:
        print("The area grows like dispersion^2 over the whole range tested.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path_1 = os.path.join(OUTPUT_DIR, "cluster_experiment_examples.png")
    path_2 = os.path.join(OUTPUT_DIR, "cluster_experiment_area.png")
    plot_examples(k, path_1)
    plot_results(results, path_2)
    print(f"\nFigures saved in {OUTPUT_DIR}/:")
    print(f"  {os.path.basename(path_1)}")
    print(f"  {os.path.basename(path_2)}")


if __name__ == "__main__":
    main()
