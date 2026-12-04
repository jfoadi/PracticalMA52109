###
## cluster_maker: computational experiment
## How does the dispersion of simulated 2D data affect the area
## occupied by clusters identified using K-means?
##
## Run from the project root with:
## python demo/cluster_experiment.py
###

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans

k = 3  # number of clusters
n_points = 300  # total number of points in the dataset
dispersions = np.linspace(0.25, 4.0, 16)
n_repeats = 5  # repeats (random seeds) per dispersion value


def mean_hull_area(X, labels, k):
    """
    Return the mean convex-hull area of the k clusters in X.

    In 2D, ConvexHull.volume is the area
    Clusters with fewer than 3 points have no area and are skipped.
    """
    areas = [ConvexHull(X[labels == c]).volume
             for c in range(k) if np.sum(labels == c) >= 3]
    return np.mean(areas)


def run_experiment():
    """
    For each dispersion value, simulate data, cluster it with K-means and
    record the mean and standard deviation of the cluster area over repeats.
    """
    df = define_dataframe_structure([
        {"name": "x", "reps": [0.0, 10.0, 5.0]},
        {"name": "y", "reps": [0.0, 0.0, 8.0]},
    ])

    means, stds = [], []
    for dispersion in dispersions:
        areas = []
        for seed in range(n_repeats):
            data = simulate_data(df, n_points=n_points,
                                 cluster_std=dispersion, random_state=seed)
            X = data[["x", "y"]].to_numpy()
            labels, centroids = kmeans(X, k=k, random_state=seed)
            areas.append(mean_hull_area(X, labels, k))
        means.append(np.mean(areas))
        stds.append(np.std(areas))
    return np.array(means), np.array(stds)


def plot_results(means, stds):
    """
    Plot mean cluster area against dispersion.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(dispersions, means, yerr=stds, marker="o", capsize=3,
                label="Mean K-means cluster area")
    ax.set_xlabel("Dispersion of simulated data")
    ax.set_ylabel("Mean convex-hull area of clusters")
    ax.set_title("Effect of dispersion on K-means cluster area")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    means, stds = run_experiment()
    for d, m, s in zip(dispersions, means, stds):
        print(f"dispersion = {d:.2f}   mean area = {m:.2f}   s.d. = {s:.2f}")
    plot_results(means, stds)