###
## cluster_maker: experiment on cluster dispersion and cluster area
## MA52109 Practical - University of Bath
## December 2026
## This file was generated with the help of Claude (Anthropic) in line with University of Bath's
## open lane assessment AI usage guidelines and then edited by me (Aniket Gharpure).
##
## This program investigates how the dispersion (cluster_std) of simulated
## 2D data affects the area of the clusters found by K-means.
##
## 1. Simulates 2D data around three fixed centres for several values of cluster_std.
## 2. Clusters each dataset with the cluster_maker K-means (k = 3, best of 5 starts).
## 3. Measures the area of each cluster with its convex hull (ConvexHull).
## 4. Plots the mean cluster area against cluster_std, for K-means and true clusters.
###

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans
from cluster_maker.evaluation import compute_inertia


if __name__ == "__main__":
    # Three fixed cluster centres (equilateral triangle with side 10)
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": [0.0, 10.0, 5.0]},
        {"name": "y", "reps": [0.0, 0.0, 8.66]},
    ])

    stds = np.linspace(0.25, 5.0, 20)   # dispersions to test
    n_repeats = 5                       # datasets per dispersion
    k = 3

    kmeans_area = []
    true_area = []
    for std in stds:
        km_rep = []
        true_rep = []
        for rep in range(n_repeats):
            # Simulate data
            df = simulate_data(seed_df, n_points=300, cluster_std=std, random_state=rep)
            X = df[["x", "y"]].to_numpy()

            # K-means from 5 random starts, keeping the lowest inertia
            # (a single start can merge two clusters into one)
            best_inertia = np.inf
            for start in range(5):
                lab, cen = kmeans(X, k=k, random_state=start)
                inertia = compute_inertia(X, lab, cen)
                if inertia < best_inertia:
                    best_inertia, labels = inertia, lab

            # In 2D, ConvexHull(...).volume is the area (.area is the perimeter)
            km_rep.append(np.mean([ConvexHull(X[labels == j]).volume for j in range(k)]))
            true_rep.append(np.mean([ConvexHull(X[df["true_cluster"] == j]).volume for j in range(k)]))
        kmeans_area.append(np.mean(km_rep))
        true_area.append(np.mean(true_rep))

    # Print results
    print("\n#########")
    print("###### Mean cluster area ######")
    print("#########\n")
    for std, km, tr in zip(stds, kmeans_area, true_area):
        print(f"cluster_std = {std:.2f}: K-means area = {km:7.2f}, true area = {tr:7.2f}")

    # Plot mean cluster area against dispersion
    plt.figure(figsize=(7, 5))
    plt.plot(stds, kmeans_area, "o-", label="K-means clusters")
    plt.plot(stds, true_area, "s--", label="True clusters")
    plt.xlabel("cluster_std")
    plt.ylabel("Mean convex hull area per cluster")
    plt.title("Effect of dispersion on cluster area")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()
