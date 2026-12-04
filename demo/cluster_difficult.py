###
## Cluster Difficult
## Katherine Hall - University of Bath
## December 4 2026
###

"""
Demonstration script showing the effectiveness of the new density-based
clustering algorithm (DBSCAN / density_cluster) on non-globular 2D data
patterns contained in `data/difficult_data01.csv` and `data/difficult_data02.csv`.

Compares standard K-Means against Density-Based Clustering to highlight
the failure of distance-centroid methods and the success of spatial density
methods on complex regular patterns.

Usage:
    python demo/cluster_difficult.py
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#Importing the algorithms from cluster_maker
from cluster_maker.algorithms import kmeans, dbscan, density_cluster


def run_difficult_demonstration():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_files = [
        os.path.join(project_root, "data", "difficult_data01.csv"),
        os.path.join(project_root, "data", "difficult_data02.csv"),
    ]

    for file_path in data_files:
        if not os.path.exists(file_path):
            print(f"File not found: {file_path}. Skipping.")
            continue

        print(f"\n==================================================")
        print(f" Processing: {file_path} ")
        print(f"==================================================")

        #1. Loading the data
        df = pd.read_csv(file_path)
        X = df[["X1", "X2"]].to_numpy(dtype=float)
        print(f"Dataset Shape: {X.shape}")

        #2. Runing the standard K-Means (k=3) for comparison
        km_labels, km_centroids = kmeans(X, k=3, random_state=42)

        #3. Running the Density-Based Spatial Clustering (DBSCAN)
        db_labels, db_centroids = density_cluster(X, min_samples=5)

        n_db_clusters = len(np.unique(db_labels[db_labels != -1]))
        n_noise = np.sum(db_labels == -1)
        print(f"K-Means identified: 3 clusters (forced globular partitioning)")
        print(f"Density-Based identified: {n_db_clusters} arbitrary-shaped clusters ({n_noise} noise points)")

        #4. Plotting the graphs of the different clusters
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        #Subplot 1: K-Means Failure
        scatter1 = axes[0].scatter(X[:, 0], X[:, 1], c=km_labels, cmap="tab10", s=20, alpha=0.8)
        axes[0].scatter(km_centroids[:, 0], km_centroids[:, 1], c="red", marker="x", s=120, linewidths=2, label="Centroids")
        axes[0].set_title(f"K-Means ({os.path.basename(file_path)})")
        axes[0].set_xlabel("X1")
        axes[0].set_ylabel("X2")
        axes[0].grid(True, linestyle="--", alpha=0.5)
        axes[0].legend()

        #Subplot 2: Density-Based Success
        scatter2 = axes[1].scatter(X[:, 0], X[:, 1], c=db_labels, cmap="tab10", s=20, alpha=0.8)
        if len(db_centroids) > 0:
            axes[1].scatter(db_centroids[:, 0], db_centroids[:, 1], c="red", marker="x", s=120, linewidths=2, label="Centroids")
        axes[1].set_title(f"Density-based ({os.path.basename(file_path)})")
        axes[1].set_xlabel("X1")
        axes[1].set_ylabel("X2")
        axes[1].grid(True, linestyle="--", alpha=0.5)
        axes[1].legend()

        plt.tight_layout()
        output_img = os.path.join(
            project_root,
            "demo",
            os.path.basename(file_path).replace(".csv", "_clustering.png"),
        )
        plt.savefig(output_img, dpi=300)
        print(f"Plot saved to: {output_img}")
        plt.show()


if __name__ == "__main__":
    run_difficult_demonstration()