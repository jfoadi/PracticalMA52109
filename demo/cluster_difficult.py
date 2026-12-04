"""Demonstrate DBSCAN on the two difficult point-pattern datasets."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker.algorithms import dbscan


if __name__ == "__main__":
    data_directory = Path(__file__).resolve().parents[1] / "data" # Get the path to the data directory
    # Use the filenames of the two difficult datasets, and set DBSCAN parameters
    filenames = ("difficult_data01.csv", "difficult_data02.csv") # Can be edited to use other datasets that have a similar structure to the given datasets here
    eps = 0.1
    min_samples = 5

    fig, axes = plt.subplots(1, len(filenames), figsize=(12, 5))

    # Loop through each dataset, read the data, perform DBSCAN clustering, and plot the results
    for ax, filename in zip(axes, filenames):
        data = pd.read_csv(data_directory / filename)
        points = data[["X1", "X2"]].to_numpy(dtype=float)
        labels = dbscan(points, eps=eps, min_samples=min_samples)

        # Create masks for cluster points and noise points, and count the number of clusters and noise points
        cluster_mask = labels >= 0
        noise_mask = labels == -1
        n_clusters = len(np.unique(labels[cluster_mask]))
        n_noise = int(np.sum(noise_mask))

        if n_clusters: # If there are clusters, plot the clustered points
            ax.scatter(points[cluster_mask, 0], points[cluster_mask, 1], c=labels[cluster_mask], cmap=plt.get_cmap("tab20", n_clusters), s=12, label="Clusters")
        if n_noise: # If there are noise points, plot them as black crosses
            ax.scatter(points[noise_mask, 0], points[noise_mask, 1], c="black", marker="x", s=20, label="Noise")

        ax.set_title(f"{filename}: {n_clusters} clusters")
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True)
        if n_noise:
            ax.legend()

        print(f"{filename}: {n_clusters} clusters, {n_noise} noise points")

    fig.suptitle(f"DBSCAN results (eps={eps}, min_samples={min_samples})")
    fig.tight_layout()
    plt.show()
