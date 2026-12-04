
###
## cluster_maker: clustering difficult regular patterns
## University of Bath
## December 2026
##
## This program demonstrates regular_pattern_clustering
## on two datasets containing difficult regular patterns.
##
## The program performs the following operations:
##
## 1. Loads both difficult datasets.
## 2. Applies the new clustering algorithm.
## 3. Displays the number and size of identified clusters.
## 4. Plots the resulting clusters and their centroids.
##

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker.algorithms import regular_pattern_clustering


def main() -> None:
    """
    Demonstrate regular-pattern clustering on both difficult datasets.

    The function loads the two supplied CSV datasets, applies
    regular_pattern_clustering and displays the resulting clusters.
    It also prints the number of clusters and the number of
    observations assigned to each cluster.

    Parameters
    ----------
    None

    Returns
    -------
    None
        Displays the clustering results and saves a plot.

    Examples
    --------
    Run from the project root:

        python demo/cluster_difficult.py
    """

    datasets = [
        "data/difficult_data01.csv",
        "data/difficult_data02.csv",
    ]

    # Create one figure containing two plots.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, path in zip(axes, datasets):

        # Check that the dataset exists.
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        # Load the CSV file.
        data = pd.read_csv(path)

        if not {"X1", "X2"}.issubset(data.columns):
            raise ValueError(
                f"{path} must contain X1 and X2 columns."
            )

        # Extract the two-dimensional observations.
        X = data[["X1", "X2"]].to_numpy(dtype=float)

        # Apply the new clustering algorithm.
        labels, centroids = regular_pattern_clustering(X)

        # Count the observations assigned to each cluster.
        counts = np.bincount(labels)

        # Display the clustering results.
        print(f"\n{path}")
        print(f"Observations: {len(X)}")
        print(f"Clusters identified: {len(centroids)}")
        print(f"Cluster sizes: {counts.tolist()}")

        # Plot the observations using their assigned cluster labels.
        ax.scatter(
            X[:, 0],
            X[:, 1],
            c=labels,
            cmap="tab20",
            s=12,
            alpha=0.85,
        )

        # Display the cluster centroids.
        ax.scatter(
            centroids[:, 0],
            centroids[:, 1],
            marker="x",
            s=110,
            linewidths=2,
            c="black",
            label="Cluster centres",
        )

        ax.set_title(
            f"{os.path.basename(path)} "
            f"({len(centroids)} clusters)"
        )
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend()

    fig.suptitle("Regular-pattern clustering results")
    fig.tight_layout()

    # Save the resulting figure.
    os.makedirs("demo_output", exist_ok=True)

    output_path = "demo_output/cluster_difficult.png"
    fig.savefig(output_path, dpi=150)

    print(f"\nPlot saved to {output_path}")

    plt.show()


if __name__ == "__main__":
    main()
