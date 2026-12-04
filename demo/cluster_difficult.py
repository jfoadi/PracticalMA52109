###
## cluster_maker: clustering difficult datasets
## University of Bath
## November 2026
##
## This program demonstrates single-linkage clustering
## on two datasets containing regularly arranged groups.
##
## The original data and clustering results are displayed
## side by side for comparison.
###

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from cluster_maker.algorithms import single_linkage


def main():
    """
    Apply single-linkage clustering to both difficult datasets.

    Reads the CSV files, identifies clusters and displays the
    results graphically. This function returns no value.
    """
    print("\nClustering Difficult Datasets")
    print("-----------------------------")
    print("Single-linkage clustering groups points using their connectivity.")

    # Define the datasets to investigate
    files = [
        "data/difficult_data01.csv",
        "data/difficult_data02.csv",
    ]

    for filename in files:
        print(f"\nProcessing {filename}")

        try:
            # Read the dataset and select the numerical features
            df = pd.read_csv(filename)
            X = df[["X1", "X2"]].to_numpy(dtype=float)

            # Apply single-linkage clustering
            labels, centroids = single_linkage(X)

        except (FileNotFoundError, KeyError, ValueError) as error:
            print(f"Unable to process dataset: {error}")
            continue

        # Display the number of identified clusters
        k = len(np.unique(labels))
        print(f"Number of data points: {len(X)}")
        print(f"Number of clusters identified: {k}")

        # Display the number of points in each cluster
        for i in range(k):
            print(f"Cluster {i}: {(labels == i).sum()} points")

        # Create two plots for comparison
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Plot the original data without cluster labels
        axes[0].scatter(X[:, 0], X[:, 1], s=10)
        axes[0].set_title("Original data")

        # Plot the identified clusters
        axes[1].scatter(
            X[:, 0], X[:, 1], c=labels, cmap="tab20", s=10
        )

        # Display the cluster centroids
        axes[1].scatter(
            centroids[:, 0], centroids[:, 1],
            c="black", marker="x", s=80, label="Centroids"
        )

        axes[1].set_title(f"Single-linkage clustering (k={k})")
        axes[1].legend()

        # Label the axes and preserve the original geometry
        for ax in axes:
            ax.set_xlabel("X1")
            ax.set_ylabel("X2")
            ax.set_aspect("equal")
            ax.grid(alpha=0.3)

        # Display the dataset name above the plots
        fig.suptitle(filename)
        fig.tight_layout()

        # Save the clustering results
        output_path = filename.replace("data/", "demo/").replace(".csv", ".png")
        fig.savefig(output_path, dpi=150)
        print(f"Plot saved to {output_path}")

    plt.show()


if __name__ == "__main__":
    main()