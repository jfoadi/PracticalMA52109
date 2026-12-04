###
## cluster_maker: demo for cluster analysis
## James Foadi - University of Bath
## November 2026
##
## This program reads a dataset containing four numerical features,
## X1, X2, X3 and X4, from data/demo_data.csv, and reduces it to
## just two features (dimensionality reduction).

## The program performs the following operations:

##
## 1. Standardises the four numerical features.
## 2. Performs PCA on the standardised data and retains the two
##    principal components.
## 3. Applies K-means clustering to the reduced dataset, using three clusters.
## 4. Displays the data in the reduced feature space, colouring observations
##    according to cluster membership.
##

"""
Demo: PCA dimensionality reduction followed by K-means clustering.

Usage:
    python demo/cluster_plot.py [path/to/data.csv]
"""

import os
import sys

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from cluster_maker.preprocessing import select_features, standardise_features
from cluster_maker.algorithms import kmeans

FEATURES = ["X1", "X2", "X3", "X4"]
N_CLUSTERS = 3
DEFAULT_DATA_PATH = "data/demo_data.csv"
OUTPUT_PATH = os.path.join("demo_output", "cluster_plot.png")


def load_features(data_path):
    """Read the CSV file and return the feature columns as a float array."""
    df = pd.read_csv(data_path)
    return select_features(df, FEATURES).to_numpy(dtype=float)


def reduce_and_cluster(X):
    """
    Standardise X, project it onto two principal components and cluster it.

    Returns
    -------
    Z : ndarray of shape (n_samples, 2)
        Data in the PC1-PC2 space.
    labels : ndarray of shape (n_samples,)
        Cluster label of each sample.
    centroids : ndarray of shape (N_CLUSTERS, 2)
        Cluster centres in the PC1-PC2 space.
    variance : ndarray of shape (2,)
        Fraction of variance explained by PC1 and PC2.
    """
    X_std = standardise_features(X)

    # PCA output is already ordered PC1, PC2
    pca = PCA(n_components=2)
    Z = pca.fit_transform(X_std)

    # K-means on the reduced 2D data
    labels, centroids = kmeans(Z, k=N_CLUSTERS, random_state=42)
    return Z, labels, centroids, pca.explained_variance_ratio_


def plot_clusters(Z, labels, centroids, variance, output_path):
    """Plot the clustered data in PC space, save it to file and display it."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="viridis", s=15)
    ax.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="x", s=100,
               label="Centroids")
    ax.set_xlabel(f"PC1 ({variance[0]:.1%} of variance)")
    ax.set_ylabel(f"PC2 ({variance[1]:.1%} of variance)")
    ax.set_title("Clustering after dimensionality reduction")
    ax.legend()
    ax.grid()

    # Save a copy of the plot before displaying it
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved to {output_path}")
    plt.show()


def main():
    """Run the demo on the CSV file given on the command line."""
    data_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA_PATH

    try:
        X = load_features(data_path)
    except FileNotFoundError:
        sys.exit(f"Error: file not found: {data_path}")
    except pd.errors.EmptyDataError:
        sys.exit(f"Error: file is empty: {data_path}")
    except (KeyError, TypeError) as err:
        sys.exit(f"Error in {data_path}: {err.args[0]}")

    try:
        Z, labels, centroids, variance = reduce_and_cluster(X)
    except ValueError as err:
        sys.exit(f"Error: cannot cluster this data: {err}")

    print(f"Loaded {X.shape[0]} samples with features {', '.join(FEATURES)} "
          f"from {data_path}")
    print(f"Variance explained: PC1 {variance[0]:.1%}, PC2 {variance[1]:.1%} "
          f"(total {variance.sum():.1%})")
    sizes = ", ".join(f"cluster {k}: {(labels == k).sum()}"
                      for k in range(N_CLUSTERS))
    print(f"Cluster sizes: {sizes}")

    plot_clusters(Z, labels, centroids, variance, OUTPUT_PATH)


if __name__ == "__main__":
    main()
