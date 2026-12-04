###
## cluster_maker: clustering difficult datasets
## MA52109 - Practical Task 05
##
## Demonstrate minimum spanning tree clustering and compare its results with the existing K-means implementation.
###

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cluster_maker.algorithms import kmeans, mst_clustering
from cluster_maker.evaluation import silhouette_score_sklearn
from cluster_maker.plotting_clustered import plot_clusters_2d

def demonstrate_clustering(filename, expected_k):
    """Compare K-means and MST clustering on a supplied dataset."""

    # Load the numerical coordinates from the CSV file.
    df = pd.read_csv(filename)
    X = df[["X1", "X2"]].to_numpy(dtype=float)

    print(f"\nDataset: {filename}")
    print(f"Number of observations: {len(X)}")

    print(f"Expected clusters from visual inspection: {expected_k}")

    # Specify the expected number of clusters for a controlled comparison between K-means and MST clustering.
    mst_labels, mst_centroids = mst_clustering(
        X, k=expected_k
    )

    # Use the same number of clusters for K-means to ensure that differences are due to the clustering methods.
    kmeans_labels, kmeans_centroids = kmeans(
        X,
        k=expected_k,
        random_state=42
    )

    # Calculate silhouette scores as a supplementary measure of cluster cohesion and separation.
    mst_score = silhouette_score_sklearn(X, mst_labels)
    kmeans_score = silhouette_score_sklearn(X, kmeans_labels)

    print(f"MST silhouette score: {mst_score:.3f}")
    print(f"K-means silhouette score: {kmeans_score:.3f}")

    # Report cluster sizes to identify unexpected fragmentation or clusters containing very few observations.
    print("MST cluster sizes:", np.bincount(mst_labels))
    print("K-means cluster sizes:", np.bincount(kmeans_labels))

    dataset_name = filename.split("/")[-1]

    # Use the existing plotting functionality of cluster_maker.
    fig_mst, ax_mst = plot_clusters_2d(
        X,
        mst_labels,
        centroids=mst_centroids,
        title=f"{dataset_name}: MST clustering"
    )

    fig_kmeans, ax_kmeans = plot_clusters_2d(
        X,
        kmeans_labels,
        centroids=kmeans_centroids,
        title=f"{dataset_name}: K-means clustering"
    )

    # Apply consistent axis limits and aspect ratios so that the spatial structure can be compared fairly.
    ax_kmeans.set_xlim(ax_mst.get_xlim())
    ax_kmeans.set_ylim(ax_mst.get_ylim())

    ax_mst.set_aspect("equal", adjustable="box")
    ax_kmeans.set_aspect("equal", adjustable="box")

    # Cluster labels are discrete rather than continuous.
    fig_mst.axes[-1].set_yticks(np.unique(mst_labels))
    fig_kmeans.axes[-1].set_yticks(np.unique(kmeans_labels))

def demonstrate_robustness():
    """Evaluate MST clustering on a newly simulated regular pattern."""

    rng = np.random.default_rng(42)

    # Generate nine cluster centres arranged in a 3 x 3 grid.
    centres = np.array([
        [x, y]
        for x in [-3, 0, 3]
        for y in [-3, 0, 3]
    ])

    # Generate 80 observations around each centre.
    X = np.vstack([
        rng.normal(loc=centre, scale=0.25, size=(80, 2))
        for centre in centres
    ])

    # Rotate the dataset to investigate whether the algorithm
    # can identify clusters independently of grid orientation.
    theta = np.deg2rad(35)

    rotation = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)]
    ])

    X = X @ rotation.T

    # Translate the dataset to test independence from location.
    X += np.array([4.0, -2.0])

    # Shuffle observations so that points from the same
    # generating group are not stored consecutively.
    rng.shuffle(X)

    labels, centroids = mst_clustering(X, k=9)

    print("\nRobustness test: simulated dataset")
    print("Expected clusters: 9")
    print("Identified clusters:", len(np.unique(labels)))
    print("Cluster sizes:", np.bincount(labels))
    print(f"Silhouette score: {silhouette_score_sklearn(X, labels):.3f}")

    # Verify that the resulting cluster sizes match the
    # known sizes of the simulated groups.
    assert len(np.unique(labels)) == 9
    assert np.all(np.bincount(labels) == 80)

    fig, ax = plot_clusters_2d(
        X,
        labels,
        centroids=centroids,
        title="Robustness test: rotated and translated 3 x 3 grid"
    )

    ax.set_aspect("equal", adjustable="box")
    fig.axes[-1].set_yticks(np.unique(labels))

def main():
    """Demonstrate MST clustering on supplied and simulated datasets."""

    demonstrate_clustering(
        "data/difficult_data01.csv",
        expected_k=6
    )

    demonstrate_clustering(
        "data/difficult_data02.csv",
        expected_k=12
    )

    # Test generalisability on a different regular pattern.
    demonstrate_robustness()

    plt.show()

if __name__ == "__main__":
    main()