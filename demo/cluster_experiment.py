###
## cluster_maker: cluster dispersion experiment
## University of Bath
## November 2026
##
## This experiment investigates how increasing the dispersion
## of simulated two-dimensional data affects the area occupied
## by clusters identified using K-means.
##
## The area of each cluster is calculated using its convex hull.
###

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull, QhullError

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans


def calculate_cluster_areas(X, labels, k):
    """
    Calculate the convex hull area of each cluster.

    Parameters
    ----------
    X : ndarray
        Two-dimensional dataset.
    labels : ndarray
        Cluster label assigned to each data point.
    k : int
        Number of clusters.

    Returns
    -------
    areas : list of float
        Convex hull area of each cluster.
    """
    areas = []

    for i in range(k):
        # Select the points belonging to the current cluster
        points = X[labels == i]

        # At least three points are required to calculate an area
        if len(points) < 3:
            areas.append(0.0)
            continue

        try:
            # Construct the convex hull around the cluster
            hull = ConvexHull(points)

            # In two dimensions, volume represents the enclosed area
            areas.append(hull.volume)

        except QhullError:
            # Assign zero area if the points cannot form a polygon
            areas.append(0.0)

    return areas


def main():
    """
    Investigate the relationship between dispersion and cluster area.

    Generates datasets with increasing standard deviation, applies
    K-means and displays the average cluster area graphically.
    This function does not return any value.
    """
    print("\nCluster Dispersion Experiment")
    print("-----------------------------")
    print("Investigating how data dispersion affects cluster area.")
    print("The area of each cluster is calculated using its convex hull.")

    # Define three fixed cluster centres
    column_specs = [
        {"name": "x", "reps": [0.0, 5.0, 10.0]},
        {"name": "y", "reps": [0.0, 5.0, 0.0]},
    ]

    # Create a DataFrame containing the cluster centres
    seed_df = define_dataframe_structure(column_specs)

    # Define the dispersion values to investigate
    std_values = np.arange(0.5, 5.1, 0.5)

    # Store the average cluster area for each dispersion value
    mean_areas = []

    print("\nStandard Deviation     Mean Cluster Area")
    print("----------------------------------------")

    for std in std_values:
        # Generate data while keeping other parameters constant
        data = simulate_data(
            seed_df, n_points=300, cluster_std=std, random_state=42
        )

        # Convert the two numerical features into a NumPy array
        X = data[["x", "y"]].to_numpy(dtype=float)

        # Apply K-means using three clusters
        labels, centroids = kmeans(X, k=3, random_state=42)

        # Calculate the area occupied by each cluster
        areas = calculate_cluster_areas(X, labels, k=3)

        # Calculate and store the average cluster area
        mean_area = np.mean(areas)
        mean_areas.append(mean_area)

        # Display the experimental results
        print(f"{std:18.1f}     {mean_area:17.2f}")

    # Plot the relationship between dispersion and cluster area
    plt.figure(figsize=(8, 6))
    plt.plot(std_values, mean_areas, marker="o", color="blue")
    plt.xlabel("Standard deviation (dispersion)")
    plt.ylabel("Mean cluster area (square units)")
    plt.title("Effect of Data Dispersion on Cluster Area")
    plt.grid(True)
    plt.tight_layout()

    # Save and display the experimental results
    plt.savefig("demo/cluster_experiment.png", dpi=150)
    print("\nResults saved to demo/cluster_experiment.png")
    plt.show()


if __name__ == "__main__":
    main()