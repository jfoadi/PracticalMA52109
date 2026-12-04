
###
## cluster_maker: experiment on data dispersion and cluster area
## University of Bath
## December 2026
##
## This experiment investigates how data dispersion affects
## the area occupied by clusters identified using K-means.
##
## The program performs the following operations:
##
## 1. Generates simulated two-dimensional clustered data.
## 2. Applies K-means clustering.
## 3. Calculates cluster areas using ConvexHull.
## 4. Repeats the experiment for different dispersion values.
## 5. Plots the relationship between dispersion and cluster area.
##

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull

from cluster_maker.dataframe_builder import (
    define_dataframe_structure,
    simulate_data,
)
from cluster_maker.algorithms import kmeans

def cluster_hull_area(X: np.ndarray, labels: np.ndarray, k: int) -> float:
    """
    Calculate the sum of the convex-hull areas of all clusters.

    Parameters
    ----------
    X : np.ndarray
        Two-dimensional observations.
    labels : np.ndarray
        Cluster label assigned to each observation by K-means.
    k : int
        Number of clusters.

    Returns
    -------
    float
        Sum of the convex-hull areas of all clusters.
    """
    total_area = 0.0

    for cluster_id in range(k):
        points = X[labels == cluster_id]

        #A convex hull requires at least three points in 2D.
        if len(points) >= 3: 
            total_area += float(ConvexHull(points).volume)

    return total_area


def main() -> None:
    """
    Run the dispersion and cluster-area experiment.

    Generates simulated data using three fixed centres, applies
    K-means for different Gaussian standard deviations, and
    calculates the total convex-hull area of the resulting clusters.

    Each dispersion setting is repeated ten times. The mean area
    and standard deviation are then plotted against dispersion.

    Parameters
    ----------
    None

    Returns
    -------
    None
        Prints the experimental results and displays a graph.

    Examples
    --------
    Run from the project root:

    python demo/cluster_experiment.py
    """

    # Define three fixed centres for the simulated data.
    centres = define_dataframe_structure([
        {"name": "x", "reps": [-5.0, 0.0, 5.0]},
        {"name": "y", "reps": [-3.0, 5.0, -3.0]},
    ])

    # Different levels of Gaussian dispersion.
    dispersions = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]

    repetitions = 10
    n_points = 300
    k = 3

    mean_areas = []
    std_areas = []

    print("Dispersion experiment: total convex-hull area of K-means clusters")
    print(f"Points per dataset: {n_points}")
    print(f"Number of clusters: {k}")
    print(f"Repetitions: {repetitions}")

    print("\nStandard deviation | Mean total area | Standard deviation of area")

    # Repeat the experiment for each dispersion value.
    for dispersion in dispersions:

        areas = []

        for repetition in range(repetitions):

            # Generate a new dataset using the selected dispersion.
            data = simulate_data(
                centres,
                n_points=n_points,
                cluster_std=dispersion,
                random_state=100 + repetition,
            )

            X = data[["x", "y"]].to_numpy(dtype=float)

            # Apply the package's manual K-means implementation.
            labels, _ = kmeans(
                X,
                k=k,
                random_state=200 + repetition,
            )

            # Calculate the total convex-hull area.
            area = cluster_hull_area(X, labels, k)
            areas.append(area)

        # Calculate the mean and standard deviation across repetitions.
        mean_area = float(np.mean(areas))
        std_area = float(np.std(areas, ddof=1))

        mean_areas.append(mean_area)
        std_areas.append(std_area)

        print(
            f"{dispersion:18.1f} | "
            f"{mean_area:15.2f} | "
            f"{std_area:24.2f}"
        )

    # Plot the experimental results.
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.errorbar(
        dispersions,
        mean_areas,
        yerr=std_areas,
        marker="o",
        capsize=4,
    )

    ax.set_xlabel("Data dispersion (Gaussian standard deviation)")
    ax.set_ylabel("Sum of cluster convex-hull areas")
    ax.set_title("Effect of data dispersion on K-means cluster area")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    # Save the graph in the output directory.
    os.makedirs("demo_output", exist_ok=True)

    output_path = os.path.join(
        "demo_output",
        "cluster_experiment.png",
    )

    fig.savefig(output_path, dpi=150)

    print(f"\nGraph saved to {output_path}")

    plt.show()


if __name__ == "__main__":
    main()
