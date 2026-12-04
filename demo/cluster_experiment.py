###
## cluster_maker: dispersion and cluster area experiment
## MA52109 - Practical Task 04
##
## Investigate how the dispersion of simulated two-dimensional data affects the area occupied by clusters found using K-means.
###

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull, QhullError

from cluster_maker.dataframe_builder import (
    define_dataframe_structure,
    simulate_data,
)
from cluster_maker.algorithms import kmeans
from cluster_maker.evaluation import compute_inertia

def calculate_cluster_areas(X, labels, k):
    """Calculate the convex hull area of each fitted cluster."""

    areas = np.zeros(k)

    for cluster_id in range(k):

        # Select only the observations assigned to the current cluster.
        points = X[labels == cluster_id]

        # At least three distinct, non-collinear points are required to form a convex hull with a positive two-dimensional area.
        points = np.unique(points, axis=0)

        if len(points) < 3:
            continue

        try:
            hull = ConvexHull(points)
            # In two dimensions, volume represents the enclosed area, while the area attribute represents the perimeter.
            areas[cluster_id] = hull.volume

        except QhullError:
            # Collinear points enclose no two-dimensional area.
            # Retain zero for such degenerate clusters.
            continue

    return areas

def fit_kmeans(X, k, random_state):
    """Run K-means from several initialisations and retain the best fit."""

    best_inertia = np.inf
    best_labels = None
    best_centroids = None

    # K-means is sensitive to the initial positions of its centroids.
    # Multiple initialisations reduce the influence of poor starting positions on the experimental results.
    for attempt in range(5):

        labels, centroids = kmeans(
            X,
            k=k,
            random_state=random_state + attempt
        )

        inertia = compute_inertia(X, labels, centroids)

        # Retain the solution with the smallest within-cluster
        # sum of squared distances.
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_centroids = centroids

    return best_labels, best_centroids

def main():
    """Run the experiment and display its results."""

    # Fix the generating centres throughout the experiment so that dispersion is the main variable being investigated.
    column_specs = [
        {"name": "x", "reps": [-6.0, 6.0, 0.0]},
        {"name": "y", "reps": [0.0, 0.0, 10.0]},
    ]

    seed_df = define_dataframe_structure(column_specs)

    n_points = 300
    k = 3
    n_repeats = 30

    # Investigate eight equally spaced dispersion values.
    # cluster_std represents the standard deviation of Gaussian noise.
    dispersion_values = np.arange(0.5, 4.5, 0.5)

    # Each row corresponds to one dispersion value.
    # Each column corresponds to one independent simulation repetition.
    mean_areas = np.zeros((len(dispersion_values), n_repeats))

    print("\nDispersion and cluster area experiment")
    print(f"Number of observations: {n_points}")
    print(f"Number of clusters: {k}")
    print(f"Repetitions per dispersion: {n_repeats}")

    # Repeat the experiment for every dispersion value.
    for i, dispersion in enumerate(dispersion_values):

        for repetition in range(n_repeats):

            # Use different seeds across repetitions but the same sequence of seeds for every dispersion value.
            # This allows more controlled comparisons of dispersion.
            seed = 100 + repetition

            data = simulate_data(
                seed_df,
                n_points=n_points,
                cluster_std=dispersion,
                random_state=seed
            )

            # Exclude the true cluster labels because K-means must identify clusters using only numerical features.
            X = data[["x", "y"]].to_numpy()

            labels, centroids = fit_kmeans(
                X,
                k=k,
                random_state=1000 + repetition * 5
            )

            # Calculate the area occupied by each fitted cluster.
            areas = calculate_cluster_areas(X, labels, k)

            # Store the average area across the three fitted clusters as the response variable for this simulation.
            mean_areas[i, repetition] = np.mean(areas)

    # Summarise the results across repetitions for each dispersion.
    average_areas = np.mean(mean_areas, axis=1)

    # Use the sample standard deviation to describe variability in the mean cluster area across independent repetitions.
    std_areas = np.std(mean_areas, axis=1, ddof=1)

    print("\nDispersion | Mean cluster area | Standard deviation")
    print("-" * 54)

    for dispersion, area, std in zip(
        dispersion_values, average_areas, std_areas
    ):
        print(f"{dispersion:10.1f} | {area:17.2f} | {std:18.2f}")

    # Figure 1: Relationship between dispersion and cluster area

    fig, ax = plt.subplots(figsize=(8, 6))

    # Error bars show one sample standard deviation above and below the mean, representing variability across simulation repetitions.
    ax.errorbar(
        dispersion_values,
        average_areas,
        yerr=std_areas,
        marker="o",
        capsize=5,
        label="Mean area ± 1 SD"
    )

    ax.set_xlabel("Dispersion (standard deviation)")
    ax.set_ylabel("Mean convex hull area (square units)")
    ax.set_title("Effect of dispersion on K-means cluster area")
    ax.set_xticks(dispersion_values)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    # Figure 2: Visual comparison of low and high dispersion

    fig_examples, axes = plt.subplots(
        1, 2,
        figsize=(12, 6),
        sharex=True,
        sharey=True
    )

    colours = plt.get_cmap("tab10")

    # Use the same random seed for both example datasets so that the main difference between them is the chosen dispersion.
    for ax, dispersion in zip(
        axes, [dispersion_values[0], dispersion_values[-1]]
    ):

        data = simulate_data(
            seed_df,
            n_points=n_points,
            cluster_std=dispersion,
            random_state=100
        )

        X = data[["x", "y"]].to_numpy()

        labels, centroids = fit_kmeans(
            X,
            k=k,
            random_state=1000
        )

        for cluster_id in range(k):

            points = X[labels == cluster_id]
            colour = colours(cluster_id)

            # Display observations according to fitted cluster membership.
            ax.scatter(
                points[:, 0],
                points[:, 1],
                color=colour,
                s=15,
                alpha=0.7,
                label=f"Cluster {cluster_id + 1}"
            )

            unique_points = np.unique(points, axis=0)

            if len(unique_points) >= 3:

                try:
                    hull = ConvexHull(unique_points)

                    # The hull vertices are ordered around its boundary.
                    # Repeat the first vertex to close the polygon.
                    boundary = unique_points[hull.vertices]
                    boundary = np.vstack((boundary, boundary[0]))

                    ax.plot(
                        boundary[:, 0],
                        boundary[:, 1],
                        color=colour,
                        linewidth=1.5
                    )

                    # Shade the enclosed region to illustrate cluster area.
                    ax.fill(
                        boundary[:, 0],
                        boundary[:, 1],
                        color=colour,
                        alpha=0.12
                    )

                except QhullError:
                    pass

        # Display the fitted centroids as black crosses.
        ax.scatter(
            centroids[:, 0],
            centroids[:, 1],
            color="black",
            marker="x",
            s=80,
            label="Centroids"
        )

        ax.set_title(f"Dispersion = {dispersion:.1f}")
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")

        # Preserve the geometric proportions of the convex hulls.
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.3)
        ax.legend()

    # Shared axes allow a fair comparison of the occupied areas.
    fig_examples.suptitle("Comparison of fitted cluster areas")
    fig_examples.tight_layout()

    plt.show()

if __name__ == "__main__":
    main()