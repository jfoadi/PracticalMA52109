###
##Design and creating a model that simulate 2d data that affects area occupied by clusters identified using K-means
###

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull, QhullError
from cluster_maker.dataframe_builder import (
    define_dataframe_structure,
    simulate_data
)
from cluster_maker.algorithms import kmeans

#functions to compute area of a 2d cluster using ConvexHull
def calculate_area(points):

    if len(points) < 3:
        return 0.0  # Area is zero if it is less than 3 points
    try:
        hull = ConvexHull(points)
        return hull.volume  # In 2D, volume is the area
    except QhullError:
        return 0.0  # will handle the cases where ConvexHull fails

def main():
    # Define the structure of the DataFrame
    df_structure = define_dataframe_structure([
        {"name": "x", "reps": [0, 5, -5]},
        {"name": "y", "reps": [0, 5, -5]}
    ])

    dispersions = [0.5, 1, 1.5, 2, 2.5, 3] #different dispersions that will be tested
    n_points = 100  # Total number of observations
    k = 3
    repetitions = 10 #this is how many times it will be repeated

    mean_areas = []
    std_areas = []

    # creates a loop that goes through different dispersion
    for dispersion in dispersions:

        trial_areas = []

        # will have the experiment run multiple times
        for seed in range(repetitions):

            # Generate simulated data
            data = simulate_data(df_structure, n_points, dispersion,random_state=seed)

            # creates a Numpy array with x and y
            X = data[["x", "y"]].to_numpy()

            # performs the K-means clustering
            labels, centroids = kmeans(
                X, k, random_state=seed
            )

            cluster_areas = []

            # this will calculate the area of each cluster
            for cluster_id in range(k):
                points = X[labels == cluster_id]
                area = calculate_area(points)
                cluster_areas.append(area)

            # creates a store for the average area
            trial_areas.append(np.mean(cluster_areas))

        # this will calculate both themean and standard deviation
        mean_areas.append(np.mean(trial_areas))
        std_areas.append(np.std(trial_areas, ddof=1))

        print(f"Dispersion: {dispersion}")
        print(f"Mean cluster area: {mean_areas[-1]:.2f}")
        print(f"Standard deviation: {std_areas[-1]:.2f}")

    # will plot our graph
    plt.errorbar(
        dispersions,
        mean_areas,
        yerr=std_areas,
        marker="o",
        linestyle="-",
        capsize=5
    )

    plt.xlabel("Dispersion")
    plt.ylabel("Mean Cluster Area")
    plt.title("TheEffect of Dispersion on Cluster Areas")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
