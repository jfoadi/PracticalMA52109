
"""
Author 269545287
Demonstration: Effect of Data Dispersion on Cluster Area

This script investigates how increasing the dispersion of simulated
data affects the total area occupied by three clusters.

For each dispersion level, the script:
1. Generates data with three obvious clusters.
2. Applies K-means clustering to the data.
3. Calculates the convex hull area of each cluster.
4. Calculates the total area across all three clusters.
5. Plots the relationship between dispersion and total cluster area.

I have not accounted for overlaps so areas may not be entirely unique.
"""

import matplotlib.pyplot as plt
from cluster_maker.algorithms import sklearn_kmeans
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from scipy.spatial import ConvexHull

# Define three fixed cluster centres using x and y coordinates.
# Each position in the x and y lists represents one cluster centre.
centres = define_dataframe_structure([
    {"name": "x", "reps": [-5, 0, 5]},
    {"name": "y", "reps": [-5, 5, -5]}
])

# Define the standard deviation values used to control dispersion.
# Larger values produce more widely spread clusters.
dispersions = [0.3, 0.6, 1.0, 1.5, 2.0, 2.5]

# To store the total convex hull area calculated for each dispersion level:
total_areas = []


# Repeat the experiment for each dispersion level.
for std in dispersions:

    # Generate a dataset containing 300 points distributed around
    # the three predefined cluster centres.
    # A fixed random state ensures reproducible results.
    df = simulate_data(
        centres,
        n_points=300,
        cluster_std=std,
        random_state=42
    )

    # Extract the x and y coordinates as a NumPy array
    # for use in the K-means algorithm.
    X = df[["x", "y"]].to_numpy()

    # Apply K-means clustering to the generated dataset.
    # Since I dont need everything in interface.py, I have called
    # kmeans directly from here.
    labels, centroids = sklearn_kmeans(
        X, k=3, random_state=42
    )

    # Store the convex hull area of each cluster.
    cluster_areas = []

    # Calculate the convex hull area for each of the three clusters.
    for cluster in range(3):

        # Select only the observations assigned to the current cluster.
        points = X[labels == cluster]

        # Construct a convex hull around the selected points.
        # The volume attribute represents the enclosed area in 2D.
        hull = ConvexHull(points)

        # Store the calculated area.
        cluster_areas.append(hull.volume)

    total_area = sum(cluster_areas)

    # Store the total area for comparison and plotting.
    total_areas.append(total_area)

    print(
        f"Dispersion: {std}, "
        f"Total cluster area: {total_area:.2f}"
    )


plt.figure(figsize=(8, 5))
plt.plot(
    dispersions,
    total_areas,
    marker="o"
)

# Add axis labels and a descriptive title.
plt.xlabel("Data dispersion (standard deviation)")
plt.ylabel("Total cluster area")
plt.title("Effect of Data Dispersion on Cluster Area")
plt.grid()

# Display the plot.
plt.show()
