import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

from cluster_maker.dataframe_builder import (
    define_dataframe_structure,
    simulate_data
)
from cluster_maker.algorithms import kmeans

# Define three fixed centres for our simulated 2D clusters
seed_df = define_dataframe_structure([
    {"name": "x", "reps": [0.0, 8.0, -8.0]},
    {"name": "y", "reps": [0.0, 8.0, 8.0]}
])

# Test increasing levels of dispersion while keeping the cluster centres and number of observations fixed
dispersion_levels = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
n_points = 300

mean_areas = []

for std in dispersion_levels:
    # Generate 300 observations around the same three centres
    df = simulate_data(
        seed_df,
        n_points=n_points,
        cluster_std=std,
        random_state=42
    )

    # Extract the two numerical features for clustering
    X = df[["x", "y"]].to_numpy()

    # Apply K-means with three clusters
    labels, centroids = kmeans(X, k=3, random_state=42)

    # Calculate the convex hull area of each cluster
    cluster_areas = []

    for cluster_id in range(3):
        cluster_points = X[labels == cluster_id]

        if len(cluster_points) >= 3:
            hull = ConvexHull(cluster_points)
            cluster_areas.append(hull.volume)

    # Calculate the average area across the three clusters
    mean_area = np.mean(cluster_areas)
    mean_areas.append(mean_area)

    print(f"Dispersion: {std}, Mean cluster area: {mean_area:.2f}")

# Plot the relationship between dispersion and mean cluster area.
plt.figure(figsize=(8, 5))
plt.plot(dispersion_levels, mean_areas, marker="o")

plt.xlabel("Cluster dispersion (standard deviation)")
plt.ylabel("Mean convex hull area")
plt.title("Effect of dispersion on K-means cluster area")
plt.grid(True)
plt.tight_layout()
plt.savefig("demo/cluster_experiment.png", dpi=150)
plt.show()