import matplotlib.pyplot as plt

from cluster_maker.dataframe_builder import (
    define_dataframe_structure,
    simulate_data
)
from cluster_maker.algorithms import kmeans
from cluster_maker.plotting_clustered import plot_clusters_2d


print("""
WELCOME TO THE INTERACTIVE CLUSTERING DEMONSTRATION!

WHAT IS CLUSTERING?
Clustering is a method of grouping observations based on their similarities.
Observations within the same cluster tend to have similar features.

WHAT IS K-MEANS?
K-means is an algorithm that divides observations into k clusters.
It assigns observations to clusters based on their distance from cluster centroids.
A centroid represents the average position of observations in a cluster.

WHAT IS DISPERSION?
Dispersion describes how spread out observations are around their centre.
Low dispersion means observations are close together.
High dispersion means observations are more spread out.

In this demonstration, you can choose the number of clusters
and the dispersion of the simulated data.
""")


# Allow the student to choose the number of clusters.
while True:
    try:
        k = int(input("Choose the number of clusters (2, 3 or 4): "))
        if k in [2, 3, 4]:
            break
        print("Please enter 2, 3 or 4.")
    except ValueError:
        print("Please enter a whole number.")

# Allow the student to choose the dispersion of the data.
while True:
    try:
        dispersion = float(input("Choose the data dispersion (0.5 to 3.0): "))
        if 0.5 <= dispersion <= 3.0:
            break
        print("Please enter a number between 0.5 and 3.0.")
    except ValueError:
        print("Please enter a valid number.")

print()
print(f"You selected {k} clusters and a dispersion of {dispersion}.")
print("Higher dispersion means observations are more spread out.")


# Define four possible cluster centres.
# Use only as many centres as the student selected.
seed_df = define_dataframe_structure([
    {"name": "x", "reps": [0.0, 8.0, -8.0, 0.0][:k]},
    {"name": "y", "reps": [0.0, 8.0, 8.0, -8.0][:k]}
])

# Generate 200 observations around the selected centres.
df = simulate_data(
    seed_df,
    n_points=200,
    cluster_std=dispersion,
    random_state=42
)

# Extract the two features for clustering.
X = df[["x", "y"]].to_numpy()

# Group the observations using K-means.
labels, centroids = kmeans(X, k=k, random_state=42)


# Display the clusters using the package's plotting function.
fig, ax = plot_clusters_2d(
    X,
    labels,
    centroids=centroids,
    title=f"K-means clustering: {k} clusters, dispersion {dispersion}"
)

print()
print("Each colour represents a different cluster.")
print("The large hexagons show the cluster centroids.")
print("A centroid is the average position of the observations in a cluster.")

plt.show()

print(f"""
UNDERSTANDING YOUR RESULTS

K-means divided the 200 observations into {k} clusters.
Each colour represents a different cluster.
The large hexagons represent the cluster centroids.

THINGS TO THINK ABOUT:
- Are the observations close together or spread out?
- Are the clusters clearly separated, or do some observations overlap?
- How might increasing dispersion affect the clustering results?

Try running the demonstration again with different settings!
Compare the graphs to see how dispersion and the number of clusters
affect the results.
""")