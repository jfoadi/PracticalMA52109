"""
An experiemnt testing how the dispersion of simulated 2D data affect
the area occupied by clusters found with K-means
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans

OUTPUT_DIR = "experiment_output"

def mean_cluster_area(X, labels):
    """Calculate the mean area taken up by the clusters"""
    areas = []
    for c in np.unique(labels):
        pts = X[labels == c]
        if len(pts) >= 3: # Skip clusters with les than 3 points because no area can be calculated
            areas.append(ConvexHull(pts).volume) 
    return np.mean(areas)

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True) # Create the output folder if it doesn't already exist

    # Three cluster centres, kept fixed so only the dispersion changes between runs
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": [0.0, 10.0, 5.0]},
        {"name": "y", "reps": [0.0, 0.0, 8.0]},
    ])

    spreads = np.linspace(0.1, 5.0, 20) # Test over 16 different dispersions between 0.25 and 4
    n_repeats = 10 # Repeat each dispersion with different seeds so results aren't down to one random sample
    mean_areas = []
    std_areas = []

    # Simulate data for each dispersion then record the mean cluster size
    for spread in spreads:
        areas = []
        for n in range(n_repeats):
            df = simulate_data(seed_df, n_points=300, cluster_std=spread, random_state=n)
            X = df[["x", "y"]].to_numpy() # Only use the features so true_cluster isn't passed into k-means
            labels, centroids = kmeans(X, k=3, random_state=n) 
            areas.append(mean_cluster_area(X, labels))
        mean_areas.append(np.mean(areas)) # Average area over the repeats
        std_areas.append(np.std(areas))   # Spread of the area over the repeats, used for the error bars
        print(f"spread = {spread:.2f}: mean cluster area = {mean_areas[-1]:.2f} +/- {std_areas[-1]:.2f}")

    fig, ax = plt.subplots(figsize=(10, 5))

    # Plot mean cluster area against dispersiom
    ax.errorbar(spreads, mean_areas, yerr=std_areas, marker="o", capsize=3)
    ax.set_xlabel("Cluster dispersion")
    ax.set_ylabel("Mean convex-hull area per cluster")
    ax.set_title("Cluster area vs dispersion")
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "cluster_area_vs_dispersion.png"), dpi=150)
    plt.show()

if __name__ == "__main__":
    main()