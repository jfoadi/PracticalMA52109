###
## Cluster Experiment
## Katherine Hall - University of Bath
## December 4 2026
###

"""
cluster_experiment.py
---------------------
A computational experiment investigating how the dispersion (Gaussian standard
deviation) of simulated 2D numerical data affects the geometric area occupied
by clusters identified using K-means.

Integrates:
- dataframe_builder.py (define_dataframe_structure, simulate_data)
- cluster_maker.algorithms (kmeans)
- scipy.spatial (ConvexHull)

Usage:
    python demo/cluster_experiment.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans


def run_dispersion_experiment() -> None:
    """
    Executes the computational experiment across a range of cluster dispersion
    levels and visualises the relationship between dispersion and cluster area.
    """
    #1. Defines a seed DataFrame structure with 3 distinct cluster centres in 2D
    column_specs = [
        {"name": "X1", "reps": [0.0, 6.0, -6.0]},
        {"name": "X2", "reps": [0.0, 6.0, -6.0]}
    ]
    seed_df = define_dataframe_structure(column_specs)

    #2. Defines the range of dispersion (cluster_std) values to test
    std_values = np.linspace(0.2, 3.5, 15)
    mean_cluster_areas = []
    total_cluster_areas = []

    #3. Performs a computational experiment over varying dispersion levels
    for std in std_values:
        # Simulate 2D dataset around cluster centres
        df = simulate_data(seed_df, n_points=300, cluster_std=std, random_state=42)
        X = df[["X1", "X2"]].to_numpy()

        #Runs the K-means clustering (k=3)
        labels, centroids = kmeans(X, k=3, random_state=42)

        #Calculates the geometric area occupied by each cluster using ConvexHull
        hull_areas = []
        for cluster_id in range(3):
            cluster_points = X[labels == cluster_id]
            if len(cluster_points) >= 3:
                # In 2D space, ConvexHull.volume gives the 2D surface area of the hull
                hull = ConvexHull(cluster_points)
                hull_areas.append(hull.volume)

        mean_area = float(np.mean(hull_areas)) if hull_areas else 0.0
        total_area = float(np.sum(hull_areas)) if hull_areas else 0.0

        mean_cluster_areas.append(mean_area)
        total_cluster_areas.append(total_area)

    #4. Presents the results graphically plotting the mean clustered areas and the total cluster areas
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(std_values, mean_cluster_areas, 'o-', color='tab:blue', linewidth=2, label='Mean Cluster Area')
    ax.plot(std_values, total_cluster_areas, 's--', color='tab:orange', linewidth=2, label='Total Cluster Area')

    ax.set_xlabel('Data Dispersion (Standard Deviation / cluster_std)', fontsize=11)
    ax.set_ylabel('Convex Hull Area (2D)', fontsize=11)
    ax.set_title('Effect of Data Dispersion on K-Means Cluster Occupied Area', fontsize=13)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(fontsize=11)
    plt.tight_layout()

    #Saving the figure
    os.makedirs('demo', exist_ok=True)
    plot_path = os.path.join('demo', 'dispersion_vs_cluster_area.png')
    plt.savefig(plot_path, dpi=300)
    print(f"Experiment plot successfully saved to: {plot_path}")
    plt.show()


if __name__ == "__main__":
    run_dispersion_experiment()
