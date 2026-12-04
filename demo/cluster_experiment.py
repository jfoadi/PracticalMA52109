"""
Computational experiment: Investigating how the dispersion of simulated 2D data
affects the area occupied by clusters identified using K-means.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

# Import from cluster_maker modules
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans

def calculate_cluster_area(X, labels, cluster_id):
    """
    Calculate the area of a specific cluster using ConvexHull.
    Returns 0 if the cluster has fewer than 3 points (cannot form a hull).
    """
    # Select points belonging to the specific cluster
    points = X[labels == cluster_id]
    
    if len(points) < 3:
        return 0.0
    
    try:
        hull = ConvexHull(points)
        return hull.volume  # In 2D, volume is the area
    except Exception:
        return 0.0

def run_experiment(dispersion, ax):
    """Helper function to run a single experiment and plot it."""
    
    # 1. Define the cluster centres (3 clusters in 2D)
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": [0.0, 5.0, -5.0]},
        {"name": "y", "reps": [0.0, 5.0, -5.0]},
    ])
    
    # 2. Simulate data with the given dispersion (cluster_std)
    # We use 300 points per experiment for a dense hull
    df = simulate_data(seed_df, n_points=300, cluster_std=dispersion, random_state=42)
    
    # 3. Extract features and run K-Means
    X = df[["x", "y"]].to_numpy()
    labels, centroids = kmeans(X, k=3, random_state=42)
    
    # 4. Calculate the area of each cluster
    areas = []
    for i in range(3):
        area = calculate_cluster_area(X, labels, i)
        areas.append(area)
    
    total_area = sum(areas)
    
    # 5. Plot the results
    scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', alpha=0.6, s=15)
    
    # Draw the convex hulls
    for i in range(3):
        points = X[labels == i]
        if len(points) >= 3:
            hull = ConvexHull(points)
            # Plot the hull boundary
            for simplex in hull.simplices:
                ax.plot(points[simplex, 0], points[simplex, 1], 'k-', linewidth=1)
    
    # Plot centroids
    ax.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=150, label='Centroids')
    
    ax.set_title(f"Dispersion (std = {dispersion})\nTotal Cluster Area = {total_area:.2f}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return total_area

def main():
    print("Running Computational Experiment: Dispersion vs Cluster Area\n")
    
    # Create a figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Run the experiment with low dispersion (tight clusters)
    print("Running experiment with LOW dispersion (std=0.5)...")
    area_low = run_experiment(dispersion=0.5, ax=ax1)
    print(f"Total area with low dispersion: {area_low:.2f}\n")
    
    # Run the experiment with high dispersion (wide clusters)
    print("Running experiment with HIGH dispersion (std=2.0)...")
    area_high = run_experiment(dispersion=2.0, ax=ax2)
    print(f"Total area with high dispersion: {area_high:.2f}\n")
    
    plt.tight_layout()
    plt.show()
    
    print("Experiment complete. See the plot for visual comparison.")

if __name__ == "__main__":
    main()
