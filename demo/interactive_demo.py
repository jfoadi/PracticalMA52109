###
## interactive_demo: demo for cluster_maker
###

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans
from cluster_maker.plotting_clustered import plot_clusters_2d

DIR = Path("demo_output")

# Generate data
def generate_data(n_points: int, spread: float) -> pd.DataFrame:
    """Module 1 (dataframe_builder): Generate a 2D dataset around 3 fixed centres."""
    seed_df = define_dataframe_structure([ # No need for student to select true centres for demonstration purposes, just have 3 fixed points.
        {"name": "x", "reps": [-4.0, 0.0, 4.0]},
        {"name": "y", "reps": [-4.0, 4.0, -2.0]},
    ])
    return simulate_data(seed_df, n_points=n_points, cluster_std=spread)

def clustering(df: pd.DataFrame, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Module 2 (algorithms): Run K-means clustering on the 2D coordinates."""
    X = df[["x", "y"]].to_numpy(dtype=float)
    labels, centroids = kmeans(X, k=k)
    return labels, centroids

def generate_plot(
    df: pd.DataFrame,
    labels: np.ndarray,
    centroids: np.ndarray,
    k: int,
    spread: float,
) -> Path:
    """Module 3 (plotting_clustered): Save a 2D cluster scatter plot."""

    DIR.mkdir(parents=True, exist_ok=True)
    plot_path = DIR / f"interactive_n{len(df)}_spread{spread:.1f}_k{k}.png" # Limit spread D.P.s for filename!

    X = df[["x", "y"]].to_numpy(dtype=float)
    fig, _ = plot_clusters_2d(
        X,
        labels,
        centroids=centroids,
        title=f"K-Means (n={len(df)}, True Groups=3, Chosen clusters={k}, Spread={spread})",
    )
    fig.savefig(plot_path)
    plt.close(fig)
    return plot_path

def main():
    """Run clustering demonstration."""
    print("Welcome to \'interactive_demo\', a simple way to explore the world of clustering and the clustering module, \'cluster_maker\'!")

    print("To begin, we are going to create a synthetic dataset to better understand the clustering algorithm. You will have the opportunity to select certain charactaristics of the dataset.")

    # Ensure correct inputs 
    try:
        n_points = int(input("Firstly, how many points would you like (for example 200): "))
        if n_points < 1:
            raise ValueError("Number of points must be a whole number of at least 1.")

        spread = float(input("Secondly, describe how you would like the points to be spread (0.5 would be tidy, whereas 3.0 would be chaotic!): "))
        if spread <= 0:
            raise ValueError("Spread must be a positive number.")

        k = int(input("Finally select how many clusters, k, you would like to identify (a number between 2 and 4 would be a good start): "))
        if k < 1 or k > n_points:
            raise ValueError(f"Number of clusters must be a whole number between 1 and {n_points}.")
    except ValueError:
        print("\nInvalid input: Number of points and clusters must be whole, positive numbers, and spread must be a positive number.")
        return

    df = generate_data(n_points, spread)
    labels, centroids = clustering(df, k)
    plot_path = generate_plot(df, labels, centroids, k, spread)
    print(f"\nClustered {n_points} points into {k} clusters. Success!")
    print(f"Plot saved to: {plot_path}")
    print("Try running this demo again with different dataset parameters and notice how it affects the plot!")


if __name__ == "__main__":
    main()
