###
## cluster_maker: interactive demo for cluster analysis
## November 2026
##
## This program generates preset or custom two-dimensional data, applies
## K-means clustering, and plots the known and predicted cluster assignments.
##
## The program performs the following operations:
## 1. Creates simulated data with user-selected cluster centres and spreads.
## 2. Standardises the data and applies one or both K-means algorithms.
## 3. Displays the generating groups and the resulting clusters.
###

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cluster_maker.algorithms import kmeans, sklearn_kmeans
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.evaluation import compute_inertia, silhouette_score_sklearn
from cluster_maker.plotting_clustered import plot_clusters_2d
from cluster_maker.preprocessing import standardise_features


RANDOM_SEED = 42

PRESETS = {
    "1": (
        "Two well-separated groups",
        [
            {"name": "x", "reps": [-4.0, 4.0]},
            {"name": "y", "reps": [0.0, 0.0]},
        ],
        160,
        0.65,
        2,
    ),
    "2": (
        "Three closer groups",
        [
            {"name": "x", "reps": [-2.5, 2.5, 0.0]},
            {"name": "y", "reps": [-1.5, -1.5, 2.5]},
        ],
        210,
        1.15,
        3,
    ),
    "3": (
        "Four groups in a square",
        [
            {"name": "x", "reps": [-3.0, 3.0, -3.0, 3.0]},
            {"name": "y", "reps": [-3.0, -3.0, 3.0, 3.0]},
        ],
        240,
        0.8,
        4,
    ),
}


# Input helpers
def ask_int(prompt, default, minimum, maximum):
    while True:
        answer = input(f"{prompt} [{default}]: ").strip()
        if not answer:
            return default
        try:
            value = int(answer)
        except ValueError:
            print("Please enter a whole number.")
            continue
        if minimum <= value <= maximum:
            return value
        print(f"Please enter a value from {minimum} to {maximum}.")


def ask_float(prompt, default, minimum):
    while True:
        answer = input(f"{prompt} [{default}]: ").strip()
        if not answer:
            return default
        try:
            value = float(answer)
        except ValueError:
            print("Please enter a number.")
            continue
        if np.isfinite(value) and value >= minimum:
            return value
        print(f"Please enter a finite number at least {minimum}.")


# Custom data generation
def make_custom_data():
    n_clusters = ask_int("Number of clusters to generate", 3, 2, 4)
    centers = []
    counts = []
    spreads = []

    for cluster_id in range(n_clusters):
        print(f"\nSet up generated cluster {cluster_id + 1}:")
        center_x = ask_float("  Centre x-coordinate", (cluster_id - 1) * 3.0, -1e9)
        center_y = ask_float("  Centre y-coordinate", 0.0, -1e9)
        count = ask_int("  Number of points", 60, 1, 2000)
        spread = ask_float("  Spread (standard deviation)", 0.7, 0.05)

        centers.append((center_x, center_y))
        counts.append(count)
        spreads.append(spread)

    seed_df = pd.DataFrame(centers, columns=["x", "y"])
    rng = np.random.RandomState(RANDOM_SEED)
    records = []
    for cluster_id, (center, count, spread) in enumerate(zip(centers, counts, spreads)):
        noise = rng.normal(scale=spread, size=(count, 2))
        points = np.asarray(center) + noise
        records.extend(
            {"x": point[0], "y": point[1], "true_cluster": cluster_id}
            for point in points
        )

    data = pd.DataFrame.from_records(records)
    return data, seed_df, n_clusters


# Interactive clustering demonstration
def main():
    print("Welcome to the cluster_maker exploration!")
    print("Clustering is a method of grouping nearby observations in a dataset.")

    # Choose a preset dataset or define custom clusters
    print("\nChoose a preset dataset or create your own:")
    for key, (name, _, n_points, spread, default_k) in PRESETS.items():
        print(
            f"  {key}. {name} "
            f"({n_points} points, spread {spread}, suggested k={default_k})"
        )
    print("  4. Custom: set each cluster's centre, point count, and spread")

    dataset_choice = ask_int("Dataset", 1, 1, 4)
    if str(dataset_choice) in PRESETS:
        name, column_specs, n_points, dispersion, suggested_k = PRESETS[
            str(dataset_choice)
        ]
        seed_df = define_dataframe_structure(column_specs)
        data = simulate_data(
            seed_df,
            n_points=n_points,
            cluster_std=dispersion,
            random_state=RANDOM_SEED,
        )
        print(f"\nUsing preset: {name}.")
    else:
        data, seed_df, suggested_k = make_custom_data()
        print("\nUsing your custom cluster settings.")

    max_k = min(len(data), 20)
    k = ask_int(
        f"Number of clusters for K-means (maximum {max_k})",
        suggested_k,
        1,
        max_k,
    )

    # Select the clustering algorithm(s)
    print("\nChoose an algorithm:")
    print("  1. cluster_maker K-means")
    print("  2. scikit-learn K-means")
    print("  3. Compare both")
    algorithm_choice = ask_int("Algorithm", 3, 1, 3)

    # Prepare the data and display the known generating groups
    X = data[["x", "y"]].to_numpy(dtype=float)
    X_cluster = standardise_features(X)
    true_fig, _ = plot_clusters_2d(
        X,
        data["true_cluster"].to_numpy(),
        centroids=seed_df.to_numpy(dtype=float),
        title="Generated groups (known generating labels)",
    )

    algorithms = {
        1: [("cluster_maker K-means", kmeans)],
        2: [("scikit-learn K-means", sklearn_kmeans)],
        3: [
            ("cluster_maker K-means", kmeans),
            ("scikit-learn K-means", sklearn_kmeans),
        ],
    }[algorithm_choice]

    # Cluster and evaluate the selected data
    for name, algorithm in algorithms:
        labels, centroids = algorithm(X_cluster, k=k, random_state=RANDOM_SEED)
        inertia = compute_inertia(X_cluster, labels, centroids)
        n_found = len(np.unique(labels))
        print(f"\n{name}: found {n_found} non-empty clusters.")
        print(f"  Inertia (within-cluster squared distance): {inertia:.2f}")
        if 2 <= n_found < len(X_cluster):
            silhouette = silhouette_score_sklearn(X_cluster, labels)
            print(
                "  Silhouette score (-1 to 1; larger often means clearer separation): "
                f"{silhouette:.2f}"
            )
        else:
            print("  Silhouette score is not defined for this number of clusters.")

        plot_clusters_2d(
            X_cluster,
            labels,
            centroids=centroids,
            title=f"{name}: k={k} (standardised features)",
        )

    # Show the generated and clustered data
    print(
        "\nCompare the generated groups with the predicted clusters. "
        "Try a custom dataset with different centres, point counts, or spreads to see their effects."
    )
    plt.show()


if __name__ == "__main__":
    main()
