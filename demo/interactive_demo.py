"""
This is a clustering demo aimed at first year undergraduate students with no 
previous knowledge of clustering.
"""

import os

import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt

from cluster_maker.dataframe_builder import simulate_data, define_dataframe_structure
from cluster_maker.data_analyser import calculate_descriptive_statistics
from cluster_maker.preprocessing import standardise_features
from cluster_maker.algorithms import sklearn_kmeans
from cluster_maker.evaluation import compute_inertia, silhouette_score_sklearn
from cluster_maker.plotting_clustered import plot_clusters_2d

OUTPUT_DIR = "interactive_demo_output"

def ask_int(low, high):
    """Ask for an integer in [low, high], re-asking until the input is valid."""
    while True:
        num = int(input(f"Pick an integer that is between {low} and {high}:"))
        if low <= num <= high:
            break
    return num

def simulate_2d_clusters(
    centroids,
    n_points,
    random_state,
    spread: float = 0.5,
    ):

    # Convert [(x1, y1), (x2, y2), ...] into column_specs format:
    # [{"name": "x", "reps": [x1, x2, ...]}, {"name": "y", "reps": [y1, y2, ...]}]
    column_specs = [
        {"name": "x", "reps": [float(c[0]) for c in centroids]},
        {"name": "y", "reps": [float(c[1]) for c in centroids]},
    ]

    seed_df = define_dataframe_structure(column_specs)
    return simulate_data(
        seed_df,
        n_points=n_points,
        cluster_std=spread,
        random_state=random_state,
    )

def explore_data(df, feature_cols):
    """
    Print descriptive statistics and data types, and save a scatter matrix
    of every pair of features.

    Parameters:

    df : pandas.DataFrame
        The input data.
    feature_cols : list of str
        Names of the feature columns to plot.
    """
    print("=== Descriptive statistics: ===\n")
    print(f"{calculate_descriptive_statistics(df).round(3)}\n")

    print("=== Data types: ===\n")
    print(f"{df.dtypes}\n") # All features must be numeric for k-means

    n_features = len(feature_cols)

    # Scatter matrix: every pair of features, to see the cluster structure by eye
    fig, ax = plt.subplots(n_features, n_features, figsize=(10, 10))
    for i in range(n_features):          # row: the feature on the y-axis
        for j in range(n_features):      # column: the feature on the x-axis
            if i == j:
                ax[i, j].hist(df[feature_cols[i]], bins=20) # Diagonal: distribution of each feature
            else:
                ax[i, j].scatter(df[feature_cols[j]], df[feature_cols[i]], s=5)

            # Label only the outer edges of the grid to keep it readable
            if i == n_features - 1:       # bottom row
                ax[i, j].set_xlabel(feature_cols[j])
            if j == 0:                    # left-hand column
                ax[i, j].set_ylabel(feature_cols[i])

    fig.suptitle("Pairwise feature plots")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "simulated_scatter_matrix.png"), dpi=150)
    plt.show()
    plt.close(fig)


def evaluate_k_range(X):
    """
    Fit k-means for k = 1 to 10 and record inertia and silhouette for each k.

    Parameters:

    X : ndarray of shape (n_samples, n_features)
        Standardised feature matrix.

    Returns:

    metrics_df : pandas.DataFrame
        Columns "k", "inertia" and "silhouette" (NaN for k = 1).
    """
    metrics_summary = []

    # Fit k-means for each k and record inertia and silhouette for model selection
    for k in (range(1,11)):
    
        labels, centroids = sklearn_kmeans(X, k = k, random_state = 50)
        
        inertia = compute_inertia(X, labels, centroids)
        try:
            sil = silhouette_score_sklearn(X, labels)
        except ValueError:  # silhouette undefined for k = 1
            sil = None

        metrics_summary.append({"k": k, "inertia": inertia, "silhouette": sil})

    return pd.DataFrame(metrics_summary)


def choose_best_k(metrics_df):
    """
    Choose the number of clusters with the highest silhouette score.

    Parameters:

    metrics_df : pandas.DataFrame
        Output of evaluate_k_range.

    Returns:

    best_k : int
        The chosen number of clusters.
    best_sil_row : pandas.Series
        The row of metrics_df for best_k.
    """
    # Choose k with the highest silhouette score 
    best_idx = metrics_df["silhouette"].idxmax() # idxmax skips the NaN at k = 1
    best_sil_row = metrics_df.loc[best_idx]
    best_k = int(best_sil_row["k"])
    return best_k, best_sil_row


def plot_final_clusters(X, labels, centroids, best_k, best_features, feature_cols):
    """
    Save a 2D plot of the final clustering on the chosen pair of features.

    Parameters:

    X : ndarray of shape (n_samples, n_features)
        Standardised feature matrix.
    labels : ndarray of shape (n_samples,)
    centroids : ndarray of shape (best_k, n_features)
    best_k : int
        The chosen number of clusters.
    best_features : list of int
        Column indices of the two features to plot.
    feature_cols : list of str
        Names of all feature columns, used in the title.
    """
    # Final clustering shown on the clearest pair of features
    fig_cluster, _ = plot_clusters_2d(
        X[:, best_features], labels, centroids = centroids[:, best_features],
        title=f"k = {best_k}: {feature_cols[best_features[0]]} vs {feature_cols[best_features[1]]} (standardised)",
    )
    fig_cluster.savefig(os.path.join(OUTPUT_DIR, f"simulated_clusters_k{best_k}.png"), dpi=150)
    plt.show()
    plt.close(fig_cluster)

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("\nClustering means finding groups of similar points in data,\n"
        "without being told in advance which point belongs to which group.\n"
        "\nIn this demo you will:\n"
        "  1. Create some 2D data containing a number of groups you choose.\n"
        "  2. Let the K-means algorithm try to find those groups by itself.\n"
        "  3. See how well it did, and how your choices affected the result.\n")
    
    print("Choose how many clusters you want your data to have:")
    n_clusters = ask_int(1,10)

    print("\nChoose how many points you want in your data:")
    n_points = ask_int(10, 500)

    rng = np.random.default_rng()
    centroids = []
    for c in range(n_clusters):
        centroid = rng.uniform(-10, 10, size=2)
        centroids.append(centroid)

    df = simulate_2d_clusters(centroids, n_points, 50)

    feature_cols = ["x", "y"]

    print("\nBefore clustering, it's good practice to look at the data.")
    print("Below are summary statistics for each feature, followed by plots of every pair of features")

    explore_data(df, feature_cols)

    X = standardise_features(df[feature_cols].to_numpy())

    print("\nUsually we don't know how many clusters there will be in our data, so we have to test\n" \
    "a few different combinations to see which fits our data the best")

    print("\nHow well the number of clusters fit our data is measured by inertia and silhouette score:")
    print("  - Inertia: how far points are from their cluster centre, in total.")
    print("  - Silhouette: how well each point fits its own cluster compared")

    metrics_df = evaluate_k_range(X)

    print("=== Scores for each k ===\n")
    print(metrics_df.round(3).to_string(index=False))

    best_k, best_sil_row = choose_best_k(metrics_df)

    print(f"\nThe highest silhouette score is {best_sil_row['silhouette']:.3f}, at k = {best_k}.")
    print("So K-means thinks the data most likely contains "
          f"{best_k} group{'s' if best_k != 1 else ''}.")

    labels, centroids = sklearn_kmeans(X, k=best_k, random_state=50)
    plot_final_clusters(X, labels, centroids, best_k, [0, 1], feature_cols)

if __name__ == "__main__":
    main()