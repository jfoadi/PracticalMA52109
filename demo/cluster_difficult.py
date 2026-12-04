
"""
Demonstration: Agglomerative Clustering on Two Datasets

This script demonstrates agglomerative clustering using two input
datasets and compares clustering quality across different values of k.

For each dataset, the script:
1. Loads the CSV data.
2. Identifies the features used for clustering.
3. Performs agglomerative clustering for k values from 2 to 7.
4. Records inertia and silhouette scores.
5. Saves the resulting cluster plots and evaluation metrics.
6. Identifies the number of clusters with the highest silhouette score.

All generated files are saved in the specified output directory.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
from cluster_maker import run_clustering

# input CSV data.
DATA_PATH_1 = "data/difficult_data01.csv"
DATA_PATH_2 = "data/difficult_data02.csv"

# Ouput dir.
OUTPUT_DIR = "output"

os.makedirs(OUTPUT_DIR, exist_ok=True)


df_1 = pd.read_csv(DATA_PATH_1)
df_2 = pd.read_csv(DATA_PATH_2)


# Both datasets have the same feature columns.
feature_cols = list(df_1.columns)


datasets = [
    ("dataset_1", DATA_PATH_1, 6),
    ("dataset_2", DATA_PATH_2, 12),
]


# Repeat the clustering experiment for each dataset.
for dataset_name, data_path, observed_k in datasets:

    # Store the evaluation metrics for the current dataset.
    metrics = []

    # Test different numbers of clusters, ranging from 2 to my observation size.
    # I set this after testing clustering a few times myself.
    for k in range(2, observed_k + 2):

        # Perform agglomerative clustering using the current value of k.
        result = run_clustering(
            input_path=data_path,
            feature_cols=feature_cols,
            algorithm="agglomerative",
            k=k,
            standardise=True,
            compute_elbow=False,
        )

        # Extract and store the clustering evaluation metrics.
        metrics.append(
            {
                "k": k,
                "inertia": result["metrics"]["inertia"],
                "silhouette": result["metrics"]["silhouette"],
            }
        )

        # Save the cluster visualisation for the current k value.
        result["fig_cluster"].savefig(
            os.path.join(
                OUTPUT_DIR,
                f"{dataset_name}_agglomerative_k{k}.png",
            ),
            dpi=150,
        )

        plt.close(result["fig_cluster"])

    metrics_df = pd.DataFrame(metrics)

    # Save the evaluation metrics to a CSV file.
    metrics_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"{dataset_name}__metrics.csv",
        ),
        index=False,
    )

    plt.figure()

    # Plot the silhouette score against the number of clusters.
    plt.plot(
        metrics_df["k"],
        metrics_df["silhouette"],
        marker="o",
    )

    # Add labels, title and gridlines to improve readability.
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Silhouette score")
    plt.title(f"Agglomerative clustering quality: {dataset_name}")
    plt.grid(True)

    # Save the silhouette score plot.
    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"{dataset_name}_silhouette_scores.png",
        ),
        dpi=150,
    )

    # Close the figure after saving.
    plt.close()

    # Identify the clusters with the highest silhouette score.
    best_k = metrics_df.sort_values(
        by="silhouette",
        ascending=False,
    )["k"].iloc[0]

    print(f"\nRecommended clustering for {dataset_name}:")
    print(f"k = {best_k}")

    print("\nMetrics summary:")
    print(metrics_df)

print(f"\nAll results are saved here:- {OUTPUT_DIR}")
