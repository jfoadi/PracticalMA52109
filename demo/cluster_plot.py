###
## cluster_maker: demo for cluster analysis
## Pavlo Shkuropatskyi - University of Bath
## November 2026
##
## This program reads a dataset containing four numerical features,
## X1, X2, X3 and X4, from data/demo_data.csv, and reduces it to
## just two features (dimensionality reduction).

## The program performs the following operations:

##
## 1. Standardises the four numerical features.
## 2. Performs PCA on the standardised data and retains the two
##    principal components.
## 3. Applies K-means clustering to the reduced dataset, using three clusters.
## 4. Displays the data in the reduced feature space, colouring observations 
##    according to cluster membership.
##

"""
PCA + K-means clustering demo for cluster_maker.

Usage (from the project root):
    python demo/cluster_plot.py [path/to/demo_data.csv]
"""

import os
import sys
from typing import List

import matplotlib

matplotlib.use("Agg") # Save figures without halting execution on a GUI window

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from cluster_maker.evaluation import compute_inertia, silhouette_score_sklearn
from cluster_maker.preprocessing import select_features, standardise_features
from cluster_maker.algorithms import kmeans

DEFAULT_DATA_PATH = os.path.join("data", "demo_data.csv")
OUTPUT_DIR = os.path.join("demo_output", "cluster_plot")
FEATURE_COLS = ["X1", "X2", "X3", "X4"]
N_CLUSTERS = 3
RANDOM_STATE = 42

def main(args: List[str]) -> None:
    """Run PCA dimensionality reduction and K-means clustering on a CSV file."""
    if len(args) > 1:
        print("Error: expected at most one command-line argument (path to CSV).")
        print(f"Usage: python demo/cluster_plot.py [{DEFAULT_DATA_PATH}]")
        sys.exit(1)

    data_path = args[0] if args else DEFAULT_DATA_PATH
    if not os.path.isfile(data_path):
        print(f"Error: input file not found: {data_path}")
        print(f"Usage: python demo/cluster_plot.py [{DEFAULT_DATA_PATH}]")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Load and validate the required numerical features
    try:
        df = pd.read_csv(data_path)
        X = select_features(df, FEATURE_COLS).to_numpy(dtype=float)
    except (KeyError, TypeError, pd.errors.EmptyDataError, pd.errors.ParserError) as err:
        print(f"Error: could not load features {FEATURE_COLS} from {data_path}: {err}")
        sys.exit(1)

    if not np.all(np.isfinite(X)):
        print(f"Error: {data_path} contains missing (NaN) or infinite values in {FEATURE_COLS}.")
        sys.exit(1)

    min_samples = max(len(FEATURE_COLS), N_CLUSTERS)
    if X.shape[0] < min_samples:
        print(f"Error: {data_path} has {X.shape[0]} rows; at least {min_samples} are required.")
        sys.exit(1)

    print("=" * 60)
    print("cluster_maker demo: PCA dimensionality reduction + K-means")
    print("=" * 60)
    print(f"Input file : {data_path} ({len(df)} samples)")
    print(f"Features   : {', '.join(FEATURE_COLS)} (standardised)")
    print(f"Clusters   : k = {N_CLUSTERS}")

    # 2. Standardise features so all four columns contribute equally to PCA
    X_std = standardise_features(X)

    # 3. Fit PCA on the standardised data (Fix 1) and select the two components
    #    with the highest explained variance (Fix 2)
    pca = PCA(n_components=4)
    Z = pca.fit_transform(X_std)
    indices = np.argsort(pca.explained_variance_ratio_)[::-1]
    Z_reduced = Z[:, indices[:2]]
    var_ratios = pca.explained_variance_ratio_[indices[:2]]

    print("\nPCA explained variance ratio:")
    print(f"  PC1 : {var_ratios[0]:.2%}")
    print(f"  PC2 : {var_ratios[1]:.2%}")
    print(f"  Total (PC1 + PC2): {var_ratios.sum():.2%}")

    # 4. Run K-means on the 2D reduced dataset so centroids live in PCA space (Fix 3)
    labels, centroids = kmeans(Z_reduced, k=N_CLUSTERS, random_state=RANDOM_STATE)
    inertia = compute_inertia(Z_reduced, labels, centroids)
    silhouette = silhouette_score_sklearn(Z_reduced, labels)
    counts = np.bincount(labels)

    print("\nClustering summary (in 2D PCA space):")
    print(f"  Inertia       : {inertia:.2f}")
    print(f"  Silhouette    : {silhouette:.3f}")
    print("  Cluster sizes : " + ", ".join(f"cluster {i}: {n}" for i, n in enumerate(counts)))

    # 5. Plot reduced data coloured by cluster labels (Fix 4) with centroids and legend
    fig, ax = plt.subplots(figsize=(7, 6))
    scatter = ax.scatter(
        Z_reduced[:, 0],
        Z_reduced[:, 1],
        c=labels,
        cmap="viridis",
        s=20,
        alpha=0.85,
    )
    ax.scatter(
        centroids[:, 0],
        centroids[:, 1],
        c="red",
        marker="x",
        s=120,
        linewidths=2.5,
        label="Centroids",
    )
    ax.set_xlabel(f"PC1 ({var_ratios[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({var_ratios[1]:.1%} variance)")
    ax.set_title(f"K-means clustering after PCA (k = {N_CLUSTERS})")
    ax.legend()
    ax.grid(True, alpha=0.4)
    fig.colorbar(scatter, ax=ax, label="Cluster label")
    fig.tight_layout()

    base = os.path.splitext(os.path.basename(data_path))[0]
    plot_path = os.path.join(OUTPUT_DIR, f"{base}_pca_clusters_k{N_CLUSTERS}.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"\nPlot saved to: {plot_path}")

if __name__ == '__main__':
    main(sys.argv[1:])