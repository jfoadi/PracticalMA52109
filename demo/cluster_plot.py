###
## cluster_maker: demo for cluster analysis
## James Foadi - University of Bath
## November 2026
## Modified by Evgenii Kondratenko - University of Bath, 04/12/2026
## Run from the project root: python demo/cluster_plot.py [data/demo_data.csv]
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
## 4. Saves a plot of the data in the reduced feature space, colouring observations
##    according to cluster membership, to demo_output/cluster_plot/cluster_plot.png.
##

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from cluster_maker.preprocessing import standardise_features
from cluster_maker.algorithms import kmeans


if __name__ == "__main__":
    # The path to the correct csv dataset is an input
    import sys
    if len(sys.argv) > 1:
        data_path = sys.argv[1]
    else:
        data_path = "data/demo_data.csv"
    
    # Read data and turn them into a numpy array
    df = pd.read_csv(data_path)
    X = df[["X1", "X2", "X3", "X4"]].to_numpy()
    
    # Standardise features
    X_std = standardise_features(X)
    
    # Project the standardised data onto the two leading principal components
    pca = PCA(n_components=2)
    Z_reduced = pca.fit_transform(X_std)
    var1, var2 = 100 * pca.explained_variance_ratio_

    # K-means clustering
    labels, centroids = kmeans(Z_reduced, k=3, random_state=42)
    sizes = np.bincount(labels)
    output_dir = os.path.join("demo_output", "cluster_plot")
    plot_path = os.path.join(output_dir, "cluster_plot.png")

    print("=" * 64)
    print("cluster_plot.py: PCA and k-means on four features")
    print(f"Input file    : {data_path}")
    print(f"Output folder : {output_dir}")
    print("=" * 64)
    print(f"Step 1  Standardised X1-X4 ({X.shape[0]} rows) to zero mean and unit variance")
    print(f"Step 2  PCA: PC1 explains {var1:.1f}%, PC2 {var2:.1f}% (total {var1 + var2:.1f}%)")
    print(f"Step 3  k-means with k = 3: cluster sizes {', '.join(str(s) for s in sizes)}")
    print(f"\nConclusion: the data form 3 clusters ({', '.join(str(s) for s in sizes)} points) in the "
          f"PC1-PC2 plane,\nwhich keeps {var1 + var2:.1f}% of the variance of the four features.")

    # Plot reduced data with cluster membership and centroids
    plt.figure(figsize=(7, 6))
    for c, size in enumerate(sizes):
        plt.scatter(Z_reduced[labels == c, 0], Z_reduced[labels == c, 1], s=15,
                    color=plt.cm.tab10(c), label=f"Cluster {c} (n = {size})")
    plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='x', s=100, label='Centroids')
    plt.xlabel(f"PC1 ({var1:.1f}% of variance)")
    plt.ylabel(f"PC2 ({var2:.1f}% of variance)")
    plt.title(f"k-means finds 3 clusters of {', '.join(str(s) for s in sizes)} points on PC1-PC2")
    plt.grid()
    plt.legend()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\nSaved files:\n  {plot_path}  PC1/PC2 scatter, one colour per cluster, centroids as red X")