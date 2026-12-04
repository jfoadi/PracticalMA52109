###
## cluster_maker: demo for cluster analysis
## James Foadi - University of Bath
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

"""Demo: standardise, reduce with PCA, cluster with K-means and plot (see header)."""

import numpy as np
import pandas as pd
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
    
    # Perform principal component analysis and "rotate" components
    pca = PCA(n_components=4)
    # ERROR: PCA was applied to the raw data X. The program is meant to apply it
    # to the standardised data X_std, so every feature has the same scale.
    # Z = pca.fit_transform(X)
    Z = pca.fit_transform(X_std)
    
    # Select principal components
    # ERROR: argsort sorts from smallest to largest, so indices[:2] selected the two
    # components that explain the LEAST variance (noise). [::-1] reverses the order
    # so that the two components explaining the MOST variance come first.
    # indices = np.argsort(pca.explained_variance_ratio_)
    indices = np.argsort(pca.explained_variance_ratio_)[::-1]
    Z_reduced = Z[:, indices[:2]]
    
    # K-means clustering
    # ERROR: K-means must be applied to the reduced (2D) data. On X_std (4 features)
    # the centroids have 4 coordinates and do not match the PC1/PC2 axes of the plot.
    # labels, centroids = kmeans(X_std, k=3, random_state=42)
    labels, centroids = kmeans(Z_reduced, k=3, random_state=42)
    
    # Plot reduced data with cluster membership and centroids
    plt.figure(figsize=(7, 6))
    # ERROR: c=range(len(labels)) coloured each point by its row number, giving a
    # smooth gradient. The points must be coloured by their cluster label.
    # plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=range(len(labels)), cmap='viridis', s=15)
    plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=labels, cmap='viridis', s=15)
    plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='x', s=100, label='Centroids')
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Clustering after dimensionality reduction")
    # ERROR: the centroids have label='Centroids' but there was no plt.legend() call,
    # so the label was never shown. The line below adds the missing legend.
    plt.legend()
    plt.grid()
    plt.show()