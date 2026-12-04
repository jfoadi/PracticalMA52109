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
    # Z = pca.fit_transform(X)
    Z = pca.fit_transform(X_std) # Perform PCA on standarised X, not the original one
    
    # Select principal components
    # indices = np.argsort(pca.explained_variance_ratio_)
    # Z_reduced = Z[:, indices[:2]]
    Z_reduced = Z[:, :2] # Select two components with the largest explained variance, not the smallest
    
    # K-means clustering
    labels, centroids = kmeans(X_std, k=3, random_state=42)

    # Perform PCA transformation on centroids
    centroids_pca = pca.transform(centroids)
    
    # Plot reduced data with cluster membership and centroids
    plt.figure(figsize=(7, 6))
    # plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=range(len(labels)), cmap='viridis', s=15)
    plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=labels, cmap='viridis', s=15)
    # Colour the data points according to their cluster labels, not individually
    # for better visual demonstration

    # plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='x', s=100, label='Centroids')
    plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1], c='red', marker='x', s=100, label='Centroids')
    # Plot the transformed centroids instead of the original one
    # so that they allign with the standarised data points in the plot
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Clustering after dimensionality reduction")
    plt.grid()
    plt.show()