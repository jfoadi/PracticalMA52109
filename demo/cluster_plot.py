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
    #Z = pca.fit_transform(X) error because the PCA is happening on the original, not the standardised data
    Z = pca.fit_transform(X_std) #corrected code  because it needs to use the standardised data for PCA

    
    # Select principal components
    #indices = np.argsort(pca.explained_variance_ratio_) error because the first part np.argsirt() sorts it in ascending order
    indices = np.argsort(pca.explained_variance_ratio_)[::-1] #corrected code because it needs to sort the explained variance ratio in descending order
    Z_reduced = Z[:, indices[:2]]
    
    # K-means clustering
    #labels, centroids = kmeans(X_std, k=3, random_state=42) error because X_std contains the standardised data
    labels, centroids = kmeans(Z_reduced, k=3, random_state=42) #correct because Z_reduced contains the reduced data needed

    # Plot reduced data with cluster membership and centroids
    plt.figure(figsize=(7, 6))
    #plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=range(len(labels)), cmap='viridis', s=15) error because the range(len(labels)) will give out colors based on their position of each individual observation
    plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=labels, cmap='viridis', s=15) #correct because it assigns colors based on their clusters
    plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='x', s=100, label='Centroids')
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Clustering after dimensionality reduction")
    plt.grid()
    plt.show()