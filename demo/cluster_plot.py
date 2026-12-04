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
    #Z = pca.fit_transform(X)
    Z = pca.fit_transform(X_std) #PCA now correctly works on the standardised data. It was being applied to the raw data before which is not what the user expects.
    
    # Select principal components
    #indices = np.argsort(pca.explained_variance_ratio_)
    indices = np.argsort(pca.explained_variance_ratio_)[::-1]  #This now correctly sorts the features in descending order of explained variance. This way we get the two principal components that explain the most variation in the data.
    Z_reduced = Z[:, indices[:2]]
    
    # K-means clustering
    #labels, centroids = kmeans(X_std, k=3, random_state=42)
    labels, centroids = kmeans(Z_reduced, k=3, random_state=42) #The clustering is now correctly applied to the reduced data (Z_reduced) instead of the standardised data (X_std). This correctly uses the two principal components for clustering, as intended.
    # Plot reduced data with cluster membership and centroids
    plt.figure(figsize=(7, 6))
    #plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=range(len(labels)), cmap='viridis', s=15)
    plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=labels, cmap='viridis', s=15) #The color of the points is now correctly determined by the cluster labels, which allows for a clear visual distinction between clusters in the plot.
    plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='x', s=100, label='Centroids')
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Clustering after dimensionality reduction")
    plt.grid()
    plt.legend() #Adding a legend to make the plot more informative.
    plt.show()