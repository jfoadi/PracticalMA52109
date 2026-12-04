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

# Main block.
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
    """
    FIX
    The standardised data has been used instead of raw data.
    """
    Z = pca.fit_transform(X_std)
    
    """
    FIX
    The first two indices would have give the the least valuable components
    as the sort is asc by default.
    The last two indices have been used instead.
    """
    # Select principal components
    indices = np.argsort(pca.explained_variance_ratio_)
    Z_reduced = Z[:, indices[-2:]]
    
    # K-means clustering
    """
    FIX
    Since using the principle components is the whole point of this function and
    all the plots are made with the Z_reduced, clusters must also be assigned
    with respect.
    """
    labels, centroids = kmeans(Z_reduced, k=3, random_state=42)
    
    # Plot reduced data with cluster membership and centroids
    plt.figure(figsize=(7, 6))
    """
    FIX
    The cluster ID are used as labels.
    Otherwise, it will look like there are len(labels) clusters.
    """
    plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=labels, cmap='viridis', s=15)
    plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='x', s=100, label='Centroids')
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Clustering after dimensionality reduction")
    plt.grid()
    plt.show()