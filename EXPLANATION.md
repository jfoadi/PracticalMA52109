# Task 2: Corrections to cluster_plot.py

## Original behaviour

The original demo script executes without runtime errors but contained several logical errors in dimensionality reduction, clustering and visualisation. As a result, the generated plot did not accurately represent K-means clustering in the reduced principal component space. It ended up putting all the data points around a single cluster.

## Identified errors and corrections

### 1. PCA applied to unstandardised data — Line 46

Original:
`Z = pca.fit_transform(X)`

Corrected:
`Z = pca.fit_transform(X_std)`

The original implementation applied PCA to the unstandardised features, despite calculating the standardised dataset. This allowed features with larger variances to disproportionately influence the principal components (scaling problem). The corrected implementation applies PCA to the standardised features for efficiently extracting the truly important features without any measurement bias.

### 2. Incorrect principal component selection — Line 50

Original:
`indices = np.argsort(pca.explained_variance_ratio_)`

Corrected:
`indices = np.argsort(pca.explained_variance_ratio_)[::-1]`

The original implementation sorted the explained variance ratios in ascending order, selecting the two components explaining the least variance. Reversing the order ensures that the two principal components explaining the most variance are retained.

### 3. Clustering applied to the incorrect dataset — Line 55

Original:
`labels, centroids = kmeans(X_std, k=3, random_state=42)`

Corrected:
`labels, centroids = kmeans(Z_reduced, k=3, random_state=42)`

The original code performed K-means clustering on the four-dimensional standardised dataset rather than the two-dimensional PCA-reduced dataset. This resulted in centroids belonging to a different feature space from the plotted observations. The corrected implementation performs clustering directly on the reduced dataset.

### 4. Incorrect colouring of observations — Line 60

Original:
`c=range(len(labels))`

Corrected:
`c=labels`

The original scatter plot assigned colours according to observation indices rather than cluster membership. Using the cluster labels ensures that observations belonging to the same cluster are displayed using the same colour, for better visualisation.

### 5. Missing plot legend — Before line 68

Added:
`plt.legend()`

The centroid scatter plot included a label, but the legend was not displayed. Adding the legend allows users to identify the red cross markers representing the cluster centroids.

## Corrected behaviour

The corrected demo script and what it is actually intended to do:

1. Read four numerical features from the input CSV file.
2. Standardise the features to zero mean and unit variance.
3. Perform principal component analysis on the standardised data (over the 4 components/features).
4. Retain the two principal components explaining the greatest variance.
5. Apply K-means clustering with three clusters to the reduced dataset.
6. Display the observations in two-dimensional principal component space (PC1,PC2), coloured according to cluster assignments.
7. Display the corresponding cluster centroids as red crosses, with an appropriate legend.


## Testing

The command used to check the corrected demo is:

`python demo/cluster_plot.py data/demo_data.csv`

The expected output is a two-dimensional scatter plot displaying three colour-coded clusters and their corresponding centroids.