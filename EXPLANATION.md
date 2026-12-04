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




# Task 4: Effect of Dispersion on Cluster Area

## Theory

### K-means Clustering

K-means is an unsupervised learning algorithm that groups data into `k` clusters by repeatedly assigning points to their nearest centroid point and updating the centroids until convergence or the iteration limit is reached. In this experiment, `k=3` was used to identify clusters and calculate their convex hull areas.

### Convex Hull Area

A convex hull is the smallest convex polygon that encloses all the data points in a cluster. It provides a useful measure of the area occupied by each cluster. In this experiment, `ConvexHull` from `scipy.spatial` was used to construct the polygon, and `hull.volume` was used to calculate its enclosed area, since the data are two-dimensional. As dispersion increases, the points become more widely distributed, generally resulting in larger convex hull areas. However, this method is sensitive to outliers.

## Experimental Method

The aim of this experiment was to investigate how the dispersion of two-dimensional data affects the area occupied by clusters identified using K-means.

Three groups containing a total of 300 data points were generated using fixed cluster centres. The standard deviation was increased from 0.5 to 5.0 in increments of 0.5, while the number of observations, cluster centres, number of fitted clusters and random seed were kept constant.

The data was not standardised because the experiment investigates how the original dispersion affects cluster area. Standardisation would change the scale of the features and consequently affect the measured areas, potentially obscuring the relationship being investigated.

K-means was applied to each dataset using three clusters. The area of each identified cluster was calculated using `ConvexHull` from `scipy.spatial`. For two-dimensional data, the `volume` attribute represents the enclosed area. The mean cluster area was then calculated and plotted against the standard deviation.

### Results and Discussion

The results show that the mean cluster area increases as the standard deviation of the generated data increases. At lower standard deviations, observations are generally concentrated around their generating centres, resulting in smaller cluster areas. As dispersion increases, observations become more widely distributed, producing larger convex hulls/areas.

Their appears to be a non-linear relationship between the mean cluster area and the standard deviation as seen in Figure 1, with the mean cluster area increasing from approximately 8.37 square units at a standard deviation of 0.5 to 231.57 square units at a standard deviation of 5.0.

### Numerical Results

| Standard Deviation | Mean Cluster Area (square units) |
|-------------------:|---------------------------------:|
| 0.5                | 8.37                             |
| 1.0                | 15.99                            |
| 1.5                | 34.08                            |
| 2.0                | 56.63                            |
| 2.5                | 80.61                            |
| 3.0                | 104.29                           |
| 3.5                | 131.99                           |
| 4.0                | 158.42                           |
| 4.5                | 191.91                           |
| 5.0                | 231.57                           |


### Graphical Results

![Effect of Data Dispersion on Cluster Area](demo/cluster_experiment.png)
*Figure 1: Relationship between standard deviation and mean cluster area.*

### Conclusion

The experiment therefore demonstrates that increasing data dispersion increases the area occupied by the identified clusters. Repeating the experiment with different random seeds could provide more reliable conclusions.



# Task 5: Clustering Difficult Datasets

In task 5, we perform single-linkage clustering using NumPy and a minimum spanning tree. The algorithm connects neighbouring points and removes longer connections to identify separate clusters.

Unlike K-means, this approach identifies clusters based on connectivity rather than distance from centroids. It also estimates the number of clusters automatically, making it applicable to similar datasets without requiring a predefined number of clusters. It is particularly useful for the difficult datasets since they contain regularly arranged groups with relatively small distances between points within each group and larger distances between neighbouring groups.

The original and clustered datasets are displayed side by side to demonstrate the effectiveness of the algorithm(Figure 2 and Figure 3, respectively).It can be observed that the algorithm is successful in accurately identifying all the clusters effectively. However, overlapping groups and outliers may affect its performance.

![Difficult Dataset 01](demo/difficult_data01.png)
*Figure 2: Single-linkage clustering on difficult dataset 1.*

![Difficult Dataset 02](demo/difficult_data02.png)
*Figure 3: Single-linkage clustering on difficult dataset 2*