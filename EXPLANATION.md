# Task 2
## Errors and Fixes
### Error 1
Line 46 was changed from 'Z = pca.fit_transform(X)' to 'Z = pca.fit_transform(X_std)'. This is because the PCA was being fitted to the unstandardised X which was causing certain bits to dominate.
### Error 2
Line 49 was changed from 'indices = np.argsort(pca.explained_variance_ratio_)' to 'indices = np.argsort(pca.explained_variance_ratio_)[::-1]'. This was because it was currently sorting the wrong way and taking the 2 parts with the least variance as aopposed to what we want which is the the 2 parts wit the most variance.
### Error 3
Line 53 was changed from 'labels, centroids = kmeans(X_std, k=3, random_state=42)' to 'labels, centroids = kmeans(Z_reduced, k=3, random_state=42)'. This was because step 3 requires that Kmeans clustering is applied to the reduced data set and that is Z_reduced.
### Error 4
Line 57 was changed from 'c=range(len(labels))' to 'c=labels' and "plt.legend()' was added on line 59. This was because originally the colouring that was assigned was not related to clusters as it shgould have been. Additionally the legend was added for clarity.

## Finalised script
What the finished script does is it reads a CSV dataset, takes the four numerical features ('X1', 'X2', 'X3', 'X4'), standardises them so that they have zero mean and unit variance, and applies PCA to project the data onto its top two principal components ('PC1' and 'PC2'). It then runs K-means clustering on the 2D reduced coordinates and displays a scatter plot of the observations coloured by cluster membership alongside the cluster centroids.

# Task 4

## Experimental Setup
To investigate how data dispersion affects the 2D spatial footprint of K-means clusters, synthetic 2D datasets of 300 points were generated around three fixed cluster centres at (0, 0), (8, 0), and (4, 7) using define_dataframe_structure and 'simulate_data' from 'cluster_maker.dataframe_builder'. The Gaussian standard deviation parameter 'cluster_std' was varied across 12 evenly spaced values from 0.20 to 3.50. For each dispersion level, cluster_maker.algorithms.kmeans was applied to partition the points, and the 2D area of each resulting cluster was measured via the convex hull enclosing its assigned points.

## Findings
1. Non-linear growth of cluster area: 
As 'cluster_std' increases, both the mean and total convex hull area grow rapidly and non-linearly. Geometrically, because linear spread in 2D scales proportionally to sigma, the area enclosed by the outer points scales approximately with sigma^2.
