###
## Explanation file for Task 2 and Task 4
## Katherine Hall - University of Bath
## December 4 2026
###

Task 2: Explanation of changes in the cluster_plot.py file

These were the following changes found in the cluster_plot.py file (some lines may have changed from me editing them):

Line 46: Z = pca.fit_transform(X)
Change: Z = pca.fit_transform(X_std) 
The PCA must be performed on the standardized features to prevent larger scales from dominating. Changing this to X_std ensures we use the correct data set we want to use.

Line 50: indices = np.argsort(pca.explained_variance_ratio_)   
Change: indices = np.argsort(pca.explained_variance_ratio_)[::-1] 
We want to reverse the sort order so we get the values with the largest variance, this is why we use [::-1] instead.

Line 55: labels, centroids = kmeans(X_std, k=3, random_state=42)
Change: labels, centroids = kmeans(Z_reduced, k=3, random_state=42) 
We want to apply kmeans to the reduced dataset, so we use Z_reduced instead of X_std.

Line 60: plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=range(len(labels)), cmap='viridis', s=15) 
Change: plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=labels, cmap='viridis', s=15) 
Assigns the colours based on row numbers rather than clusters.

The original performs PCA transformations on the original dataset. It also selects the wrong variance and applies kmeans clustering to the original 4D standardised features matrix X_std instead of the reduced 2D matrix. Also when it assigns colours to the graph it does these based on their sequential row rather than the clusters they are in whilst also trying to plot 4D centroids onto a 2D space.

The corrected script uses the correct, updated data, and provides the 2D scatter plot of the clusters. It standardises the four numerical features and then performs the PCA transformation and gets the largest variance. It then does the kmeans clustering for k=3 directly onto the reduded dataset and gets the 2D scatter plot, colouring the clusters based on their cluster labels.

---------------------------------------------------------

Task 4: Findings from the Cluster Experiment

Using define_dataframe_structure()and simulate_data() from cluster_maker.dataframe_builder, 2D synthetic datasets were generated around three fixed seed centers at (0,0), (6,6), and (-6,-6).
The noise standard deviation cluster_std was varied systematically across 15 steps from highly compact clusters to highly dispersed, heavily overlapping clusters.
For each dataset, K-means clustering, where k=3, was performed using cluster_maker.algorithms.kmeans. The convex hull boundary of points in each cluster was computed using scipy.spatial.ConvexHull, where hull.volume quantifies the enclosed 2D polygon area.

The experiment shows that as data dispersion increases, both the mean and total cluster convex hull areas increases at an accelerating rate, similar to a quadratic relationship.

Low Dispersion: Clusters remain tightly localized near their original seed centers. Convex hull areas are small and well-separated.
High Dispersion: Points from adjacent clusters overlap extensively. Although K-means partitions space via rigid linear Voronoi boundaries between centroids, individual cluster areas continue expanding significantly because extreme outlier points push out the outer vertices of each cluster's convex hull.