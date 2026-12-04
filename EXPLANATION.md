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

Task 4: Explanations and findings from the Cluster Experiment

To invetigate how dispersion affects cluster area, I used define_dataframe_structure() and simulate_data() from clutster_maker.dataframe_builder to generate 300 2D points around three fixed centres.: (0,0), (6,6) and (-6,-6). I tested 15 values of cluster_std, from 0.2 to 3.5. For each dataset, I used cluter_makers kmeans implementation with k=3 then calculated the convex hull area of each identified cluster using scipy.spatial.ConvexHull. In two dimensions, ConvexHull.volume gives the area enclosed by the hull. The script plots the mean and total areas and saves the graph to demo/dispersion_vs_cluster_area.png.

The graph shows that both mean and total convex-hull areas increase as dispersion increases, with the curves becoming steeper at higher dispersion. This visual trend is broadly consistent with a quadratic relationship over the tested range, although no quadratic model was fitted. More dispersed points can extend the outer boundary of a cluster and increase its convex hull area. Since the experiment generates one fixed-seed dataset at each dispersion level, it demonstrates the trend for this reproducible run but does not measure variation between repeated simulations.