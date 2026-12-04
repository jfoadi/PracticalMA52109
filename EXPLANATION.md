These were the following changes found in the cluster_plot.py file (some lines may have changed from me editing them):

Line 46: Z = pca.fit_transform(X)
Change: Z = pca.fit_transform(X_std) #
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

The original performs PCA transformations on the original dataset. It also selects the wrong variance abd applies kmeans clustering to the original 4D standardised features matrix X_std instead of the reduced 2D matrix. Also when it assigns colours to the graph it does these based on their sequential row rather than the clusters they are in whilst also trying to plot 4D centroids onto a 2D space.

The corrected script uses the correct, updated data, and provides the 2D scatter plot of the clusters. It standardises the four numerical features and then performs the PCA transformation and gets the largest variance. It then does the kmeans clustering for k=3 directly onto the reduded dataset and gets the 2D scatter plot, colouring the clusters based on their cluster labels.