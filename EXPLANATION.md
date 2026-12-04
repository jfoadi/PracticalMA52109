## Task 2: EXPLANATION.md file

### 1. Lines of code that needed changing and the changes I made:

Line numbers refer to the original `demo/cluster_plot.py`. Which I then commented out and wrote the correct code underneath.

| Line | Original code | Corrected code |
|---|---|---|
| 46 | `Z = pca.fit_transform(X)` | `Z = pca.fit_transform(X_std)` |
| 49 | `indices = np.argsort(pca.explained_variance_ratio_)` | `indices = np.argsort(pca.explained_variance_ratio_)[::-1]` |
| 53 | `labels, centroids = kmeans(X_std, k=3, random_state=42)` | `labels, centroids = kmeans(Z_reduced, k=3, random_state=42)` |
| 57 | `plt.scatter(..., c=range(len(labels)), ...)` | `plt.scatter(..., c=labels, ...)` |
| before `plt.grid()` | (missing) | `plt.legend()` added |


# The changes explained:
- **Line 46:** PCA is now applied to the standardised data `X_std` instead of the raw data `X` originally.
- **Line 49:** `[::-1]` reverses the order of the indices from `np.argsort`, so that `indices[:2]` selects the two components with the **largest** explained variance. This is as 'np.argsort' sorts the indices from smallest to largest and we need them in descending order to keep the two largest variances.
- **Line 53:** K-means is now applied to the reduced two-dimensional data `Z_reduced`, which is what it is meant to do instead of the four-dimensional standardised data `X_std`.
- **Line 57:** points are now coloured by their cluster label (`labels`) instead of their row number.
- **Legend:** `plt.legend()` was added so the "Centroids" label is displayed on the graph.




### 2. What was wrong with the original script and how it was fixed
The script ran without crashing, but it did not do what its header describes:
standardise the data, 
reduce it to the two most important principal components,
cluster the reduced data with K-means (k = 3), 
and plot the clusters.

- **Standardisation was ignored.** `X_std` was computed but PCA was run on `X`. Without
  standardisation, features with larger values dominate the principal components.
  *Fix:* pass `X_std` to `pca.fit_transform`.
- **The wrong principal components were kept.** * `np.argsort` puts the components in order from the smallest explained variance to the largest, so `indices[:2]` was actually picking the two least important components (PC4 and PC3), which together explain only about 0.4% of the variance (I got this value from adding the code: print("Explained variance ratio per PC:", np.round(pca.explained_variance_ratio_, 4)))
In other words, the script threw away almost all of the useful information and kept mostly noise.
  *Fix:* reverse the order with `[::-1]` so that PC1 and PC2 are kept.
- **K-means was applied to the wrong data.** The script clustered `X_std`, the full four-dimensional data, rather than the reduced data `Z_reduced`. This meant the PCA step was pointless, as the clustering never used it. It also meant the centroids came out as four-dimensional points in the original feature space, while the plot was drawn in PC1/PC2 space, so the centroids did not line up with the points they belonged to.
  *Fix:* run `kmeans` on `Z_reduced`, so data, clusters and centroids are all in the PC1/PC2 space being plotted.
- **The colours were meaningless.** `c=range(len(labels))` coloured each point by its row number (0 to 299), so the colours showed nothing about cluster labels.
  *Fix:* use `c=labels`.
- **No legend was shown.** The centroids had `label='Centroids'`, but `plt.legend()` was never called. 
  *Fix:* add `plt.legend()`.


### 3. What the corrected demo script now does
The corrected script:
1. reads the features `X1`, `X2`, `X3`, `X4` from the CSV file given on the command line
   (default `data/demo_data.csv`);
2. standardises them to zero mean and unit variance;
3. performs PCA on the standardised data and keeps PC1 and PC2. Together these explain about 99.6% of the total variance (0.512 + 0.485), so almost no information is lost when reducing from 4 to 2 dimensions;
4. applies the package's K-means with k = 3 to the two principal components;
5. plots the data in the PC1/PC2 plane, coloured by cluster, with the three centroids marked by red crosses and a legend.
