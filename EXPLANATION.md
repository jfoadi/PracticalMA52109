# EXPLANATION
# This file was generated with the help of Claude (Anthropic) in line with University of Bath's open lane assessment AI usage guidelines and then edited by me (Aniket Gharpure).

## Task 2: Fixing demo/cluster_plot.py

### What the script is meant to do
According to its header, the script reads four numerical features (X1, X2, X3, and X4) from
data/demo_data.csv, and then, 
    - standardizes them, 
    - uses PCA to keep the two principal components that explain the most   variance, 
    - applies K-means with three clusters to the reduced data, 
    - and plots the observations in the reduced space coloured by
    cluster membership, together with the cluster centroids.

### What was wrong
The script ran without errors, but it did not do what its header describes:

1. **PCA on raw data:** `pca.fit_transform(X)` used the unstandardised data,
   even though `X_std` had been computed. Features on larger scales would
   dominate the components.
2. **Wrong components kept:** `np.argsort` sorts in ascending order, so
   `indices[:2]` selected the two components with the *smallest* explained
   variance, which carry almost no information.
3. **Clustering in the wrong space:** K-means was run on the 4D `X_std`
   instead of the 2D reduced data, so the clusters and centroids did not
   correspond to the plotted points.
4. **Wrong colouring:** points were coloured with `c=range(len(labels))`,
   that is, by row number, not by cluster label.
5. **No legend:** the centroids had a label, but `plt.legend()` was never
   called (This is a "good to have" addition. The script runs as intended even without this change).

### Lines changed
- `Z = pca.fit_transform(X)` became `Z = pca.fit_transform(X_std)`
- `np.argsort(pca.explained_variance_ratio_)` became
  `np.argsort(pca.explained_variance_ratio_)[::-1]`
- `kmeans(X_std, k=3, random_state=42)` became
  `kmeans(Z_reduced, k=3, random_state=42)`
- The single scatter call with `c=range(len(labels))` was replaced by `c=labels`
- `plt.legend()` was added before `plt.show()`

### What the fixed script does
It standardises the four features, projects them onto the two principal
components with the largest explained variance, runs
the package's K-means with k = 3 on that 2D data, and plots three well-separated
clusters of 100 points each, with each centroid at the centre of its cluster
and a legend for indicating centroids. The silhouette score improves from about -0.03 to about 0.84.



## Task 4: Effect of dispersion on K-means cluster area -

`demo/cluster_experiment.py` uses `define_dataframe_structure` and `simulate_data` to generate 300 points around three fixed centres (an equilateral triangle with side 10), for 20 values of `cluster_std` from 0.25 to 5, with 5 datasets per value. Each dataset is clustered with the
`cluster_maker` `kmeans` (k = 3). The best of 5 random starts is kept, judged by `compute_inertia`, because a single start sometimes merges two clusters. 
The area of each cluster is the area of its convex hull (`ConvexHull(...).volume`, since in 2D `.area` is the
perimeter). The mean area per cluster is plotted against `cluster_std`, both for the K-means
clusters and for the true clusters.

**Findings.** Cluster area grows with dispersion. For small `cluster_std` (up to about 1.5) the
clusters are well separated, K-means finds the true clusters, and the two curves coincide. The
area grows roughly with the square of `cluster_std` (for example 4.25 at 0.5 and 17.0 at 1.0), as
expected for a two-dimensional area when the spread of the points doubles. For larger
`cluster_std` the clusters overlap. K-means assigns each point to its nearest centroid, so its
clusters cannot overlap and they grow more slowly than the true ones: at `cluster_std = 5` the
K-means area is about 245, against 425 for the true clusters. So once the dispersion is large
compared with the distance between the centres, K-means increasingly underestimates the area of
the real groups.