# Explanation of Fixes to `demo/cluster_plot.py`

## Lines Changed and Description of Changes

1. **PCA input and component count (approx line 49 -> 58):**
   - **OLD** Ran `PCA(n_components=4)` on the unstandardised array `X`.
   - **EDITED:** Ran `PCA(n_components=2)` on the standardised array `X_std` (`Z_reduced = pca.fit_transform(X_std)`).

2. **Principal component selection (aprox line 59):**
   - **OLD:** Sorted variance ratios ascending with `np.argsort(pca.explained_variance_ratio_)` and sliced `indices[:2]`.
   - **EDITED:** Kept the first two principal components (`PC1` and `PC2`, ordered by highest explained variance) via `PCA(n_components=2).fit_transform(X_std)`.

3. **Data clustered by K-means (approx line 62 -> 67):**
   - **OLD** Called `kmeans(X_std, k=3, random_state=42)` on the 4D standardised features.
   - **EDITED:** Called `kmeans(Z_reduced, k=3, random_state=42)` on the 2D PCA-reduced features.

4. **Scatter plot point colours (aprox line 76):**
   - **OLD** Coloured points using `c=range(len(labels))` in `plt.scatter(...)`.
   - **EDITED:** Coloured points by cluster assignment using `c=labels` (and added `plt.legend()`).


![Original unedited output](demo/old_cluster_plot.png)
![Corrected cluster plot](demo/fixed_cluster_plot.png)


## What Was Wrong and How It Was Fixed

- **PCA on unstandardised data:** Standardising features first puts `X1`–`X4` on a comparable scale before computing principal components, passing `X_std` to `PCA` fixes this.
- **Selecting lowest-variance components:** `np.argsort` orders smallest-to-largest, so `indices[:2]` picked the two least informative components rather than `PC1` and `PC2`. Using `PCA(n_components=2)` selects the top two principal components.
- **Clustering in 4D instead of 2D:** Clustering `X_std` produced 4D centroids and clusters from the unreduced space rather than the 2D projection. Clustering `Z_reduced` matches the 2D space being plotted.
- **Colouring by row index instead of cluster:** `c=range(len(labels))` shaded points by row order rather than cluster ID; passing `c=labels` groups points by cluster.

## Summary of Corrected Script Behaviour

The updated `demo/cluster_plot.py` loads `X1`–`X4` from the input CSV, standardises them with `standardise_features`, reduces them to the first two principal components (`PC1` and `PC2`) using `PCA(n_components=2)`, clusters the 2D points into three clusters (`k=3`) via `kmeans`, and plots the 2D data coloured by cluster label with the cluster centroids marked.

#------------------------------------------------------------------------------------------

## Question 4 ## 
## Dispersion vs. K-Means Cluster Area Experiment (`demo/cluster_experiment.py`)

### Experimental Setup
Using `define_dataframe_structure` and `simulate_data` from `cluster_maker.dataframe_builder`, 2D datasets of 240 points (80 per cluster) were generated around three seed centres (`(-6, 0)`, `(0, 5)`, and `(6, 0)`) across dispersion levels (`cluster_std`) from `0.2` to `3.0`. At each dispersion level, `kmeans` (`k=3`) partitioned the points, and `scipy.spatial.ConvexHull` (using `.volume` for 2D polygon area) measured the area covered by each identified cluster.

![Dispersion vs K-Means Cluster Area](demo/cluster_experiment_plot.png)

### Findings and Discussion
- **Area grows rapidly with dispersion:** As `cluster_std` increases, points spread further from their centres, causing both per-cluster mean convex-hull area and total combined hull area to rise steeply (roughly scaling with the square of linear spread).
- **Boundary shifts and wider variation at high dispersion:** At low-to-moderate dispersion (`cluster_std <= 1.5`), clusters remain compact and well separated with relatively consistent areas across clusters. At higher dispersion (`cluster_std >= 2.0`, especially `3.0`), wider scatter pushes outer points further out and shifts K-means boundaries between neighbouring clusters, increasing both area and cross-cluster variation.
- **Convex hull sensitivity to boundary points:** Because a convex hull is defined by the outermost points rather than average distance to a centroid, a few extreme points can noticeably stretch the hull area, making it a helpful visual measure of spatial footprint alongside compactness metrics like inertia.

#---------------------------------------------------------------------------------------------------------

## QUESTION 5 ##
## Clustering Regular 2D Patterns (`demo/cluster_difficult.py`)

### Approach and Implementation
To handle regular, non-globular arrangements of points without modifying existing `cluster_maker` behaviour, `estimate_epsilon` and `neighbourhood_cluster` were added to `cluster_maker/algorithms.py` using only NumPy, the Python standard library, and `cluster_maker.preprocessing.standardise_features`. After standardising features so axis scales do not bias distances, the algorithm estimates a density-aware neighbourhood radius (`eps`), identifies core points with at least `min_samples` neighbours within `eps`, expands connected components via breadth-first traversal along core neighbourhoods, and returns `(labels, centroids)` matching the package's standard interface.

![Regular 2D patterns clustering comparison](demo/cluster_difficult_plot.png)

### Comparison with Standard K-Means
- **Why K-means struggles on structured grids:** Standard `kmeans` partitions 2D space into straight-edged Voronoi cells around centroids, which can split compact clusters or merge adjacent groups across grid columns/rows and place centroids away from dense cores.
- **How `neighbourhood_cluster` performs:** By following local neighbourhood connections rather than straight-line distance to central prototypes, `neighbourhood_cluster` tracks the regular spatial layout of `difficult_data01.csv` and `difficult_data02.csv` much more faithfully, while remaining generalisable to other non-globular or regular 2D patterns.