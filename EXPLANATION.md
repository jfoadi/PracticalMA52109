# Explanation of Task 2 (`demo/cluster_plot.py`)

## 1. Lines Changed and Fixes Made

The original `demo/cluster_plot.py` ran without raising exceptions, but produced a misleading figure (scatter plot): a single noisy point cloud coloured as a random rainbow, with red centroids plotted far outside the data. Four logical bugs were identified and fixed:

1. **Line 42 — PCA fitted on unstandardised data**
   - **Original:** `Z = pca.fit_transform(X)`
   - **Change:** `Z = pca.fit_transform(X_std)`
   - **Why:** The script computed `X_std = standardise_features(X)` on line 38, then it was never used. Fitting PCA on raw `X` allows features with larger numerical scales to dominate the principal components, which is why we standardised them in the first place.

2. **Line 45 — Lowest-variance components selected instead of highest**
   - **Original:** `indices = np.argsort(pca.explained_variance_ratio_)`
   - **Change:** `indices = np.argsort(pca.explained_variance_ratio_)[::-1]`
   - **Why:** `np.argsort` sorts in ascending order, so `Z[:, indices[:2]]` retained the two *least* informative components (PC4 and PC3, mostly noise) instead of PC1 and PC2. Reversing the order selects the two components capturing the largest share of variance.

3. **Line 49 — K-means run in 4D standardised space instead of 2D PCA space**
   - **Original:** `labels, centroids = kmeans(X_std, k=3, random_state=42)`
   - **Change:** `labels, centroids = kmeans(Z_reduced, k=3, random_state=42)`
   - **Why:** The script is intended to cluster the 2D reduced dataset. Running k-means on 4D `X_std` meant `centroids[:, 0]` and `centroids[:, 1]` were coordinates in `(X1, X2)` space rather than `(PC1, PC2)` space, causing the centroids to appear far away from the plotted clusters.

4. **Line 53 — Points coloured by row index instead of cluster label**
   - **Original:** `plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=range(len(labels)), cmap='viridis', s=15)`
   - **Change:** `c=labels`
   - **Why:** Passing `range(len(labels))` coloured each observation by its row number (`0` to `n - 1`) rather than its cluster membership.

5. **Visualisation and user-experience improvements (lines 52–59)**
   - Added `matplotlib.use("Agg")` and saved the figure to `demo_output/cluster_plot/` instead of blocking execution with `plt.show()`.
   - Added `ax.legend()`, a colourbar, explained-variance axis labels, input validation with a clear `Usage:` message, and a printed console summary (PCA variance explained, inertia, silhouette score, and cluster sizes).

## 2. Summary of What the Corrected Script Does

When run from the project root (`python demo/cluster_plot.py data/demo_data.csv`), the script:

1. Validates the command-line argument and loads numeric features `X1`–`X4` using `select_features`.
2. Standardises all four features to zero mean and unit variance using `standardise_features`.
3. Applies PCA to the standardised data and retains the top two principal components (PC1 and PC2).
4. Runs `kmeans` with `k = 3` on the 2D PCA projection and computes inertia and silhouette score.
5. Prints a clear summary of explained variance, clustering metrics, and cluster sizes to the terminal.
6. Saves the labelled 2D cluster scatter plot (with centroids, legend, and colourbar) to `demo_output/cluster_plot/demo_data_pca_clusters_k3.png`.

## Task 4: Effect of Data Dispersion on K-means Cluster Area

### Experimental Design
To investigate how data dispersion (`cluster_std`, denoted \(\sigma\)) affects the 2D area occupied by K-means clusters, `demo/cluster_experiment.py` generates \(n = 300\) synthetic points around \(k = 3\) fixed centres—\((0, 0)\), \((8, 0)\), and \((4, 7)\)—using `dataframe_builder.define_dataframe_structure` and `simulate_data`. Across nine dispersion levels (\(\sigma \in [0.25, 4.0]\)) and five random seeds per level, the script partitions the data with `algorithms.sklearn_kmeans` and measures each cluster's 2D area via `scipy.spatial.ConvexHull(points).volume` (in 2D, `volume` returns polygon area whereas `area` returns perimeter).

### Key Findings

| Dispersion (\(\sigma\)) | Mean Hull Area (\(\pm 1\) SD) | Total Hull Area | Mean Silhouette |
| :--- | :--- | :--- | :--- |
| 0.25 | 1.063 ± 0.084 | 3.189 | 0.944 |
| 0.50 | 4.251 ± 0.336 | 12.754 | 0.885 |
| 0.75 | 9.566 ± 0.757 | 28.698 | 0.825 |
| 1.00 | 17.077 ± 1.429 | 51.232 | 0.763 |
| 1.50 | 36.193 ± 2.341 | 108.578 | 0.637 |
| 2.00 | 57.610 ± 3.438 | 172.830 | 0.531 |
| 4.00 | 157.707 ± 13.423 | 473.120 | 0.374 |

1. **Exact quadratic scaling when clusters are well separated (\(\sigma \le 1.0\)):** Doubling \(\sigma\) from \(0.25\) to \(0.50\) increases mean hull area by a factor of \(4.00\times\) (\(1.063 \to 4.251\)), and tripling it to \(0.75\) increases area by \(9.00\times\) (\(1.063 \to 9.566\)). Because coordinates of an isotropic 2D Gaussian cloud scale linearly with \(\sigma\), the enclosed convex hull area scales as \(\text{Area} \propto \sigma^2\).
2. **Sub-quadratic growth under cluster overlap (\(\sigma \ge 1.5\)):** As dispersion grows further, neighbouring clouds begin to overlap and cluster separation degrades (mean silhouette falls from \(0.944\) at \(\sigma = 0.25\) to \(0.374\) at \(\sigma = 4.0\)). At \(\sigma = 4.0\), pure quadratic scaling would predict a mean area of \(\approx 272.1\), whereas the observed area is only \(157.71 \pm 13.42\). Because K-means partitions the plane into disjoint Voronoi cells, its linear decision boundaries clip the overlapping tails of adjacent clusters, restricting hull growth and increasing seed-to-seed variance.
3. **Visual confirmation:** The saved figures in `demo_output/cluster_experiment/` (`area_vs_dispersion.png` and `convex_hull_snapshots.png`) illustrate both the \(\sigma^2\) regime at low dispersion and the straight-edged clipping of the convex hulls at \(\sigma = 3.5\), alongside the full table in `cluster_area_summary.csv`.
![Mean Cluster Area vs Dispersion](demo_output/cluster_experiment/area_vs_dispersion.png)

![K-means Clusters and Convex Hulls](demo_output/cluster_experiment/convex_hull_snapshots.png)