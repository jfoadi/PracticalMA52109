# Explanation of Task 2

## Lines changed in `demo/cluster_plot.py`

Line numbers refer to the original script.

| Line | Original | Change |
|---|---|---|
| 45 | `pca = PCA(n_components=4)` | `pca = PCA(n_components=2)` |
| 46 | `Z = pca.fit_transform(X)` | `Z_reduced = pca.fit_transform(X_std)` |
| 48-50 | `indices = np.argsort(...)`, `Z_reduced = Z[:, indices[:2]]` | removed |
| 53 | `kmeans(X_std, k=3, random_state=42)` | `kmeans(Z_reduced, k=3, random_state=42)` |
| 57 | `c=range(len(labels))` | `c=labels` |
| 63 | `plt.show()` | `plt.legend()`, then save to `demo_output/cluster_plot/cluster_plot.png` and close |
| 17, 21-23 | header and imports | header describes the saved plot; `numpy` import (no longer used) replaced by `os` and the non-interactive `Agg` backend |

## What was wrong and how it was fixed

1. **PCA on unscaled data.** The standardised array `X_std` was computed but PCA was fitted on the raw `X`. **Fix:** fit PCA on `X_std`.
2. **Wrong principal components plotted.** `np.argsort` sorts in ascending order, so `indices[:2]` selected the two components with the *lowest* explained variance (0.2% and 0.1%), which are noise. **Fix:** ask PCA for two components; scikit-learn already orders them by decreasing variance.
3. **Clustering in the wrong space.** K-means ran on the four-dimensional `X_std`, so its centroids were four-dimensional and were drawn on PC axes where they have no meaning. **Fix:** run K-means on `Z_reduced`.
4. **Points coloured by row index.** `c=range(len(labels))` produced a colour gradient across the rows instead of one colour per cluster. **Fix:** `c=labels`.
5. **Plot not saved and legend missing.** The figure was only shown on screen and the `Centroids` label was never displayed. **Fix:** draw the legend, save the figure to `demo_output/cluster_plot/` and close it.

## What the corrected demo does

- Reads X1 to X4 from the CSV given on the command line (default `data/demo_data.csv`) and standardises them.
- Projects the data onto the first two principal components, which together explain 99.6% of the variance (51.2% and 48.5%).
- Clusters the projected data with the package's K-means (k = 3), giving three clusters of 100 points each.
- Prints each step with the explained variance, the cluster sizes and a conclusion.
- Saves a PC1/PC2 scatter plot coloured by cluster, with the centroids marked, to `demo_output/cluster_plot/cluster_plot.png`.

# Explanation of Task 4: effect of dispersion on K-means cluster area

## Aim

To measure how the spread of simulated two-dimensional clusters changes the area of the clusters found by K-means, where the area of a cluster is the area of the convex hull of its points.

## Design

- **Data**: three cluster centres on an equilateral triangle with side 10, built with `define_dataframe_structure`; 300 points per dataset generated with `simulate_data`.
- **Factor**: the cluster standard deviation, 20 values from 0.25 to 5.0, with 10 independent datasets per value.
- **Clustering**: the package's `kmeans` with k = 3. Because it uses a single random start, the best of 5 restarts (lowest inertia from `compute_inertia`) is kept.
- **Response**: the mean convex-hull area per cluster, computed with `scipy.spatial.ConvexHull` (in two dimensions its `volume` attribute is the area).
- **Controls**: the hull area of the true generating clusters, and the agreement between the K-means labels and the true labels.

## Results

- The mean cluster area grows 228-fold, from 1.08 at a standard deviation of 0.25 to 246.42 at 5.0 (`02_area_vs_dispersion.png`).
- While the clusters are separated (standard deviation up to 2.5, agreement at least 95%), area grows as a power of the standard deviation with exponent 1.94 on a log-log scale (`03_loglog_slope.png`). Area/std² stays between 14 and 18, and the K-means areas match the true-cluster areas.
- From a standard deviation of 2.75 the agreement falls below 95%, reaching 0.728 at 5.0 (`04_agreement.png`). In this range the exponent drops to 1.39, and at 5.0 the K-means areas are 41.2% below the true-cluster areas (246 against 419).

## Discussion

For separated clusters, scaling the spread by a factor s scales every point's offset from its centre by s, so the hull area scales by s²: the measured exponent of 1.94 confirms this. Once the clusters overlap, K-means no longer recovers them. It assigns each point to the nearest centroid, which divides the plane into three non-overlapping regions, so each cluster's hull is limited by the boundaries with its neighbours. The true clusters keep growing into each other, while the K-means clusters cannot. The area therefore grows more slowly than s², and the gap from the true areas measures how much of the structure K-means misses. Convex-hull area also depends on the most extreme points, so it would grow with the number of points and is sensitive to outliers. The experiment uses one geometry, one sample size and the correct k; other settings would change the numbers but not the two regimes.

## How to run

```
python demo/cluster_experiment.py
```

The four figures and a CSV summary (`results.csv`) are saved in `demo_output/cluster_experiment/`.

# Explanation of Task 5: clustering regular patterns of points

## The problem

`difficult_data01.csv` holds 600 points in 6 compact blobs, and `difficult_data02.csv` holds 1200 points in 12 blobs. In both files the blob centres sit on a regular triangular lattice, and every blob has about 100 points. The package's `kmeans` has two weaknesses on such data. It must be told k, and it starts from k random points. With many blobs, two starting points often land in the same blob, so K-means splits that blob and merges two others. Even when told the correct k, it recovers the clusters in only 4 of 20 random starts on the first file and 2 of 20 on the second.

## What was added to `cluster_maker/algorithms.py`

Only NumPy and existing package functions are used. Both new methods return `(labels, centroids)` like `kmeans`, so the evaluation and plotting functions accept their output unchanged.

- `init_centroids_plusplus`: k-means++ seeding. Each new starting centroid is drawn with probability proportional to its squared distance from the nearest centroid already chosen, so the starts spread over the lattice.
- `robust_kmeans`: the package's `assign_clusters` and `update_centroids` steps, run from 10 k-means++ starts, keeping the lowest-inertia solution.
- `select_k_silhouette` and `auto_kmeans`: run `robust_kmeans` for k = 2 to 30 and keep the k with the highest silhouette score. The score is computed in NumPy, on a subsample for large data.
- `affinity_propagation`: every point is a candidate exemplar (centre). Points exchange "responsibility" and "availability" messages until the set of exemplars stops changing. The number of clusters is not given; the `preference` parameter (median similarity by default) controls how many clusters are found.

Both methods number clusters by position, so repeated runs give identical labels. They also validate their input: non-array or non-finite data, a boolean or out-of-range k, and invalid `damping` raise errors that name the bad value. They are exported from `cluster_maker`, available through `run_clustering(algorithm="auto_kmeans" | "affinity_propagation")`, and covered by `tests/test_lattice_clustering.py`. The package also gained `adjusted_rand_index` in `evaluation.py`, to measure agreement between two clusterings, and two plotting helpers in `plotting_clustered.py`. The plots switch to 20 colours when there are more than 10 clusters.

## Results (`python demo/cluster_difficult.py`)

| Dataset | auto_kmeans k | affinity_propagation k | agreement (ARI) | plain `kmeans` correct |
|---|---|---|---|---|
| difficult_data01 | 6 (silhouette 0.767) | 6 | 1.000 | 4 / 20 starts |
| difficult_data02 | 12 (silhouette 0.796) | 12 | 1.000 | 2 / 20 starts |

The two methods choose k in unrelated ways (a silhouette scan and message passing), yet they produce identical partitions. `auto_kmeans` also gives the same result for 5 further seeds. During development, both methods were also tested on synthetic square and hexagonal lattices of 9 to 25 blobs. Every lattice was recovered with ARI of at least 0.96. In the hardest case, 25 hexagonal blobs that almost touch, `affinity_propagation` found 25 clusters and `auto_kmeans` found 26. The methods rely on compact, similar-sized groups. Elongated or ring-shaped clusters would need a different approach.

## The hidden structure: a stretched square grid

Every blob in a file has the same elliptical shape. The blobs of `difficult_data01` are stretched 1.54 times along about 79 degrees, and those of `difficult_data02` 1.72 times along about 43 degrees. Undoing that one linear stretch turns both files into square grids of round blobs (2 x 3 and 3 x 4). The second-nearest centres are then 1.41 times as far as the nearest, the diagonal of a square. Here the stretch is mild and the blobs are far apart, so all methods succeed. With closer blobs and a stronger stretch, clustering the raw coordinates splits or merges blobs along the stretched direction. `standardise_features` cannot help, because it rescales x and y separately and so cannot undo a stretch along a diagonal.

`destretch_clustering` therefore works in a loop. It starts from `affinity_propagation`, whose clusters may be over-split but lie inside single blobs. From those clusters it estimates the shared blob shape (the pooled within-cluster covariance) and maps the data so that the blobs become round. It then re-clusters, and repeats until the estimated stretch settles. The final clustering is done on the corrected data, and centroids are reported in the original coordinates. It is available through `run_clustering(algorithm="destretch")`. To see where each method breaks, `distort_clusters` makes `difficult_data02` harder, taking the 12 blobs found by `auto_kmeans` as the known truth. Stretching alone widens the gaps between blobs as much as the blobs themselves, so it hurts only moderately. Variants B and C therefore also move the blobs closer together, keeping the spread inside each blob, before an extra stretch along the estimated 43 degrees. ARI against the true blobs (k found in brackets; the estimated stretch includes the 1.72x already in the file):

| Variant | Spacing | Extra stretch (estimated) | auto_kmeans | affinity_propagation | destretch_clustering |
|---|---|---|---|---|---|
| A | 1.0 | 8 (13.77) | 0.82 (k = 12) | 0.79 (k = 13) | 1.00 (k = 12) |
| B | 0.6 | 5 (8.71) | 0.14 (k = 2) | 0.55 (k = 20) | 0.99 (k = 12) |
| C | 0.5 | 5 (6.16) | 0.13 (k = 2) | 0.45 (k = 21) | 0.73 (k = 20) |

Variant B is where the methods separate: `auto_kmeans` and `affinity_propagation` fail, while `destretch_clustering` still recovers the blobs. In C the blobs overlap so much that even the de-stretched data cannot be separated cleanly. The demo saves variant B with its true labels as `difficult_data02_stretched.csv`.

The method assumes that all clusters share one shape. Clusters with different shapes or orientations would need a model with one covariance per cluster, such as a Gaussian mixture.

## How to run

```
python demo/cluster_difficult.py
```

Three figures per dataset (`_01_stretch`, `_02_silhouette_by_k`, `_03_methods`) and two for the stretched variants (`stretched_variant_04_methods.png`, `stretched_variant_05_ari_by_method.png`) are saved in `demo_output/cluster_difficult/`, together with `difficult_data02_stretched.csv`. Start with `difficult_data02_01_stretch.png`, which shows the raw data next to the de-stretched square grid. The full run takes a few minutes.
