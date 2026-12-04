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
