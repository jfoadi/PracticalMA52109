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
