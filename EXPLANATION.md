# EXPLANATION

## Task 2: corrections to `demo/cluster_plot.py`

Command used to run the script:

```
python demo/cluster_plot.py data/demo_data.csv
```

### 1. Lines that needed changing

The original lines were kept in the script as comments (`#`), with the corrected line directly below and a short comment giving the reason.

| Line (corrected file) | Original code | Corrected code |
|---|---|---|
| 49 | `Z = pca.fit_transform(X)` | `Z = pca.fit_transform(X_std)` |
| 56 | `indices = np.argsort(pca.explained_variance_ratio_)` | `indices = np.argsort(pca.explained_variance_ratio_)[::-1]` |
| 63 | `labels, centroids = kmeans(X_std, k=3, random_state=42)` | `labels, centroids = kmeans(Z_reduced, k=3, random_state=42)` |
| 70 | `plt.scatter(..., c=range(len(labels)), ...)` | `plt.scatter(..., c=labels, ...)` |
| 77 | (missing) | `plt.legend()` added |

### 2. What was wrong and how it was fixed

The script ran without errors, but it did not do what its header describes.

1. **PCA on the wrong data (line 49).** The header says PCA is applied to the standardised data. The script used the raw array `X`. It now uses `X_std`, so all four features have the same scale.
2. **Wrong components kept (line 56).** `np.argsort` sorts from smallest to largest, so `indices[:2]` picked the two components explaining the *least* variance. For this dataset those two explain only about 0.4% of the variance together (0.25% and 0.11%), so the plot showed noise. Reversing the order with `[::-1]` selects the two components that explain the most variance (51% and 48%).
3. **K-means on the wrong data (line 63).** The header says K-means is applied to the reduced dataset. The script clustered the four standardised features, so the centroids had four coordinates and were drawn at the wrong places on the PC1/PC2 axes. K-means now runs on `Z_reduced`, so the centroids live in the same 2D space as the plotted points.
4. **Colours (line 70).** `c=range(len(labels))` coloured every point by its row number, giving a colour gradient with no link to the clusters. It now uses `c=labels`, so each point has the colour of its cluster.
5. **Legend (line 77).** The centroids were given `label='Centroids'`, but `plt.legend()` was never called, so the label never appeared. It was added.

After the corrections the script was run again. The plot shows three well separated groups of 100 points, each with its centroid at its centre.

### 3. What the corrected demo does

1. Reads the four numerical features `X1`, `X2`, `X3`, `X4` from `data/demo_data.csv` (or from another csv file given on the command line).
2. Standardises the four features (mean 0, standard deviation 1).
3. Performs PCA on the standardised data, and keeps the two principal components that explain the most variance (dimensionality reduction from four features to two).
4. Applies K-means with three clusters to the reduced data.
5. Shows a scatter plot in the PC1/PC2 plane, with the points coloured by cluster, the centroids marked with red crosses, and a legend.
