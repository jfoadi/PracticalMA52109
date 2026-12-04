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

## Task 4: how the dispersion of the data affects the area of K-means clusters

Script: `demo/cluster_experiment.py` (run with `python demo/cluster_experiment.py`, about 10 seconds). The two figures are saved in `demo_output/`.

### The experiment

- **Data:** three clusters with fixed centres 10 units apart, 300 points in total, simulated with `define_dataframe_structure` and `simulate_data` from `dataframe_builder.py`. The *dispersion* is the standard deviation of the noise around each centre (`cluster_std`), taken from 0.5 to 4.0 in steps of 0.5.
- **Clustering:** the K-means of `cluster_maker` (`kmeans`) with k = 3. It starts from random centroids and can get stuck, so it is run 5 times and the solution with the smallest inertia is kept.
- **Area:** the area of the convex hull (`ConvexHull` from `scipy.spatial`, attribute `volume`, which is the area in 2D) of the points of each cluster found by K-means. For each dataset the three areas are averaged.
- **Repeats:** 20 new random datasets for every dispersion, so that the result does not depend on one lucky sample.

### Results

| Dispersion | Mean area | Std over datasets | Area / dispersion^2 |
|---|---|---|---|
| 0.5 | 4.3 | 0.3 | 17.1 |
| 1.0 | 17.2 | 1.1 | 17.2 |
| 2.0 | 63.9 | 4.7 | 16.0 |
| 3.0 | 120.7 | 9.4 | 13.4 |
| 4.0 | 182.8 | 11.4 | 11.4 |

`cluster_experiment_area.png` plots the mean area against the dispersion, and `cluster_experiment_examples.png` shows one dataset for dispersions 0.5, 2.0 and 4.0 with the clusters and their hulls.

### Discussion

- **The area increases with the dispersion.** The increase is large: it goes from about 4 to about 180, a factor of more than 40 for a dispersion that is only 8 times larger.
- **For small dispersions the area is proportional to the dispersion squared.** Up to a dispersion of about 1.5 the ratio area / dispersion^2 is constant (about 17). This is what one expects: multiplying all distances by a factor multiplies areas by the square of that factor.
- **For larger dispersions the area grows more slowly than that.** From a dispersion of 2 the ratio falls (to 11.4 at 4.0). The figure with the examples shows why: the clusters become wide enough to touch each other, and K-means gives every point to its nearest centroid, so a cluster cannot expand into its neighbours.
- **The spread between datasets grows with the dispersion** (standard deviation from 0.3 to 11.4), but it stays small compared with the change in the mean, so the trend is clear.

### Limitations

The conclusions are for this set-up: three clusters of equal size and equal dispersion, with centres 10 units apart. The range where the area is proportional to the dispersion squared depends on the distance between centres: in a quick check it ended at a smaller dispersion for centres 6 units apart and lasted longer for centres 20 units apart.
