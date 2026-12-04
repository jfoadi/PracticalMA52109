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