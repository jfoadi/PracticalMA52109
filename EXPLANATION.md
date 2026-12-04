# Explanation for Task 02

## Original behaviour of the script

The original `cluster_plot.py` script ran without producing any runtime errors. However, it contained four logical errors that prevented it from performing the intended clustering analysis. The original plot showed overlapping observations with colours that did not represent cluster membership, and the centroids were not positioned correctly within the displayed data.

## Identification and correction of errors

The line numbers below refer to the original version of `cluster_plot.py` before any modifications were made.

### Line 46: PCA performed on unstandardised data

Original code:

```python
Z = pca.fit_transform(X)
```

Corrected code:

```python
Z = pca.fit_transform(X_std)
```

Although the features were standardised in the preceding section, the original code performed PCA on the unstandardised data. This could cause features with larger numerical scales to have a greater influence on the principal components. The corrected code uses the standardised data, ensuring that the features are placed on a comparable scale before PCA is performed.

### Line 49: Incorrect selection of principal components

Original code:

```python
indices = np.argsort(pca.explained_variance_ratio_)
```

Corrected code:

```python
indices = np.argsort(pca.explained_variance_ratio_)[::-1]
```

The original code sorted the explained variance ratios in ascending order, resulting in the selection of the two principal components that explained the least variance. Reversing the sorted indices arranges the components in descending order of explained variance. Therefore, the two principal components that explain the greatest proportion of variance are retained.

### Line 53: K-means applied to the incorrect dataset

Original code:

```python
labels, centroids = kmeans(X_std, k=3, random_state=42)
```

Corrected code:

```python
labels, centroids = kmeans(Z_reduced, k=3, random_state=42)
```

The original code applied K-means clustering to the four-dimensional standardised dataset rather than the two-dimensional PCA-reduced dataset. Consequently, the computed centroids did not belong to the same feature space as the plotted observations. The corrected code performs clustering on the reduced dataset, ensuring that both observations and centroids are represented in the same two-dimensional feature space.

### Line 57: Incorrect colouring of observations

Original code:

```python
plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=range(len(labels)), cmap='viridis', s=15)
```

Corrected code:

```python
plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=labels, cmap='viridis', s=15)
```

The original code assigned colours according to the indices of observations rather than their cluster membership. Replacing `range(len(labels))` with `labels` ensures that observations belonging to the same cluster are displayed using the same colour.

## Summary of the corrected script

The corrected script reads the four numerical features from the CSV dataset and standardises them to have zero mean and unit variance. It then performs Principal Component Analysis (PCA) and retains the two principal components that explain the greatest proportion of variance.

K-means clustering is applied to the two-dimensional reduced dataset using three clusters and a fixed random state for reproducibility. Finally, the observations are displayed in the reduced feature space, with colours representing cluster membership and red crosses representing the cluster centroids.

## Verification of the corrected script

The corrected script was executed using:

```bash
python demo/cluster_plot.py data/demo_data.csv
```

The resulting plot displayed three clearly separated clusters, each represented by a distinct colour, with the corresponding centroids positioned within their respective clusters.

The existing unit tests were also executed using:

```bash
python -m pytest tests/ -v
```

All four unit tests passed, confirming that the previously tested package functionality remained unaffected by the changes to the demonstration script.