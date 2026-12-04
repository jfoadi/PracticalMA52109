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

# Explanation for Task 04

## Experimental design

A computational experiment was conducted to investigate the relationship between the dispersion of simulated two-dimensional data and the area occupied by clusters identified using K-means.

Three generating cluster centres, 300 observations and three fitted clusters were used throughout the experiment. Dispersion was varied from 0.5 to 4.0 in increments of 0.5. All other simulation parameters were kept constant to isolate the effect of dispersion.

For each dispersion value, 30 simulations were performed to account for random variation. K-means was executed using five different centroid initialisations for each simulated dataset, retaining the solution with the lowest inertia. This reduced the influence of poor centroid initialisation on the results.

The area occupied by each fitted cluster was calculated using `ConvexHull` from `scipy.spatial`. Since the observations were two-dimensional, the `volume` attribute of the convex hull was used to obtain its enclosed area. The mean area across the three fitted clusters was calculated for each simulation.

## Discussion of findings

The results demonstrate a clear positive relationship between dispersion and the mean area occupied by fitted clusters. As dispersion increased from 0.5 to 4.0, the mean convex hull area increased from 4.36 to 196.52 square units.

At lower dispersion values, the relationship was approximately quadratic. For example, doubling dispersion from 0.5 to 1.0 increased the mean cluster area from 4.36 to 17.46 square units, approximately four times its original value. This is consistent with the geometric property that scaling distances by a factor increases two-dimensional area by the square of that factor.

At higher dispersion values, the relationship departed from this approximately quadratic behaviour. A possible explanation is that the original generating groups increasingly overlap, causing K-means to redistribute observations between fitted clusters.

The standard deviation of the mean cluster areas also increased with dispersion, from 0.35 to 13.95 square units, indicating greater absolute variability between simulation repetitions. The error bars in the first figure represent one standard deviation above and below the mean, rather than confidence intervals.

The second figure provides a visual comparison between dispersion values of 0.5 and 4.0. At low dispersion, the clusters are compact and well separated, whereas at high dispersion, the fitted clusters occupy substantially larger regions.

One limitation of using convex hull area is its sensitivity to extreme observations, since the outermost points determine the boundary of each cluster.

Overall, the experiment demonstrates that increasing dispersion increases the area occupied by clusters identified using K-means under the investigated simulation settings.