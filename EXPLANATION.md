# ANS 2.

## Identification and correction of errors

### 1. Lines of code with changes

** Lines have been given according to my code not the original.

**Line 50 (PCA fitting function input parameter)**

Before:
```python
Z = pca.fit_transform(X)
```

After:
```python
Z = pca.fit_transform(X_std)
```

Before, PCA was performed on the non-standardised data.
`X_std` was used so that PCA is performed on the standardised features.

**Line 60 (PC selection)**

Before:
```python
Z_reduced = Z[:, indices[:2]]
```

After:
```python
Z_reduced = Z[:, indices[-2:]]
```

Before, the explained variance ratios had the least valuable components chosen as argsort is ascending by default.
The last two indices have been used for the most valuable components instead.

**69 (K-means function input parameter)**

Before:
```python
labels, centroids = kmeans(X_std, k=3, random_state=42)
```

After:
```python
labels, centroids = kmeans(Z_reduced, k=3, random_state=42)
```

Before, clustering was performed on the standardised data not the reduced (2 feature) PC data - `Z_reduced` .

**Line 78 Scatter plot colours**

Before:
```python
plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=range(len(labels)), cmap='viridis', s=15)
```

After:
```python
plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=labels, cmap='viridis', s=15)
```

Before, index rather than cluster ID coloured the points, Changing `range(len(labels))` to `labels` ensures colouring according to cluster ID.

### 2. Explanation of the original mistakes and corrections

The original script contained four logical errors as the aforementioned section suggests.
Proper PCA and K-means clustering was not being performed.

To summarise:

* PCA was applied to the raw data instead of the standardised data. Features with large scales will have a disproportionate influence on results.

* The script selected the two most insignificant components explaining the least variance because `np.argsort()` sorts values in ascending order unless specified otherwise.

* K-means was performed on the standardised data. This is pointless as the goal is to cluster the data with only the PC. This was corrected by passing `Z_reduced` to the K-means algorithm.

* The scatter plot used observation indices instead of cluster labels to determine point colours. This was corrected by using `labels` as the colour argument.

** Details on fixes have been provided in the previous section. Please refer to them for any clarity. Thank you.

### 3. Summary of the corrected script.

* The corrected script reads the input CSV file, extracts X1, X2, X3 and X4 and standardises them.

* Then it performs PCA on the standardised data and selects the two principal components explaining the most variance.

* K-means clustering is subsequently performed on this reduced two component data with three clusters.

* The script generates a scatter plot showing the observations coloured according to their assigned cluster alongside the cluster centroids.

In my case, the plots have been coloured properly with proper centroid placement.



# ANS 4.

## Effect of Data Dispersion on Cluster Area
My demo investigate how increasing the dispersion of simulated two-dimensional data affects area occupied by clusters identified using K-means.

Three obvious cluster centres were used, with 300 data points generated around them.
The standard deviation was gradually increased from 0.3 to 2.5, while keeping the number of clusters and their centres constant.

K-means was used to identify three clusters.
The ConvexHull function from scipy.spatial was then used to calculate the area occupied by each cluster.
These areas were added together to obtain the total cluster area.

The results show how increasing dispersion affects the total area occupied by the clusters.
As dispersion increases, data points become more spread out, generally resulting in larger convex hull areas.

At higher dispersion levels, clusters may also overlap, making it harder for K-means to distinguish between them accurately.

Overall, the experiment demonstrates that increasing data dispersion generally increases the area occupied by clusters.
