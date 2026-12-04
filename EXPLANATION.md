# Task 2 – Correction of `cluster_plot.py`

## 1.Original purpose of the script

The original `demo/cluster_plot.py` script was designed to demonstrate dimensionality reduction and clustering using the `cluster_maker` package.

It reads a dataset containing four numerical features (`X1`, `X2`, `X3` and `X4`) from a CSV file and performs the following operations:

1. Loads the dataset using pandas.
2. Standardises the four numerical features using `standardise_features()` from `cluster_maker.preprocessing`.
3. Applies Principal Component Analysis (PCA) to reduce the dimensionality of the data.
4. Applies K-means clustering with three clusters using the `kmeans()` function from `cluster_maker.algorithms`.
5. Displays the observations in a two-dimensional scatter plot, using colours to represent cluster membership and red crosses to represent the centroids.

The script originally ran without crashing, but several mistakes meant that the results were not displayed as intended.

## 2. Problems identified and corrections made

### Correction 1 – PCA applied to unstandardised data 

**Original code:**

```python
pca = PCA(n_components=4)
Z = pca.fit_transform(X)
```

**Corrected code:**

```python
pca = PCA(n_components=4)
Z = pca.fit_transform(X_std)
```

**Explanation:**

The original script applied PCA to `X`, which contained the original unstandardised features.

Since the features can have different scales and variances, features with larger numerical values could have a greater influence on PCA. I corrected this by using `X_std`, which contains the standardised features. This ensures that PCA is performed on data with zero mean and unit variance.

### Correction 2 – Incorrect selection of principal components

**Original code:**

```python
indices = np.argsort(pca.explained_variance_ratio_)
Z_reduced = Z[:, indices[:2]]
```

**Corrected code:**

```python
indices = np.argsort(pca.explained_variance_ratio_)[::-1]
Z_reduced = Z[:, indices[:2]]
```

**Explanation:**

The original code used `np.argsort()` to sort the explained variance indices from lowest to highest. It then selected the first two indices, meaning it retained the two principal components explaining the least variance. This was incorrect because the objective of PCA is to retain the components that explain the greatest amount of variation in the data. I corrected this by adding `[::-1]` to reverse the order of the sorted indices. The two components with the highest explained variance are therefore selected.

I retained `PCA(n_components=4)` so that all four principal components are initially calculated before selecting the two most important ones.

### Correction 3 – K-means applied to the wrong dataset 

**Original code:**

```python
labels, centroids = kmeans(X_std, k=3, random_state=42)
```

**Corrected code:**

```python
labels, centroids = kmeans(Z_reduced, k=3, random_state=42)
```

**Explanation:**

The original script applied K-means to `X_std`, which contained four standardised features.
However, the purpose of the demonstration is to perform clustering in the reduced two-dimensional PCA feature space. I corrected this by passing `Z_reduced` to K-means instead. This means that clustering is performed using the same two principal components that are displayed in the scatter plot.
The centroids are consequently calculated in the same two-dimensional PCA space as the observations.
The parameter `k=3` specifies three clusters, while `random_state=42` ensures reproducibility.

### Correction 4 – Incorrect colouring of observations 

**Original code:**

```python
plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1],
            c=range(len(labels)), cmap='viridis', s=15)
```

**Corrected code:**

```python
plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1],
            c=labels, cmap='viridis', s=15)
```

**Explanation:**

The original code used `range(len(labels))` to assign colours. This gave each observation a different colour value based on its position in the dataset, rather than its cluster membership.
I corrected this by using `c=labels`.
The labels returned by K-means identify which cluster each observation belongs to. Using them as the colour values means that observations belonging to the same cluster are displayed using the same colour.
This makes the three clusters easier to distinguish visually.

### Centroid plotting

The original script plotted the centroids returned by K-means using:

```python
plt.scatter(centroids[:, 0], centroids[:, 1],
            c='red', marker='x', s=100, label='Centroids')
```

The plotting statement itself was retained. However, because K-means now operates on `Z_reduced`, the returned centroids are also expressed in the two-dimensional PCA coordinate system.
This makes the centroid positions consistent with the coordinates of the observations in the scatter plot.

## 3. Summary of the corrected script

The corrected `cluster_plot.py` now performs the intended dimensionality reduction and clustering process.

It first loads the four numerical features from the CSV dataset and standardises them using `standardise_features()`.

PCA is then applied to the standardised data using four components. The explained variance ratio is used to identify and select the two principal components that explain the greatest amount of variation.
The resulting two-dimensional dataset, `Z_reduced`, is passed to the manual K-means implementation from `cluster_maker.algorithms`, with three clusters requested.
Finally, Matplotlib displays the observations in a scatter plot using PC1 and PC2 as the axes. The observations are coloured according to their cluster labels, and the three cluster centroids are displayed as red crosses.

The corrected script therefore ensures that:

- PCA uses standardised data.
- The two principal components with the highest explained variance are selected.
- K-means operates on the reduced two-dimensional dataset.
- Observations are coloured according to their actual cluster membership.
- Centroids are displayed in the same coordinate system as the observations.

## 4. Comparison of the original and corrected graphical output
In the original graph:
The original script produced an incorrect graphical representation of the clustering results.
In the original graph, the observations were coloured using range(len(labels)) rather than their actual cluster labels. Consequently, the colours represented the position of each observation in the dataset instead of its cluster membership. Additionally, the PCA component selection retained the components explaining the least variance, resulting in a less informative two-dimensional representation.

In the corrected graph:
The two principal components with the highest explained variance are displayed as the the 2 axes of the graph.
Observations belonging to the same cluster share the same colour.
The three K-means centroids are displayed as red crosses.
The observations and centroids are represented in the same two-dimensional PCA space.


## 4. Execution

################################################################################
## Task 4 – Investigating how data dispersion affects the cluster area identified using K-means.
### Method

The purpose of this experiment is to investigate how the dispersion of simulated two-dimensional data affects the area occupied by clusters identified using K-means.

First, `define_dataframe_structure()` and `simulate_data()` from `dataframe_builder.py` are used to generate 300 observations around three fixed centres. Six different Gaussian standard deviation values are tested, ranging from 0.2 to 1.2. A higher standard deviation produces more dispersed data.

For each dispersion value, ten datasets are generated using different random seeds. The manual K-means algorithm from `cluster_maker` is then applied with `k=3` to identify three clusters.

Next, the observations belonging to each cluster are extracted using their assigned labels. `ConvexHull` from `scipy.spatial` is used to calculate the area occupied by each cluster. In two dimensions, the `volume` attribute of `ConvexHull` represents the area enclosed by the convex hull. The areas of the three clusters are added together to calculate the total cluster area for each experiment.

Finally, the mean total area and standard deviation are calculated across the ten repetitions for each dispersion value. These results are presented in a graph, with error bars showing the variation between repetitions.

### Results and discussion

The experiment shows that the total convex-hull area generally increases as data dispersion increases.

For example, the mean total cluster area increases from approximately 6.10 at a standard deviation of 0.2 to 82.24 at a standard deviation of 1.2.

This happens because increasing the Gaussian standard deviation spreads the observations further away from their original centres. As a result, the convex hulls generally cover larger areas.

The relationship is not perfectly linear because the convex hull area depends on the outermost observations in each cluster, and every simulation produces slightly different data. At higher dispersion levels, clusters may also overlap more, which can influence the assignments made by K-means.

Overall, the experiment demonstrates that increasing the dispersion of simulated data generally increases the area occupied by the clusters identified by K-means. The repeated simulations and error bars help show the variability in the results.

The graph is saved as `demo_output/cluster_experiment.png`.

################################################################################

# Task 5: regular_pattern_clustering module
In this task we will cover how to cluster two-dimensional data arranged in regular
patterns, such as the supplied datasets data/difficult_data01.csv data/difficult_data02.csv.

K-means is useful when clusters are reasonably compact and separated. However it has an important limitation: you must specify the number of clusters in advance.
We want a method that can discover how many groups are present from the arrangement of the observations, without being given k.
The central idea is that points that are sufficiently close to one another are connected and groups of connected points become clusters.


## Overview of the approach
The algorithm follows these steps:
1. Validate the input data and parameters: Check that the input is a two-dimensional NumPy array with exactly two columns, at least three observations and only finite values. Also check that the parameters are valid.
2. Calculate pairwise Euclidean distances: Calculate the distance between every pair of observations and store the results in a distance matrix.
3. Find each observation's nearest-neighbour distance: For each observation, np.min(distances, axis=1) finds its nearest other observation. The median of these nearest-neighbour distances provides a typical local spacing between observations. We multiply this median by neighbor_scale to obtain the radius used to decide whether two observations should be connected.
4. Connect nearby observations: Connect every pair of observations whose distance is no greater than the calculated radius.
5. Find connected components: Use a Union-Find data structure to identify groups of observations that are connected, directly or through a chain of other observations.
6. Keep sufficiently large components: Treat components that meet the minimum-size threshold as candidate cluster cores. Smaller components are treated as fragments.
7. Assign observations in smaller components: Assign each observation in a small component to the nearest core-cluster centroid.
8. Recalculate the final centroids: Calculate the mean coordinates of all observations assigned to each cluster.
9. Return the results: Return the cluster labels and centroids.
The algorithm does not ask the user to provide the number of clusters.

## test_robustness.py:
To evaluate the robustness of regular_pattern_clustering, I created a separate script called test_robustness.py.
The script tests the algorithm using the two supplied datasets and additional simulated datasets. These simulated datasets contain different numbers of clusters, regular and staggered arrangements, and different levels of dispersion.
I also tested the sensitivity of the algorithm to the neighbor_scale parameter, the distance between cluster centres, and changes in coordinate scale.
The results showed that the algorithm correctly identified the expected number of clusters in 16 out of 17 tests. Both supplied datasets were clustered correctly, identifying 6 and 12 clusters respectively. All generated-pattern tests also identified the expected number of clusters.

The coordinate-scale tests were successful, showing that multiplying all coordinates by 0.01 or 100 did not change the number of identified clusters.

One test using neighbor_scale=3 identified 7 clusters instead of the expected 6. This demonstrates that a smaller neighbourhood radius can split an original cluster into separate connected components.

Overall, the tests provide evidence that the algorithm can identify a range of regular two-dimensional patterns beyond the two supplied examples. However, its performance depends on the neighbourhood radius and the characteristics of the data. These tests do not guarantee success for every possible pattern.

# Summary
Results when I run python demo/test_robustness.py demonstrate that the algorithm:
1. Correctly clusters both supplied datasets.
2. Handles different numbers of groups.
3. Handles regular and staggered arrangements.
4. Handles different levels of dispersion in the tested range.
5. Handles different distances between groups in the tested range.
6. Is invariant to uniform changes in coordinate scale.
7. Can be sensitive to the choice of neighbor_scale.





 