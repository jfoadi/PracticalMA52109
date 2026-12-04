# Task 2

## Changes made to demo/cluster_plot.py

| Line | Original Code | New Code | Reason |
|------|---------------|----------|--------|
| 46 | Z = pca.fit_transform(X) | Z = pca.fit_transform(X_std) | The function pca.fit_transform was not using the standardized data. |
| 49 | indices = np.argsort(pca.explained_variance_ratio_) | indices = np.argsort(pca.explained_variance_ratio_)[::-1] | The function argsort by default sorts from smallest to largest, so the original line is actually taking the 2 least important components. |   
| 53 | labels, centroids = kmeans(X_std, k=3, random_state=42) | labels, centroids = kmeans(Z_reduced, k=3, random_state=42) | The original line was still using the 4D data instead of the 2D data. |
| 57 | plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=range(len(labels)), cmap='viridis', s=15) | plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=labels, cmap='viridis', s=15) | Points were being coloured by their row number instead of the actual cluster. |
| 63 |   | plt.legend() | The graph uses the arg "label = Centroids" but doesn't add a legend to utilize it, so a line was added for the legend. |

## What was wrong?
The original script ran without errors but the analysis was wrong. It conducted the PCA on raw data, kept the two weakest components and clustered the wrong data, along with labelling said points incorrectly.

## What the script does now
The script now correctly uses the standardized data and keeps the two principal components keeping the most variance, runs k-means with k=3 on the data and plots PC1 against PC2, coloured by cluster and with the centroids marked correctly. 
It is worth mentioning that lines 45-50 can be shortened to 2 lines:

pca = PCA(n_components=2) 
Z_reduced = pca.fit.transform(X_std)

This is because the PCA function by default orders components from most to least important, therefore the argument n_components=2 already takes the 2 principal components, making the argsort line redundant.


# Task 4
## Results 
| Spread | Mean area per cluster (3 s.f.) |
|--------|--------------------------------|
| 0.25 | 1.46 |
| 0.5 | 5 |
| 1.0 | 18.1 | 
| 1.5 | 38.1 |
| 2.0 | 63.7 |
| 3.0 | 118 |
| 4.0 | 177 |
| 5.0 | 249 |

## Findings
We can see from the results that mean area per cluster does grow with spread, and in fact doubling the spread roughly quadruples the mean area. This makes sense as area is a 2D quantity and spread is 1D, therefore areaa scales roughly with spread squared. 

When the spread is large, the clusters overlap, so K-means splits the space with straight boundaries. This causes the hulls to "press against" each other, meaning the area keeps growing but at a slower rate, as seen when the curve bends very slightly in the log-log plot. This is because each cluster is "cut-off" by its neighbours.

## Limitations
Covex hulls are sensitive to outliers, as one extreme point can stretch the polygon. The hull area is also affected by the number of points simulated. We can also see that at small dispersions the error bars are large. This is likely due to occasional failures in the k-means function, which leads to 2 blobs merging into one cluster and producing very large hull areas.