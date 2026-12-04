###
## Task 2 Explanation
###

### 1) Lines of code changed and what was wrong 

# a) line 46: "Z = pca.fit_transform(X)"
## What was wrong: The script calculated the standardised data "X_std" but then ran PCA on the raw, unscaled data "X". This means features with larger scales would unfairly dominate the principal components. 
## Fix made: Changed "Z = pca.fit_transform(X)" to "Z = pca.fit_transform(X_std)" to ensure that PCA is applied to the standardised features. 

# b) line 50: "Z_reduced = Z[:, indices[:2]]"
## What was wrong : "np.argsort" sorts the explained variance ratios from smallest to largest. Taking "[:2]" selected the two least important components, losing the most important structural information. 
## Fix made: Changed "Z_reduced = Z[:, indices[:2]]" to "Z_reduced = Z[:, indices[-2:]]" to select the two most important components (the highest variance). 

# c) Line 57: "plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=range(len(labels)), cmap='viridis', s=15)"
## What was wrong: The points were coloured using "range(len(labels))", which creates a smooth gradient of colours. This does not represent the actual cluster assignments produced by K-means. 
## Fix made: Changed to "c=range(len(labels)) to "c=labels" so each point is coloured according to its true cluster label. 


### 2) Summary of what the corrected demo script now does 
# The corrected script now correctly: 
# a) Loads the four numerical features from "demo_data.csv".
# b) standardises the features so they all have a mean of 0 and a variance of 1.
# c) Applies PCA to standardised data and extracts the two most important principal components - PC1 and PC2.
# d) Runs K-means clustering on the standardised data to find three clusters.
# e) Plots the data in the 2D PCA space, colouring each point by its cluster assignment and displaying the centroid of each cluster as a red "X".



###
## Task 4 Explanation
###

## Objective
# The experiment aimed to investigate how the dispersion (spread) of simulated two-dimensional data affects the area occupied by clusters identified using K-means. 

## Methodology
# 1) I generated 300 data points around 3 fixed cluster centres using "simulate_data" from the "dataframe_builder" module.
# 2) I ran the experiment twice: once with a low dispersion "cluster_std=0.5" and once with a high dispersion "cluster_std=2.0".
# 3) i applied the "kmeans" algorithm from "cluster_maker.algorithms" to assign points to clusters.
# 4) For each cluster, I used "ConvexHull" from "scipy.spatial" to calculate the area of the smallest convex polygon enclosing the points. We then summed these areas to get the total cluster area.

## Findings
# The results shown in the generated plot demonstrate a clear positive correlation between data dispersion and cluster area:
# a) Low Dispersion (std=0.5): The clusters are tight and dense. The convex hulls closely wrap around the centroids, resulting in a small total area. 
# b) High Dispersion (std=2.0): The data points are spread far apart. The convex hulls expand significantly to enclose the outliers, resulting in a much larger total area.

## Conclusion
# The dispersion of the underlying data directly determines the spatial footprint of the identified clusters. 
# K-means will always find clusters, but if the data is highly dispersed, the resulting clusters will occupy a larger area and may begin to overlap, making the separation less distinct. 
# This highlights the importance of preprocessing (like standardisation) and choosing the right "k" value when clustering real-world data.