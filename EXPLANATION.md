# Task 2 - Corrections to cluster_plot.py

## Changes made

### Correction 1 - lines 46-47 

pca.fit_transform(X) was replaced with pca.fit_transform(X_std)

The original code was using unstandardised data to perform Principal Component Analysis (PCA). However, this creates an issue as features with large scales can have a bigger influence. We want the features to be on comparable scales, so we use standardisation for that. The variable for the standardised data has already been created in the line above, so we simply change the function variable to use that. 


### Correction 2 - lines 53-55

indices = np.argsort(pca.explained_variance_ratio_) and Z_reduced = Z[:, indices[:2]] was replaced by
Z_reduced = Z[:, :2]

As we are performing PCA, we are looking to use the principal components explaining the most variance becuase the aim of PCA is to reduce the number of features while retaining as much information about the variation in the dataset as possible. In the original code, the points were sorted in the ascending order and then the irst 2 principal components were takes. However, that means we are using the two components explaining the least variance which is not what we want. The corrected code takes the first two principal components directly, because PCA already orders them from the largest to the smallest explained variance.

### Correction 3 - lines 63-64

labels, centroids = kmeans(X_std, k=3, random_state=42) was replaced by 
labels, centroids = kmeans(Z_reduced, k=3, random_state=42)

In the original code, the X_std was used that contains the 4 standardised features, which makes it a 4-dimensional variable. So the original code performed the k-means clustering in 4 dimensions even though we plot only 2 dimensions. The centroids were calculated in 4 dimensions, but the plotting code used their first 2 coordinates as if they were PCA coordinates. This meant the centroids were plotted incorrectly. In the fixed code we are using Z_reduced that contains the two principal components retained after PCA. Which is exactly what we need.

### Correction 4 - lines 70-71

plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=range(len(labels)), cmap='viridis', s=15) 
was replaced by 
plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=labels, cmap='viridis', s=15)

Here, we changed the parameter c which is responsible for assigning the colours to each point. In the original code, an individual numerical value was assigned to each point based on its poisition in the dataset. This produces a continuous range of colours, unrelated to the clustering that we calculated. We replaced that by assigning colour to each observation of the 3 cluster labels that were calculated. Which means in the plot we get 3 clusters of points of different colours. 

## Summary of the corrected script

In this script, we aim to use Principal Component Analysis (PCA) to reduce the dimensions of our data and create a plot showing observations belonging to different clusters, with a centroid in the middle of each group. First, we standardise the four numerical features to put them on comparable scales. We then perform PCA to reduce the data from four dimensions to two, retaining the two principal components that explain the largest amount of variance. This allows us to reduce the number of features while keeping as much information as possible. Next, we perform K-means clustering on the reduced two-dimensional data, using k=3 to divide the observations into three clusters. The algorithm assigns a cluster label to each observation and calculates the centroid of each cluster. Finally, we plot the two-dimensional data, assigning colours to each observation based on its calculated cluster label. The result is a plot showing three separate groups of points, each with its own colour and a centroid marked by a red cross.




# Task 4 - Computational Experiment 

## Method 

We want to investigate how the dispersion of simulated two-dimensional data affects the area occupied by K-means clusters. We used define_dataframe_structure() to specify three fixed cluster centres and simulate_data() to generate 300 observations around them. We varied the standard deviation from 0.5 to 3.0, keeping the cluster centres and number of observations constant. For each dispersion level, we applied K-means clustering with three clusters. We then used ConvexHull to calculate the area occupied by the observations in each cluster and calculated the mean area across the three clusters.

## Results and Discussions

We can see that increasing the dispersion leads to an increase in the mean cluster area. At a standard deviation of 0.5, the mean area was approximately 4.00, compared with 126.36 at a standard deviation of 3.0. The relationship is not linear, as the area increases more rapidly at higher dispersion levels. We can expect that because increasing the standard deviation spreads observations in both dimensions, resulting in larger areas.

The experiment uses one simulated dataset for each dispersion level, so the results may vary with a different random seed. Repeating the simulations would provide a more reliable estimate of the relationship.



# Task 5 – Clustering difficult datasets

We implemented a distance-based clustering algorithm in algorithms.py. The algorithm groups observations based on whether they are connected through neighbouring points within a specified distance threshold. Unlike K-means, this method does not require us to specify the number of clusters in advance. Instead, it identifies groups by exploring the connections between observations. We tested the algorithm on two datasets containing 600 and 1,200 observations respectively, using a distance threshold of 0.08. The algorithm identified 6 clusters in the first dataset and 12 in the second. The resulting plots show that the identified clusters correspond to the distinct groups visible in the data.

