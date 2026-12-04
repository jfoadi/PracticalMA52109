The original script's intention is to conduct a PCA, then create 3 clusters, each displayed in a different colour based on the result. However, when the script is run for the first time, the points appear as a smooth colour gradient and the data is not properly concentrated around the centroids. Additionally, the centroids were incorrectly placed among outliers.
In order to fix this, 4 errors were found and corrected. 
1 - PCA was applied to the wrong data (line 46) - it was applied to "X" instead of "X_std" , the PCA needed to be applied to the standardised data
2 - the wrong principal components were used (line 49) - the argsort command returns the indicies in ascending order so that components with the smallest explained variance were used rather than the principal components with the largest explained variance. 
3 - K-means applied to the wrong dataset (line 53) - clustering should be performed on the reduced data (Z_reduced) set as opposed to the standardised data (X_std) so the swap had to be made to ensure the right data was being used
4. Points were incorrectly coloured. points were coloured according to an pbservation index, which produced a gradient. "c=range(len(labels))" was changed to "c=labels".

The corrected script standardises the input data, performs PCA on the standardised features, retains the two principal components with the largest explained variance, applies K-means clustering with three clusters to the reduced dataset, and displays the resulting clusters and centroids in the two-dimensional principal component space.

Task 4 - Experiment - Effect of Dispersion on K-Means Cluster Area

using the structures from the dataframe_builder, 300 two-dimensial points were simulated around 3 clusters across different dispersion values. For each dispersion value, 20 random seeds were run and the 2d area of the clusters were calculated using 'scipy.spatial.ConvexHull(pts).volume`
A regression was fitted and ran to test the relationship between the two variables.

Findings:
mean cluster convex hull area increases substantially as dispersion increases
Although a linear regression captures the overall upward trend, the plotted points curve noticeably upward relative to the straight line—underestimating at low and high spreads while overestimating in the middle