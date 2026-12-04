# Task 2: Demo Script Corrections

## Lines changed

- Line 46: changed PCA to fit it on `X_std` instead of the original `X`
- Lines 49-50 changed selection to make it select the two dimensions with the highest variance, rather than the lowest variance.
- Line 53: changed clustering to operate on `Z_reduced`, the 2D PCA data, instead of the original 4D standardised data.
- Line 57: changed the point colours from `range(len(labels))` to `labels`, so points in the same cluster share a colour.

## What was wrong and how it was fixed

The original script fitted PCA on raw data, requested four components, and selected the two components with the smallest explained variance. This was inconsistent with the stated intention to standardise the data, retain the leading two principal components, and display the data in its PCA-reduced 2D space.

It also clustered the original 4D standardised data while trying to plot 4D centroids in the 2D PCA plot. In addition, `range(len(labels))` assigned a separate colour index to each observation instead of displaying cluster membership.

The corrected script fits PCA on `X_std` and chooses the two components with highest variance, then obtains `Z_reduced`, and applies K-means to that same 2D data. The resulting labels and 2D centroids can therefore be plotted consistently in PC1-PC2 coordinates.

## What the corrected demo now does

The script reads `data/demo_data.csv`, reads the four numeric features `X1` to `X4`, standardises them, reduces them to two principal components, clusters the PCA coordinates into three clusters, and displays the observations coloured by cluster with the cluster centroids marked.