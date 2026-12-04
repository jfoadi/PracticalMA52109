# Task 2: `cluster_plot.py`

## Changes made

In `demo/cluster_plot.py`:

- **Lines 45–46:** Changed PCA to use two components and fit it to `X_std`, the standardised features. The previous code fitted PCA to the unstandardised `X`, then selected components by sorting explained variance in ascending order, which retained the two least informative components.
- **Line 49:** Changed K-means input from `X_std` to `Z_reduced`. The script description says it clusters the reduced data, and clustering in this space makes the cluster results correspond to the plotted coordinates.
- **Line 53:** Changed the scatter plot color values from the row sequence `range(len(labels))` to `labels`, so points are colored by their cluster membership.
- **Line 54:** The existing centroid plotting call now uses centroids computed in the same PCA space as the displayed points, so the markers appear at their actual cluster centers.

## Original issue and fix

The original script combined different feature spaces: it fitted PCA to raw features, clustered standardised four-dimensional features, and plotted the points in a selected pair of PCA coordinates. It also selected the lowest-variance components and colored points by row number. As a result, colors did not show cluster membership and the centroid markers did not correspond to the plotted points. The corrected script standardises the features, projects them onto the two principal components with the greatest variance, clusters those coordinates, and plots the resulting memberships and centroids together.

## What the corrected demo does

Run `python demo/cluster_plot.py data/demo_data.csv` from the project root. The script reads the four features, standardises them, projects observations into two dimensions using PCA, applies three-cluster K-means in that two-dimensional space, and displays a scatter plot colored by cluster with the cluster centroids marked.

