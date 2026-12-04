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


# Task 4: Dispersion experiment

## Method

Run the experiment from the project root with `python demo/cluster_experiment.py`. It uses `define_dataframe_structure` and `simulate_data` from `dataframe_builder.py` to create 360 two-dimensional observations around three fixed centres. At each of seven noise standard deviations, from 0.25 to 2.5, it generates eight datasets with different random seeds. The package's manual `kmeans` implementation assigns each dataset to three clusters. The script computes each cluster's convex-hull area with `scipy.spatial.ConvexHull`, sums the three areas, and plots the mean with one standard-deviation error bars. The graph is saved to `demo/cluster_dispersion_experiment.png` and displayed when run in an interactive plotting environment.

## Findings

The summed convex-hull area increased at every tested dispersion, from a mean of 3.36 square units at standard deviation 0.25 to 306.37 at 2.5. The rise was nonlinear: the point groups spread out and the outer hulls expanded more rapidly at higher noise levels. Standard deviations across the eight repetitions were modest relative to the means, so this increasing trend was consistent across the generated samples.

This experiment measures the sum of the three cluster hull areas; it does not measure the area of their union, so any overlap between hulls is counted more than once. The clustering algorithm always returns three groups, meaning the result describes how the hull areas of those assigned groups change as the data become more dispersed, rather than whether three is the best number of clusters.

![Mean summed convex-hull area versus simulated data dispersion](demo/cluster_dispersion_experiment.png)

| Noise standard deviation | Mean summed cluster area | Standard deviation |
| ---: | ---: | ---: |
| 0.25 | 3.36 | 0.21 |
| 0.50 | 13.45 | 0.85 |
| 0.75 | 30.25 | 1.91 |
| 1.00 | 53.78 | 3.40 |
| 1.50 | 121.15 | 8.20 |
| 2.00 | 209.89 | 8.96 |
| 2.50 | 306.37 | 8.91 |

