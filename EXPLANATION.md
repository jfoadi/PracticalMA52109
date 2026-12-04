# Task 2: Cluster plot demo

## Changes to `demo/cluster_plot.py`

The original demo ran, but parts of its computation and plot did not match the
description at the top of the script:

- **PCA input and component selection (lines 44–48):** PCA was fitted to the
  unstandardised `X`, even though standardised data `X_std` had already been
  prepared. It also computed four components and sorted their variances in
  ascending order, selecting the two least informative components. The script
  now fits two-component PCA directly to `X_std`. PCA returns components in
  decreasing order of explained variance, so these are the two most informative
  directions.
- **Data used for K-means (lines 50–52):** K-means was run on all four
  standardised features, while the plot displayed PCA coordinates. As a result,
  its centroids were in a different coordinate space from the plotted points.
  K-means now runs on `Z_reduced`, the same two-dimensional PCA data shown in
  the plot. Its centroids can therefore be plotted at their correct positions.
- **Point colours (line 56):** The scatter plot used `range(len(labels))` for
  its colours, so colour represented row number rather than cluster membership.
  It now uses `labels`, giving every point the colour of its assigned cluster.

## What the corrected demo does

The script reads the four numeric features from the supplied CSV, standardises
them, projects them onto the two principal components that explain the most
variance, and applies three-cluster K-means in that reduced space. It displays
the observations coloured by their cluster and marks the matching K-means
centroids with red crosses.
