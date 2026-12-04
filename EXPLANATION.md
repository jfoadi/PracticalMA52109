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

## Task 4: Effect of dispersion on K-means cluster area

`demo/cluster_experiment.py` builds three fixed two-dimensional centres with
`dataframe_builder`, simulates 240 points at each of eight Gaussian spread
values (0.25 to 2.00), and applies the package's manual K-means with `k=3`.
For every assigned cluster, it calculates a convex hull using
`scipy.spatial.ConvexHull`; the measured area is the sum of the three hull
areas. The script repeats each spread setting 12 times and plots the mean total
area with one standard deviation of repeat-to-repeat variation. It also plots
example low- and high-spread datasets with their hull boundaries.

The mean summed hull area increased at every tested spread, from **4.32 square
units** at spread 0.25 to **147.34 square units** at spread 2.00. The full
sequence of means was 4.32, 13.89, 27.02, 47.06, 70.55, 92.81, 118.72, and
147.34 square units. This supports the expected result: as the points are
generated farther from their centres, K-means clusters occupy larger areas.
At the widest spreads, the generated groups overlap more, while K-means still
assigns every point to one of three clusters. The hull area measures the outer
boundary around assigned points, so it can be influenced by extreme points
and does not measure density or the true generating region. The repeated runs
and error bars show some variation due to random simulation and centroid
initialisation.
