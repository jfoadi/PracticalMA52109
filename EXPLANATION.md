# Explanation for Task 2

## Part 1 - Describing Identified Changes to demo/cluster_plot.py

Line numbers refer to the original script. In the corrected script, each
original line has been retained as a comment directly above its replacement.

**Line 46**
- Original: `Z = pca.fit_transform(X)`
- Corrected: `Z = pca.fit_transform(X_std)`
- Change: PCA is now fitted to the standardised data `X_std` instead of the raw data `X`.

**Line 49**
- Original: `indices = np.argsort(pca.explained_variance_ratio_)`
- Corrected: `indices = np.argsort(pca.explained_variance_ratio_)[::-1]`
- Change: the output of `np.argsort`, which is in ascending order, is reversed with `[::-1]`, so that `indices[:2]` on line 50 now selects the two components with the largest explained variance instead of the two with the smallest.

**Line 53**
- Original: `labels, centroids = kmeans(X_std, k=3, random_state=42)`
- Corrected: `labels, centroids = kmeans(Z_reduced, k=3, random_state=42)`
- Change: the input to K-means was changed from the four-dimensional standardised data `X_std` to the two-dimensional reduced data `Z_reduced`.

**Line 57**
- Original: `c=range(len(labels))`
- Corrected: `c=labels`
- Change: the colour argument of the data scatter plot was changed from the row index of each observation to its cluster label.

**Line 62**
- Original: (absent)
- Corrected: `plt.legend()`
- Change: a call to `plt.legend()` was inserted before `plt.grid()` so that the existing `'Centroids'` label is displayed.


## Part 2 -  What Was Wrong with the Original Script and How It Was Fixed

The original script ran with no errors however there was a porblem. The problem came from what was written that the script should do and what the script was doing. It displayed a single structureless cloud of points, coloured arbitrarily, with centroids lying away from the data. Four errors and one omission were responsible:

1. **PCA on unstandardised data (line 46).** The standardised array `X_std`
   was computed but never used, so features with larger scales could dominate
   the principal components. This was fixed by passing `X_std` to PCA.

2. **Retention of the wrong components (line 49).** Because `np.argsort` sorts
   in ascending order, it returned `[3, 2, 1, 0]`, and the script kept the two
   components explaining the least variance (approximately 0.4% of the total).
   These contain only residual noise, which is why no cluster structure was
   visible. This was fixed by reversing the sort, so that the two leading
   components, explaining approximately 99.6% of the variance, are retained.

3. **Clustering in the wrong space (line 53).** K-means was applied to the
   four-dimensional standardised data, so the resulting centroids were
   four-dimensional and did not correspond to the plotted principal-component
   coordinates. This was fixed by clustering the reduced data `Z_reduced`.

4. **Incorrect colouring (line 57).** Observations were coloured by their row
   index, so the colours conveyed no information about cluster membership.
   This was fixed by colouring by the cluster labels.

5. **Missing legend (line 62).** The centroids were labelled `'Centroids'`,
   but the legend was never drawn. This was fixed by calling `plt.legend()`.


## Part 3 - Summary of the Corrected Demo Script

The corrected script now performs the analysis described in its header:

1. Reads the features `X1`–`X4` from the CSV file given on the command line,
   defaulting to `data/demo_data.csv`.
2. Standardises the four features to zero mean and unit variance.
3. Applies PCA to the standardised data and retains the two principal
   components with the greatest explained variance, which together account
   for approximately 99.6% of the total variance.
4. Applies the `cluster_maker` K-means implementation, with three clusters, to
   this two-dimensional representation.
5. Plots the observations in the plane of the first two principal components,
   coloured by cluster membership, with the three centroids marked in red and
   identified in a legend.



# Task 4: Effect of Dispersion on the Area of K-means Clusters

## Aim and method

The experiment investigates how the dispersion of simulated two-dimensional data
affects the area of the clusters identified by K-means. Dispersion is the standard
deviation `cluster_std` used in `simulate_data`, and the area of a cluster is the
area of the convex hull of its points, computed with `ConvexHull(points).volume`
(in two dimensions `.volume` is the area and `.area` is the perimeter).

Three centres equally spaced on a circle of radius 5 were defined with
`define_dataframe_structure`, and 300 points were simulated for 12 dispersion
values between 0.25 and 3.0. The number of points, the centres and k = 3 were held
fixed, and no standardisation was applied, since it would remove the dispersion
under study. Each dispersion level was repeated with 10 random seeds, and the same
area was computed for the true generating groups as a baseline.

## Results

As shown in `experiment_area_vs_dispersion.png`, the mean cluster area increases
with dispersion for both the K-means clusters and the true groups. For dispersion
up to 1.0 the two almost coincide (17.7 ± 2.6 against 17.0 ± 1.2 at 1.0). Beyond
approximately 2.0 they diverge: at 3.0 the K-means area is 109.7 ± 10.1, about 28%
smaller than the true-group area of 152.5 ± 11.0. A log–log fit gives area ∝
dispersion^b with b = 2.00 for the true groups at all dispersions, whereas for
K-means b = 1.84 at low dispersion and 1.46 at high dispersion.

## Discussion

The exponent of 2 for the true groups is expected: scaling the spread of the data
by a factor σ scales every length by σ and therefore every area by σ². At low
dispersion the groups are well separated, so each K-means cluster coincides with
one true group and the areas agree. As dispersion increases the groups overlap,
and K-means assigns each point to its nearest centroid, dividing the plane along
straight boundaries. Points in the tail of one group are therefore assigned to a
neighbouring cluster, and the hulls cannot overlap (`experiment_example_hulls.png`),
so the K-means clusters occupy a smaller area than the true groups and grow more
slowly with dispersion.

At the lowest dispersion the K-means area is slightly larger and more variable
than the true-group area (1.38 ± 0.97 against 1.06 ± 0.08). In one of the ten
repetitions, the single-start K-means converged to a local minimum in which two
groups were merged and the third was split, illustrating the sensitivity of
K-means to its initial centroids.

In conclusion, cluster area grows approximately with the square of the dispersion
while clusters are well separated, and more slowly once they overlap, because
K-means divides the overlapping region between clusters. The study is limited to
three equally spaced centres, a fixed sample size and ten repetitions per level.