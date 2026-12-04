# Explanation for Task 2

## Lines changed in `demo/cluster_plot.py`

The line numbers refer to the original script. In each case I commented out the original
line and put the corrected line directly underneath.

| Original line | Original code | Changed to |
|---|---|---|
| 46 | `Z = pca.fit_transform(X)` | `Z = pca.fit_transform(X_std)` |
| 49 | `indices = np.argsort(pca.explained_variance_ratio_)` | `indices = np.argsort(pca.explained_variance_ratio_)[::-1]` |
| 53 | `labels, centroids = kmeans(X_std, k=3, random_state=42)` | `labels, centroids = kmeans(Z_reduced, k=3, random_state=42)` |
| 57 | `plt.scatter(..., c=range(len(labels)), ...)` | `plt.scatter(..., c=labels, ...)` |

## What was wrong and how I fixed it

The header of the script says it should standardise the four features, run PCA on the
standardised data, keep the two main principal components, cluster those using k-means with 3 clusters, and plot the result showing each cluster in a different colour. It ran without crashing, but the output was not as described.

1. **PCA was run on the raw data (line 46).** `X_std` was calculated but never used, so
   PCA ran on the unscaled features. PCA combines the four features into new ones, chosen so the first captures as much of the spread in the data as possible. A feature on a bigger scale naturally has a bigger spread, so PCA would focus on it and the other features would count less than they should. Running PCA on the standardised data puts every feature on the same scale, so each one counts equally. I fixed this by changing pca.fit_transform(X) to pca.fit_transform(X_std), so PCA now uses the standardised data that was already calculated a few lines earlier.

2. **The wrong two components were kept (line 49).** `np.argsort` sorts from smallest to
   largest, so `indices[:2]` picked the two components with the *least* variance. For
   this data those explain only about 0.1% and 0.2% of the variance, so the plot was
   mostly noise. To fix this I added `[::-1]`, this reverses the order so the two strongest components are kept.

3. **k-means clustered the wrong data (line 53).** It was originally run on the four standardised
   features instead of the two reduced components. This meant the labels didn't come from
   the data being plotted, and the centroids had four coordinates (X1 to X4), so plotting
   their first two values on the PC1/PC2 axes put the red crosses in the wrong places. I
   changed it to instead cluster `Z_reduced` so that the clustering and the plot use the same two components.

4. **Points were coloured by row number (line 57).** `c=range(len(labels))` gave every
   point its row number, so that each point got its own shade and the plot
   looked like a rainbow instead of showing each separate cluster by colour. I fixed this by using `c=labels` as this gives one colour per cluster.

## What the corrected demo does

Run from the project root with:

```bash
python demo/cluster_plot.py data/demo_data.csv
```

It reads the four features X1 to X4, standardises them, and uses PCA to reduce them to
the two principal components that carry almost all the variance which in this case is about 99.7%. It then
runs the package's own k-means clustering with k = 3 on those two components and shows a scatter
plot of PC1 against PC2. Each point is coloured by its cluster and the three centroids are
marked with red crosses. The plot shows three clearly separated groups, with each
centroid in the middle of its group.

# Task 4: How the spread of the data affects cluster area

## What I did

The script `demo/cluster_experiment.py` makes 2D data around three fixed centres using
`define_dataframe_structure` and `simulate_data` from `dataframe_builder`. I kept everything
the same between runs (the centres, 300 points, and k = 3) and only changed the spread of
the points, trying standard deviations from 0.25 up to 4.

I went with three centres because I only wanted the spread to change from one run to the
next. Three groups give K-means something to separate, and as the spread grows they start
to run into each other, which turned out to be the interesting part. It's also few enough
that the plots stay easy to read and each cluster still has 100 points. I put the centres
in a triangle, at (0, 0), (6, 0) and (3, 5), so they're all roughly the same distance
apart and start overlapping at about the same time.

Each dataset was clustered with the package's own `kmeans`. A single run of it can get
stuck with two centres in the same group, so I ran it 10 times and kept the run with the
lowest inertia. To measure how big each cluster is, I used `ConvexHull` from
`scipy.spatial`, which is like stretching a rubber band around the points in a cluster.
In 2D its `.volume` gives the area inside (`.area` would actually give the perimeter).
I repeated every spread on 5 different random datasets and averaged the results.

The script saves two plots in `demo_output/cluster_experiment/`:
- `area_vs_std.png` shows the average cluster area against the spread, on log scales.
- `example_hulls.png` shows example clusters at three different spreads, with their hulls.

## What I found

- The clusters always get bigger as the data gets more spread out, from an average area of
  about 1 at a standard deviation of 0.25 to about 139 at 4.
- While the three groups are still clearly apart, doubling the spread
  makes the clusters about 4 times bigger. This is what we expect, because area is a
  length times a length, so if every distance doubles the area goes up by 2 x 2 = 4.
  The fitted power was 1.99, which is basically the spread squared.
- Once the groups start to overlap (spread of 2 and above), the growth slows down, and
  doubling the spread only makes the clusters about 2.9 times bigger. At that point the
  three groups have merged into one big cloud, so K-means isn't really finding the
  original groups any more. It's just cutting the cloud into three pieces, and each piece
  is limited by the clusters next to it, so it can't grow as fast.
- The results barely changed between the 5 random datasets (the error bars are small), so
  the pattern isn't down to one lucky sample.

## Limitations

The convex hull is quite sensitive to outliers, because one stray point far from the rest
stretches the whole hull. The hull area also increases slightly with the number of
points, which is why I kept the number of points the same for every run.
