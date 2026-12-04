# EXPLANATION

## Task 2: Fixing `demo/cluster_plot.py`

### What the script is supposed to do
The header describes a simple pipeline: read the four features X1–X4,
standardise them, use PCA to keep the two most important principal
components, run K-means with three clusters on that 2D data, and plot the
result coloured by cluster with the centroids marked.

### What it actually did
When I first ran it, nothing crashed, but the plot was clearly wrong. All the
points sat in one round blob between about -0.5 and 0.5, the colours shifted
gradually from point to point instead of forming groups, and two of the three
red centroids were nowhere near the data. Looking at the CSV, there are
obviously three groups in there, so the script was hiding the very thing it
was meant to show.

### What went wrong and how I fixed it

**1. PCA was run on the raw data (line 46).**
The script standardised the data on line 42 but then passed the original `X`
to PCA, so the standardisation was wasted. This matters because PCA is
sensitive to scale, and a feature with bigger numbers would dominate. I
changed it to `pca.fit_transform(X_std)`.

**2. It kept the two *least* useful components (lines 45, 49–50).**
PCA kept all four components, and then `np.argsort` sorted them by explained
variance in ascending order. Taking `indices[:2]` therefore picked the two
components with the smallest variance, which are mostly noise. That is where
the shapeless blob came from. Since scikit-learn already returns components
from most to least important, I set `n_components=2` and used the output
directly (`Z_reduced = Z`), which removes the sorting step altogether.

**3. K-means clustered the wrong data (line 53).**
K-means was given the 4D standardised data rather than the 2D PCA output.
Its centroids were therefore 4D points, and the plot drew their first two
coordinates on axes labelled PC1 and PC2. They were simply in a different
coordinate system, which is why they appeared outside the data. Passing
`Z_reduced` instead means the points and centroids now live in the same space.

**4. Colours showed row numbers, not clusters (line 57).**
`c=range(len(labels))` gave each point its own number based on its position
in the file, so the colour said nothing about cluster membership. Using
`c=labels` gives every point in the same cluster the same colour.

**5. The legend never appeared (after line 61).**
The centroids were labelled `'Centroids'`, but `plt.legend()` was never
called, so I added it.

### Line changes at a glance (original line numbers)

| Line(s) | Before | After |
|---|---|---|
| 21 | `import numpy as np` | `import os` |
| 45 | `pca = PCA(n_components=4)` | `pca = PCA(n_components=2)` |
| 46 | `Z = pca.fit_transform(X)` | `Z = pca.fit_transform(X_std)` |
| 49–50 | `indices = np.argsort(...)`, `Z_reduced = Z[:, indices[:2]]` | `Z_reduced = Z` |
| 53 | `kmeans(X_std, k=3, random_state=42)` | `kmeans(Z_reduced, k=3, random_state=42)` |
| 57 | `c=range(len(labels))` | `c=labels` |
| after 61 | – | `plt.legend()` |
| 63 | `plt.show()` | save to `demo_output/cluster_plot.png`, then `plt.show()` |

Once the `argsort` call was gone, NumPy was no longer used, so I swapped its
import for `os`, which I needed to create the output folder. I also made the
script save the figure before showing it, so the result is kept after the
window is closed.

### Further improvements
With the bugs fixed, I tidied the script so it is easier to use and to read.
None of these change what it computes.

- **Structure:** the code is split into small functions (`load_features`,
  `reduce_and_cluster`, `plot_clusters`, `main`), each with a docstring, and
  `import sys` has moved to the top with the other imports.
- **Error handling:** a missing or empty file, or a file without the X1–X4
  columns, now gives a one-line error message instead of a Python traceback.
  The column check reuses `select_features` from `cluster_maker`.
- **Printed summary:** the script reports how many samples it loaded, how
  much variance PC1 and PC2 explain, and the size of each cluster.
- **Plot labels:** the axes show the variance each component explains, for
  example "PC1 (51.2% of variance)".

### What the corrected script does now
It reads X1–X4 from the CSV file given on the command line (or
`data/demo_data.csv` by default), standardises them, projects the data onto
the first two principal components, and runs K-means with k = 3 on that 2D
projection. It prints a short summary, then plots the points coloured by
cluster with the centroids marked, saves the figure to
`demo_output/cluster_plot.png`, and displays it. For example:

```
Loaded 300 samples with features X1, X2, X3, X4 from data/demo_data.csv
Variance explained: PC1 51.2%, PC2 48.5% (total 99.6%)
Cluster sizes: cluster 0: 100, cluster 1: 100, cluster 2: 100
Plot saved to demo_output/cluster_plot.png
```

The new plot finally shows what the data contain: three tight,
well-separated clusters, each with its centroid in the middle. This makes
sense given the data, since X1 is almost the same as X2 and X3 is almost the
same as X4, so there are really only two independent directions and very
little is lost by dropping to 2D. In the plot, PC1 separates one cluster from
the other two, and PC2 splits the remaining pair.

## Task 4: How dispersion affects the area of K-means clusters

### The experiment
`demo/cluster_experiment.py` asks a simple question: if the points in each
group are more spread out, how much more space do the clusters found by
K-means take up?

I kept everything fixed except the spread. Three groups of 100 points are
simulated around the corners of an equilateral triangle with side 8, using
`define_dataframe_structure` and `simulate_data`. The spread (the standard
deviation passed to `simulate_data`) goes from 0.25 to 3.0 in steps of 0.25,
and each value is repeated with 20 different random seeds. Every dataset is
clustered with `cluster_maker`'s own `kmeans` (k = 3), and the area of each
cluster is measured as the area of its convex hull, the smallest convex
shape enclosing all its points, using `scipy.spatial.ConvexHull`. In 2D the
hull's area is stored in `.volume`, as `.area` is actually the perimeter.

As a control, I also measured the hull areas of the *true* groups, i.e. the
groups the points were generated from. Comparing the two separates the
effect of the data spreading out from the effect of how K-means divides it
up. I also recorded how well each K-means clustering agrees with the true
groups.

The script prints a results table and saves two plots to
`demo_output/cluster_experiment/`: `area_vs_spread.png` (mean area against
spread, on linear and log-log axes) and `example_hulls.png` (the clusters
and their hulls at spreads 0.5, 1.5 and 3.0).

### Results

| Spread | K-means area | True-group area | Agreement |
|---|---|---|---|
| 0.25 | 1.4 | 1.1 | 96.7% |
| 1.00 | 18.0 | 17.1 | 96.7% |
| 1.50 | 37.0 | 38.5 | 99.1% |
| 2.00 | 57.9 | 68.5 | 95.4% |
| 3.00 | 103.2 | 154.1 | 83.8% |

Fitting a straight line on the log-log plot gives area ∝ spread^p with
p = 2.00 for the true groups and p = 1.75 for the K-means clusters.

### Discussion
**While the groups are well separated (spread up to about 1.5), cluster
area grows with the square of the spread.** This is what we should expect:
area is two-dimensional, so stretching every distance by a factor of σ
stretches areas by σ². K-means finds essentially the true groups here, so
its curve sits right on top of the control.

**The K-means results are noisier at small spreads.** With tight groups,
the true-group areas hardly vary between runs, but the K-means areas do.
Looking closer, in 2 of the 20 runs K-means got stuck in a poor solution:
it merged two groups into one cluster and split the third, giving a hull
stretched across two groups. That is why the agreement is 96.7% rather than
100%. This is not caused by the dispersion; it happens because
`cluster_maker`'s `kmeans` uses a single random start, so a bad start
cannot be recovered from. (scikit-learn avoids this by trying 10 starts.)

**Once the groups start to overlap (spread above about 1.75), K-means
clusters grow more slowly than the true groups.** Between spreads 2 and 3
the true groups still grow like σ², but the K-means clusters only grow like
σ^1.4. The reason is the way K-means works: every point goes to its nearest
centroid, so the clusters are non-overlapping regions with straight
boundaries between them (clearly visible in `example_hulls.png` at spread
3.0). Their hulls therefore cannot overlap, and their total area can never
exceed the hull of the whole dataset. The true groups have no such limit:
they overlap freely, and from a spread of about 2.1 their average area is
even larger than a third of the whole dataset's hull. At the same time the
agreement drops to 84%, because points in the overlap zones are given to
the wrong cluster.

**In short:** more dispersion means larger clusters, roughly in proportion
to the spread squared, but only while the groups are distinct. Once they
overlap, K-means cuts the data into neighbouring pieces, so it
underestimates how much space each real group occupies and misassigns the
points where groups meet.

**Limitations.** The convex hull is sensitive to outliers: a single stray
point can add a lot of area, and the hull grows with the number of points,
so areas are only comparable at a fixed group size (100 here). The results
also depend on the distance between the centres (8 here): with centres
further apart, the overlap, and the slow-down of K-means areas, would start
at a larger spread.

## Task 5: Clustering regular patterns (`mst_clustering`)

### Why the data is difficult
`difficult_data01.csv` holds 6 blobs on a slanted 2 × 3 grid, and
`difficult_data02.csv` holds 12 blobs on a slanted 3 × 4 lattice. The
blobs are well separated, but two things go wrong with K-means. First,
nobody tells us how many clusters there are. Second, even when given the
right k, `cluster_maker`'s `kmeans` failed in all 20 runs I tried: with a
single random start among so many blobs, it always ends up merging some
blobs and splitting others (for example clusters of 207 and 23 points
instead of about 100 each).

### The idea
What really separates the blobs is empty space. So I added
`mst_clustering` to `algorithms.py`, which looks for gaps instead of
centres:

1. **Minimum spanning tree.** Connect all points with the shortest possible
   total length of edges (Prim's algorithm). Edges inside a blob are short;
   the few edges that jump between blobs are the longest in the tree.
2. **Cut the longest edges.** Removing them splits the tree into clusters,
   whatever their shape, so elongated or slanted blobs are not a problem.
3. **Choose the number of clusters automatically**, by keeping the cut
   with the highest silhouette score (using `silhouette_score_sklearn` from
   `evaluation.py`). The user can still pass `n_clusters` instead.

Two refinements make it robust beyond the two example files:

- **Outliers.** A stray point is joined to the tree by a long edge and would
  otherwise become a one-point cluster. Groups smaller than
  `min_cluster_size` (by default 0.5% of the points, at least 5) are merged
  into the nearest real cluster.
- **Bridges between blobs.** When blobs nearly touch, a thin trail of points
  can link them with short edges ("chaining"). Following the idea behind
  HDBSCAN, distances are replaced by the *mutual reachability distance*,
  which is never smaller than either point's distance to its 10th nearest
  neighbour. Points inside a blob are unaffected, but sparse bridge points
  become far from everything, so the bridges are cut.

To keep it fast, the number of clusters for every possible cut is found in
a single pass by adding the tree's edges back from shortest to longest, so
only one candidate per k needs to be built and scored. Distances are
computed one row at a time, so memory grows linearly with the data size.

### Fitting in with the package
`mst_clustering` uses only NumPy, the standard library and existing
`cluster_maker` code. Like `kmeans`, it takes a NumPy array, returns
`(labels, centroids)` and raises clear `TypeError`/`ValueError`s, so it
works directly with `compute_inertia`, `plot_clusters_2d` and the rest of
the package. It is exported from `cluster_maker/__init__.py` and is
available in `run_clustering` as `algorithm="mst"` (with `k=None` to choose
the number of clusters automatically). New unit tests in
`tests/test_mst_clustering.py` check lattices, elongated blobs, a given k,
outliers, data with no structure and invalid input.

### Results
`demo/cluster_difficult.py` runs both datasets and saves a three-panel
figure for each to `demo_output/cluster_difficult/`: the spanning tree with
the cut edges in red, `cluster_maker`'s K-means given the same k, and the
new method.

| Dataset | Method | Clusters | Silhouette | Inertia |
|---|---|---|---|---|
| difficult_data01 | `mst_clustering` | 6 (found) | 0.767 | 2.28 |
| | K-means | 6 (given) | 0.577 | 7.97 |
| difficult_data02 | `mst_clustering` | 12 (found) | 0.796 | 2.19 |
| | K-means | 12 (given) | 0.608 | 11.35 |

The new method finds the right number of clusters on its own and recovers
every blob, while K-means, even when told k, merges and splits blobs. To
check robustness beyond the two files, I also ran it on 80 randomly
generated lattices (2 × 2 to 5 × 5, with random slant, stretching, group
sizes and outliers): it found the right number of clusters in 76 of them.

### Limitations
The method relies on gaps: if blobs actually touch, there is no gap to cut
and they are merged (this caused the 4 misses above). It also takes time
proportional to the square of the number of points, which is fine for
thousands of points but slow for hundreds of thousands.
