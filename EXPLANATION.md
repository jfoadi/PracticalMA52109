# Task 2: `cluster_plot.py`

## Lines changed

Line numbers below refer to the original `demo/cluster_plot.py` before the fix.

- **lines 21–26:** I removed the unused NumPy import and added `Path`/`sys` setup to put the project root on import path before I imported `cluster_maker`. When you run python demo/cluster_plot.py ... directly as a script, Python doesn't automatically know where the parent project folder is—so from cluster_maker... can fail with ModuleNotFoundError, so this just prevents that from happening, this change is NOT STRICTLY NECESSARY if package was already installed
- **lines 45–50:** I now fit PCA to `X_std` (the standardized data), and used its two returned components directly with the n_components argument being 2 instead of 4. The old code fit PCA to unscaled `X`, then sorted explained variance in ascending order and selected the two least informative components, breaking the logic of choosing the most informativw components. Now the changes code returns the 2 most informative components instead.
- **lines 53:** I now run K-means on `Z_reduced`, the 2d PCA representation, as stated in the script's description. Previously it clustered all four standardized features instead, which was a dimension mistmatch. 
- **lines 57–58:** Color data points by their K-means `labels`, and plot the centroids returned from the same 2d clustering. Previously points were colored by row number and 4d centroids were incorrectly used as coordinates on a 2d plot.
- **After original line 62:** Added a legend so the centroid markers are identified.

## What was wrong and how it was fixed

The script's documented workflow was to standardize 4 features, reduce them to two principal components, cluster the reduced data into 3 groups, and plot the observations by clusters. The original implementation used unstandardized input for PCA, selected the lowest-variance components, clustered a different representation from the one being displayed, and colored points by their position in the fil itself rather than their cluster, breaking the workflow. Its centroid coordinates also did not correspond to the plotted axes. I also added some extra code, in case the package is not already installed for exactness. 

The corrected script uses standardized data for PCA, then the 2d PCA coordinates for both K-means and plotting. Point colors now reflect the cluster the point is in, and centroid markers use the matching two-dimensional coordinates.

## Corrected behavior

Running this demo script `python demo/cluster_plot.py data/demo_data.csv` reads the four `X1`–`X4` columns, standardises them, projects the 300 observations onto the first two principal components, applies three-cluster K-means in that reduced/projected space, and displays a labeled scatter plot with points colored by cluster and with red X markers for cluster centroids. 

## Task 4: Effect of Data Dispersion on Cluster Area

The experiment keeps 3 2d cluster centres fixed and increases the Gaussian noise standard deviation from 0.25 to 2.00. At each setting it generates 300 points and runs the package's K-means implementation for 10 fixed random seeds. It measures each assigned cluster's area using its convex hull, then reports the mean area per cluster across the runs. The figure compares that area trend with the cluster boundaries from an example run at the highest dispersion. It is saved as `demo_output/cluster_area_experiment.png`.

The average area per cluster rose steadily from 1.06 at dispersion 0.25 to 63.28 at dispersion 2.00. This pattern makes sense: as points spread farther from their centres, the regions enclosing K-means groups usually cover more area. At higher dispersion, groups overlap more, so their measured hull areas also reflect how K-means divides that overlap.
