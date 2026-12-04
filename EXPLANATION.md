# Task 2 Explanatory File, *demo/cluster_plot.py* 

*Note: Line numbers refer to the original line of the problematic code, as the solutions have been placed directly underneath them, with the problemtic code being commented out.*

## Corrections
Four bugs were identified. They have been highlighted and corrected as follows:

1. Line 46 was changed from `Z = pca.fit_transform(X)` to `Z = pca.fit_transform(X_std)`. This was necessary as the `pca.fit_transfrom()` method was being given an unstandardised X array. Therefore, to fix the problem, `X_std` should be passed as an argument instead. 

2. Line 50 was changed from `indices = np.argsort(pca.explained_variance_ratio_)` to `indices = np.argsort(pca.explained_variance_ratio_)[::-1]`. This was necessary as the method `np.argsort()` sorts `pca.explained_variance_ratio_` in ascending order, and so the line `Z_reduced = Z[:, indices[:2]]` selects the two lowest components, not the two highest. Thusly adding `[::-1]` sorts them in descending order and so the line `Z_reduced = Z[:, indices[:2]]` then correctly selects the two highest components.

3. Line 55 was changed from `labels, centroids = kmeans(X_std, k=3, random_state=42)` to `labels, centroids = kmeans(Z_reduced, k=3, random_state=42)`. This was necessary as X_std has four columns (four dimensional) whereas Z_reduced has two (two dimensional), and therefore had to be changed in order to create a two dimensional PCA plot (as it needs to be given two dimensional centroids, not four dimensional ones). So simply changing the value passed as an argument from `X_std` to `Z_reduced` solves this bug.

4. Line 60 was changed from `plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=range(len(labels)), cmap='viridis', s=15)` to `plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=labels, cmap='viridis', s=15)`. This was necessary since the points should be coloured according to the cluster to which they belong as opposed to their index position. Therefore fixing this problem is as simple as changing `c=range(len(labels))` to `c=labels`.

## A Summary of the Problems

The output of the script, though error-free, did not match its intentions. Namely: feature standardisation was foresaken; indices kept the lowest componets, not the highest; the cluster plot was given a four dimensional array, not a two dimensional one; the points on the plot were coloured according to their index as opposed to the cluster to which they belonged.

## Corrected Functionality

Running the command `python demo/cluster_plot.py data/demo_data.csv` loads features `X1`, `X2`, `X3` and `X4` from the entered CSV file (`data/demo_data.csv`). It then procedes by standardising them (a zero mean and variance of one). In then performs principle component analysis, projecting the data to `PC1` and `PC2`. Finally, a scatter plot is produced showing the identified cluster centeroids with crosses, and observations coloured by their cluster.

# Task 4 Explanatory File, *demo/cluster_experiment.py*

In `demo/cluster_experiment.py`, 2D datasets of 300 points were simulated around three fixed centres across increasing dispersion levels (standard deviation from 0.20 to 2.50), clustered into 3 groups using K-means, and measured using ConvexHull from scipy.spatial.

Here are the results:

| Dispersion (Standard Deviation) | Mean Cluster Area |
| :---: | :---: |
| 0.20 | 0.803 |
| 0.50 | 4.644 |
| 0.80 | 20.417 |
| 1.20 | 25.071 |
| 1.60 | 49.074 |
| 2.00 | 66.499 |
| 2.50 | 92.369 |

The plot was saved to `demo_output/dispersion_vs_area.png`.

## Brief Discussion of Findings

There was strong positive growth. Increasing the standard deviation causes the mean 2D convex hull area to grow rapidly. It rose more than 100-fold from 0.803 at a standard deviation of 0.20 to 92.369 at 2.50.
