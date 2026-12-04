# Task 2
Lines of code Changed:

Changed line 45 - pca = PCA(n_components=4) to:
    pca = PCA(n_components = 2), 
    in order to keep the two leading components (sklearn sorts by decreasing varience)

Changed line 47 - Z = pca.fit_transform(X) to:
     Z = pca.fit_transform(X_std)
     as PCA must be applied to standardised data
    
Removed line 51 and 52 - indices = np.argsort(pca.explained_variance_ratio_) and Z_reduced = Z[:, indices[:2]]:
    This sorted by and selected the two LEAST informative components

Changed line 56 - labels, centroids = kmeans(X_std, k=3, random_state=42):
     labels, centroids = kmeans(Z_reduced, k=3, random_state=42)
     as Plot axes were PC1 and PC2, i.e. the 2D data Z_reduced

Changed line 62 - plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=range(len(labels)), cmap='viridis', s=15) to:
    plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=labels, cmap='viridis', s=15)
    to colour by cluster memership

Added plt.legend() to line 70

The original script fitted PCA on raw data rather than on X_std, used the two components with the smallest varience (PC3 & 4), and kmeans was ran using the 4D X_std, not the reduced data, and points were coloured by range(len(labels)), making them have a colour gradient instead of cluster colours. Additionally, the centroids have label "Centroids", but plt.legend() was never called.

The corrected script standardises the four features and projects them into the first two principal components. Then clusters the 2D projection into three groups with kmeans and plots them. This results in three well separated clusters, each having its own colour, with a red cross at the center of each.

# Task 4 How dispersion effects the area of kmeans clusters

cluster_experimnent.py fixes three cluster centers using define_dataframe_structure. For 20 values of cluster_std between 0.25 and 5, it simulated points with simulate_data, repeated with 20 different random seeds. Each set is clustered with cluster_maker.kmeansm and the area of each cluser is measured as the area of its convex hull, using scipy spatial.convexhull. The figure cluster_experiment.png shows the mean hull area per cluster against cluster_std, with error bars over the 20 repeats, the same area divided by cluster_std squared and example clusterings with their hulls at low and hiigh dispersion.

## Findings

Area increases steadily wiht dispersion. More spread out data occupies more of the plane, so the clusters found by kmeans do too

While lusterrs are well separated, area grows rougly like cluster_std squared. Area is a 2d quantity, so scaling every point's disrtance from its center by sigma scales the hull area by about sigma squared. The figure shows the ratio of area / sigma squared saying in a narrow band in this regime.

Once clusters begin overlapping growth is slower than sigma squared. Ratio falls steadily to 8 at sigma = 5. Kmeans no longer recovers true clusters, it splits the merged cloud along straight boundaries.  For very large sigma, the three generating centers become negligible, as data look slike one big cloud. 

Variability grows with dispersion, because the hull depends on the most extreme points, which become more variable as sigma increases. 

As such, cluster area is a reliable indicator of dispersion, while clusters are well separated. Once clusters begin overlapping, the area reflects how k means partitions the data as much as the spread of the underlying groups.
