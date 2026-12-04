## Bugs in demo/cluster_ploy.py

1) PCA was originally running on the non-standardised data because X_std doesn't appear after being defined. The change was: 
Z = pca.fit_transform(Z) -->  Z = pca.fit_transform(Z_std)

2) The script sorted the components by explained variance in ascending order and kept the first two, so it retained the two least informative components. Fixed by using PCA(n_components=2) on the standardised data, which keeps the two components with the largest explained variance.

3) The script ran kmeans on the 4D data rather than the 2D transformed data. The change was:
labels, centroids = kmeans(X_std, k=3, random_state=42) --> labels, centroids = kmeans(Z_reduced, k=3, random_state=42). 

4) In the plotting, the points were coloured by row rather than number. The change was: 
c=range(len(labels)) --> c=labels

5) The plot is never saved anywhere and thus was never closed. The easiest change was defining an output directory (OUTPUT_DIR = "demo_output") and saving the figure in it (plot_path = os.path.join(OUTPUT_DIR, "pca_clusters.png"), plt.savefig(plot_path, dpi=150)).

## What the corrected demo does

Ran with: (I'm using a MacBook)

    python3 demo/cluster_plot.py [path/to/data.csv>]

it defaults to data/demo_data.csv.

1) Reads the 4 numeric features "X1,...,X4" from the CSV as a pandas dataframe and converts the dataframe to a numpy array.
2) Standardises the features to mean 0 and standard deviation 1, so that every feature can contribute equally.
3) Applies PCA (Principle Component Analysis) to the standardised data and keeps the first 2 principle components i.e. the two that carry the most deviation.
4) Runs kmeans (with k=3 i.e. 3 centroids) on this 2D, reduced data.
5) Plots the data in the PC1-PC2 (Principle Component) plane, coloured by cluster, with the centroids marked and then saves that figure in a new directory, "demo_outupt" as a .png file: "pca_clusters.png" rather than opening a window. That way the demo runs through to completion without user interaction. 