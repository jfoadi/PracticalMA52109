## TASK 2

### Code Correction

**Note**: Line numbers cited in this section refer to the final revised version of cluster_plot.py, not the original one.

<ins>Line 46</ins>: The original code was performing PCA on unstandardised X. It was changed to taking standardised X in line 47.

<ins>Line 51</ins>: The original code was selecting two principal components with smallest explained variance, since line 50 sorted the indices in ascending order. This was contrary to our intention, as we want to select the components with largest explained variance. Hence, it is changed to selecting the first two columns of the Z array, as PCA already orders the principal components by decreasing explained variance. Line 50 was removed since it was no longer needed.

<ins>Line 62</ins>: The original code was colouring the data points each individually. However, the intention of the visualisation is to demonstrate distinct clusters. Hence, it was changed in order to colour the data points according to the cluster label they have in line 63.

<ins>Line 67</ins>: The original code was plotting the original centroids, which would not allign with the standarised data points. An extra line of code (line 58) was added to transform the centroids into PCA space. In line 68, the transformed centroids are plotted, so that they would allign with the clusters in the plot output.

### Description of cluster_plot.py

This demo script reads a demo dataset provided in the cluster_maker package and performs K-means clustering using functions available in the package. It aims to idenfity and classify the data points into 3 clusters. The output is presented by a plot in PCA space, which would colour the 3 clusters distinctly and label the corresponding centroids with red crosses. PCA was done by imported submodule from sklearn. Both the data points and the centroids were transformed into a two-dimensional PCA space so that they could be visualised into a 2D-plot.

