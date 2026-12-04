## What were the incorrect lines of code?

1. line 46. It uses the data pre standardisation in the pca object.

   ```python
   Z = pca.fit_transform(X)
   ```

   To fix this, I used `X_std`:

   ```python
   Z = pca.fit_transform(X_std)
   ```

2. line 49. It sorted the explained variance ratios in ascending order.

   ```python
   indices = np.argsort(pca.explained_variance_ratio_)
   ```

   To fix this, I flipped the list into descending order:

   ```python
   indices = np.argsort(pca.explained_variance_ratio_)[::-1]
   ```

3. line 53. It ran kmeans on the raw 4 feature data.

   ```python
   labels, centroids = kmeans(X_std, k=3, random_state=42)
   ```

   To fix this, I passed the principal components into kmeans:

   ```python
   labels, centroids = kmeans(Z_reduced, k=3, random_state=42)
   ```

4. line 57. It assigned each data point a colour based on its row index. 

   ```python
   plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=range(len(labels)), cmap='viridis', s=15)
   ```

   To fix this, I passed `labels` as the colour argument:

   ```python
   plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=labels, cmap='viridis', s=15)
   ```

5. line 62. Did not call a legend before showing the plot:

   ```python
   plt.show()
   ```

   To fix this, I called a legend before `plt.show()`:

   ```python
   plt.legend()
   plt.show()
   ```
## What was wrong with the original script?

First of all, the original script did not perform PCA analysis on the standardised features. Although PCA does centre the data by subtracting the mean of the columns, it does not standardise the variance. Since the raw data had been standardised in a line above it was a simple fix to pass the standardised data into `PCA()` instead of the raw data.

The script retained all 4 features in PCA and then selected the 2 that had the lowest explained variance ratio instead of the highest. One way to fix this was by using `PCA(n_components = 2)` instead of `PCA(n_components = 4)` but in order to keep to the code's original structure as much as possible I kept the 4 components but correctly chose the two with the highest explained variance ratios.

Then, when the script came to run kmeans it was still using the 4 feature data instead of the reduced data. This defeats the point of doing the PCA analysis initially, so I passed in `Z_reduced`.

The demo scripts plot had two key errors. First of all it coloured each point individually and not as clusters, so I changed this by using `labels` as the colouring argument. Also, centroids were plotted and given a label but this wasn't shown on the figure, so I called a legend.

## What does the corrected script now do?

The corrected script reads four numerical features X1, X2, X3 and X4 from the CSV file given on the command line and carries out a PCA analysis and clustering workflow:

1. **Standardisation:** each feature is rescaled to have zero mean and unit variance using `standardise_features`, so that no feature dominates the choice of principal components or clusters because it is disproportionately scaled.
2. **Dimensionality reduction:** PCA is fitted to the standardised data, and the two principal components with the largest explained variance ratios (PC1 and PC2) are retained. 
3. **Clustering:** K-means from `cluster_maker` is applied to the two-dimensional reduced data with $k = 3$ and a fixed random state (`random_state=42`) so the results are reproducible. 
4. **Visualisation:** the data is plotted in as PC1 vs PC2, with each point coloured by its assigned cluster and the three centroids marked with red crosses and labelled in a legend.

## Task 4

## Discussion of findings

Cluster area increases steadily with dispersion, from about 0.33 at a standard deviation 0.1 to about 242 at a standard deviation of 5. 

## Task 4

## Discussion of findings

Cluster area increases with dispersion, from about 0.33 at a standard deviation 0.1 to about 242 at a standard deviation of 5. Also, the area grows more quickly at higher dispersions as you can see in the plot which tended towards a quadratic sort of growth. This is because each cluster spreads out in 2 directions, so its area increases with the square of the standard deviation. 
