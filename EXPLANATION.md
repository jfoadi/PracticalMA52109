## What the script is currently doing
The main problem here is to do with the clustering, it is not clustering properly.

The first reason is because the clustering occurs on the wrong data, it is being done on the raw data instead of the standardised data.

The next problem is to do with the principal component selection, np.argsort() works in ascending order so this means when it is applied to the explained variance we want the final two principal components since they have the highest variances and so cover most of our test data. Instead here, we are picking the weakest components which means our pca does not observe patterns as well as it can do

Another problem arises from the fact that the code has not transformed the centroids using pca, it has just been applied to the data which is why the centroids are in such weird locations

This carries forth into the plotting and is the reason why they appear is weird places

## What is it supposed to do
The main aim of the script is to carry out dimension reductionality i.e. there are too many observations relative to the dimensions

It uses the features available to create principal components that are some combination of the features

These features are then used to create clusters

## Sections of the code that are wrong and the corrections
Under the "###################" is the correction
`Line 46`
```python
Z = pca.fit_transform(X)

#######################
Z = pca.fit_transform(X_std) 
```

`line 52`
```python
Z_reduced = Z[:, indices[:2]]
#######################
Z_reduced = Z[:,:2]
```

`line 58` - just missing code
```python
#######################
centroid_pca = pca.transform(centroids)[:,:2]
```

`line 62`
```python
plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=range(len(labels)), cmap='viridis', s=15)
#######################
plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=labels, cmap='viridis', s=15)
```

range being used on the colours messed up how it is plotted, instead


`line 63`
```python
plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='x', s=100, label='Centroids')
#######################
plt.scatter(centroid_pca[:, 0], centroid_pca[:, 1], c='red', marker='x', s=100, label='Centroids')
```

The plot was of the unadjusted (unstandardised and unfitted)
centroid locations