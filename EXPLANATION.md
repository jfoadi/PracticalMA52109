## For cluster_plot to work properly I had to make 4 changes in the file to ensure that the dimensionality reduction works as intended.

## 1st error) Initially the variable pca had assigned the number 4. This is incorrect because the number of principle components are infact 2 as shown in the comments above the code. This error is located at line 46. 

## 2nd error) Secondly the pca transform was not initially done to the correct variable X_std which is the standardized data, instead it was done to the variable X the pandas dataframe which was corrected. This error is located at line 48.

## 3rd error) A new variable Z_reduced was defined as the principle components which is part of the dimensionality reduction, however this variable Z_reduced was not taken into account when calculating the kmeans clustering. Therefore I changed X_std in kmeans to Z_reduced instead. This error is located at line 56.

## 4th error) The 4th error was in the plot generation where the coloring was not previously set to match the cluster membership, changed c=len(range(labels)) to c=labels to fix the problem. This error is located at line 61.

## Summary) The package is initiated by introducing a set of modules into the script. The purpose of the file is to produce a kmeans clustering package using 3 clusters. This is done by introducing a pandas dataframe using the read.csv command which leads to producing variable X using X_1,X_2,X_3,X_4 and transforms this into numpy array. then using standardise features we standardise X into X_std. alongisde this we perform pca on the desired number of components which are 2 and define new variable Z used to transform X_std into. further the script selects the principle components with defined clusters using kmeans and then proceeds to produce a plot of the cluster where the dimensionality has been reduced. 

# Comparing the plots of the original script to the corrected script. the old script generated the 3 centroids but they were not close to accurate when compared to the scattered data on the diagram. 2 of the centroids were way off the scatterplot and only the third one was an accurate representation of the cluster in the diagram.
# The corrected script demonstrates how clustering should occur with centroids marked at almost the center of each set of scattered data.

## what was wrong with the original script: the variable pca had n_components=4 which indicates that the script would not reduce the dimensionality to 2. the variable Z had not accounted for the standardised X (X_std) which caused the wrong components to be rotated. Also Kmeans was ran under the standardized X variable rather than the variable Z which had reduced dimensionality. The colouring of the clusters was also corrected in the plotting functions.