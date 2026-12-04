## For cluster_plot to work properly I had to make 4 changes in the file to ensure that the dimensionality works as intended.

## 1st error) Initially the variable pca had assigned the number 4. This is incorrect because the number of principle components are infact 2 as shown in the comments above the code.

## 2nd error) Secondly the pca transform was not initially done to the correct variable X_std which is the standardized data, instead it was done to the variable X the pandas dataframe which was corrected.

## 3rd error) A new variable Z_reduced was defined as the principle components which is part of the dimensionality reduction, however this variable Z_reduced was not taken into account when calculating the kmeans clustering. Therefore I changed X_std in kmeans to Z_reduced instead.

## 4th error) The 4th error was in the plot generation where the coloring was not previously set to match the cluster membership, changed c=len(range(labels)) to c=labels to fix the problem.