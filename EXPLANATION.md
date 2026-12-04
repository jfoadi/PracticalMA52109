###
## Task 2
###
#Errors
-Line 46: Z = pca.fit_transform(X) to Z = pca.fit_transform(X_std)
    In line 46, the code was performing the PCA on the original dataset X, instead of running it on the standardised one, X_std. This caused observations with larger variance could of had a greater influence on the principal components. So I had changed the X to X_std to make sure it ran on the standardised data
-Line 51: indices = np.argsort(pca explained_variance_ratio_) to indices = np.argsort(pca.explained_variance_ratio_)[::-1]
    The code uses np.argsort() which would sort the varaince in ascending order, which resulted in the two components with the lowest explained variance being picked. I had add [::-1] to change it to a descending order, so it can select the two components with the largest explained variance. 
-Line 56: labels, centroids = kmeans(X_std, k=3, random_state=42) to labels, centroids = kmeans(Z_reduced, k=3, random_state=42)
    The code used K-means clustering to X_std which contains four features, rather than using the reduced data. I took out X_std and changed it to Z_reduced so that it only being performed on the two principal components rather than the bigger dataset. 
-Line 61: plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=range(len(labels)), cmap='viridis', s=15) to plt.scatter(Z_reduced[:, 0], Z_reduced[:, 1], c=labels, cmap='viridis', s=15) 
    The code uses c=range(len(labels)) which will only assign the color based on order of observation rather than the cluster like we want. I change c to c=labels so the observations within the same cluster all have the same color. 

#Overview of Correct
    After correcting the code, the code will read four numerical features from the given CSV file and then standardises them before then performing the PCA. The code will keep the two principal components with the largest explained variance and then apply K-means clustering with 3 clusters to the reduced dataset. The results are of a scatter-plot with all the observation color coordinated to their specific cluster. 

###
## Task 4
###

Overview: 
We wanted to investigate how the dispersion of simulated two-dimensional data affects the area occupied by clusters identified using K-means. 


Findings:
I created a random dataset that has 100 observations in it and that will contain 3 centers. I had the dispersion ranging from 0.5 to 3 while every other factor remained the same. In order to test the dispersion, I had created a loop that will test each disperion for 10 times at each level of the dispersion. Then I had used both K-means and ConvexHull to assign the cluster then find the area of each cluster. My finding was the mean of cluster area against the dispersion plotted. With the graph as the dispersion got bigger then the mean cluster area was bigger with dispersion of 3 having about an area of 72. 