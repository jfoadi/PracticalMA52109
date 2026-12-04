###
## Explanation for Task 2
###

### To start of this explanation file for Task 2, I will first list the changes made in order to make cluster_plot.py work as intended

## Lines of code that need changing and reasons for their alterations

# Line 46: Adjustment of X to X_std as the script was not working with the standardised data as intended.
# Line 49: The addition of [::-1] in order to select PC1 and PC2 instead of PC3 and PC4 as it was previously sorted in ascending order.
# Line 53: Changed X_std to Z_reduced so that clustering happened on 2D data. 
# Line 57: Altered c=range(len(labels)) to c=labels as it was assigning colours based on their row rather than their labels. 

## Brief explanation on what was wrong with the original script

# Considering and analysing the code alteration outlined above, the original script did not work the way it was intended as it forgot to use the standardised data that was previously calculated, it then worked with the incorrect components of PC3 and PC4 instead of PC1 and PC2 due to overlooking the order they were sorted into. After this, the 4D data was then clustered instead of 2D data, hence leading to many incorrect information including the plot. Finally, the data was colour coded incorrectly on the plot based on their row as opposed to the intended colour system of their assigned labels. 

## Summary of what the corrected demo script now does

# Taking into consideration the changes made and their reasonings, the final cluster_plot.py takes 4 different data categories and standardises each one to have a 0 mean and a standard deviation of 1. With this data, PCA is carried out with the 2 top components of PC1 and PC2. Next, K means clustering is utilised and applied to this 2D dataset to assign cluster labels and the centroids. This is all presented in a 2D plot as a visual tool.

###
## Explanation for Task 4
###

# Task 4, completed in cluster_experiment.py, carries out a computational experiment to investigate how the dispersion of simulated two-dimensional data affects the area occupied by clusters identified using K-means. Analysing the graph produced, we start to understand how, as the data dispersion increases, as does the cluster area.  