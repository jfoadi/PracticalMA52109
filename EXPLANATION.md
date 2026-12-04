QUESTION 2

1) The first error is on line 46, originally we standardise the data X correctly but then use the unstandardised data for the PCA, I changed X to X_std so it uses the standardised data for 
PCA

2) The second error is on line 50, for PCA we want to keep the components with the most variance
but argsort orders from smallest to biggest, so we end up with the components with the smallest
variance - therefore I changed argsort to have [::-1] on the end so it orders from biggest to smallest and therefore keeps the components with the largest variance

3) The 3rd error is on line 55- originally it performed k means clutering on the standardised
data X_std but not on the reduced version Z_reduced which it should be performed on so i changed
X_std to Z_reduced

4) The 4th error is on line 60 - orignally it coloured the points of each cluster based
on its row number but I have changed it so it colours the points of each cluster
the same colour(based on the label) by changing 'c=range(len(labels))' to 'c=labels'

Overall the script takes an input of a dataset containing 4 features, it then standardises the data, does PCA to reduce the number of features from 4 to 2 and performs k-means clustering.
Finally it plots a 2D scatter graph of the data with the 3 centroids highlighted and the points of each cluster all of the same colour. 



QUESTION 4

The graph shows that average cluster area increases as dispersion increases. Higher dispersion causes data points to spread further from their cluster centres, leading to larger cluster areas. 
This is only a brief experiment with k=3 fixed but the graph is consistant for each dispersion and logically it does make sense that more spread out points should lead to greater cluster areas.