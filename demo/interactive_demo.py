


#Printing the intital message 
print('-------------------------')
print('Welcome to cluster maker!')
print('-------------------------')
print('\nThis is a python module designed to for you to test out how clustering works')

print('\nStandardising ensures each feature is of a similar scale so each one has a similar' \
' influence on the clustering')

std = input("Standardise? (y/n): ") #Asks student if they want to standadise or not and takes 
#std = y or n depending


print('\nThe number of clusters is how many groups you want to split the data into')
k = int(input("How many clusters would you like (between 2 and 10)? "))# Asks the student how many
#clusters they want and sets it to k

from cluster_maker.preprocessing import select_features, standardise_features
import pandas as pd 
from cluster_maker.algorithms import sklearn_kmeans
import numpy as np 

#We use the demo data for the students to test with for the first 2 features
df = pd.read_csv("data/demo_data.csv")
X_df = select_features(df,['X1','X2'])
X = X_df.to_numpy(dtype=float)

#Standardises based on the input
if std == 'y':
    X = standardise_features(X)


#Takes input of our data X and students choice of k to find the labels and centroids
labels, centroids = sklearn_kmeans(
    X,
    k=k,
    random_state=100
)


from cluster_maker.evaluation import compute_inertia,silhouette_score_sklearn

#Finds the inertia 
inertia = compute_inertia(
    X,
    labels,
    centroids
)

#Finds the silhouette
silhouette = silhouette_score_sklearn(
    X,
    labels
)

print("\nHere is the information found based on your input:")

#prints some information about the clusters
print(f"Clusters chosen: {k}")
print(f"Inertia: {inertia:.3f}")
print(f"Silhouette score: {silhouette:.3f}")

import matplotlib.pyplot as plt
from cluster_maker.plotting_clustered import plot_clusters_2d

#Here we use the plotting module to for the student to visualise the clusters
plot_clusters_2d(
    X,
    labels,
    centroids=centroids,
    title=f"K-Means Clustering (k={k})"
)

#Gives the option to the student of if they want to see the graph
graph = input('\nWould you like to see a scatter graph of the clusters?(y/n)')
if graph == 'y':
    plt.show()
else:
    exit(0)
