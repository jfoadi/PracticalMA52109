from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data


#This chooses our 3 centroids
seed_df = define_dataframe_structure([
    {"name": "x", "reps": [0, 5, 20]},
    {"name": "y", "reps": [0, 10, 20]}
])

#These will be our different options for dispersion (standard deviation of noise around clusters)
dispersion_options = [0.5, 1.0, 1.5, 2.0, 2.5]

#Creates some empty lists ready to be used later
areas = []
average_areas = []


#Loops through the different dispersion options
for dispersion in dispersion_options:

        #Uses the simulate_data function to generate 100 points around the clusters with
        #the various dispersions

        df = simulate_data(
        seed_df,
        n_points=100,
        cluster_std=dispersion,
        random_state=100
    )

        #This converts the dataframe columns to an array and does k means for k=4
        X = df[["x", "y"]].to_numpy()


        from cluster_maker.algorithms import kmeans

        labels, centroids = kmeans(
         X,
        k=3,
        random_state=100
)

        from scipy.spatial import ConvexHull

        
        #For each cluster we calculate the areas using convex hull
        for cluster in range(3):
            #Just selects the points only belonging to current cluster
            cluster_points = X[labels == cluster]

            hull = ConvexHull(cluster_points)
            #Storing the cluster area 
            areas.append(hull.volume)


        import numpy as np 

        #Here we compute the average area across each cluster for this paticualar dispersion value
        mean_area = np.mean(areas)

        #Storing mean area
        average_areas.append(mean_area)

#This plots the areas against the different dispersion options
import matplotlib.pyplot as plt
plt.plot(
    dispersion_options,
    average_areas,
    marker="o"
)

plt.xlabel("Cluster dispersion")
plt.ylabel("Average Cluster Area")
plt.title("Effect of Dispersion on Cluster Area")
plt.show()