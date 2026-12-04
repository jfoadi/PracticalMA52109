###
## Interactive Demo for cluster_maker
###

import matplotlib.pyplot as plt
import numpy as np

from cluster_maker.dataframe_builder import (
    define_dataframe_structure,
    simulate_data
)
from cluster_maker.algorithms import kmeans
from cluster_maker.evaluation import (
    compute_inertia,
    silhouette_score_sklearn
)
from cluster_maker.plotting_clustered import plot_clusters_2d

def main():
    #Welcome message to the students
    print("Welcome to the interactive demo for cluster_maker!")
    print("This demo will help to guide you through the process of clustering ")
    print("-------------------------------------------------")
    print("Clustering is grouping data points together based on similar observations.")
    print("In this demo, we use K-means clustering, which is assigning observations to the nearest cluster center.")
    print("In this demo, we will go through the basic steps of clustering!!")
    print("-------------------------------------------------")
    #Creates a basic graph with 3 clusters
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": [0, 5, -5]},
        {"name": "y", "reps": [0, 5, 5]}
    ])
#Allows the user the ability to chose the number of obersavtions and freedom to choose to explore
    while True:
        print("\nChoose your clustering settings:")

        #Look at observations between 10 and 100, dispersion, and number of clusters
        try:
            n_points = int(input("Number of observations (10-100): "))
            cluster_std = float(input("Dispersion (e.g. 0.5, 1 or 2): "))
            k = int(input("Number of clusters (2-10): "))

            if not 10 <= n_points <= 100:
                print("Please enter between 10 and 100 observations.")
                continue

            if cluster_std <= 0:
                print("Dispersion must be positive.")
                continue

            if not 2 <= k <= min(10, n_points - 1):
                print("Please choose a valid number of clusters.")
                continue

        except ValueError:
            print("Invalid input. Please enter numerical values.")
            continue
        df = simulate_data(
            seed_df,
            n_points=n_points,
            cluster_std=cluster_std,
            random_state=42
        )

        X = df[["x", "y"]].to_numpy() 
# Shows the user how to apply K-means clustering
        labels, centroids = kmeans(
            X,
            k=k,
            random_state=42
        )
        #Will evaluate the clustering results using inertia and silhouette score
        inertia = compute_inertia(X, labels, centroids)
        print("\nClustering Results")
        print("------------------")
        print(f"Number of clusters requested: {k}")
        print(f"Inertia: {inertia:.2f}")
        print("Inertia measures how spread out points are")
        print("around their assigned cluster centres.")

        if 2 <= len(np.unique(labels)) < len(X):
            silhouette = silhouette_score_sklearn(X, labels)
            print(f"Silhouette Score: {silhouette:.3f}")
            print("When the score is close to 1, then that indicate better clustering.")
        else: 
            print("Silhouette Score: Not applicable.")
        
        #Will plot the clustering results
        fig, ax =plot_clusters_2d(X, labels, centroids =centroids, title=f"K-means: k={k}, dispersion={cluster_std}")
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        plt.show()
        plt.close(fig)

        #Allows the user the choice to try some more or stop the demo
        again = input("\nWould you like to try again with different settings? (y/n): ")

        #Allows the user to end the demo, if choosing not to
        if again.strip().lower() not in ["yes", "y"]:
            print("Thank you for using the interactive demo for cluster_maker!")
            break

if __name__ == "__main__":
    main()

