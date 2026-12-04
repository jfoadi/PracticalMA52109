## An interactive demonstration of the `cluster_maker` package aimed at first-year
## undergraduate students with no previous knowledge of clustering

# Clustering is a technique in data analysis and machine learning, used to group similar data points together based on their features. 
# The `cluster_maker` package provides an interface for performing clustering tasks, including data preprocessing, algorithm selection, evaluation, and visualization.

# Import relevant libraries and modules
import numpy as np
import matplotlib.pyplot as plt

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans
from cluster_maker.plotting_clustered import plot_clusters_2d


if __name__ == "__main__":
    print("Explore how the number of clusters and the spread of the data affect K-means for 100 total data points. The spread controls how scattered the points are.")
    print("The data is generated around three centres; the best value of k is not known in advance.")
    print("Enter nothing to default to k=2,3,4 and a spread of 0.8, or enter your own values in the format k1,k2,k3. The number of clusters must be between 1 and 100, and the spread must be a positive number.")

    # create a DataFrame structure with two features and three centres (-4,0), (0,4), (4,0).
    centres = define_dataframe_structure([{"name": "feature_1", "reps": [-4.0, 0.0, 4.0]},
                                          {"name": "feature_2", "reps": [0.0, 4.0, 0.0]},])

    n_points = 100 # set number of points to generate in total
    while True:
        k_input = input("Enter k values to compare, separated by commas:").strip()
        if not k_input:
            k_values = (2, 3, 4) # default values
            break
        try:
            entered_values = [int(value.strip()) for value in k_input.split(",")] # converting the list to integers
        except ValueError:
            print("Please enter positive whole numbers separated by commas.")
            continue
        if not entered_values or any(k < 1 or k > n_points for k in entered_values): # checking if any k is less than 1 or greater than n_points
            print(f"Each k must be between 1 and {n_points}.")
            continue
        k_values = tuple(dict.fromkeys(entered_values)) # removing duplicates while preserving order
        break

    while True:
        spread_input = input("Enter the data spread (standard deviation; press Enter for 0.8): ").strip()
        if not spread_input:
            cluster_std = 0.8 # default value
            break
        try:
            cluster_std = float(spread_input) # converting the input to a float
        except ValueError:
            print("Please enter a positive number.")
            continue
        if cluster_std <= 0:
            print("The standard deviation must be greater than zero.")
            continue
        break

    # simulate 100 total data points around the centres with some noise (normally distributed with mean 0 and std given by cluster_std)
    data = simulate_data(centres, n_points=n_points, cluster_std=cluster_std, random_state=42,)

    # prepare the same data for each K so the results are comparable
    features = np.asarray(data[["feature_1", "feature_2"]], dtype=float)

    # loop through different values of k (number of clusters) to see how the clustering changes
    for k in k_values:
        print(f"\nRunning K-means with k={k} clusters...")
        # Run K-means clustering with k clusters
        labels, centroids = kmeans(features, k=k, random_state=42)

        # Plot the results of the clustering
        plot_clusters_2d(features, labels, centroids=centroids, title=f"K-means clustering with k={k}",)

    plt.show()

