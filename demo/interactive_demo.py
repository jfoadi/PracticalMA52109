###
## cluster_maker: interactive demo for beginners
## University of Bath
## November 2026
##
## This program introduces students to K-means clustering.
## Users can generate data, change clustering parameters
## and visualise how their choices affect the results.
## 
## This is a simple demonstration of the cluster_maker package
###

import matplotlib.pyplot as plt

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans
from cluster_maker.plotting_clustered import plot_clusters_2d
from cluster_maker.evaluation import silhouette_score_sklearn


def get_input(prompt, minimum, maximum, dtype=int):
    """
    Request and validate numerical input from the user.
    """
    while True:
        try:
            value = dtype(input(prompt))

            # Check whether the input is within the permitted range
            if minimum <= value <= maximum:
                return value

            print(f"Please enter a value between {minimum} and {maximum}.")

        except ValueError:
            print("Invalid input. Please enter a number.")


def main():
    """
    Demonstrate clustering using user-defined synthetic data.
    """
    print("\nWelcome to the interactive clustering demo!")
    print("-------------------------------------------")
    print("Clustering is a method of grouping similar data points together.")
    print("K-means groups points based on their distance from cluster centres.")
    print("These centres are called centroids.")

    while True:
        # Allow the user to choose the number of groups of data points to generate
        print("\nStep 1: Generate some data")

        n_groups = get_input(
            "How many groups of data points would you like to generate (2-5)? ", 2, 5
        )

        # Allow the user to control how closely grouped the points are
        print("\nA smaller spread produces tighter groups.")
        print("A larger spread makes the groups more likely to overlap.")

        spread = get_input(
            "Choose the spread of the data (0.1-5): ", 0.1, 5, float
        )

        # Define the centres of the generated groups
        column_specs = [
            {"name": "x", "reps": [5.0 * i for i in range(n_groups)]},
            {"name": "y", "reps": [5.0 * (i % 2) for i in range(n_groups)]},
        ]

        # Generate 150 observations around the group centres
        seed_df = define_dataframe_structure(column_specs)
        data = simulate_data(
            seed_df, n_points=150, cluster_std=spread, random_state=42
        )

        # Convert the numerical features into a NumPy array
        X = data[["x", "y"]].to_numpy(dtype=float)

        print("\nStep 2: Apply K-means clustering")
        print("K-means requires us to specify how many clusters to find.")
        print("This does not have to match the number of generated groups.")

        k = get_input(
            "How many clusters should K-means find (2-8)? ", 2, 8
        )

        # Apply K-means to the generated data
        labels, centroids = kmeans(X, k=k, random_state=42)

        print("\nStep 3: Understand your results")

        # Calculate a measure of cluster separation
        score = silhouette_score_sklearn(X, labels)

        print(f"Silhouette score: {score:.3f}")
        print("This score measures how well the clusters are separated.")
        print("A score closer to 1 generally indicates better separation.")

        # Display the number of observations in each cluster
        for i in range(k):
            print(f"Cluster {i}: {(labels == i).sum()} points")

        # Plot the clustered observations and their centroids
        fig, ax = plot_clusters_2d(
            X, labels, centroids=centroids,
            title=f"K-means clustering (k={k}, spread={spread})"
        )

        ax.set_xlabel("Feature x")
        ax.set_ylabel("Feature y")

        print("\nEach colour represents a different cluster.")
        print("The hexagonal markers represent the cluster centres.")
        print("Close the plot to continue.")

        plt.show()
        plt.close(fig)

        # Encourage students to explore different parameters
        print("\nTry changing the spread or the number of clusters.")
        choice = input("Would you like to try again (y/n)? ").strip().lower()

        if choice != "y":
            print("Thank you for exploring clustering!")
            break


if __name__ == "__main__":
    main()