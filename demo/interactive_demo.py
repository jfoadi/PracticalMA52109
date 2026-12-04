###
## cluster_maker: interactive clustering demonstration
## MA52109 - Practical Task 03
##
## An educational demonstration of K-means clustering for beginners.
## Users can investigate how dispersion and the choice of k affect
## the quality of clustering.
###

import numpy as np
import matplotlib.pyplot as plt

# Import functions from four different modules of cluster_maker.
from cluster_maker.dataframe_builder import (
    define_dataframe_structure,
    simulate_data,
)
from cluster_maker.algorithms import kmeans
from cluster_maker.evaluation import (
    compute_inertia,
    silhouette_score_sklearn,
)
from cluster_maker.plotting_clustered import plot_clusters_2d

def get_integer(prompt, minimum, maximum):
    """Request an integer within a specified range."""

    # Repeat the prompt until the user provides a valid integer.
    while True:
        try:
            value = int(input(prompt))

            # Restrict the input to the permitted range.
            if minimum <= value <= maximum:
                return value

        except ValueError:
            # Prevent the program from crashing if the user enters
            # text or another value that cannot be converted to an integer.
            pass

        print(f"Please enter an integer between {minimum} and {maximum}.")

def get_float(prompt, minimum, maximum):
    """Request a numerical value within a specified range."""

    # Unlike the number of clusters, dispersion can take decimal values.
    while True:
        try:
            value = float(input(prompt))

            if minimum <= value <= maximum:
                return value

        except ValueError:
            # Handle invalid numerical inputs.
            pass

        print(f"Please enter a number between {minimum} and {maximum}.")

def main():
    """Run the interactive clustering demonstration."""

    # Introduce the basic concepts without assuming prior knowledge of clustering or unsupervised machine learning.
    print("\nWelcome to the interactive clustering demonstration!")
    print("Clustering means grouping similar observations together.")
    print("K-means assigns observations to their nearest cluster centre.")
    print("These cluster centres are called centroids.")

    # Allow multiple experiments without restarting the program.
    while True:

        # Step 1: Generate a simulated dataset

        print("\n--- Step 1: Generate a dataset ---")

        # The number of generating groups is chosen independently of the number of clusters that K-means will later identify.
        n_clusters = get_integer(
            "How many groups should the dataset contain (2-6)? ",
            2, 6
        )

        print("Dispersion controls how spread out the observations are.")
        print("Small values produce compact groups.")
        print("Large values may cause groups to overlap.")

        # Dispersion represents the standard deviation of the Gaussian noise added around each generating cluster centre.
        cluster_std = get_float(
            "Choose the dispersion (0.2-4.0): ",
            0.2, 4.0
        )

        # Generate equally spaced angles between 0 and 2*pi radians.
        # endpoint=False avoids duplicating the first centre at 2*pi.
        angles = np.linspace(
            0, 2 * np.pi, n_clusters, endpoint=False
        )

        # Arrange the generating centres on a circle of radius 5.
        # Using sine and cosine allows the number of centres to change dynamically according to the user's choice.
        # Convert the NumPy arrays to lists to match the expected input format of define_dataframe_structure().
        column_specs = [
            {"name": "x", "reps": (5 * np.cos(angles)).tolist()},
            {"name": "y", "reps": (5 * np.sin(angles)).tolist()},
        ]

        # Create a seed DataFrame containing one row per generating cluster and one column per numerical feature.
        seed_df = define_dataframe_structure(column_specs)

        # Simulate 300 observations around the generating centres.
        # Keep the sample size fixed so that users can investigate the effects of dispersion and k without changing sample size.
        # A fixed random state makes the simulation reproducible.
        data = simulate_data(
            seed_df,
            n_points=300,
            cluster_std=cluster_std,
            random_state=42
        )

        # Extract only the numerical features for clustering.
        # K-means expects a NumPy array rather than a DataFrame.
        X = data[["x", "y"]].to_numpy()

        # Store the original generating labels for visual comparison.
        # These labels must not be included in X because clustering is an unsupervised learning method.
        true_labels = data["true_cluster"].to_numpy()

        # Step 2: Perform K-means clustering

        print("\n--- Step 2: Perform K-means clustering ---")
        print("The value of k tells K-means how many clusters to find.")
        print("Try choosing a value different from the number of true groups.")

        # Allow users to investigate under-clustering and over-clustering by choosing a k different from the number of generating groups.
        k = get_integer(
            "How many clusters should K-means identify (2-8)? ",
            2, 8
        )

        # Apply the manual K-means implementation from cluster_maker.
        # The algorithm repeatedly assigns observations to their nearest centroid and updates centroids using the mean of assigned points.
        # The returned labels describe cluster membership, while centroids contain the coordinates of the estimated cluster centres.
        labels, centroids = kmeans(X, k=k, random_state=42)

        # Step 3: Evaluate clustering quality

        print("\n--- Step 3: Evaluate the results ---")

        # Inertia is the within-cluster sum of squared Euclidean distances.
        # It measures how compact the fitted clusters are.
        inertia = compute_inertia(X, labels, centroids)

        print(f"Inertia: {inertia:.2f}")
        print("Inertia measures the total squared distance of points")
        print("from their assigned centroids.")
        print("Lower inertia indicates more compact fitted clusters,")
        print("but increasing k generally reduces inertia.")

        # Inertia alone is not sufficient for choosing the best k, since increasing k generally reduces within-cluster distances.
        # The silhouette score additionally considers the separation between clusters as well as their internal cohesion.
        try:
            silhouette = silhouette_score_sklearn(X, labels)

            print(f"\nSilhouette score: {silhouette:.3f}")
            print("The silhouette score ranges from -1 to 1.")
            print("Values closer to 1 indicate better separated clusters.")
            print("Values near 0 indicate overlapping clusters.")
            print("Negative values can indicate poor cluster assignments.")

        except ValueError:
            # The silhouette score is undefined for certain clustering results, such as when only one distinct cluster is identified.
            # Handle this without terminating the demonstration.
            print("Silhouette score is unavailable for this result.")

        # Provide feedback based on the relationship between the number of generating groups and the number of fitted clusters.
        if k < n_clusters:
            print("\nYou selected fewer clusters than the true number of groups.")
            print("Some original groups may have been merged.")

        elif k > n_clusters:
            print("\nYou selected more clusters than the true number of groups.")
            print("Some original groups may have been split.")

        else:
            # Matching the true number of groups does not guarantee correct clustering, particularly when groups overlap or the initial centroids are poorly positioned.
            print("\nYour chosen k matches the true number of groups.")
            print("However, overlapping groups may still be difficult to separate.")

        # Step 4: Visualise and compare the results

        print("\n--- Step 4: Visualise the results ---")
        print("Compare the original groups with the clusters found by K-means.")
        print("Cluster label numbers may differ between the two plots.")
        print("Focus on the grouping of observations rather than their colours.")

        # Plot the simulated observations using their original labels.
        # This provides a reference against which the fitted clustering results can be compared.
        fig_true, ax_true = plot_clusters_2d(
            X,
            true_labels,
            title=f"Original groups: {n_clusters}, dispersion = {cluster_std}"
        )

        # Plot the same observations using the labels estimated by K-means.
        # Include the fitted centroids to show the centres of the clusters.
        fig_fitted, ax_fitted = plot_clusters_2d(
            X,
            labels,
            centroids=centroids,
            title=f"K-means clustering: k = {k}"
        )

        # Use identical axis limits so that differences between the two plots reflect clustering rather than different plot scales.
        ax_fitted.set_xlim(ax_true.get_xlim())
        ax_fitted.set_ylim(ax_true.get_ylim())

        # Ensure one unit on the x-axis has the same visual length as one unit on the y-axis to preserve spatial relationships.
        ax_true.set_aspect("equal", adjustable="box")
        ax_fitted.set_aspect("equal", adjustable="box")
        
        # Cluster labels are discrete integers rather than continuous values.
        # Display only the actual cluster labels on each colour bar.
        fig_true.axes[-1].set_yticks(np.unique(true_labels))
        fig_fitted.axes[-1].set_yticks(np.unique(labels))

        print("Close both plot windows to continue.")
        plt.show()

        # Close the figures to avoid accumulating unused figures when the user performs multiple experiments.
        plt.close(fig_true)
        plt.close(fig_fitted)

        # Step 5: Repeat or exit the demonstration

        # Validate the user's response before starting another experiment.
        while True:
            again = input(
                "\nWould you like to try different settings (y/n)? "
            ).strip().lower()

            if again in ("y", "n"):
                break

            print("Please enter y or n.")

        # Exit the main loop if the user does not wish to continue.
        if again == "n":
            print("\nThank you for exploring K-means clustering!")
            break

if __name__ == "__main__":
    main()