###
## cluster_maker: interactive demo for first-year students
## MA52109 Practical - Task 3
##
## WHAT IS CLUSTERING?
## Clustering puts data points into groups (clusters) so that points
## in the same group are close to each other. Nobody tells the computer
## what the groups are: it has to find them from the data alone.
##
## WHAT DOES THIS DEMO DO?
## 1. You create a dataset made of a few "groups" of points.
## 2. You choose whether to standardise the data.
## 3. You choose k, the number of clusters K-means should look for.
## 4. You see the clusters found, and some numbers that measure how good they are.
## 5. You can draw an "elbow curve", which helps to choose k.
##
## Modules of cluster_maker used:
##  - dataframe_builder  : create the dataset
##  - preprocessing      : select and standardise the features
##  - algorithms         : K-means clustering
##  - evaluation         : inertia, silhouette score, elbow curve
##  - plotting_clustered : plots of clusters and of the elbow curve
##
## Run from the project root with:
##     python demo/interactive_demo.py
## (close each plot window to carry on)
###

import numpy as np
import matplotlib.pyplot as plt

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.preprocessing import select_features, standardise_features
from cluster_maker.algorithms import kmeans
from cluster_maker.evaluation import compute_inertia, silhouette_score_sklearn, elbow_curve
from cluster_maker.plotting_clustered import plot_clusters_2d, plot_elbow
#all of these 5 above are modules of cluster_maker


# Seed for reproducibility: same choices -> same results
#if there is no seed set, the random number generator will give different results each time the program is run
SEED = 42 #this is a random seed, any number can be used, but the same number must be used to get the same results each time the program is run


def ask_number(question, smallest, largest, default):
    """
    Ask the user for a whole number between smallest and largest.
    Pressing Enter gives the default value.
    Wrong answers (letters, numbers out of range) are asked again,
    so the program never crashes because of a typing mistake.
    """
    while True:
        answer = input(f"{question} ({smallest}-{largest}, Enter = {default}): ")
        # Enter on its own: use the default
        if answer.strip() == "":
            return default
        # Try to turn the text into an integer
        try:
            number = int(answer)
        except ValueError:
            print("That is not a whole number, please try again.")
        else: 
              #Check that the number is in the allowed range
            if smallest <= number <= largest:
                return number 
            print(f"Please type a number between {smallest} and {largest}.")
        
        # f-string: the f before the quotes lets us put variables inside { }.
        # Python replaces {smallest}, {largest} and {default} with their values,


def ask_yes_no(question):
    """Ask a yes/no question. Returns True for yes and False for no."""
    while True:
        answer = input(f"{question} (y/n): ").strip().lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please type y or n.")


if __name__ == "__main__":

    print("=" * 60)
    print(" Welcome! Let's learn about clustering with K-means.")
    print("=" * 60)

    ###
    ## STEP 1: create a dataset
    ###
    print("\nSTEP 1: create your data")
    print("Your data will be made of 'groups' of points.")
    print("Each group is one TRUE group. Later we check if K-means finds them.")

    n_groups = ask_number("How many groups (true groups)?", 2, 5, 3)
    spread = ask_number(
        "How spread out should the groups be? 1 = tight, 5 = very spread out",
        1, 5, 1,
    )

    # Centres of the groups: placed along a diagonal line, 5 units apart.
    # Each dictionary is one column (feature); 'reps' lists one value per group.
    centres_x = [5.0 * i for i in range(n_groups)]
    centres_y = [5.0 * i for i in range(n_groups)]
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": centres_x},
        {"name": "y", "reps": centres_y},
    ])
    print("\nThe centres of your groups are:")
    print(seed_df)

    # Simulate 100 points per group, with Gaussian noise around each centre.
    #noise is added to make the data more realistic, otherwise every point in a group would sit exactly on the group's centre.
    # cluster_std is the standard deviation of the noise (the spread).
    data = simulate_data(
        seed_df,
        n_points=100 * n_groups,
        cluster_std=float(spread),
        random_state=SEED,
    )
    print("\nFirst 5 rows of your data ('true_cluster' is the true group):")
    print(data.head())

    # Plot the TRUE groups, so we know the right answer
    X_raw = data[["x", "y"]].to_numpy()
    plot_clusters_2d(X_raw, data["true_cluster"].to_numpy(),
                     title="TRUE groups (K-means cannot see these colours)")
    print("\nLook at the plot of the true groups, then close it to continue.")
    plt.show()

    ###
    ## STEP 2: prepare the data (preprocessing)
    ###
    print("\nSTEP 2: prepare the data")
    # Keep only the features used for clustering (not 'true_cluster'!)
    X_df = select_features(data, ["x", "y"])
    X = X_df.to_numpy(dtype=float)

    print("Standardising gives every feature mean 0 and standard deviation 1, so that no feature dominates just because its numbers are bigger.")
    if ask_yes_no("Do you want to standardise the data?"):
        X = standardise_features(X)
        print("Data standardised.")
    else:
        print("Data left as they are.")

    ###
    ## STEP 3: K-means clustering (repeat as many times as you like)
    #you decide how many clusters you do
    ###
    print("\nSTEP 3: K-means clustering")
    print("K-means needs to be told k, the number of clusters to look for.")
    print("It starts from k random centres and repeats two steps:")
    print("  - give each point to its nearest centre;")
    print("  - move each centre to the mean of its points;")
    print("until the centres stop moving.")

    try_again = True
    while try_again:
        print(f"\nHint: you made {n_groups} groups. Try that k first, then other values!")
        k = ask_number("Choose k", 1, 8, n_groups)

        # Run the K-means algorithm of cluster_maker
        labels, centroids = kmeans(X, k=k, random_state=SEED)

        # Number of points in each cluster
        print(f"\nPoints in each cluster: {np.bincount(labels)}")

        # Inertia: sum of squared distances of the points from their centroid.
        # Smaller inertia = tighter clusters.
        inertia = compute_inertia(X, labels, centroids)
        print(f"Inertia = {inertia:.2f}  (smaller means tighter clusters)")

        # Silhouette score: between -1 and 1. Close to 1 = well separated clusters.
        # It needs at least 2 clusters, so we catch the error for k = 1.
        try:
            score = silhouette_score_sklearn(X, labels)
            print(f"Silhouette score = {score:.3f}  (close to 1 is good)")
        except ValueError:
            print("Silhouette score needs at least 2 clusters.")

        # Plot the clusters found. Black-edged hexagons are the centroids.
        plot_clusters_2d(X, labels, centroids=centroids,
                         title=f"Clusters found by K-means with k = {k}")
        print("Look at the plot, then close it to continue.")
        plt.show()

        try_again = ask_yes_no("\nDo you want to try another value of k?")

    ###
    ## STEP 4: the elbow method
    ###
    print("\nSTEP 4: how to choose k when we do NOT know the true groups")
    print("We run K-means for k = 1, 2, ..., 8 and plot the inertia.")
    print("Inertia always goes down when k grows, but after the best k")
    print("it only goes down a little. The bend (the 'elbow') suggests the best k.")
    if ask_yes_no("Do you want to see the elbow curve?"):
        k_values = list(range(1, 9))
        inertias = elbow_curve(X, k_values, random_state=SEED)
        for k in k_values:
            print(f"  k = {k}: inertia = {inertias[k]:.2f}")
        plot_elbow(k_values, [inertias[k] for k in k_values])
        print(f"Can you see the elbow at k = {n_groups}? Close the plot to finish.")
        plt.show()

    ###
    ## Summary
    ###
    print("\nWhat we learned:")
    print(" - K-means always finds k clusters, even if k is wrong: check the results!")
    print(" - Spread-out groups overlap and are harder to separate.")
    print(" - Inertia, the silhouette score and the elbow curve help to choose k.")
    print("Goodbye!")