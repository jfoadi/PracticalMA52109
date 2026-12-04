###
## Cluster Difficult
## Katherine Hall - University of Bath
## December 4 2026
###

#Here we are creating an interactive file for the undergrad student to run so they can find out what clustering is.

"""
An introductory, interactive demonstration of cluster_maker.

Run from the project root with:
    python demo/interactive_demo.py
"""

import numpy as np
import matplotlib.pyplot as plt

from cluster_maker.algorithms import kmeans
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.evaluation import compute_inertia, silhouette_score_sklearn
from cluster_maker.plotting_clustered import plot_clusters_2d
from cluster_maker.preprocessing import select_features

###
##Initialising the students choices
###

#different choices for how separated the points are
LAYOUTS = {
    "1": {
        "name": "well separated",
        "centres": [(0, 0), (5, 0), (2.5, 4.5)],
    },
    "2": {
        "name": "closely spaced",
        "centres": [(0, 0), (2.6, 0), (1.3, 2.2)],
    },
    "3": {
        "name": "in a line",
        "centres": [(-4, 0), (0, 0), (4, 0)],
    },
}
#different choices for the spread of the points
SPREADS = {
    "1": (0.35, "small"),
    "2": (0.9, "medium"),
    "3": (1.6, "large"),
}


def ask_choice(prompt, choices):
    """Display numbered choices and return the selected choice key."""
    while True:
        print(prompt)
        for key, description in choices:
            print("  {}. {}".format(key, description))
        answer = input("Choose a number: ").strip()
        if answer in dict(choices):
            return answer
        print("Please enter one of the numbers shown.\n")

###
## Here we are asking the student to make their own selection to generate data and show them how what clustering is.
###

def run_demo():
    print("Welcome to the cluster_maker exploration!")
    print(
        "Clustering is a way to group points that are similar. "
        "You will choose how points are generated and how many groups (clusters) "
        "K-means should try to find. For each of the following questions choose a number to create your own data! \n"
    )

    layout_key = ask_choice(
        "1) How do you want the points arranged? Choose the arrangement of the three groups:",
        [(key, layout["name"]) for key, layout in LAYOUTS.items()],
    )
    spread_key = ask_choice(
        "\n2) How close do you want the points to be? Choose how spread out points are around each group centre:",
        [
            (key, "standard deviation {}; {} spread".format(*spread))
            for key, spread in SPREADS.items()
        ],
    )
    #choosing how many groups of points they want
    k_choices = [
        (str(k), "{} clusters".format(k))
        for k in range(2, 6)
    ]
    k = int(
        ask_choice(
            "\n3) How many 'groups' of points do you want? Choose how many clusters K-means should find:",
            k_choices,
        )
    )

    layout = LAYOUTS[layout_key]
    cluster_std, spread_name = SPREADS[spread_key]
    seed_df = define_dataframe_structure(
        [
            {"name": "x", "reps": [centre[0] for centre in layout["centres"]]},
            {"name": "y", "reps": [centre[1] for centre in layout["centres"]]},
        ]
    )
    data = simulate_data(
        seed_df,
        n_points=180,
        cluster_std=cluster_std,
        random_state=42,
    )

    #keep the known generating groups separate from the features used by K-means.
    X = select_features(data, ["x", "y"]).to_numpy(dtype=float)
    true_labels = data["true_cluster"].to_numpy()
    labels, centroids = kmeans(X, k=k, random_state=42)
    inertia = compute_inertia(X, labels, centroids)
    silhouette = silhouette_score_sklearn(X, labels)

    #plotting the group of data without the kmeans clustering
    plot_clusters_2d(
        X,
        true_labels,
        title="The groups used to generate the points",
    )
    #plotting the data without the kmeans clustering
    plot_clusters_2d(
        X,
        labels,
        centroids=centroids,
        title="K-means result (requested k={})".format(k),
    )
    plt.show()

#explanation to the students on what the results mean
    print("\nSo what has happened?")
    print(
        "You created {} points in three {} groups with {} spread, "
        "then asked K-means to find {} clusters.".format(
            len(X), layout["name"], spread_name, k
        )
    )
    print("K-means found {} groups.".format(len(np.unique(labels))))
    print("Inertia (within-group squared distances): {:.2f}".format(inertia))
    print("Silhouette score (roughly -1 to 1; higher is usually better): {:.2f}".format(
        silhouette
    ))
    print(
        "Why not try changing the spread or the requested number of clusters. "
        "Inertia usually decreases as you ask for more clusters, so compare "
        "it alongside the plot and silhouette score."
    )
    #further explanations of inertia and the silhouette score
    learn_more = ask_choice(
        "\nWould you like to know more about inertia and the silhouette score?",
        [("1", "Yes"), ("2", "No")],
    )
    if learn_more == "1":
        print(
            "\nUnderstanding the scores:\n"
            "Inertia adds up the squared distances from each point to the "
            "centre of its assigned cluster. Lower inertia means points are "
            "closer to their cluster centres, but adding more clusters will "
            "usually lower inertia too.\n"
            "The silhouette score compares how close each point is to its "
            "own cluster with how close it is to the nearest other cluster. "
            "It ranges from -1 to 1: a higher score usually means clearer, "
            "better-separated groups; a score near 0 suggests overlap; a "
            "negative score can mean some points may fit better in another "
            "group."
        )
 

if __name__ == "__main__":
    run_demo()