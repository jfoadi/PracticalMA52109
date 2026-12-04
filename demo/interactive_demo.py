"""A short, guided introduction to clustering with cluster_maker."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

# This lets the demo find the package when run from the project folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from cluster_maker.algorithms import kmeans
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.plotting_clustered import plot_clusters_2d
from cluster_maker.preprocessing import select_features, standardise_features


def ask_choice(prompt, choices):
    "This will repeat a question until the answer is one of the offered choices."
    while True:
        answer = input(prompt).strip().lower()
        if answer in choices:
            return answer
        print("Choose one of: " + ", ".join(choices))


def ask_integer(prompt, minimum, maximum):
    "This will ask for a whole number within the given range."
    while True:
        try:
            answer = int(input(prompt))
        except ValueError:
            print("Please enter a whole number.")
            continue
        if minimum <= answer <= maximum:
            return answer
        print(f"Choose a number from {minimum} to {maximum}.")


def get_data():
    "This will let the student choose the supplied data or a small generated example."
    choice = ask_choice("Data: [1] supplied dataset, [2] synthetic example: ", {"1", "2"})
    if choice == "1":
        data = pd.read_csv(PROJECT_ROOT / "data" / "demo_data.csv")
        features = list(data.select_dtypes(include="number").columns)
    else:
        centres = define_dataframe_structure([
            {"name": "x", "reps": [-4, 0, 4]},
            {"name": "y", "reps": [-2, 4, -2]},
        ])
        data = simulate_data(centres, n_points=150, cluster_std=0.8, random_state=7)
        features = ["x", "y"]
    return data, features


def show_one_result():
    "This will cluster one dataset and show a short summary and plot."
    print("\nClustering groups nearby points based on the features you choose.")
    data, features = get_data()
    print("Available features: " + ", ".join(features))

    if len(features) == 2:
        chosen = features
    else:
        first = ask_integer(f"First feature number (1-{len(features)}): ", 1, len(features))
        second = ask_integer(f"Second feature number (1-{len(features)}): ", 1, len(features))
        while second == first:
            print("Choose a different feature for the second axis.")
            second = ask_integer(f"Second feature number (1-{len(features)}): ", 1, len(features))
        chosen = [features[first - 1], features[second - 1]]

    values = select_features(data, chosen).to_numpy(dtype=float)
    if ask_choice("Standardise the features? [y/n]: ", {"y", "n"}) == "y":
        values = standardise_features(values)
        print("The features now use a similar scale.")

    k = ask_integer("How many groups should K-means find? (2-8): ", 2, 8)
    labels, centres = kmeans(values, k=k, random_state=42)
    counts = [int((labels == group).sum()) for group in range(k)] 
    print(f"\nK-means made {k} groups with {counts} points in each.")
    print("Look at the plot: each colour is a group, and the large markers are its centres.")

    plot_clusters_2d(values, labels, centroids=centres, title="Your K-means groups")
    plt.show()


def main():
    "This will run the short demo again or finish when the student is ready."
    print("Welcome! Try changing the features, scaling, or number of groups to compare the plot.\n")
    while True:
        show_one_result()
        if ask_choice("Try another run? [y/n]: ", {"y", "n"}) == "n":
            print("Thanks for exploring clustering!")
            break
        plt.close("all")


if __name__ == "__main__":
    main()
