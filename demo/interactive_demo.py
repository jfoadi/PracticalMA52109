"Interactive undergraduate tool for understanding clustering "
from __future__ import annotations

import matplotlib.pyplot as plt

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.preprocessing import select_features, standardise_features
from cluster_maker.algorithms import kmeans
from cluster_maker.plotting_clustered import plot_clusters_2d


def main() -> None:
    print("Let's look into how K-means finds groups ('clusters') in 2D data.")
    print("We have 3 hidden groups centred around (-40, -2), (0, 4), and (50, -1).")
    print("Notice that 'x' is 10x wider than 'y' so you can test standardisation!\n")

    # 1. Generate synthetic 2D data using dataframe_builder
    seed_df = define_dataframe_structure([
        {"name": "x", "reps": [-40.0, 0.0, 50.0]},
        {"name": "y", "reps": [-2.0, 4.0, -1.0]},
    ])
    df = simulate_data(seed_df, n_points=180, cluster_std=0.8, random_state=42)

    # 2. Interactive menu loop
    while True:
        print("\n--- K-Means Clustering Menu ---")
        raw_k = input("Enter number of clusters k (2 to 8), or 'q' to quit : ").strip().lower()
        if raw_k == "q":
            print("Goodbye!")
            break

        # Validate k
        if raw_k == "":
            k = 3
        else:
            try:
                k = int(raw_k)
                if not (2 <= k <= 8):
                    print("Please choose a whole number between 2 and 8.")
                    continue
            except ValueError:
                print("Invalid entry. Type a whole number (e.g. 3) or 'q' to quit.")
                continue

        # Ask whether to standardise features first
        std_choice = input("Standardise features so 'x' and 'y' have equal scale? [Y/n]: ").strip().lower()
        use_std = std_choice != "n"

        # 3. Preprocess, cluster, and plot
        X = select_features(df, ["x", "y"]).to_numpy(dtype=float)
        if use_std:
            X = standardise_features(X)
            print("-> Standardised features to zero mean and unit variance.")
        else:
            print("-> Using raw unstandardised features ('x' dominates distance).")

        labels, centroids = kmeans(X, k=k, random_state=42)
        print(f"-> Assigned {len(X)} points into k={k} clusters.")

        fig, ax = plot_clusters_2d(
            X,
            labels,
            centroids=centroids,
            title=f"K-means Clustering (k={k}, standardise={use_std})",
        )
        plt.show()
        plt.close(fig)


if __name__ == "__main__":
    main()