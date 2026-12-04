###
### This demo aims to allow the user to generate a dataset with desired number of clusters 
### and then explore what k-mean clustering algorithm does.
###

import numpy as np
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data

def introduction():
    print("""
================================================================================

This is an interactive demo to provide some visual intuition on k-mean clustering algorithm.
K-means clustering algorithm would try to group data points into clusters based on their similarity.

================================================================================

How many clusters would you like your dataset to have? """)

    while True:
        try:
            n = input("Enter a single-digit positive integer: ")

            if 1 <= int(n) <= 9:
                break
            else:
                print("Please enter a single-digit positive integer.")

        except ValueError:
            print("Please enter a valid input.")

    print("""How many clusters would you like the algorithm tries finding?""")

    while True:
        try:
            k = input("Enter a single-digit positive integer: ")

            if 1 <= int(k) <= 9:
                break
            else:
                print("Please enter a single-digit positive integer.")

        except ValueError:
            print("Please enter a valid input.")

    return n, k



def generate_dataset(n):
    rng = np.random.default_rng(42)

    column_specs = [
    {"name": "x", "reps": rng.uniform(-10, 10, n)},
    {"name": "y", "reps": rng.uniform(-10, 10, n)},
    ]

    seed_df = define_dataframe_structure(column_specs)

    df = simulate_data(
        seed_df,
        n_points=100,
        cluster_std=1.0,
        random_state=42
        )
    return df


if __name__ == "__main__":
    introduction()