
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cluster_maker.algorithms import kmeans, sklearn_kmeans
from cluster_maker.data_analyser import (
    calculate_correlation,
    calculate_descriptive_statistics,
)
from cluster_maker.evaluation import (
    compute_inertia,
    silhouette_score_sklearn,
)
from cluster_maker.preprocessing import select_features, standardise_features
from sklearn.decomposition import PCA


# Easy tutorial:
# Use data/demo_data.csv after the first CLI question.
# Use 1,2,3,4 after the second CLI question.
# Use yes after the third CLI question.
# Use 2 after the fourth CLI question.
# Use 3 after the fifth CLI question.


print("\nGreetings, fresher!")
print("This is a clustering demo")

# Load data.
data_path = input("Please enter the path to your CSV file: ")


try:
    df = pd.read_csv(data_path)
except FileNotFoundError:
    print(f"File '{data_path}' was not found. "
        "Please check the address and try again."
    )
    sys.exit(1)

print("\nData loaded successfully!")
print("\nThe first 10 rows of your data:")
print(df.head(10))


# Elementary Data Analysis.
print("\nAvailable numeric features:")

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

for i, col in enumerate(numeric_cols):
    print(f"Column {i + 1}. {col}")

print("\nDescriptive stats:")
print(calculate_descriptive_statistics(df[numeric_cols]))

print("\nCorrelations:")
print(calculate_correlation(df[numeric_cols]))


# PCA
while True:
    choice = input(
        "\nPlease enter the index of the column you want to use, separated by commas: "
    )

    try:
        selected_numbers = [
            int(x.strip()) for x in choice.split(",")
        ]

        if (
            # At least 2 must be chosen.
            len(selected_numbers) < 2
            # set chekcs for unique index.
            or len(set(selected_numbers)) != len(selected_numbers)
            # Cannot be empty or more than the features.
            or any(x < 1 or x > len(numeric_cols) for x in selected_numbers)
        ):
            print("Please select at least two different valid features.")
            continue

        # The numeric columns corresponding to the  selected numbers are here.
        # I have used 1 based indexing as the user i a fresher and may not know.
        # that it actually starts from 0.
        features = [numeric_cols[x - 1] for x in selected_numbers]
        break

    except ValueError:
        print("Invalid input. Please enter numbers separated by commas.")

# Chose a valid subset.
X_df = select_features(df, features)
# Conversion to numpy for cluster_maker usage.
X = X_df.to_numpy(dtype=float)
# No missing values allowed!
if not np.isfinite(X).all():
    raise ValueError("Selected features contain missing or infinite values.")



# Standardisation.
answer = input(
    "\nWould you like to standardise the data? (yes/no): "
).lower()

if answer in ["yes", "y"]:
    X = standardise_features(X)
    print("Data standardised.")

else:
    print("Original feature scales retained.")


# Clustering

print("\nChoose a clustering algorithm:")
print("1. Manual K-means")
print("2. Scikit-learn K-means")

while True:
    algorithm_choice = input("Enter 1 or 2: ")

    if algorithm_choice in ["1", "2"]:
        break

    print("Please stick to the provided options.")



# Enter k
while True:
    try:
        k = int(input("\nHow many clusters would you like? "))

        if 2 <= k < len(X):
            break

        print(f"Please limit the count between 2 and {len(X) - 1}.")

    except ValueError:
        print("Please enter a valid whole number.")


# Clustering Function call.

print("\nRunning clustering...")

if algorithm_choice == "1":

    labels, centroids = kmeans(
        X, k=k, random_state=42
    )

else:

    labels, centroids = sklearn_kmeans(
        X, k=k, random_state=42
    )


# Evaluation.

inertia = compute_inertia(X, labels, centroids)

silhouette = silhouette_score_sklearn(X, labels)

print("\nRESULTS")

print("Number of clusters:", k)
print("Inertia:", round(inertia, 3))
print("Silhouette score:", round(silhouette, 3))

print("\nCluster sizes:")

for cluster in np.unique(labels):
    print(
        f"Cluster {cluster}: {np.sum(labels == cluster)} data points"
    )


# Visualisation

if X.shape[1] > 2:

    print("\nThe data has > two features.")
    print("Using PCA to display the clusters in 2D.")

    pca = PCA(n_components=2)

    X_plot = pca.fit_transform(X)
    centroids_plot = pca.transform(centroids)

else:

    X_plot = X
    centroids_plot = centroids


plt.figure(figsize=(8, 6))

plt.scatter(
    X_plot[:, 0],
    X_plot[:, 1],
    c=labels,
    cmap="viridis",
    s=30
)

plt.scatter(
    centroids_plot[:, 0],
    centroids_plot[:, 1],
    color="red",
    marker="X",
    s=150,
    label="Centroids"
)

plt.xlabel("Feature 1 / Principal Component 1")
plt.ylabel("Feature 2 / Principal Component 2")
plt.title("K-means Clustering Results")
plt.legend()
plt.grid()

plt.show()


print("\nThank you very much for using Cluster Maker!!!")
