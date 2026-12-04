from cluster_maker.preprocessing import standardise_features
from cluster_maker.algorithms import kmeans
from cluster_maker.evaluation import compute_inertia
from cluster_maker.plotting_clustered import plot_clusters_2d
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
import matplotlib.pyplot as plt
import pandas as pd

print(" Interactive Clustering Demo")
print()
print(" For students learning clustering")
print()
print("This program introduces the basic ideas behind clustering.")
print(" This demo will:")
print("- Read a data set from a CSV file")
print("- Standardise the features")
print("- Put the data into groups of similar observations (clusters) using K-means clustering")
print()
print("Try different values of k to see how the number of clustrs effects the results. ")

k = int(input("Enter the number of clusters (k): "))
standardise = input("Standardise features? (y/n): ").strip().lower() == 'y'
df = pd.read_csv("data/demo_data.csv")
X = df.select_dtypes(include="number").iloc[:, :2].to_numpy()

if standardise:
    X = standardise_features(X)  

labels, centroids = kmeans(X, k=k, random_state=42)


inertia = compute_inertia(X, labels, centroids)

print(f"Clusters chosen: {k}")
print(f"Standardisation applied: {standardise}")
print(f"Inertia: {inertia:.2f}")

fig, ax = plot_clusters_2d(
    X,
    labels,
    centroids=centroids,
    title=f"K-Means Clustering (k={k}, standardise={standardise})"
)
plt.show()

