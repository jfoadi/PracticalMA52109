###
## Task 4
###

# Note: Adapting interactive_demo.py for Task 4 

import matplotlib.pyplot as plt
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans
from scipy.spatial import ConvexHull
from cluster_maker.preprocessing import select_features 

if __name__ == "__main__":
    rdf = define_dataframe_structure([
        {"name": "x", "reps": [-4.0, 0.0, 9.0]},
        {"name": "y", "reps": [-3.0, 2.0, -5.0]},])
    
    spr = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    ar = []

    for s in spr:
        df = simulate_data(rdf, n_points=250, cluster_std=s, random_state=53)
        X = select_features(df, ["x", "y"]).to_numpy(dtype=float)
        labels, centroids = kmeans(X, k=3, random_state=53)

        mean_ar = sum(ConvexHull(X[labels == c]).volume for c in range(3)) / 3
        ar.append(mean_ar)

    plt.plot(spr, ar, color='purple')
    plt.grid(True)
    plt.xlabel("Dispersion")
    plt.ylabel("Mean cluster area")
    plt.title("Effect of Data Dispersion on cluster area")
    plt.show() 