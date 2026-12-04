## A computational experiment to investigate how the dispersion of simulated 
## two-dimensional data affects the area occupied by clusters identified using K-means

# import relevant libraries and modules
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull, QhullError

from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans


if __name__ == "__main__":
    # define the centres of the clusters (-5,0), (0,5), (5,0)
    centres = define_dataframe_structure([{"name": "x", "reps": [-5.0, 0.0, 5.0]}, 
                                          {"name": "y", "reps": [0.0, 5.0, 0.0]}])
    
    # define a range of dispersions (standard deviations) to test
    dispersions = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    # set number of points and repeats for the experiment
    n_points = 300
    n_repeats = 10
    mean_areas = []
    all_run_areas = []

    for dispersion in dispersions: # run the experiment for each dispersion value
        run_areas = []
        for repeat in range(n_repeats): # repeating the experimen n_repeats times to account for randomness in data generation and clustering
            seed = 42 + repeat # to get different data on each repeat, but still reproducible
            data = simulate_data(centres, n_points=n_points, cluster_std=dispersion, random_state=seed,)# generate simulated data with the specified dispersion and number of points
            features = data[["x", "y"]].to_numpy(dtype=float) # prepare the features for clustering
            labels, _ = kmeans(features, k=3, random_state=seed) # perform the clustering using K-means with k=3 clusters

            total_area = 0.0
            for cluster_id in np.unique(labels): # compute the convex hull area for each cluster and sum them up
                points = features[labels == cluster_id] # get the points belonging to the current cluster
                if len(points) < 3:
                    raise ValueError(f"Cluster {cluster_id} has fewer than 3 points; its convex hull area cannot be computed.")
                try:
                    total_area += float(ConvexHull(points).volume) # compute the area of the convex hull for the current cluster and add it to the total area
                except QhullError as error: # handle the case where the convex hull cannot be computed (e.g., if points are collinear)
                    raise ValueError(f"Could not compute the convex hull for cluster {cluster_id}.") from error

            run_areas.append(total_area) # store the total area for this run of the experiment

        # compute the mean and standard deviation of the total areas across all repeats for the current dispersion value
        mean_area = float(np.mean(run_areas))
        area_std = float(np.std(run_areas, ddof=1))
        mean_areas.append(mean_area)
        all_run_areas.append(run_areas)
        print(f"Spread {dispersion:.2f}: mean total cluster area ", f"{mean_area:.2f} +/- {area_std:.2f}")

    # Plot the results of the experiment
    fig, ax = plt.subplots(figsize=(7, 5))
    for dispersion, run_areas in zip(dispersions, all_run_areas): # plot the individual run areas for each dispersion value with a small jitter to avoid overlap (otherwise would all be on the same x value and hard to read)
        x_positions = np.full(n_repeats, dispersion)
        jitter = np.linspace(-0.03, 0.03, n_repeats) 
        ax.scatter(x_positions + jitter, run_areas, alpha=0.6, marker = "x") # scatterplot of the individual run areas with some transparency (alpha=0.6) for better visibility
    ax.plot(dispersions, mean_areas, color="black", marker="o", label="Mean area") # plot the mean areas as a line with markers
    
    ax.set_xlabel("Data dispersion (standard deviation)")
    ax.set_ylabel("Total area of K-means cluster convex hulls")
    ax.set_title("Effect of data dispersion on cluster area")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    plt.show()