from cluster_maker.plotting_clustered import (plot_clusters_2d, plot_elbow)
from cluster_maker.algorithms import sklearn_kmeans
from cluster_maker.preprocessing import (standardise_features, select_features)
from cluster_maker.evaluation import elbow_curve
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from itertools import combinations


def prompt_bool(question: str) -> bool:
    """Ask a question that only accepts 'true' or 'false' (any casing)."""
    while True:
        raw = input(f"{question} \n(type 'true' or 'false'): ").strip().lower()
        if raw == "true":
            return True
        if raw == "false":
            return False
        print("Invalid input. Please type only 'true' or 'false'")

def prompt_num(question: str) -> int:
    """Ask the user to enter 1, 2, or 3 and return it as an integer."""
    while True:
        raw = input(f"\n{question} (enter 1, 2, or 3): ").strip()
        if raw in {"1", "2", "3"}:
            return int(raw)
        print("Invalid input. Please enter 1, 2, or 3.")

def main():

    print("This is an interactive demo of clustering")

    #Creation of simulated data with 3 features
    rng = np.random.default_rng(0)
    X = np.hstack([
        rng.normal(loc = (3.5), scale= (1.2), size = 30 ),
        rng.normal(loc = (9), scale= (0.4), size = 30 ),
    ])
    Y = np.hstack([
        rng.normal(loc = (1), scale= (1.2), size = 30 ),
        rng.normal(loc = (4), scale= (0.4), size = 30 ),
    ])
    Z = np.hstack([
        rng.normal(loc = (8), scale= (1.2), size = 30 ),
        rng.normal(loc = (10), scale= (0.4), size = 30 ),            
    ])
    df = pd.DataFrame({
        "X":X,
        "Y":Y,
        "Z":Z,
    })


    unique_pairs = [list(pairs) for pairs in combinations(df.columns, 2)]
    #List of unique feature pair combinations that could be made
    

    #Give user the option to see what happens
    for pair in unique_pairs:
        print(pair)

    
    choice = prompt_num("Choose 1,2 or 3 only corresponding to the pair")


    #Show the impact of standardisation of data on the final output
    stand = "Would you like to standardise your data?"
    #This is a simple standardisation, this will allow them to understand what role standardsing has
    if prompt_bool(stand):
        X_arr = standardise_features(df[unique_pairs[choice-1]].to_numpy())
    else:
        X_arr = df[unique_pairs[choice-1]].to_numpy()

    labels,centroid = sklearn_kmeans(X_arr,k = 3)

    #Show how the optimal number of the elbows is usally chosen and compare
    #to the example output of 3 clusters
    elbow = "Would you like to see an elbow plots of all the pairs"
    if prompt_bool(elbow):
        elbow_inertia = elbow_curve(df[unique_pairs[choice-1]].to_numpy(),list(range(1,8)))
        fig_elbow,_= plot_elbow(list(range(1,8)),[elbow_inertia[val] for val in list(range(1,8))])
        plt.title(f"{unique_pairs[choice-1]}")
        plt.show()

    
    #Plot the k means clustering to visualise what has actually been done
    fig, ax = plot_clusters_2d(X_arr,labels = labels, centroids = centroid)
    plt.title(f"{unique_pairs[choice-1]}")
    plt.show()



    
if __name__ == "__main__":
    main()




