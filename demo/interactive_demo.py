###
## Task 3: Interactive demonstration of the cluster_maker package designed for first-year students with no previous knowledge of clustering. 
###

import os 
import sys 
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt 

# Importing from 3 different cluster_maker modules 
from cluster_maker.interface import run_clustering 
from cluster_maker.plotting_clustered import plot_clusters_2d, plot_elbow
from cluster_maker.algorithms import sklearn_kmeans

def print_welcome(): 
    print("=" * 60)
    print("Welcome to the Interactive Clustering Demo!")
    print("=" * 60)
    print("Clustering is the process of grouping similar data points together")
    print("In this demo, we will use the K-means algorithm to cluster a")
    print("dataset of simulated data and visualise the results. \n")
    print("Let's get started!\n")
    
def get_user_choice(prompt, valid_choices): 
    """Helper function to get valid input from the user."""
    while True: 
        choice = input(prompt).strip()
        if choice in valid_choices: 
            return choice 
        print(f"Invalid input. Please choose from: {valid_choices}")

def main(): 
    print_welcome()

    # Define the dataset 
    data_path = "data/difficult_data01.csv"
    if not os.path.exists(data_path): 
        print(f"Error: Could not find the dataset at {data_path}")
        sys.exit(1)

    df = pd.read_csv(data_path)
    feature_cols = df.columns.tolist() # Use all numeric features
    print(f"Dataset loaded successfully from: {data_path}")
    print(f"It contains {len(df)} data points and {len(feature_cols)} features.\n")

    # --- STEP 1: Choose number of clusters ---
    print("--- Step 1: How many clusters (groups) do you want to create? ---")
    print("(Hint: The Elbow Method can help you decide! Try running the demo with k=3 or k=4).")
    k_input = get_user_choice("Enter a number between 1 and 6: ", [str(i) for i in range(1, 7)])
    k = int(k_input)
    
    # --- STEP 2: Choose algorithm ---
    print("\n--- Step 2: Which algorithm would you like to use? ---")
    print("1. 'kmeans' (Manual implementation from scratch)")
    print("2. 'sklearn_kmeans' (Professional implementation from scikit-learn)")
    algo_choice = get_user_choice("Enter 1 or 2: ", ['1', '2'])
    algorithm = "kmeans" if algo_choice == '1' else "sklearn_kmeans"

    # --- STEP 3: Run the clustering ---
    print(f"\n--- Running clustering with k={k} using {algorithm} ---")
    print("Please wait...")
    
    # Use the high-level interface to do everything!
    result = run_clustering(
        input_path=data_path,
        feature_cols=feature_cols,
        algorithm=algorithm,
        k=k,
        standardise=True, # Always a good idea
        random_state=42
    )
    
    print("\nClustering complete!")
    print(f"Silhouette Score: {result['metrics']['silhouette']:.4f}")
    print("(A score closer to 1.0 means the clusters are well-separated and distinct.)\n")

    # --- STEP 4: Plot and explain ---
    print("Generating plot...")
    
    # Use the package's plotting function
    fig, ax = plot_clusters_2d(
        result["data"][feature_cols].to_numpy(), 
        result["labels"], 
        centroids=result["centroids"],
        title=f"Clusters produced by {algorithm} (k={k})"
    )
    
    # Add user guidance
    plt.figtext(0.5, 0.01, 
                "The dots are your data points. The colours show which group they belong to.\n"
                "The red 'X' marks are the centroids (the centre of each group).", 
                ha="center", fontsize=9, style='italic')
    
    plt.show()
    print("Demo complete. Feel free to run the script again with a different k!")

if __name__ == "__main__":
    main()