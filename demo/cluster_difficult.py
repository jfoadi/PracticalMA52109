"""
Demonstration of the grid-based clustering algorithm on difficult datasets. 
"""

import os 
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from cluster_maker.algoritms import grid_clustering
from cluster_maker.preprocessing import select_features, standardise_features
from cluster_maker .plotting_clustered import plot_clusters_2d

def main():
    print("=" * 60)
    print("Grid-Based Clustering on Difficult Datasets")
    print("=" * 60)

    datasets = ["difficult_data01.csv", "difficult_data02.csv"]
    os.makedirs("demo_output", exist_ok=True)
    
    for dataset in datasets:
        data_path = f"data/{dataset}"
        if not os.path.exists(data_path):
            print(f"Error: {data_path} not found.")
            continue
            
        print(f"\nProcessing {dataset}...")
        df = pd.read_csv(data_path)
        
        feature_cols = df.columns[:2].tolist()
        X = select_features(df, feature_cols).to_numpy(dtype=float)
        X_scaled = standardise_features(X)
        
        labels, centroids = grid_clustering(X_scaled, grid_size=0.3, min_points=2)
        
        num_clusters = len(np.unique(labels))
        print(f"Found {num_clusters} clusters.")
        
        fig, ax = plot_clusters_2d(
            X_scaled, 
            labels, 
            centroids=centroids, 
            title=f"Grid Clustering: {dataset} ({num_clusters} clusters)"
        )
        
        plot_filename = f"demo_output/{dataset.replace('.csv', '_grid_clusters.png')}"
        fig.savefig(plot_filename, dpi=150)
        plt.close(fig)
        print(f"Plot saved to {plot_filename}")

    print("\nDemonstration complete!")

if __name__ == "__main__":
    main()
    