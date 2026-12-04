from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from cluster_maker.dataframe_builder import define_dataframe_structure, simulate_data
from cluster_maker.algorithms import kmeans

SPREADS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]
N_SEEDS = 20
N_POINTS = 300
K = 3

def make_points(spread, seed):
    column_specs = [
        {"name": "x", "reps": [0, 5, -5]},
        {"name": "y", "reps": [0, 5, -5]},
    ]
    seed_df = define_dataframe_structure(column_specs)
    data = simulate_data(seed_df, n_points=N_POINTS, cluster_std=spread, random_state=seed)
    return data[["x", "y"]].to_numpy()

def cluster_areas(X, labels):
    areas = []
    for label in np.unique(labels):
        pts = X[labels == label]
        if len(pts) >= 3:
            areas.append(ConvexHull(pts).volume)
    return areas

def run_regression(spreads, areas):
    X = np.array(spreads).reshape(-1, 1)
    y = np.array(areas)
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    mse = mean_squared_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    return model.coef_[0], model.intercept_, mse, r2

def main():
    all_areas = []
    for spread in SPREADS:
        spread_areas = []
        for seed in range(N_SEEDS):
            X = make_points(spread, seed)
            labels, _ = kmeans(X, k=K, random_state=seed)
            areas = cluster_areas(X, labels)
            spread_areas.extend(areas)
        all_areas.append(np.mean(spread_areas))

    slope, intercept, mse, r2 = run_regression(SPREADS, all_areas)

    print(f"Regression results: slope={slope:.4f}, intercept={intercept:.4f}, MSE={mse:.4f}, R^2={r2:.4f}")

    plt.scatter(SPREADS, all_areas, label="Mean Cluster Areas")
    plt.plot(SPREADS, slope * np.array(SPREADS) + intercept, color='red', label="Linear Regression")
    plt.xlabel("Spread")
    plt.ylabel("Mean Cluster Area")
    plt.title("Cluster Area vs Spread")
    plt.legend()
    plt.savefig("demo/cluster_experiment.png")
    plt.show()

if __name__ == "__main__": 
    main()