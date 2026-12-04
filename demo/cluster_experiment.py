## computational experiment to investigate how the dispersion of 
## simulated two-dimensional data affects the area occupied by clusters identified using 
## K-means.

from cluster_maker import define_dataframe_structure, simulate_data, select_features, kmeans

# list of dictionaries
lDict = [
    {'name':'a', 'reps':[1, 1, 0, 0]},
    {'name':'b', 'reps':[0, 0, 1, 1]},
    {'name':'c', 'reps':[0, 1, 0, 1]}]

# define dataframe structure
seed_df = define_dataframe_structure(lDict)



