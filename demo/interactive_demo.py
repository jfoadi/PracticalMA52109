# Demo script to test the cluster_maker select_features function.


from cluster_maker import select_features, define_dataframe_structure, simulate_data

# Create a list of dictionaries
lDict = [
    {'name':'a', 'reps':[1, 1, 0, 0]},
    {'name':'b', 'reps':[0, 0, 1, 1]},
    {'name':'c', 'reps':[0, 1, 0, 1]}
]

print(lDict)

# Define the dataframe structure
seed_df = define_dataframe_structure(lDict)
print(seed_df)

# Simulating the data points
dP = simulate_data(seed_df, n_points = 50)
print(dP)

# Testing the select_features function
dP2 = select_features(dP,['a'])     #raises no error
print(dP2)
dP3 = select_features(dP,['label']) #raises KeyError
print(dP3)
dP4 = select_features(dP,'b')       #raises TypeError
print(dP4)
