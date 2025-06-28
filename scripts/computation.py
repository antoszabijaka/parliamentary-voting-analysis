import pandas as pd
import numpy as np

pd.set_option('future.no_silent_downcasting', True)
file_path = "voting_data.csv"

dtype_dictonary = {
    "Diputado": "string",
    **{f"Głosowanie {i}": "category" for i in range(1, 6055)}
}

votes_numerical = {
    "Sí": 1,
    "No": 0,
    "Abstención": -1,
    "No vota": -2,
    np.nan: -3
}


def filter_matrix(threshold=0.0002):
    global voting_matrix, df
    total_votes = voting_matrix.shape[1]
    missing_votes = np.sum(voting_matrix == -3, axis=1)
    mask = missing_votes / total_votes > threshold
    voting_matrix = voting_matrix[~mask]
    df = df.iloc[~mask, :]


def calculate_similarity(deputy1, deputy2):
    pass


df = pd.read_csv(file_path, low_memory=False)
voting_matrix = df.iloc[:, 1:].replace(votes_numerical).to_numpy(dtype=np.int8)
filter_matrix()
print(voting_matrix.shape)
print(voting_matrix)