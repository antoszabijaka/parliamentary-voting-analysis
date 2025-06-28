import pandas as pd

replace = {
    "Sí": 1,
    "No": -1,
    "Abstención": 0,
}

df = pd.read_csv('../data/voting_data.csv')
df = df.replace(replace)
df.to_csv("votings_numerical.csv", index=False)