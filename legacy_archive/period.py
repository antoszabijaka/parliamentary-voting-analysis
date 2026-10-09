import pandas as pd

df = pd.read_csv("csv/vote_matrix_modified.csv")

votes_columns = [col for col in df.columns if 'vote_' in col and not (df[col] == -3).all()]

def find_entry_and_departure(row):
    entry_date = None
    departure_date = None
    had_mandate = False

    for col in votes_columns:
        if row[col] != -3 and not had_mandate:
            entry_date = col
            had_mandate = True
        elif row[col] == -3 and had_mandate:
            departure_date = col
            break
    
    return pd.Series([entry_date, departure_date])

df[['entry_date', 'departure_date']] = df.apply(find_entry_and_departure, axis=1)
output_df = df[['Unnamed: 0', 'entry_date', 'departure_date']]
output_df.to_csv("entry_and_departure_dates.csv", index=False, encoding='utf-8')

print("Wyniki zostały zapisane do pliku 'entry_and_departure_dates.csv'.")
