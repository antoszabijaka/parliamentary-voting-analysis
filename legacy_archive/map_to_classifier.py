import pandas as pd
import numpy as np

input_file = "voting_vectors.csv"
output_file_csv = "voting_vectors_classes.csv"

VOTE_MAPPING = {
    'Sí': 0,
    'Abstención': 1,
    'No': 2,
    'No vota': 3,
    'Brak danych': 4
}

try:
    df = pd.read_csv(input_file, encoding='utf-8')
    print(f"Pomyślnie wczytano plik: {input_file}")

    vote_columns = df.columns[2:]

    df[vote_columns] = df[vote_columns].replace(VOTE_MAPPING)
    df[vote_columns] = df[vote_columns].apply(pd.to_numeric, errors='coerce')

    df.to_csv(output_file_csv, index=False, encoding='utf-8')
    print(f"\nUtworzono nowy plik: {output_file_csv}")

    nan_count = df[vote_columns].isna().sum().sum()
    if nan_count > 0:
        print(f"Uwaga: Znaleziono {nan_count} wartości, których nie można było zmapować (są teraz NaN).")


    numpy_array = df[vote_columns].to_numpy()
    print("numpy shape:", numpy_array.shape)

except FileNotFoundError:
    print(f"BŁĄD: Nie znaleziono pliku {input_file}")
except Exception as e:
    print(f"Wystąpił nieoczekiwany błąd: {e}")