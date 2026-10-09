import pandas as pd

csv_path = "vote_matrix_modified.csv"
df = pd.read_csv(csv_path)

# Usuń 2. i 3. kolumnę (indeksowanie od 0, więc kolumny 1 i 2)
df = df.drop(df.columns[[12]], axis=1)

# Zapisz wynik do nowego pliku CSV
output_path = "vote_matrix_modified2.csv"
df.to_csv(output_path, index=False)

print(f"Zaktualizowany plik zapisano jako {output_path}")
#%%
