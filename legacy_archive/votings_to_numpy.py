import pandas as pd
import numpy as np
import csv
import os

# Nazwa pliku wejściowego z poprzedniego kroku (zawierającego kolumnę 'Grupo')
input_file = "voting_vectors3.csv"
output_file_csv = "voting_vectors_numeryczne.csv"

# Definicja mapowania wartości
VOTE_MAPPING = {
    'Sí': 1,              # Głos Za
    'Abstención': 0,      # Wstrzymanie się
    'No': -1,             # Głos Przeciw
    # Wartości, które mają być numeryczne. Inne zostaną zamienione na NaN.
}

# Wartości, które chcemy jawnie zamienić na NaN (Not a Number)
NAN_VALUES = ['No vota', 'Brak danych']

try:
    # 1. Wczytanie danych za pomocą Pandas
    df = pd.read_csv(input_file, encoding='utf-8')
    print(f"Pomyślnie wczytano plik: {input_file}")

    # 2. Identyfikacja kolumn z głosami (zakładamy, że to kolumny od indeksu 2)
    vote_columns = df.columns[2:]

    # 3. Zastosowanie mapowania i konwersja na float
    
    # Krok 3a: W pierwszej kolejności zamieniamy 'No vota' i 'Brak danych' na np.nan
    df[vote_columns] = df[vote_columns].replace(NAN_VALUES, np.nan)
    
    # Krok 3b: Następnie zamieniamy głosy na wartości numeryczne (1, 0, -1)
    # Wszelkie inne wartości są już NaN po kroku 3a lub zostaną zignorowane.
    df[vote_columns] = df[vote_columns].replace(VOTE_MAPPING)
    
    # Upewnienie się, że typ danych to float, aby obsłużyć NaN
    df[vote_columns] = df[vote_columns].astype(float)
    
    print("Pomyślnie przekonwertowano głosy na wartości numeryczne (1, 0, -1, NaN).")


    # ---------------------------------------------
    # Opcja 1: Zapis do nowego pliku CSV
    # ---------------------------------------------

    # Zapis do CSV, używając 'NaN' jako reprezentacji dla brakujących wartości
    df.to_csv(output_file_csv, index=False, encoding='utf-8', na_rep='NaN')
    print(f"\nUtworzono nowy plik CSV: {output_file_csv}")


    # ---------------------------------------------
    # Opcja 2: Konwersja do tablicy NumPy
    # ---------------------------------------------
    
    # Tworzenie tablicy NumPy wyłącznie z numerycznymi danymi głosowania
    numpy_array = df[vote_columns].to_numpy()

    print("\n---------------------------------------------")
    print("Pola z głosami jako tablica NumPy:")
    print("---------------------------------------------")
    print(numpy_array)
    print(f"\nKształt tablicy NumPy: {numpy_array.shape}")
    
except FileNotFoundError:
    print(f"BŁĄD: Plik wejściowy '{input_file}' nie został znaleziony. Upewnij się, że znajduje się w tym samym katalogu, co skrypt.")
except Exception as e:
    print(f"Wystąpił nieoczekiwany błąd: {e}")