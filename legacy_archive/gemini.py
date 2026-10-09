import os
import json
import csv
import re

output_file = "voting_vectors3" # Zmieniona nazwa pliku wyjściowego
input_folder = "json_data"
voting_data = {} # Słownik będzie teraz przechowywał {'deputado': {'grupa': '...', 'glosy': [...]}}
all_votes_keys = [] 
all_deputados = set()

# Pobranie i posortowanie plików według numerów sesji i głosowania
def sort_key(file_name):
    match = re.match(r"sesion(\d+)votacion(\d+)\.json", file_name)
    if match:
        session_num = int(match.group(1))
        vote_num = int(match.group(2))
        return (session_num, vote_num)
    return (float('inf'), float('inf')) 

sorted_list = sorted(os.listdir(input_folder), key=sort_key)

# ----------------------------
# FAZA 1: Zbieranie wszystkich unikalnych deputowanych, grup i głosowań
# ----------------------------

# Słownik do przechowywania informacji o deputowanych (grupa + pusty wektor)
deputado_info = {}

for file_name in sorted_list:
    if file_name.endswith(".json"):
        file_path = os.path.join(input_folder, file_name)
        vote_key = f"S{sort_key(file_name)[0]}V{sort_key(file_name)[1]}" # np. S5V3
        all_votes_keys.append(vote_key)
        
        try:
            with open(file_path, encoding='utf-8') as json_file:
                data = json.load(json_file)
        except json.JSONDecodeError as e:
            print(f"Błąd parsowania pliku {file_name}: {e}")
            continue

        if "votaciones" in data:
            for vote in data["votaciones"]:
                diputado = vote["diputado"]
                grupo = vote["grupo"]
                
                if diputado not in deputado_info:
                    # Zapisujemy grupę i inicjalizujemy pustą listę na głosy
                    deputado_info[diputado] = {'grupa': grupo, 'glosy': []}


# ----------------------------
# FAZA 2: Inicjalizacja wektorów
# ----------------------------

# Inicjalizacja wektorów dla każdego deputowanego
num_votations = len(all_votes_keys)
default_vector = ['Brak danych'] * num_votations

for info in deputado_info.values():
    # Używamy kopii, aby każdy deputowany miał niezależny wektor głosów
    info['glosy'] = default_vector[:]


# ----------------------------
# FAZA 3: Wypełnianie wektorów danymi
# ----------------------------

for file_index, file_name in enumerate(sorted_list):
    if file_name.endswith(".json"):
        file_path = os.path.join(input_folder, file_name)
        
        try:
            with open(file_path, encoding='utf-8') as json_file:
                data = json.load(json_file)
        except json.JSONDecodeError:
            continue

        if "votaciones" in data:
            for vote in data["votaciones"]:
                diputado = vote["diputado"]
                voto = vote["voto"]
                
                # Wstawienie właściwego głosu na odpowiednią pozycję (file_index) w wektorze
                if diputado in deputado_info:
                    deputado_info[diputado]['glosy'][file_index] = voto
                
# ----------------------------
# FAZA 4: Zapis do pliku CSV
# ----------------------------

with open(output_file, mode='w', newline='', encoding='utf-8') as csv_file:
    writer = csv.writer(csv_file)
    
    # Tworzenie nagłówka: 'Deputado', 'Grupo' + wszystkie klucze głosowań
    header = ['Deputado', 'Grupo'] + all_votes_keys
    writer.writerow(header)
    
    # Zapis danych
    for deputado, info in deputado_info.items():
        # Wiersz zawiera nazwisko, grupę, a następnie wektor głosów
        row = [deputado, info['grupa']] + info['glosy']
        writer.writerow(row)

print(f"Plik '{output_file}' został utworzony i zawiera teraz grupę parlamentarną w drugiej kolumnie.")