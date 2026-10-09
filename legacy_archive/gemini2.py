import os
import json
import csv
import re

output_file = "voting_vectors4.csv" 
input_folder = "json_data"
all_votes_keys = [] 
diputado_info = {} 

# --- KONFIGURACJA OPTYMALIZACJI ---
# Co ile plików sprawdzać braki w grupie parlamentarnej.
# Np. wartość 5 oznacza, że będziemy sprawdzać co 5. plik.
STEP_SIZE = 30 
# ----------------------------------

# Pobranie i posortowanie plików według numerów sesji i głosowania
def sort_key(file_name):
    match = re.match(r"sesion(\d+)votacion(\d+)\.json", file_name)
    if match:
        session_num = int(match.group(1))
        vote_num = int(match.group(2))
        return (session_num, vote_num)
    return (float('inf'), float('inf')) 

sorted_list = sorted([f for f in os.listdir(input_folder) if f.endswith(".json")], key=sort_key)

# ----------------------------
# FAZA 1: Zbieranie WSZYSTKICH unikalnych deputowanych, grup i głosowań
#         (Logika uzupełniania braków w grupie jest stosowana co STEP_SIZE)
# ----------------------------

print(f"Przetwarzanie plików i uzupełnianie grup co {STEP_SIZE} plik(i)...")

for file_index, file_name in enumerate(sorted_list):
    file_path = os.path.join(input_folder, file_name)
    vote_key = f"S{sort_key(file_name)[0]}V{sort_key(file_name)[1]}"
    
    if vote_key not in all_votes_keys:
         all_votes_keys.append(vote_key)
    
    try:
        with open(file_path, encoding='utf-8') as json_file:
            data = json.load(json_file)
    except json.JSONDecodeError:
        continue

    if "votaciones" in data:
        # Sprawdzanie i uzupełnianie grupy parlamentarnej tylko co STEP_SIZE plików lub przy pierwszym napotkaniu
        should_check_grupo = (file_index % STEP_SIZE == 0)

        for vote in data["votaciones"]:
            diputado = vote["diputado"]
            grupo = vote["grupo"]
            
            # Krok 1: Inicjalizacja (Dla każdego deputowanego, który się pojawi)
            if diputado not in diputado_info:
                # Jeśli deputowany jest nowy, jego grupa jest inicjowana tą pierwszą wartością
                diputado_info[diputado] = {'grupa': grupo, 'glosy': []}
            
            # Krok 2: Opcjonalne Uzupełnianie braków w Grupie (Logika)
            if should_check_grupo:
                current_stored_grupo = diputado_info[diputado]['grupa']

                # Jeżeli zapisana grupa jest pusta/nieznana, a bieżąca grupa jest znana, to uzupełnij
                is_current_grupo_valid = current_stored_grupo and current_stored_grupo != ''

                if not is_current_grupo_valid and grupo and grupo != '':
                    diputado_info[diputado]['grupa'] = grupo


# ----------------------------
# FAZA 2: Inicjalizacja wektorów głosów dla wszystkich znalezionych deputowanych
# ----------------------------

num_votations = len(all_votes_keys)
default_vector = ['Brak danych'] * num_votations

for info in diputado_info.values():
    # Jeśli wektor glosy nie został wcześniej zainicjowany (dla nowych deputowanych)
    if not info['glosy']:
         info['glosy'] = default_vector[:]
    else:
        # Dla deputowanych zainicjowanych w Fazie 1, nadpisz pustą listę wektorem domyślnym
         info['glosy'] = default_vector[:]


# ----------------------------
# FAZA 3: Wypełnianie wektorów danymi
# ----------------------------

for file_index, file_name in enumerate(sorted_list):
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
            
            if diputado in diputado_info:
                # Wypełnianie głosu na odpowiedniej pozycji
                diputado_info[diputado]['glosy'][file_index] = voto

                
# ----------------------------
# FAZA 4: Zapis do pliku CSV
# ----------------------------

with open(output_file, mode='w', newline='', encoding='utf-8') as csv_file:
    writer = csv.writer(csv_file)
    
    header = ['diputado', 'Grupo'] + all_votes_keys
    writer.writerow(header)
    
    for diputado, info in diputado_info.items():
        row = [diputado, info['grupa']] + info['glosy']
        writer.writerow(row)

print(f"\nPlik '{output_file}' został utworzony/zaktualizowany.")
print(f"Grupy parlamentarne zostały uzupełnione z częstotliwością co {STEP_SIZE} plik(i).")