import os
import json
import csv

output_file = "voting_vectors.csv"
input_folder = "json_data"
voting_data = {}

import re

# Pobranie i posortowanie plików według numerów sesji i głosowania
def sort_key(file_name):
    match = re.match(r"sesion(\d+)votacion(\d+)\.json", file_name)
    if match:
        session_num = int(match.group(1))
        vote_num = int(match.group(2))
        return (session_num, vote_num)
    return (float('inf'), float('inf'))  # pliki niepasujące na końcu

sorted_list = sorted(os.listdir(input_folder), key=sort_key)
for file_name in sorted_list:
    file_path = os.path.join(input_folder, file_name)
    with open(file_path, encoding='utf-8') as json_file:
        data = json.load(json_file)
        if "votaciones" in data:
            for vote in data["votaciones"]:
                diputado = vote["diputado"]
                voto = vote["voto"]

                if diputado not in voting_data:
                    voting_data[diputado] = []
                voting_data[diputado].append(voto)

with open(output_file, mode='w', newline='', encoding='utf-8') as csv_file:
    writer = csv.writer(csv_file)
    
    max_votes = max(len(votes) for votes in voting_data.values())
    header = ["Diputado"] + [f"Głosowanie {i+1}" for i in range(max_votes)]
    writer.writerow(header)
    
    for diputado, votes in voting_data.items():
        row = [diputado] + votes
        writer.writerow(row)

print(f"Dane zostały zapisane w pliku {output_file}.")