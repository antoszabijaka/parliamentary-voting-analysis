import os
import json

input_folder = "votings_json"

for file_name in os.listdir(input_folder):
    if file_name.endswith(".json"):
        file_path = os.path.join(input_folder, file_name)
        try:
            with open(file_path, "r", encoding="utf-8") as json_file:
                data = json.load(json_file)
            
            with open(file_path, "w", encoding="utf-8") as json_file:
                json.dump(data, json_file, indent=4, ensure_ascii=False)
            
            print(f"Plik {file_name} został sformatowany.")
        except Exception as e:
            print(f"Błąd podczas formatowania pliku {file_name}: {e}")

print("Formatowanie zakończone.")
