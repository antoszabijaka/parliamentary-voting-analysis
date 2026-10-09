import pandas as pd
from deep_translator import GoogleTranslator
from tqdm import tqdm
import time
import os
import json

# 1. Wczytanie danych
df = pd.read_csv('votes_content.csv')
unique_texts = df['tresc_glosowania'].dropna().unique()

progress_file = 'cache_tlumaczen.json'

# 2. Wczytanie zapisanego postępu (jeśli istnieje)
if os.path.exists(progress_file):
    with open(progress_file, 'r', encoding='utf-8') as f:
        translations = json.load(f)
    print(f"Wczytano {len(translations)} gotowych tłumaczeń z cache.")
else:
    translations = {}

translator = GoogleTranslator(source='es', target='pl')

# 3. Tłumaczenie z obsługą błędów i wznawianiem
for text in tqdm(unique_texts, desc="Tłumaczenie"):
    # Pomijamy teksty, które już zostały przetłumaczone wcześniej
    if text in translations:
        continue
        
    success = False
    retries = 0
    
    # Próbuj przetłumaczyć maksymalnie 3 razy
    while not success and retries < 3:
        try:
            translations[text] = translator.translate(text)
            success = True
            time.sleep(0.3)  # Lekkie opóźnienie usypiające czujność Google
        except Exception as e:
            retries += 1
            # Jeśli Google zablokuje IP, czekamy 5 sekund przed kolejną próbą
            time.sleep(5) 

    # Jeśli po 3 próbach dalej jest błąd, wpisujemy oryginał (aby uniknąć nieskończonej pętli)
    if not success:
        translations[text] = text
        
    # 4. Zapis do pliku co każdą iterację (zabezpiecza przed utratą danych)
    with open(progress_file, 'w', encoding='utf-8') as f:
        json.dump(translations, f, ensure_ascii=False, indent=2)

# 5. Podmiana w głównym zbiorze danych i zapis
df['tresc_glosowania_pl'] = df['tresc_glosowania'].map(translations)
df.to_csv('votes_content_pl.csv', index=False, encoding='utf-8-sig')
print("\nZakończono! Zapisano pełny plik do votes_content_pl.csv")