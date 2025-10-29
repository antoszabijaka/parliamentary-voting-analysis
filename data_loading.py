import json
import os
import numpy as np
import pandas as pd
from datetime import datetime

def load_parliamentary_groups(json_dir='json_data'):
    groups = {}
    
    json_files = [f for f in os.listdir(json_dir) if f.endswith('.json')]
    if not json_files:
        print("Uwaga: Nie znaleziono plików JSON z informacjami o grupach")
        return groups
        
    with open(os.path.join(json_dir, json_files[0]), 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    for vote in data.get('votaciones', []):
        deputy_name = vote.get('diputado', '')
        group = vote.get('grupo', '')
        if deputy_name and group:
            groups[deputy_name] = group
            
    return groups

def get_vote_dates_from_json(json_dir='json_data'):
    json_files = [f for f in os.listdir(json_dir) if f.endswith('.json')]
    dates = []
    for fn in json_files:
        try:
            with open(os.path.join(json_dir, fn), 'r', encoding='utf-8') as f:
                data = json.load(f)
            fecha = None
            if isinstance(data, dict):
                fecha = data.get('fecha')
                if fecha is None and 'votaciones' in data:
                    for v in data.get('votaciones', []):
                        if isinstance(v, dict) and 'fecha' in v:
                            fecha = v.get('fecha')
                            break
            if fecha:
                try:
                    dt = datetime.strptime(fecha.strip(), '%d/%m/%Y').date()
                except Exception:
                    try:
                        dt = datetime.strptime(fecha.strip(), '%d-%m-%Y').date()
                    except Exception:
                        continue
                dates.append((fn, dt))
        except Exception:
            continue

    dates.sort(key=lambda x: x[1])
    return [d for (_, d) in dates]

def split_vote_indices_quarters(dates_or_range):
    n_votes = len(dates_or_range)
    quarter_size = n_votes // 4
    
    quarters = []
    for i in range(4):
        start_idx = i * quarter_size
        end_idx = (i + 1) * quarter_size if i < 3 else n_votes
        quarter_indices = list(range(start_idx, end_idx))
        quarters.append(quarter_indices)
    
    return quarters

def load_vectors(path, min_participation=None, start=2, stop=6000):
    df = pd.read_csv(path, dtype=str)
    deputies_with_groups = df.iloc[:, 0:2].values
    numeric_df = df.iloc[:, start:stop].apply(pd.to_numeric, errors='coerce')
    numeric_array = numeric_df.values
    numeric_array, deputies_names = filter_deputies(numeric_array, deputies_with_groups[0], min_votes_threshold=min_participation)

    return numeric_array.astype(np.float32), deputies_with_groups

def filter_deputies(X, names, min_votes_threshold=0.6):
    participation = (~np.isnan(X)).mean(axis=1)
    valid_deputies = participation >= min_votes_threshold
    
    print(f"\nUsunięto deputowanych, których obecności były poniżej {min_votes_threshold*100}%:")
    print(f"- Przed: {len(names)} deputowanych")
    print(f"- Po: {valid_deputies.sum()} deputowanych")
    print(f"- Usunięto: {len(names) - valid_deputies.sum()}")
    
    filtered_names = np.array(names)[valid_deputies]
    deputies_names = filtered_names  # Zaktualizuj globalną zmienną
    return X[valid_deputies], filtered_names