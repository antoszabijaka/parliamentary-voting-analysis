import json
import os
import numpy as np
import pandas as pd
from datetime import datetime
import re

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


def get_vote_dates_aligned(json_dir='json_data'):
    """Return voting dates in the same session/vote order as CSV columns."""
    dated_votes = {}
    for filename in os.listdir(json_dir):
        match = re.match(r'^sesion(\d+)votacion(\d+)\.json$', filename)
        if not match:
            continue
        session, vote = (int(value) for value in match.groups())
        try:
            with open(os.path.join(json_dir, filename), 'r', encoding='utf-8') as handle:
                data = json.load(handle)
            date_text = data.get('informacion', {}).get('fecha')
            if not date_text:
                continue
            date_value = datetime.strptime(date_text.strip(), '%d/%m/%Y').date()
            dated_votes[(session, vote)] = date_value
        except (OSError, ValueError, json.JSONDecodeError):
            continue

    ordered_keys = sorted(dated_votes)
    if not ordered_keys:
        raise ValueError(f"No dated votes found in {json_dir}")
    return [dated_votes[key] for key in ordered_keys]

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

def split_vote_indices_by_year(dates):
    yearly_indices = {}
    for i, date in enumerate(dates):
        year = date.year
        if year not in yearly_indices:
            yearly_indices[year] = []
        yearly_indices[year].append(i)
    return yearly_indices


def _metadata_columns(columns):
    """Return the metadata columns and their positions before vote columns."""
    if len(columns) < 2:
        raise ValueError("Voting vectors must contain deputy and group columns")

    normalized = [str(column).strip().lower() for column in columns]
    party_markers = ("party", "partia", "partido", "partido político", "partido politico")
    has_party = any(marker in normalized[2] for marker in party_markers) if len(normalized) > 2 else False
    metadata_count = 3 if has_party else 2
    return normalized[:metadata_count], metadata_count


def load_vectors(path, min_participation=None, start=0, stop=None, numeric=True):
    df = pd.read_csv(path, dtype=str)
    metadata_columns, metadata_count = _metadata_columns(df.columns)
    deputies_metadata = (
        df.iloc[:, :metadata_count]
        .fillna("N/A")
        .replace("", "N/A")
        .astype(str)
        .values
    )

    # ``start`` and ``stop`` are offsets within the vote columns, not the CSV.
    vote_start = metadata_count + max(0, int(start))
    vote_stop = None if stop is None else metadata_count + int(stop)

    # Always load numeric for participation filtering
    numeric_df_for_filtering = df.iloc[:, vote_start:vote_stop].apply(pd.to_numeric, errors='coerce')
    numeric_array_for_filtering = numeric_df_for_filtering.values

    if min_participation is not None:
        valid_deputies_mask = filter_deputies(numeric_array_for_filtering, deputies_metadata, min_votes_threshold=min_participation)
        deputies_metadata = deputies_metadata[valid_deputies_mask]
    else:
        valid_deputies_mask = np.ones(len(deputies_metadata), dtype=bool)

    if numeric:
        numeric_df = df.iloc[:, vote_start:vote_stop].apply(pd.to_numeric, errors='coerce')
        numeric_array = numeric_df.values[valid_deputies_mask]
        return numeric_array.astype(np.float32), deputies_metadata, metadata_columns
    else:
        string_array = df.iloc[:, vote_start:vote_stop].values[valid_deputies_mask]
        return string_array, deputies_metadata, metadata_columns

def filter_deputies(X, deputies, min_votes_threshold=0.6):
    participation = (~np.isnan(X)).mean(axis=1)
    valid_deputies = participation >= min_votes_threshold

    print(f"\nUsunięto deputowanych, których obecności były poniżej {min_votes_threshold*100}%:")
    print(f"- Przed: {len(deputies)} deputowanych")
    print(f"- Po: {valid_deputies.sum()} deputowanych")
    print(f"- Usunięto: {len(deputies) - valid_deputies.sum()}")
    
    return valid_deputies