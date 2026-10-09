import os
import json
import pandas as pd

rows = []

for filename in sorted(os.listdir("json_data")):
    if not filename.endswith(".json"):
        continue

    path = os.path.join("json_data", filename)

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    info = data.get("informacion", {})

    date = info.get("fecha")
    content_parts = [
        info.get("titulo"),
        info.get("textoExpediente"),
        info.get("tituloSubGrupo"),
    ]
    content = " ".join(part.strip() for part in content_parts if part and str(part).strip())

    if date and content:
        rows.append({
            "data_glosowania": date,
            "tresc_glosowania": content
        })

df = pd.DataFrame(rows, columns=["data_glosowania", "tresc_glosowania"])

# zapis do pliku CSV
output_path = "votes_content.csv"
df.to_csv(output_path, index=False, encoding="utf-8")

print(f"Zapisano {len(df)} rekordów do pliku: {output_path}")
print(df.head())