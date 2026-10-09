import os
import zipfile
import requests
from io import BytesIO

urls_file = "urls.txt"

output_folder = "votings_json"

if not os.path.exists(output_folder):
    os.makedirs(output_folder)


def download_zip(url):
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    response = requests.get(url, headers=headers)
    response.raise_for_status()
    return BytesIO(response.content)


def extract_json_from_zip(zip_file, output_folder):
    with zipfile.ZipFile(zip_file) as zip_ref:
        for file_name in zip_ref.namelist():
            if file_name.endswith(".json"):
                zip_ref.extract(file_name, output_folder)
                print(f"Plik {file_name} został zapisany w {output_folder}")


def cleanup_files(zip_path, output_folder):
    if os.path.exists(zip_path):
        os.remove(zip_path)
        print(f"Plik ZIP {zip_path} został usunięty.")


with open(urls_file, "r") as f:
    urls = [line.strip() for line in f.readlines()]

for url in urls:
    print(f"Przetwarzanie URL: {url}")
    try:
        zip_file = download_zip(url)

        zip_path = os.path.join(output_folder, "temp_download.zip")
        with open(zip_path, "wb") as f:
            f.write(zip_file.getbuffer())

        extract_json_from_zip(zip_path, output_folder)

        cleanup_files(zip_path, output_folder)
    except Exception as e:
        print(f"Wystąpił błąd podczas przetwarzania URL: {url}. Szczegóły: {e}")

print("Proces zakończony. Pozostawiono tylko pliki JSON.")
