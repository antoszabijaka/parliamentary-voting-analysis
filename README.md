# Parliamentary Networks

Projekt bada podobieństwa i struktury klastrowe głosowań deputowanych hiszpańskiego
Kongresu Deputowanych z okresu 2019-2023. Kod wczytuje dane głosowań,
przetwarza macierz deputowanych i głosowań, redukuje jej wymiar, znajduje grupy
głosujących oraz zapisuje wyniki i metryki.

Projekt jest modularny i może być rozszerzany o nowe okresy parlamentarne, inne
zbiory głosowań lub kolejne metody analizy. Obecna implementacja i przykłady
są skonfigurowane pod dane o strukturze zgodnej z Kongresem Deputowanych.

## 1. Zakres analizy

- wczytywanie macierzy głosowań w formacie CSV,
- filtrowanie deputowanych według udziału w analizowanym zakresie głosowań,
- obsługa brakujących głosów i stałych cech,
- skalowanie cech,
- redukcja wymiaru z użyciem PCA lub autoenkodera PyTorch,
- klastrowanie hierarchiczne i klastrowanie Leiden,
- analiza przedziałów głosowań oraz okien czasowych,
- porównanie sąsiednich okien metodą Adjusted Rand Index,
- metryki zgodności z grupami i partiami, Rae fractionalization i indeks Hixa,
- eksport tabel, metryk, grafu, dendrogramu i raportów.

## 2. Struktura repozytorium

| Plik lub katalog | Odpowiedzialność |
|---|---|
| `program.py` | Konfiguracja, okna analizy, przygotowanie danych i klastrowanie |
| `data_loading.py` | Wczytywanie CSV, metadanych deputowanych i dat głosowań z JSON |
| `preprocessing.py` | Imputacja braków, filtr cech i opcjonalne skalowanie/PCA |
| `autoencoder.py` | Warstwa reprezentacyjna PyTorch |
| `clustering.py` | Klastrowanie hierarchiczne i Leiden oraz graf podobieństwa |
| `analysis.py` | Silhouette, ARI, Hix agreement i Rae fractionalization |
| `visualization.py` | Generowanie dendrogramów i eksport raportów tekstowych |
| `utils.py` | Zapis wyników, metryk i grafów |
| `run_experiments.py` | Wielokrotne uruchomienia programu dla zestawu parametrów |
| `analysis_utils.py` | Analiza i wizualizacja zbiorczych wyników eksperymentów |
| `example_program.ini` | Przykład konfiguracji pojedynczej analizy |
| `example_experiments.ini` | Przykład konfiguracji eksperymentów |
| `tests/` | Testy konfiguracji i głównych funkcji analitycznych |

## 3. Instalacja

Wymagany jest Python 3. Zainstaluj zależności z pliku `requirements.txt`:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Główne zależności to NumPy, pandas, scikit-learn, PyTorch, SciPy, python-igraph,
leidenalg, Matplotlib, seaborn i pytest. UMAP jest opcjonalny i wymaga
dodatkowo pakietu `umap-learn`.

## 4. Dane wejściowe

Podstawowym wejściem jest CSV. Dwie pierwsze kolumny identyfikują deputowanego i jego
grupę parlamentarną:

```text
deputy,parliamentary_group,vote_001,vote_002,...,vote_n
```

Jeżeli trzecia kolumna reprezentuje partię, jej nazwa musi zawierać co najmniej
jedno z rozpoznawanych słów: `party`, `partia`, `partido` albo
`partido político`. Wtedy układ metadanych ma postać:

```text
deputy,parliamentary_group,party,vote_001,vote_002,...,vote_n
```

Pozostałe kolumny są interpretowane jako głosowania. Moduł `load_vectors()`
konwertuje ich wartości do liczb; brakujące lub niezidentyfikowane wartości
mogą występować jako `NaN`.

Przykład:

```csv
deputy,parliamentary_group,party,vote_001,vote_002,vote_003
Deputowana A,Group A,Party X,1,-1,
Deputowany B,Group A,Party X,-1,-1,1
Deputowany C,Group B,Party Y,1,,1
```

Kody 1 i -1 są używane dla głosów pozytywnych i negatywnych. Zero i wartości
brakujące są traktowane jako brakujące/trzecia kategoria w indeksach głosu.
Domyślna ścieżka to `data/voting_vectors_numeric.csv`.

### Metadane dat głosowań

Analiza oparta na dniach odczytuje pliki JSON z katalogu `json_data/`
współrzędnego z głównym katalogiem danych. Nazwy plików muszą mieć postać
`sesion<nr>votacion<nr>.json`, a pole daty musi znajdować się pod
`informacion.fecha` w formacie `dd/mm/RRRR`.

```text
data/votes.csv
json_data/sesion1votacion1.json
json_data/sesion1votacion2.json
```

Datowane głosowania są sortowane według numeru sesji i numeru głosowania, a ich
kolejność musi odpowiadać kolejności kolumn głosowań w CSV.

## 5. Uruchomienie

Najprostsza analiza:

```powershell
Copy-Item example_program.ini program.ini
python program.py
```

Jeżeli `program.ini` nie istnieje, skrypt użyje `example_program.ini`. Jeśli
żadna konfiguracja nie istnieje, kończy działanie kodem `2`.

Wartości z pliku INI są rozpoznawane jako tekst, liczba całkowita, liczba
zmiennoprzecinkowa, wartość logiczna albo lista rozdzielana przecinkiem lub
średnikiem. Nazwy parametrów rozdzielane myślnikiem są normalizowane do formy
ze znakami podkreślenia.

## 6. Konfiguracja `[program]`

| Parametr | Domyślnie | Znaczenie |
|---|---:|---|
| `input` | `data/voting_vectors_numeric.csv` | CSV z macierzą głosowań |
| `out` | `results/clusters.csv` | Podstawowa ścieżka wyników |
| `statistics_level` | `both` | `group`, `party` albo `both` |
| `min_participation` | `None` | Minimalny udział deputowanego w analizowanym zakresie |
| `vote_start` | `1` | Numer pierwszego głosowania |
| `vote_stop` | `None` | Numer ostatniego głosowania |
| `vote_window` | `None` | Rozmiar okna głosowań |
| `vote_step` | `1` | Krok przesuwnego okna |
| `date_based` | `True` | Okna według dat zamiast numerów głosowań |
| `date_window_days` | `365` | Szerokość okna kalendarzowego |
| `date_step_days` | `365` | Krok okna kalendarzowego |
| `method` | `leiden` | `leiden` albo `hierarchical` |
| `embed_method` | `pca` | `pca` albo `autoencoder` |
| `embed_size` | `16` | Liczba składowych PCA albo wymiar latentny |
| `embed_epochs` | `100` | Epoki autoenkodera |
| `embed_batch_size` | `32` | Rozmiar batcha autoenkodera |
| `scale` | `False` | Skalowanie `StandardScaler` przed reprezentacją |
| `min_feature_std` | `0.01` | Próg odchylenia standardowego cech |
| `absence` | `mean` | `mean`, `zero` albo `ignore` |
| `seed` | `123` | Ziarno losowe |
| `n_clusters` | `5` | Maksymalna liczba klastrów hierarchicznych |
| `linkage` | `ward` | Metoda linkage |
| `distance_metric` | `euclidean` | Metryka odległości |
| `plot_dendrogram` | `True` | Eksport dendrogramu dla hierarchii i raportu Leiden |
| `resolution` | `1.4` | Rozdzielczość Leiden; może być listą |
| `similarity` | `cosine` | Obecnie obsługiwana metryka grafu |
| `threshold` | `0.5` | Minimalne podobieństwo tworzące krawędź |
| `viz_method` | `pca` | Opcja funkcji wizualizacyjnej: `pca`, `tsne` lub `umap` |
| `viz_n_neighbors` | `15` | Liczba sąsiadów UMAP |
| `viz_min_dist` | `0.1` | `min_dist` UMAP |
| `viz_perplexity` | `30.0` | Perplexity t-SNE |

Przykład podstawowej konfiguracji znajduje się w `example_program.ini`.

## 7. Przetwarzanie danych

```text
CSV i metadane
  -> wybór zakresu głosowań albo okna dat
  -> filtr udziału deputowanych
  -> usunięcie kolumn zawierających same NaN
  -> obsługa pozostałych braków
  -> usunięcie cech o małym zróżnicowaniu
  -> opcjonalne skalowanie
  -> reprezentacja PCA lub autoenkoderem
  -> klastrowanie Leiden lub hierarchiczne
  -> metryki i statystyki
  -> eksport wyników
```

### Obsługa braków

- `mean` usuwa kolumny samych `NaN`, a pozostałe braki uzupełnia średnią
  kolumny.
- `zero` usuwa kolumny samych `NaN`, a pozostałe braki zastępuje zerem.
- `ignore` usuwa kolumny z udziałem braków większym niż 30%, a pozostałe braki
  uzupełnia średnią kolumny.

Strategia `ignore` oznacza odrzucenie cech o dużej liczbie braków, a nie
modelowanie mechanizmu ich powstawania.

### PCA i autoenkoder

PCA jest stosowana, gdy `embed_method = pca`. Dodatnia wartość `embed_size`
mniejsza od liczby cech ogranicza liczbę składowych do tej wartości. Wartość
`0` lub ujemna pozostawia aktualną macierz bez ograniczenia liczby składowych.

Autoenkoder ma warstwę wejściową do wymiaru latentnego, aktywację `tanh`,
dekoder liniowy, używa MSE i Adam oraz zachowuje 15% próbek do
walidacji. Trening ma early stopping po dziesięciu epokach bez poprawy.

## 8. Metody klastrowania

### Klastrowanie hierarchiczne

`cluster_hierarchical()` wykonuje aglomeracyjne klastrowanie SciPy i przycina
hierarchię do dokładnie `n_clusters` klastrów. Jeśli `linkage = ward`, metryka
odległości musi mieć wartość `euclidean`.

### Leiden

Leiden tworzy graf deputowanych, w którym:

- wierzchołki reprezentują deputowanych,
- krawędzie są tworzone dla podobieństwa przekraczającego `threshold`,
- wagi krawędzi są wartościami podobieństwa,
- partycja jest wyznaczana przez
  `RBConfigurationVertexPartition`.

Podobieństwo domyślne jest cosinusowe. Jeśli `resolution` jest listą,
analizowane są osobne rozdzielczości, a do głównego pliku CSV trafia ostatnia
z nich.

## 9. Metryki

### Silhouette

Silhouette jest liczone w przestrzeni reprezentacji z metryką cosinusową. Przy
mniej niż dwóch klastrach metryka nie jest dostępna i może mieć wartość `null`.

### Adjusted Rand Index

ARI porównuje przypisanie deputowanych do klastrów z przypisaniem do partii albo grup
parlamentarnych. W tym samym mechanizmie porównuje się sąsiednie okna
głosowań na podstawie deputowanych wspólnych dla obu okien.

### Indeks zgodności Hixa

Dla każdej grupy i każdego głosowania indeks porównuje liczbę głosów za,
przeciw i trzeciej kategorii obejmującej brak lub niemożność klasyfikacji:

```text
(maximum - (total - maximum) / 2) / total
```

Wynik jednej grupy jest średnią po głosowaniach. Wartość 1 oznacza pełną
jednomyślność w interpretacji tej definicji, a 0 wysokie rozproszenie.

### Rae fractionalization

Dla grupy `g`:

```text
F_g = 1 - sum(p_k^2)
```

gdzie `p_k` jest udziałem członków grupy przypisanych do klastra `k`. Wynik
0 oznacza, że grupa znajduje się w jednym klastrze; wartości wyższe oznaczają
większe rozproszenie.

Deputowani bez mapowania w dostępnych metadanych otrzymują etykietę `N/A`.

## 10. Wyniki

Dla `out = results/clusters.csv` program może utworzyć:

| Plik | Zawartość |
|---|---|
| `clusters.csv` | Deputowany, klaster, grupa i partia |
| `clusters_metrics.json` | Metryki i liczba klastrów |
| `clusters_stats.csv` | Liczności grup w klastrach |
| `clusters_percentages.csv` | Udziały grup w klastrach |
| `clusters_group_stats.csv` | Liczności klastrów w grupach |
| `clusters_group_percentages.csv` | Rozkład klastrów w grupach |
| `clusters_party_stats.csv` | Statystyki partii w klastrach |
| `graph.gexf` | Graf deputowanych utworzony przez Leiden |
| `plots/*_dendrogram.png` | Wizualizacja dendrogramu |
| `*_dendrogram.txt` | Tekstowa reprezentacja dendrogramu |
| `plots/leiden_resolutions_leiden.txt` | Podsumowanie wielu rozdzielczości Leiden |
| `*_linkage.csv` | Macierz linkage |

Nazwy okien mają postać `clusters_w<start>_<stop>.csv` dla wielu przedziałów
głosowań. W oknach dziennych nazwy nadal używają indeksów pierwszego i ostatniego
głosowania w oknie.

## 11. Eksperymenty

Uruchomienie siatki eksperymentów:

```powershell
Copy-Item example_experiments.ini experiments.ini
python run_experiments.py
```

Skrypt tworzy kombinacje metod reprezentacji, klastrowania i obsługi braków.
Wyniki są zapisywane do katalogów `experiment_results/` oraz
`experiment_plots/`, a zbiorczy rekord eksperymentów trafia do
`experiment_results.csv`.

`[parameter_space]` w `experiments.ini` może nadpisywać listy parametrów z
domyślnej konfiguracji skryptu. Przykładowa lista znajduje się w
`example_experiments.ini`.

## 12. Testy

Uruchom wszystkie testy:

```powershell
python -m pytest -q
```

Uruchom pojedynczy moduł:

```powershell
python -m pytest tests/test_analysis.py -q
```

Testy obejmują konfigurację, tworzenie okien, metryki, raporty dendrogramu,
autoenkoder i analizę eksperymentów.

## 13. Typowe problemy

### Brak pliku wejściowego

Sprawdź parametr `input` i uruchom skrypty z katalogu głównego repozytorium.
Na Windows ścieżki mogą być bezwzględne albo podane z ukośnikami odwrotnymi.

### Brak metadanych dat

Dla `date_based = true` wymagany jest katalog `json_data/` oraz pliki zgodne
z nazwami sesji i głosowań. W każdym pliku musi być pole
`informacion.fecha` w formacie `dd/mm/RRRR`.

### Zbyt mało klastrów

Sprawdź `threshold`, `resolution`, liczbę braków i liczbę deputowanych. Silhouette nie
jest dostępny, gdy wynik zawiera mniej niż dwa klastry.

### UMAP i biblioteki grafowe

Funkcje UMAP i t-SNE są dostępne jako opcje modułu wizualizacji. Algorytm
Leiden wymaga `python-igraph` i `leidenalg` zdefiniowanych w
`requirements.txt`.

## 14. Zależności między modułami

```text
program.py
├── data_loading.py
├── preprocessing.py
├── autoencoder.py
├── clustering.py
│   └── utils.py
├── analysis.py
├── visualization.py
└── utils.py

run_experiments.py
├── program.py
└── analysis_utils.py
```
