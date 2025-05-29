# ZPRP_25L - Design Proposal
<i>Alekander Nowak, Marta Piraszewska, Albert Torzewski</i>

### Jak uruchomić środowisko?

Projekt został stworzony za pomocą narzędzia `uv`. Aby uruchomić środowisko, przejdź do folderu zawierającego projekt, po czym wykonaj następujące komendy:

- `uv venv`
- `source .venv/bin/activate` - na Linuxie/WSL, na Windowsie `source .venv/bin/activate.bat`
- `uv pip install -r pyproject.toml`


### Temat projektu:
<b>Zreprodukowanie eksperymentów head2toe</b>

Celem projektu jest reprodukcja wyników eksperymentalnych z artykułu Head2Toe: Utilizing Intermediate Representations for Better Transfer Learning. 

Źródła autorów artykułu można znaleźć w ich repozytorium na githubie. 

W ramach projektu należy stworzyć kod reimplementujący eksperymenty w oparciu o bibliotekę pytorch, trzymając się dobrych praktyk programistycznych, a następnie spróbować zreprodukować wyniki z oryginalnego artykułu.

### Planowany zakres eksperymentów
Zakres eksperymentów z założenia będzie się pokrywał z sekcją nr 4 oryginalnego artykułu pod tytułem “Evaluating Head2Toe”, gdzie dokładnie został opisany cały proces i zakres przeprowadzonych badań.

### Funkcjonalność
Celem naszego projektu jest utworzenie implementacji metody transfer learningu przedstawionej w artykule Head2Toe i wykorzystanie jej do dotrenowania już gotowych architektur modeli. 

Te nowe wersje modeli będą później testowane na podstawie zestawu benchmarków VTAB, a wyniki zostaną zapisane do osobnych plików.

### Stack technologiczny
Celem projektu jest odtworzenie badania ze wskazanego artykułu podmieniając bibliotekę tensorflow na pytorch.

Zgodnie z tym będziemy się wzorować plikiem requirements.txt z oryginalnego kodu źródłowego.

| Biblioteka    | Przeznaczenie |
| -------- | ------- |
| absl-py  | Kolekcja Pythonowych narzędzi do tworzenia aplikacji - w tym loggowanie oraz przeprowadzanie testów   |
| numpy | Biblioteka do wielowymiarowych obliczeń macierzowych     |
| ml-collections | Biblioteka z użytecznymi kontenerami do ML |
| sklearn | Biblioteka do zadań ML |
| pytorch | Główna biblioteka do zadań ML |
| -e git+https://github.com/google-research/task_adaptation.git#egg=task_adaptation | Visual Task Adaptation Benchmark (VTAB) wykorzystany do eksperymentów i pomiarów w oryginalnym artykule naukowym. |

Poza tym:
- Generowanie dokumentacji - Sphinx
- Włączanie projektu - start.sh / setup.py / make
- Tworzenie projektu - `uv`
- Linter + fixer - `ruff`
- Formatter - `black`

### Harmonogram

| Termin | Zadanie |
| ------ | ------- |
| 24.03.25 - 30.03.25 | Analiza artykułu naukowego + lektura artykułów naukowych związanych z tematem transfer learningu + konsultacje |
| 31.03.25 - 6.04.25 | Analiza kodu z repo Head2Toe |
| 7.04.25 - 13.04.25 | Analiza, transformacje oraz czyszczenie danych |
| 14.04.25 - 20.04.25 | Tutaj trzeba coś pokazać - research na nasz dany temat + zparsowane dane? |
| 21.04.25 - 27.04.25 | Replikacja kodu z artykułu Head2Toe |
| 28.04.25 - 4.05.25 | Replikacja kodu z artykułu Head2Toe |
| 5.05.25 - 11.05.25 | Replikacja kodu z artykułu Head2Toe |
| 12.05.25 - 18.05.25 | Replikacja eksperymentów + opisanie wyników |
| 19.05.25 - 25.05.25 | Podsumowanie projektu, napisanie dokumentacji. |
| 26.05.25 - 1.06.25 | <i>czas zapasowy</i> |

### Dane
Projekt jest testowany na VTAB, do którego należy 19 zbiorów danych podzielonych na 3 kategorie

#### Proste 
- cifar
- svhn
- caltech101
- dtd
- oxford_flowers102
- oxford_iiit_pet
- sun397

#### Wyspecjalizowane
- resisc45
- eurosAT
- patch_camelyon
- diabetic_retinopathy

#### Ustrukturyzowane
- clevr_count
- clevr_dist
- dsprites_loc
- dsprites_ori
- smallnorb_azi
- smallnorb_ele
- dmlab
- kitti


### Bibliografia
Artykuł Head2Toe + implementacja w kodzie:
- https://arxiv.org/abs/2201.03529
- https://github.com/google-research/head2toe/tree/main

"A comprehensive survey on transfer learning (2020)":
- https://arxiv.org/abs/1911.02685

vtab1k-pytorch
- https://github.com/BenediktAlkin/vtab1k-pytorch