# Biometria — Projekt 3: Porównanie algorytmów ścieniania (odciski palców)

Implementacja i porównanie algorytmów ścieniania linii papilarnych oraz
wyznaczanie minucji (zakończeń i bifurkacji).

Zaimplementowane metody ścieniania:

1. **Szkieletyzacja morfologiczna** — `S(A) = ⋃ₖ Sₖ(A)`,
   `Sₖ(A) = (A ⊖ kB) − [(A ⊖ kB) ∘ B]` (erozja + otwarcie), zgodnie z wykładem
   (`scienianie.pdf`, s. 176–177).
2. **Ścienianie morfologiczne (hit-or-miss)** — `thin(A,B) = A − (A ⊛ B)`
   iterowane po 8 elementach strukturalnych Golaya/Gonzaleza
   (`scienianie.pdf`, s. 178–180). Daje spójny szkielet ~1 px.
3. **K3M** — algorytm Saeeda i in. (2010): fazy 0–5 z tablicami wag
   `A1…A5` oraz faza końcowa `Apxl`. Daje spójny szkielet 1 px.

Dodatkowo:

- **Przetwarzanie wstępne**: normalizacja, pole orientacji grzbietów,
  estymacja częstotliwości, **filtracja Gabora** (Hong i in.), binaryzacja,
  segmentacja obszaru odcisku.
- **Poprawa połączeń poprzerywanych linii**: domknięcie morfologiczne przed
  ścienianiem oraz po ścienianiu usuwanie krótkich odgałęzień (spurs) i
  łączenie współliniowych zakończeń grzbietów.
- **Wyznaczanie minucji** metodą Crossing Number: zakończenia (`CN = 1`) i
  bifurkacje (`CN = 3`), z filtracją minucji fałszywych (przy brzegu maski i
  zbyt blisko siebie).
- **Raport** porównawczy (`output/report.md`) z metrykami i wnioskami.

## Instalacja

```bash
pip install -r requirements.txt
```

(Wymagane: numpy, opencv-python, scipy, matplotlib.)

## Użycie

```bash
# przetwórz wszystkie obrazy z images/ (a gdy pusty — automatycznie z img/)
python src/main.py

# konkretne pliki (np. po jednym odcisku z każdego palca)
python src/main.py img/101_1.tif img/102_1.tif

# cały katalog odcisków
python src/main.py --input-dir img

# tryb demonstracyjny (generuje syntetyczne odciski i je przetwarza)
python src/main.py --demo

# binaryzacja prosta (CLAHE + próg adaptacyjny) zamiast filtracji Gabora
python src/main.py --simple
```

Zbiór odcisków (`img/`, format FVC `10X_Y.tif`) **nie jest dołączony do
repozytorium** ze względu na licencję bazy FVC — umieść własne obrazy w
katalogu `images/` lub `img/` (zob. `images/README.txt`). Katalog `output/`
z wynikami powstaje po uruchomieniu `python src/main.py`. Wyniki ilościowe
w sprawozdaniu wyznaczono na reprezentatywnej próbce — pierwszym odcisku
każdego z 10 palców (`101_1`…`110_1`).

Wyniki dla każdego obrazu trafiają do `output/<nazwa>/`:

| plik | zawartość |
|------|-----------|
| `stages.png` | etapy przetwarzania wstępnego |
| `binary.png` | binarna mapa grzbietów |
| `skel_<metoda>.png` | surowy szkielet danej metody |
| `skel_<metoda>_repaired.png` | szkielet po naprawie połączeń |
| `minutiae_<metoda>.png` | szkielet z naniesionymi minucjami |
| `comparison.png` | zestawienie wszystkich metod |

Zbiorczy raport: `output/report.md`.

Oznaczenia minucji na rysunkach: **czerwone kółko** = zakończenie,
**zielony kwadrat** = bifurkacja.

## Struktura kodu

```
src/
  preprocessing.py   normalizacja, orientacja, Gabor, binaryzacja, segmentacja
  thinning.py        szkielet morfologiczny, ścienianie hit-or-miss, K3M
  postprocess.py     domknięcie, usuwanie spurs, łączenie zakończeń
  minutiae.py        Crossing Number + filtracja minucji
  visualize.py       nakładki, znaczniki minucji, rysunki porównawcze
  synth.py           syntetyczne odciski do testów (whorl, grating)
  main.py            potok przetwarzania + generowanie raportu
images/              tu wrzuć swoje odciski palców
output/              wyniki i raport
```

## Uwagi do porównania

Surowa **szkieletyzacja morfologiczna** wiernie realizuje wzór z wykładu, ale
daje szkielet **niespójny** (setki składowych) i lokalnie grubszy niż 1 px, co
czyni go mało przydatnym do ekstrakcji minucji. **Ścienianie morfologiczne** i
**K3M** dają spójny szkielet ~1 px; K3M zwykle ma mniej bocznych odgałęzień
(mniej minucji fałszywych) kosztem dłuższego czasu obliczeń. Pełne omówienie
i wyniki w sprawozdaniu (`report/sprawozdanie.pdf`).
