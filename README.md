# Eigen-subspații pentru clasificarea leziunilor prostatice

Proiect de algebră liniară pentru inteligență artificială — CSIE, ASE.

**Scop:** adaptarea algoritmului eigenfaces la decupaje RMN alb-negru (hărți ADC), cu SVD, PCA, pseudoinversă Moore–Penrose și clasificare prin distanța la două subspații. Este un experiment academic, nu un instrument medical. Nu localizează tumori și nu poate furniza un diagnostic.

## Rulare (Python 3.11+)

```bash
python -m pip install -r requirements.txt
python main.py
python predict.py --list
python predict.py --id ProstateX-0014_Finding1
```

Fără parametri, `predict.py` afișează primele zece leziuni de test. Etichetele «Benign*» indică leziuni fără cancer raportat, nu neapărat biopsie negativă. Nu încărca imagini ale pacienților în acest program.

## Structura proiectului

- `main.py` — încărcare, PCA separat pentru clase, PCA global pentru reper, validare încrucișată pe pacienți, clasificare, verificări matematice, evaluare și figuri.
- `predict.py` — demonstrația de clasificare a unei leziuni din test.
- `date/leziuni.npz` — imagini ADC și metadate, cu atribuirea documentată în `DATA.md`.
- `rezultate/` — imagini, fișier JSON cu metrici, CSV cu predicții și modelul antrenat; se regenerează la rulare.
- `raport.tex` — sursa editabilă a raportului; compilare `xelatex raport.tex` (de două ori, pentru referințe).

## Rezultate obținute efectiv

223 leziuni / 151 pacienți la antrenare, 76 leziuni / 49 pacienți la test. Pe test, subspațiile PCA au 54/76 predicții corecte (71,1%), AUC 0,751, sensibilitate 64,3% și specificitate 75,0%. Reperul media ADC centrală are AUC 0,829 și sensibilitate mai mare, dar specificitate mai mică. Aceste rezultate nu validează utilizarea medicală.

Corelațiile absolute dintre primele cinci scoruri PCA comune și eticheta binară, doar pe antrenare, sunt calculate în `main.py` și salvate în `rezumat.json`; legătura cu tema Cursului 9 este discutată în raport. Acestea sunt corelații descriptive, nu teste de semnificație.

## Pregătirea pentru predare

1. Dezarhivează proiectul. Creează un repository **propriu** pe GitHub.
2. Încarcă fișierele păstrând structura directoarelor și `DATA.md` (atribuirea datelor). De exemplu, din directorul extras, prin terminal: `git init`, `git add .`, `git commit -m "Proiect algebra liniara"`, apoi conectează repository-ul gol conform comenzilor GitHub și execută `git push`.
3. Copiază URL-ul depozitului propriu în câmpul de pe coperta PDF. Completează și numele/grupa. Salvează PDF-ul completat și verifică faptul că URL-ul este vizibil.

În raport, depozitul din bibliografie este **sursa datelor**, nu depozitul propriu al acestui proiect.
