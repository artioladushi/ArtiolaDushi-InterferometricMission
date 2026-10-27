# SpOC 3 – Interferometric Mission (Large observatory in halo)

Projekt për lëndën *Dizajn dhe Analizë të Algoritmeve*.
Problemi: [ESA Optimize – SpOC 3 Interferometric Mission](https://optimize.esa.int/challenge/spoc-3-interferometric-mission), instanca **large-observatory-in-halo**.

## Përmbledhje

40 satelitë fluturojnë rreth një "mothership" në orbitë halo (Toka–Hëna). Duhet të zgjedhim pozicionin dhe shpejtësinë fillestare të secilit (240 variabla), që formacioni të japë sa më shumë **baseline të ndryshme** (zhvendosje të ndryshme çiftesh) në tri vëzhgime: t = 0, pas 1 periudhe dhe pas 2 periudhash.

**Rezultati më i mirë i verifikuar: 1.5663** (`results/fast/refined_seed13.json`), i kontrolluar me `udp.fitness` nga kodi zyrtar. Sipas fragmenteve të leaderboard-it që pashë, rezultati më i mirë publik ishte rreth 1.596; ky numër mund të jetë i vjetruar.

## Si llogaritet objektivi

Çdo satelit projektohet në rrjetën 21×21×21, pastaj në tri plane (XY, XZ, YZ). Për çdo plan, *fill factor* është numri i zhvendosjeve të ndryshme midis qelizave të zëna, pjesëtuar me 41×41 = 1681. Objektivi është minus **minimumi** mbi tri vëzhgimet i shumës së tri fill factor-ëve.

Shënim: teksti i faqes së ESA-s flet për `max`, por kodi zyrtar kthen `-min(fill_factor)`. Kodi është ai që vlerëson, ndaj përdorim minimumin. Pra çdo rezultat është i formës k/1681 dhe rezultati më i mirë ynë është 2633/1681.

## Qasja

1. **Analiza.** Dinamika është lineare (matricat STM), dhe një satelit i zgjedhur rastësisht mbetet brenda rrjetës në të tri kohët me probabilitet vetëm 2·10⁻⁵ (`scripts/explore.py`). Kjo e bën kërkimin mbi 240 variablat e papërpunuara pothuajse të pamundur.
2. **Ri-parametrizim.** Zgjedhim pozicionin në t = 0 dhe në t = 1 periudhë dhe zgjidhim shpejtësinë që i lidh (një shumëzim 3×3; numri i kushtëzimit është 9.6). Kështu mbijeton rreth 3.2% e kandidatëve (`scripts/explore2.py`), pra rreth 1,600 herë më shumë.
3. **Evaluator i shpejtë** (`src/evaluator.py`): numëron zhvendosjet e ndryshme direkt, pa autokorrelacion. Verifikuar kundër `udp.fitness` zyrtar (`scripts/check_eval.py`, diferenca 0 ose rreth 1e-16).
4. **Simulated annealing mbi nënbashkësi** të një pool-i kandidatësh (`scripts/search.py`, versioni i ngadaltë).
5. **Përditësim inkremental me numba** (`src/fast_search.py`): mban një numërues për çdo zhvendosje dhe një ndërrim satelitësh kushton O(n), jo O(n²).
6. **Rifillim nga zgjidhja më e mirë** (`scripts/refine.py`) me temperaturë më të ulët.
7. **Lëvizje të vazhdueshme** (`src/cont_search.py`): në vend të ndërrimit nga pool-i, zhvendos pak një satelit dhe rillogarit shpejtësinë. Logjika u testua kundër evaluatorit me matrica të rreme; rezultati mbi problemin real është ende i pa regjistruar (shih më poshtë).

## Rezultatet

| Metodë | Rezultati | Shënim |
|---|---|---|
| Kërkim rastësor, 240 variabla | 0.0018 | 20,000 vlerësime, 96 s |
| Differential evolution, 240 variabla | 0.0054 | 37,200 vlerësime, 190 s, pa akordim |
| 40 satelitë të rastësishëm nga pool-i | rreth 0.90–1.05 | pa kërkim |
| Annealing i ngadaltë (`search.py`) | 1.458 – 1.483 | disa seed-e; 200,000 iteracione rreth 400 s |
| Annealing inkremental (`fast_search.py`) | 1.5402 – 1.5592 | 4 seed-e; seed 3 me 10M iteracione, 521 s |
| Rifillim (`refine.py`) | 1.5640 – **1.5663** | seed 13 me T 0.0012 → 0.00005, 10M iteracione |
| Lëvizje të vazhdueshme (`cont_search.py`) | *për t'u plotësuar* | |

Krahasimi me DE nuk është plotësisht i drejtë: DE mori vetëm 37 mijë vlerësime dhe pa akordim, kështu që nuk tregon se asnjë metodë mbi variablat e papërpunuara nuk mund të funksionojë.

## Kompleksiteti (vlerësime nga analiza e kodit)

n = 40 satelitë, G = 21 (konstante).

| Veprim | Kosto |
|---|---|
| Vlerësim i plotë i një zgjidhjeje (`evaluator.py`) | O(n² log n) |
| Një ndërrim me përditësim inkremental (`fast_search.py`) | O(n) |
| Memoria e numëruesve | O(G²) |
| Gjithë kërkimi | O(iteracione · n) |

Praktikisht, iteracioni u shpejtua nga rreth 2 ms në rreth 50 µs.

## Kufizime

- Annealing është heuristikë: nuk ka garanci cilësie dhe nuk dimë sa larg jemi nga optimumi.
- Kërkimi me ndërrim nga pool-i i fundëm ngec te vlera të caktuara; ekzekutimet me temperaturë më të lartë dhe lëvizjet e vazhdueshme synojnë ta kapërcejnë këtë.
- Verifikimi është kundër kodit zyrtar `golomb_hard.py` nga repo `esa/SpOC3`. Nuk e di nëse platforma Optimize ende pranon dorëzime.

## Struktura

```
src/        evaluator.py, fast_search.py, cont_search.py, udp_halo.py
scripts/    test, explore, explore2, check_eval, baseline, search, refine, verify
results/    best_solution_final.json, fast/ (fast_*, refined_*, cont_*), annealing_slow/
```

`src/udp_halo.py` është skedari zyrtar i problemit nga ESA (`golomb_hard.py`), nën licencën MPL 2.0 (shih `LICENSE`).

## Si ekzekutohet

Të gjitha komandat nga **folderi kryesor**.

```bash
conda create -n spoc3 -c conda-forge python=3.11 "heyoka.py=3.2.0" pygmo numpy scipy matplotlib pillow numba
conda activate spoc3

python scripts/check_eval.py                     # evaluatori im kundrejt atij zyrtar
python src/fast_search.py 1 10000000             # seed, iteracione [T0 T1]
python scripts/refine.py results/fast/refined_seed13.json 21 10000000 0.0012 0.00005
python src/cont_search.py results/fast/refined_seed13.json 31 5000000   # T0 T1 sigma p_global opsionale
python scripts/verify.py results/fast/refined_seed13.json               # kontroll kundrejt udp.fitness
```

Heyoka duhet të jetë versioni 3.2.0 (4.0.0 jep gabim gjatë ngarkimit të problemit).