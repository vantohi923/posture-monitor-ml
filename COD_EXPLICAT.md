# 🧩 Codul explicat: ce face fiecare fișier și fiecare funcție

> README-ul principal spune **ce** am construit și **de ce**. Fișierul acesta spune **cum**:
> trece prin fiecare fișier din `src/`, în ordinea în care l-am scris, și explică fiecare funcție
> și fiecare bucată importantă de cod.

## Pe scurt: ce face proiectul

O aplicație care te urmărește prin camera laptopului și te avertizează când stai cocoșat:

```
📷 cadru  ──►  🦴 33 de puncte  ──►  📐 6 numere  ──►  🤖 model  ──►  drept / cocoșat / aplecat  ──►  🚨 alertă
 (OpenCV)      (MediaPipe)           (features.py)     (antrenat de mine)                             (după 3 s)
```

Proiectul are **două părți**:

| Parte | Când rulează | Fișiere |
|---|---|---|
| **Antrenare** (offline) | o singură dată, când am date noi | `collect_data.py` → `explore.py` → `train.py` → `evaluate.py` |
| **Aplicația** (live) | de fiecare dată când o pornesc | `app.py` |

Amândouă folosesc **aceleași** două fișiere de bază: `pose_detector.py` (găsește corpul) și
`features.py` (transformă corpul în numere). Așa, modelul primește live exact același tip de numere
pe care l-a văzut la antrenare.

## Cuprins

1. [`pose_detector.py`: găsește corpul în imagine](#1-pose_detectorpy-găsește-corpul-în-imagine)
2. [`features.py`: din puncte în numere](#2-featurespy-din-puncte-în-numere)
3. [`test_camera.py`: verific camera și numerele](#3-test_camerapy-verific-camera-și-numerele)
4. [`collect_data.py`: îmi strâng datele](#4-collect_datapy-îmi-strâng-datele)
5. [`explore.py`: mă uit la date](#5-explorepy-mă-uit-la-date)
6. [`train.py`: compar modelele](#6-trainpy-compar-modelele)
7. [`evaluate.py`: analizez erorile și salvez modelul](#7-evaluatepy-analizez-erorile-și-salvez-modelul)
8. [`app.py`: aplicația live](#8-apppy-aplicația-live)
9. [Funcțiile din biblioteci pe care le folosesc](#9-funcțiile-din-biblioteci-pe-care-le-folosesc)

---

## 1. `pose_detector.py`: găsește corpul în imagine

**Rolul:** ascunde partea complicată de MediaPipe într-o clasă mică, ca restul scripturilor să
scrie doar două linii:

```python
detector = DetectorCorp()
puncte = detector.detecteaza(cadru)   # lista cu 33 de puncte sau None
```

### `class DetectorCorp`

#### `__init__(self, video=True, segmentare=False)`: pregătește detectorul

Se apelează o singură dată, la pornire. Încarcă modelul MediaPipe din
`models/pose_landmarker_full.task` (9,4 MB, descărcat de la Google).

| Parametru | Ce înseamnă |
|---|---|
| `video=True` | pentru camera live: MediaPipe folosește și cadrele anterioare, deci punctele sunt mai stabile |
| `video=False` | pentru poze separate, fără legătură între ele (le folosesc în Ziua 8) |
| `segmentare=True` | calculează și **masca persoanei** (unde e omul și unde e fundalul), pentru Ziua 9 |

Mai pregătește trei variabile:
- `self.start`: momentul pornirii, ca să pot calcula timpul fiecărui cadru;
- `self.ultimul_timp_ms`: timpul ultimului cadru trimis;
- `self.ultima_masca`: masca persoanei, dacă am cerut segmentare.

#### `detecteaza(self, cadru_bgr)`: găsește cele 33 de puncte

Se apelează **la fiecare cadru**. Pașii:

1. **Convertește culorile din BGR în RGB** (Lab 7 / Lab 13). OpenCV ține culorile în ordinea
   albastru-verde-roșu, iar MediaPipe le vrea roșu-verde-albastru.
2. **Calculează timpul cadrului** (doar în modul video). MediaPipe cere un timp în milisecunde
   care **crește mereu**. `max(..., self.ultimul_timp_ms + 1)` garantează asta chiar dacă două cadre
   vin în aceeași milisecundă.
3. **Rulează modelul:** `detect_for_video` în modul video, `detect` pentru poze.
4. **Salvează masca**, dacă există.
5. **Returnează** punctele primei persoane sau `None` dacă nu e nimeni în cadru.

Fiecare dintre cele 33 de puncte are 4 valori:

| Valoare | Ce înseamnă | Exemplu |
|---|---|---|
| `x` | poziția orizontală, de la 0 (stânga) la 1 (dreapta) | 0.52 = puțin la dreapta mijlocului |
| `y` | poziția verticală, de la 0 (sus) la 1 (jos). **Crește în jos!** | 0.30 = în treimea de sus |
| `z` | adâncimea, estimată față de șolduri (negativ = mai aproape de cameră) | −1.2 |
| `visibility` | cât de sigur e MediaPipe că punctul se vede, de la 0 la 1 | 0.98 = sigur |

---

## 2. `features.py`: din puncte în numere

**Rolul:** cele 33 de puncte sunt prea multe și depind de unde stai în cadru. Le transform în
**6 numere** care descriu doar **postura**.

### Constantele

```python
NAS = 0
URECHE_STG, URECHE_DR = 7, 8
UMAR_STG, UMAR_DR = 11, 12
```

Sunt pozițiile din lista MediaPipe ale punctelor de care am nevoie. De exemplu, `puncte[11]` e
umărul stâng.

`NUME_CARACTERISTICI` e lista cu numele celor 6 numere. O folosesc peste tot: ca antet în CSV,
la antrenare și în aplicație, ca ordinea să fie mereu aceeași.

### `distanta(a, b)`: distanța dintre două puncte

```python
return math.hypot(a.x - b.x, a.y - b.y)
```

E teorema lui Pitagora: `√(Δx² + Δy²)`.

**Exemplu:** umărul stâng la (0.60, 0.70), cel drept la (0.40, 0.70) → distanța = √(0.2² + 0²) = **0.20**.

### `extrage_caracteristici(puncte)`: cele 6 numere

**Pasul 1: verificări.** Dacă un umăr are `visibility < 0.5` sau umerii sunt practic în același
punct, returnează `None`. Fără umeri buni, orice calcul ar fi greșit.

**Pasul 2: mediile.** Calculează înălțimea medie a umerilor (`umeri_y`), a urechilor (`urechi_y`)
și adâncimea medie a umerilor (`umeri_z`).

**Pasul 3: cele 6 numere, toate împărțite la lățimea umerilor.**

```
        👂      👂          ← urechi_y
             👃            ← NAS.y
                           ↕  cap_umeri = (umeri_y − urechi_y) / latime_umeri
   💪─────────────💪       ← umeri_y
   ←─ latime_umeri ─→
```

| # | Caracteristică | Formula | Ce arată | Media drept / cocoșat / aplecat |
|---|---|---|---|---|
| 1 | `cap_umeri` | (umeri_y − urechi_y) / lățime | cât de sus e capul față de umeri; **scade** când te cocoșezi | 0.79 / 0.68 / 0.65 |
| 2 | `nas_umeri` | (umeri_y − nas_y) / lățime | la fel, dar cu nasul; scade și mai mult, pentru că și capul se înclină | 0.72 / 0.56 / 0.49 |
| 3 | `latime_umeri` | distanța dintre umeri (**neîmpărțită**) | cât de aproape ești de cameră; **crește** când te apleci | 0.48 / 0.50 / 0.57 |
| 4 | `diferenta_umeri` | (umăr_stg_y − umăr_dr_y) / lățime | un umăr mai jos decât celălalt | ~0 |
| 5 | `diferenta_urechi` | (ureche_stg_y − ureche_dr_y) / lățime | capul înclinat într-o parte | ~0 |
| 6 | `adancime_cap` | (nas_z − umeri_z) / lățime | cât de în față e capul (z e doar estimat, deci zgomotos) | ~−1.2 |

**De ce împart la lățimea umerilor?** Dacă te apropii de cameră, toate distanțele cresc. Raportul
dintre ele rămâne însă același, deci numerele descriu **forma** posturii, nu distanța față de
cameră. `latime_umeri` e singura lăsată neîmpărțită, tocmai ca să rețină cât de aproape ești,
lucru care deosebește „aplecat” de celelalte.

---

## 3. `test_camera.py`: verific camera și numerele

**Rolul:** un script de verificare. Pornește camera, desenează **scheletul** pe corp și scrie cele
6 numere pe ecran, live.

Nu are funcții proprii, doar o buclă `while True` care, la fiecare cadru:

1. **citește** cadrul cu `camera.read()`;
2. **găsește** punctele cu `detector.detecteaza(cadru)`;
3. **desenează** scheletul cu `drawing_utils.draw_landmarks(...)`, adică puncte unite prin linii;
4. **calculează** cele 6 numere;
5. **întoarce imaginea în oglindă** cu `cv2.flip(cadru, 1)`, ca să fie natural, ca într-o oglindă;
6. **scrie** numerele cu `cv2.putText`, **după** flip, altfel textul ar ieși în oglindă. Dacă umerii
   nu se văd, scrie cu roșu „Umerii nu se vad”;
7. **iese** la tasta `q`.

Rulare: `python src/test_camera.py`

---

## 4. `collect_data.py`: îmi strâng datele

**Rolul:** construiește **setul de date propriu**. Stau în fața camerei, apăs o tastă pentru
postura în care sunt, iar fiecare cadru devine un rând în CSV.

Rulare: `python src/collect_data.py <persoana> <sesiune>`, de exemplu
`python src/collect_data.py frate acasa_zi`.

### Bucățile scriptului

**1. Argumentele din linia de comandă.** `sys.argv` e lista cuvintelor scrise după `python`.
Dacă nu sunt exact 3 (scriptul, persoana, sesiunea), afișează cum se folosește și se oprește.

**2. Fișierul CSV.**
- Calea e `data/<persoana>_<sesiune>.csv`.
- **Protecție:** dacă fișierul există deja, se oprește („Exista deja...”), ca să nu șteargă o
  sesiune înregistrată.
- Scrie **antetul**: `persoana, sesiune, eticheta` + cele 6 nume de caracteristici.

**3. Tastele și contorul.**
```python
TASTE = {ord("1"): "drept", ord("2"): "cocosat", ord("3"): "aplecat"}
numar = {"drept": 0, "cocosat": 0, "aplecat": 0}
```
`ord("1")` e codul numeric al tastei „1”, adică 49. `numar` ține câte rânduri am salvat din
fiecare postură.

**4. Bucla, la fiecare cadru:**
- dacă am o etichetă aleasă **și** se vede o persoană, calculează cele 6 numere și scrie rândul:
  ```
  frate,acasa_zi,cocosat,0.66,0.52,0.49,0.02,-0.03,-1.25
  ```
- **la fiecare al 15-lea rând** dintr-o postură (`numar[eticheta] % 15 == 0`) salvează și **poza**
  în `data/imagini/<eticheta>/`. Pozele sunt pentru experimentul de robustețe din Ziua 8;
- afișează eticheta curentă și contorul;
- tastele: `1` / `2` / `3` aleg postura, `0` = pauză (nu salvează nimic), `q` = ieșire.

**5. La final** închide fișierul (`fisier.close()`), ca datele să fie scrise complet pe disc.

---

## 5. `explore.py`: mă uit la date

**Rolul:** înainte de orice model, verific că datele sunt bune.

| Linia | Ce face |
|---|---|
| `glob.glob("data/*.csv")` | găsește toate fișierele CSV din `data/` |
| `pd.concat([...], ignore_index=True)` | le lipește într-un singur tabel |
| `value_counts()` pe `eticheta` / `persoana` / `sesiune` | câte rânduri am din fiecare: clasele sunt echilibrate? |
| `groupby("eticheta")[...].mean()` | media fiecărei caracteristici pe fiecare postură |
| `date.boxplot(..., by="eticheta")` | 6 grafice cu „cutii”: se vede ce caracteristică separă posturile |

**Cum citești un boxplot:** cutia conține jumătatea din mijloc a valorilor, iar linia din cutie e
mediana. Dacă cutiile pentru „drept” și „cocoșat” **nu se suprapun**, caracteristica le separă bine.

Rulare: `python src/explore.py`

---

## 6. `train.py`: compar modelele

**Rolul:** compară 3 modele în **două feluri de testare**, ca să arate diferența dintre o testare
greșită și una corectă.

### Datele

```python
X = date[NUME_CARACTERISTICI]   # intrările: cele 6 numere
y = date["eticheta"]            # răspunsul corect
```

**Grupurile:** dacă am mai multe persoane, grupul e **persoana**; dacă am una singură, grupul e
**sesiunea**. Grupul spune ce trebuie ținut deoparte la test.

### Cele 3 modele

| Model | Ce face |
|---|---|
| `DummyClassifier(strategy="most_frequent")` | **baseline**: spune mereu postura cea mai frecventă. Orice model real trebuie să-l bată |
| `make_pipeline(StandardScaler(), LogisticRegression())` | aduce numerele la aceeași scară, apoi trasează **granițe drepte** între posturi |
| `RandomForestClassifier(n_estimators=200)` | **200 de arbori de decizie** care votează |

### Cele două testări

| | Cum împarte datele | Rezultat (1 persoană) |
|---|---|---|
| ❌ `KFold(5, shuffle=True)` | amestecă rândurile și le împarte în 5 părți | Random Forest **0.97** |
| ✅ `LeaveOneGroupOut()` | ține deoparte **un grup întreg** (o sesiune sau o persoană) | Random Forest **0.41** |

**De ce prima e greșită:** cadrele vecine dintr-un video sunt aproape identice. Amestecate, unul
ajunge la antrenare și „geamănul” lui la test, deci modelul doar recunoaște ce a văzut deja. Asta
se numește **data leakage**.

`cross_val_score(..., scoring="f1_macro")` antrenează și testează de mai multe ori și dă scorul
F1 macro pentru fiecare rundă. Afișez media lor.

Rulare: `python src/train.py`

---

## 7. `evaluate.py`: analizez erorile și salvez modelul

**Rolul:** ia modelul ales (regresia logistică), află **unde** greșește, apoi îl antrenează pe
toate datele și îl salvează pentru aplicație.

| Pas | Cod | Ce face |
|---|---|---|
| 1 | `cross_val_predict(..., cv=LeaveOneGroupOut())` | pentru **fiecare rând**, o predicție făcută de un model care **nu i-a văzut grupul** |
| 2 | `classification_report(y, predictii)` | precision, recall și F1 pentru fiecare postură |
| 3 | `ConfusionMatrixDisplay.from_predictions(...)` | **matricea de confuzie** → `results/matrice_confuzie.png` |
| 4 | `date.groupby(grupuri)["corect"].mean()` | pe ce persoană sau sesiune greșește cel mai des |
| 5 | `model.fit(X, y)` | antrenează modelul final pe **toate** datele |
| 6 | `permutation_importance(...)` | ce caracteristică contează cel mai mult → `results/importanta.png` |
| 7 | `joblib.dump(model, "models/model.joblib")` | salvează modelul (2 KB) pentru `app.py` |

**Precision și recall pe exemplul „cocoșat”:**
- **precision:** din toate cadrele pe care modelul le-a numit „cocoșat”, câte chiar erau cocoșate;
- **recall:** din toate cadrele care erau cocoșate, câte a prins modelul.

**Matricea de confuzie:** rândurile sunt răspunsul corect, coloanele predicția. Pe diagonală sunt
nimeririle, iar în afara ei confuziile. De exemplu, 940 de cadre „cocoșat” au fost prezise „drept”.

**Permutation importance:** amestec la întâmplare o singură coloană, de exemplu `nas_umeri`, și
văd cât scade scorul. Dacă scade mult, coloana contează mult.

Rulare: `python src/evaluate.py`

---

## 8. `app.py`: aplicația live

**Rolul:** aplicația pe care o folosești. Încarcă modelul salvat și, la fiecare cadru, decide
postura, o netezește în timp și te avertizează dacă stai greșit prea mult.

### La pornire

```python
SECUNDE_PANA_LA_ALERTA = 3
model = joblib.load("models/model.joblib")
ultimele_caracteristici = deque(maxlen=7)    # filtrul median (Lab 5)
ultimele_probabilitati = deque(maxlen=15)    # filtrul medie (Lab 4)
inceput_postura_gresita = None
```

`deque(maxlen=7)` e o listă care ține **doar ultimele 7** elemente. Când adaug al 8-lea, primul iese
singur.

### În buclă, la fiecare cadru

**1. Găsește punctele și cele 6 numere**, exact ca la antrenare.

**2. Filtrul median pe caracteristici (Lab 5).**
```python
mediana = np.median(ultimele_caracteristici, axis=0)
```
Ia mediana fiecărei coloane pe ultimele 7 cadre. Dacă într-un cadru MediaPipe „sare”, valoarea
greșită e ignorată:
```
cap_umeri pe 7 cadre:  0.61 0.60 0.62 [0.20] 0.61 0.59 0.60
sortate:               0.20 0.59 0.60 [0.60] 0.61 0.61 0.62   → mediana = 0.60 ✅
```

**3. Probabilitățile și filtrul medie (Lab 4).**
```python
ultimele_probabilitati.append(model.predict_proba(intrare)[0])
medie = np.mean(ultimele_probabilitati, axis=0)
postura = model.classes_[np.argmax(medie)]
```
- `predict_proba` dă probabilitatea fiecărei posturi, de exemplu `[0.10, 0.25, 0.65]` pentru
  aplecat / cocoșat / drept;
- `np.mean(..., axis=0)` face media pe ultimele 15 cadre, deci un cadru nesigur nu mai schimbă eticheta;
- `np.argmax` găsește poziția celei mai mari probabilități, iar `model.classes_` o transformă în nume.

**4. Cronometrul pentru alertă.**
```
postura greșită și cronometrul oprit  →  pornește cronometrul (inceput_postura_gresita = acum)
postura greșită și cronometrul pornit →  durata = acum − inceput_postura_gresita
postura „drept” sau nimeni în cadru   →  cronometrul se resetează (durata = 0)
alerta = durata > 3 secunde
```

**5. Afișarea.**
- chenar de 15 pixeli, **verde** `(0, 200, 0)` sau **roșu** `(0, 0, 255)`. Culorile în OpenCV sunt
  **BGR**, deci roșul e ultimul număr;
- textul `Postura: cocosat (2s)` sus;
- la alertă, „INDREAPTA-TE!” mare, jos.

**6. Ieșirea:** tasta `q`, apoi închide camera și ferestrele.

Rulare: `python src/app.py`

---

## 9. Funcțiile din biblioteci pe care le folosesc

| Funcție | Bibliotecă | Ce face |
|---|---|---|
| `cv2.VideoCapture(0)` | OpenCV | deschide camera 0 (camera laptopului) |
| `camera.read()` | OpenCV | citește un cadru; întoarce `(ok, imagine)` |
| `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` | OpenCV | schimbă ordinea culorilor |
| `cv2.flip(img, 1)` | OpenCV | oglindește imaginea pe orizontală |
| `cv2.putText(...)` | OpenCV | scrie text pe imagine |
| `cv2.rectangle(...)` | OpenCV | desenează un dreptunghi (chenarul) |
| `cv2.imshow` / `cv2.waitKey(1)` | OpenCV | afișează fereastra / așteaptă 1 ms o tastă |
| `cv2.imwrite(cale, img)` | OpenCV | salvează imaginea pe disc |
| `PoseLandmarker` | MediaPipe | modelul pre-antrenat care găsește cele 33 de puncte |
| `pd.read_csv` / `pd.concat` | pandas | citește un CSV / lipește mai multe tabele |
| `value_counts()` / `groupby().mean()` | pandas | numără valorile / media pe grupuri |
| `np.median` / `np.mean` / `np.argmax` | numpy | mediană / medie / poziția maximului |
| `deque(maxlen=n)` | collections | listă care ține doar ultimele `n` elemente |
| `make_pipeline(StandardScaler(), ...)` | scikit-learn | leagă scalarea și modelul într-un singur model |
| `cross_val_score` / `cross_val_predict` | scikit-learn | testare încrucișată: scoruri / predicții |
| `KFold` / `LeaveOneGroupOut` | scikit-learn | împărțire aleatoare / ține deoparte câte un grup |
| `classification_report` | scikit-learn | precision, recall, F1 pe fiecare clasă |
| `permutation_importance` | scikit-learn | importanța fiecărei caracteristici |
| `joblib.dump` / `joblib.load` | joblib | salvează / încarcă modelul antrenat |
| `time.time()` / `time.monotonic()` | time | ora curentă în secunde (pentru cronometru și timpul cadrelor) |
