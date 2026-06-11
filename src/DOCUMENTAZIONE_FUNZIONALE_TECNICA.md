# Sistema embedded per il rilevamento di pallet e barcode

## Documentazione funzionale e tecnica del codice Raspberry Pi + Picamera2 + Hailo

## Indice

- [1. Scopo del sistema](#1-scopo-del-sistema)
- [2. Vista funzionale](#2-vista-funzionale)
- [3. Struttura del repository](#3-struttura-del-repository)
- [4. Versioni della pipeline live](#4-versioni-della-pipeline-live)
- [5. Sequenza tecnica di esecuzione](#5-sequenza-tecnica-di-esecuzione)
- [6. Quality gate globale](#6-quality-gate-globale)
- [7. Inferenza Hailo](#7-inferenza-hailo)
- [8. Post-processing YOLOv8](#8-post-processing-yolov8)
- [9. Filtri geometrici sui barcode](#9-filtri-geometrici-sui-barcode)
- [10. Associazione barcode–pallet](#10-associazione-barcodepallet)
- [11. Lettura del barcode](#11-lettura-del-barcode)
- [12. Smoothing temporale delle detection](#12-smoothing-temporale-delle-detection)
- [13. Stabilizzazione video](#13-stabilizzazione-video)
- [14. Controllo della frequenza](#14-controllo-della-frequenza)
- [15. Profilazione della pipeline](#15-profilazione-della-pipeline)
- [16. Identità del pallet](#16-identità-del-pallet)
- [17. Conversione pixel-centimetri](#17-conversione-pixel-centimetri)
- [18. Annotazioni grafiche](#18-annotazioni-grafiche)
- [19. Interazione durante il live](#19-interazione-durante-il-live)
- [20. Output prodotti](#20-output-prodotti)
- [21. Dirty benchmark](#21-dirty-benchmark)
- [22. Dipendenze ricavate dal codice](#22-dipendenze-ricavate-dal-codice)
- [23. Avvio previsto della pipeline finale](#23-avvio-previsto-della-pipeline-finale)
- [24. Parametri della variante finale](#24-parametri-della-variante-finale)
- [25. Stato effettivo del codice presente nell’archivio](#25-stato-effettivo-del-codice-presente-nellarchivio)
- [26. Integrazione minima consigliata](#26-integrazione-minima-consigliata)
- [27. Limiti architetturali](#27-limiti-architetturali)
- [28. Taratura consigliata](#28-taratura-consigliata)
- [29. Troubleshooting](#29-troubleshooting)
- [30. Miglioramenti futuri](#30-miglioramenti-futuri)
- [31. Sintesi conclusiva](#31-sintesi-conclusiva)
- [32. Appendice: codice storico in `backup/` e `deprecated/`](#32-appendice-codice-storico-in-backup-e-deprecated)

---

> Documento ricavato dall’analisi statica completa dell’archivio `src.7z`.
> 
> Il repository contiene il codice applicativo, due modelli compilati in formato HEF, immagini di prova, strumenti di benchmark e più versioni della pipeline. Questa documentazione distingue sempre tra **funzionamento progettato** e **stato effettivo del codice presente nell’archivio**.

---

## 1. Scopo del sistema

Il progetto realizza una pipeline di visione artificiale embedded pensata per essere eseguita su una piattaforma Raspberry Pi dotata di:

- camera gestita tramite **Picamera2/libcamera**;
- acceleratore AI **Hailo**, utilizzato attraverso HailoRT;
- due reti neurali distinte, compilate in formato **HEF**:
  - `best_pallet.hef`, per il rilevamento dei pallet;
  - `best_barcode.hef`, per il rilevamento dei barcode;
- OpenCV per acquisizione, elaborazione, annotazione e registrazione video;
- pyzbar e, nelle varianti più evolute, OCR di fallback per leggere il contenuto del barcode.

Dal punto di vista funzionale, il sistema deve:

1. acquisire un flusso video dalla camera;
2. individuare i pallet presenti in ogni frame;
3. individuare i barcode;
4. associare ciascun barcode al pallet più plausibile;
5. decodificare il barcode o leggere il testo human-readable stampato sull’etichetta;
6. visualizzare i risultati in tempo reale oppure lavorare in modalità headless;
7. registrare metriche, rilevamenti e associazioni in CSV;
8. produrre un report Excel finale;
9. opzionalmente registrare il video annotato;
10. ridurre l’impatto di blur, vibrazioni, falsi positivi intermittenti e variazioni di luminosità.

Il risultato non è quindi un semplice detector, ma una pipeline completa che combina **acquisizione, inferenza, post-processing, associazione logica, lettura del codice, stabilizzazione e logging**.

---

## 2. Vista funzionale

### 2.1 Attori e componenti

| Componente | Ruolo |
|---|---|
| Raspberry Pi | Esegue il programma, controlla la camera e coordina l’acceleratore |
| Camera Module | Produce i frame del flusso video |
| Hailo/HailoRT | Esegue le due reti neurali compilate in HEF |
| Modello pallet | Restituisce le bounding box dei pallet |
| Modello barcode | Restituisce le bounding box dei barcode |
| Modulo barcode reader | Decodifica il payload o applica OCR sul crop |
| Modulo di matching | Associa ogni barcode a un pallet |
| Moduli di qualità e smoothing | Riducono inferenze inutili e instabilità temporale |
| Logger | Salva dati per frame e per oggetto |
| OpenCV | Gestisce overlay, preview, screenshot e video |

### 2.2 Flusso funzionale principale

```mermaid
flowchart TD
    A[Picamera2 acquisisce il frame] --> B[Conversione XRGB/BGRA in BGR]
    B --> C[Crop centrale quadrato]
    C --> D[Calcolo qualità del frame]
    D -->|Qualità insufficiente| E[Salta inferenza e logging del frame]
    D -->|Qualità sufficiente| F[Inferenza modello pallet su Hailo]
    F --> G[Inferenza modello barcode su Hailo]
    G --> H[Decode YOLOv8 + NMS]
    H --> I[Filtri geometrici sui barcode]
    I --> J[Matching barcode → pallet]
    J --> K[Decode pyzbar / OCR di fallback]
    K --> L[Smoothing temporale delle bounding box]
    L --> M[Disegno box, testi, statistiche e associazioni]
    M --> N[Stabilizzazione opzionale del solo output]
    N --> O[Preview o modalità headless]
    N --> P[Registrazione video opzionale]
    N --> Q[CSV frame + CSV rilevamenti]
    Q --> R[Esportazione report Excel alla chiusura]
```

### 2.3 Risultato atteso per ogni frame

La struttura logica restituita dal detector è un dizionario con tre insiemi principali:

```python
{
    "pallets":  [...],
    "barcodes": [...],
    "matches":  [...]
}
```

Ogni pallet contiene almeno:

```python
{
    "bbox": (x1, y1, x2, y2),
    "conf": 0.93,
    "class_id": 0,
    "label": "pallet"
}
```

Ogni barcode contiene almeno:

```python
{
    "bbox": (x1, y1, x2, y2),
    "conf": 0.88,
    "class_id": 0,
    "label": "barcode",
    "text": ""
}
```

Nella variante più evoluta sono previsti anche:

```python
{
    "testo_barcode": "1234567890123",
    "decoded": [...],
    "pallet_id": 17,
    "id_pallet_associato": 17
}
```

Un elemento di `matches` collega il barcode al pallet:

```python
{
    "barcode": {...},
    "pallet": {...},          # oppure None
    "distance": 0.0,
    "pallet_id": 17,
    "text": "1234567890123",
    "decoded": [...]
}
```

---

## 3. Struttura del repository

L’archivio contiene il contenuto di quella che, nei percorsi importati dal codice, è considerata la directory `src/`.

```text
src/
├── cli/
│   ├── hailo_picamera2_live.py
│   ├── hailo_picamera2_live_qt.py
│   └── hailo_picamera2_live_qt_f.py
│
├── inference/
│   ├── barcode_reader.py
│   ├── dual_model_detector.py
│   ├── hailo_picamera_runner.py
│   ├── video_stabilizer.py
│   ├── yolov8_postprocess.py
│   │
│   ├── feature/
│   │   ├── barcode_reader.py
│   │   └── dual_model_detector.py
│   │
│   ├── logger/
│   │   ├── csv_logger.py
│   │   └── excel_exporter.py
│   │
│   └── utils/
│       ├── barcode_log_filter.py
│       ├── fps_rate_controller.py
│       ├── frame_quality.py
│       ├── metric_scale.py
│       └── temporal_smoother.py
│
├── model/
│   ├── best_pallet.hef
│   └── best_barcode.hef
│
├── tools/
│   ├── dirty_benchmark.py
│   └── make_dirty_benchmark.py
│
├── data/
├── data_test/
├── backup/
└── deprecated/
```

### 3.1 Contenuto rilevato

- 3 entry point live in `cli/`;
- 2 modelli HEF, per circa 20 MB complessivi;
- 22 immagini in `data/`;
- 8 immagini in `data_test/`;
- moduli attivi per inferenza, qualità, smoothing, logging e benchmark;
- 27 file Python aggiuntivi nelle directory `backup/` e `deprecated/`.

Le cartelle `backup/` e `deprecated/` documentano l’evoluzione del progetto, ma non devono essere considerate parte della pipeline finale.

---

## 4. Versioni della pipeline live

### 4.1 `hailo_picamera2_live.py`

È la versione base della pipeline live.

Funzioni principali:

- acquisizione con Picamera2;
- doppio modello pallet + barcode;
- preview OpenCV oppure modalità headless;
- registrazione AVI/MJPG opzionale;
- stabilizzazione visiva opzionale;
- logging CSV;
- esportazione Excel finale;
- monitor opzionale della nitidezza tramite varianza del Laplaciano.

La lettura del testo barcode è disattivata per impostazione predefinita e viene attivata con `--read-text`.

### 4.2 `hailo_picamera2_live_qt.py`

È una variante sperimentale separata dalla base per introdurre due funzioni senza alterare il comportamento originale:

- **quality gate**, che può saltare l’inferenza sui frame troppo mossi, scuri o privi di contrasto;
- **temporal smoothing**, che stabilizza le bounding box tra frame consecutivi.

Nonostante il suffisso `qt`, il codice non realizza un’interfaccia Qt vera e propria: la preview continua a essere gestita tramite `cv2.imshow()`.

### 4.3 `hailo_picamera2_live_qt_f.py`

È la variante funzionalmente più completa e rappresenta l’intento di versione finale.

Aggiunge:

- lettura barcode attiva per impostazione predefinita, disattivabile con `--no-read-text`;
- profiler delle fasi della pipeline;
- controllo della frequenza di inferenza con `--infer-every`;
- rate limiter per mantenere una cadenza coerente con il video;
- conversione operativa pixel-centimetri;
- identificativo “sticky” del pallet;
- filtro logico dei barcode associati a un pallet;
- debug periodico di testo e payload barcode;
- quality gate e temporal smoother;
- soglia dichiarata per il blur locale del crop barcode.

Questa è la versione da prendere come riferimento architetturale, ma presenta alcune incongruenze di integrazione descritte nella sezione **Stato effettivo e criticità**.

---

## 5. Sequenza tecnica di esecuzione

### 5.1 Inizializzazione

All’avvio, la variante finale esegue queste operazioni:

1. legge gli argomenti della riga di comando;
2. crea la directory di output;
3. costruisce i percorsi dei modelli HEF;
4. crea `DualModelDetector`;
5. crea un unico `VDevice` Hailo condiviso dai due modelli;
6. configura due network group, uno per modello;
7. crea i runner Hailo per pallet e barcode;
8. inizializza quality gate, smoother, stabilizzatore e rate controller;
9. configura Picamera2 nel formato `XRGB8888`;
10. apre il writer MJPG se è stata richiesta la registrazione;
11. avvia la camera;
12. entra nel loop real-time.

### 5.2 Acquisizione del frame

Il frame viene acquisito con:

```python
frame_main = picam2.capture_array("main")
```

Il formato XRGB/BGRA viene convertito in BGR:

```python
frame_bgr = cv2.cvtColor(frame_main, cv2.COLOR_BGRA2BGR)
```

Successivamente viene sempre applicato un crop centrale quadrato:

```python
frame_square = crop_to_square(frame_bgr)
```

Con la risoluzione predefinita `1280 × 960`, il risultato è un’immagine quadrata `960 × 960`, ottenuta rimuovendo porzioni laterali simmetriche.

L’opzione `--square` modifica anche la configurazione della camera, forzando direttamente larghezza e altezza al valore minimo tra i due.

### 5.3 Controllo del colore

L’opzione `--swap-rb` scambia i canali rosso e blu dopo la conversione iniziale. È pensata come correzione empirica quando la preview presenta una dominante cromatica anomala.

Deve essere usata con cautela, perché il detector considera l’array in ingresso come BGR e il runner lo converte successivamente in RGB. Uno scambio non necessario altera quindi anche l’ordine dei canali fornito al modello.

---

## 6. Quality gate globale

Il modulo `frame_quality.py` calcola tre metriche su una versione ridotta del frame, per impostazione predefinita `320 × 320`.

### 6.1 Metriche

| Metrica | Calcolo | Interpretazione |
|---|---|---|
| `blur_var` | Varianza del Laplaciano | Valore alto = maggiore nitidezza |
| `mean_luma` | Media dei livelli di grigio | Valore basso = scena scura |
| `std_luma` | Deviazione standard dei livelli di grigio | Valore basso = immagine piatta o a basso contrasto |

### 6.2 Regola di accettazione

Un frame viene accettato solo se soddisfa contemporaneamente:

```text
blur_var  >= blur_min
mean_luma >= luma_min
std_luma  >= std_min
```

Valori predefiniti:

```text
blur_min = 60.0
luma_min = 25.0
std_min  = 8.0
```

Se il gate è attivo e il frame non supera il controllo:

- le due inferenze Hailo non vengono eseguite;
- `pallets`, `barcodes` e `matches` vengono azzerati;
- sul frame compare `SKIP: LOW QUALITY`;
- il frame non viene registrato nei CSV dalla pipeline finale.

Il video annotato può comunque contenere il frame scartato, corredato dall’indicazione di bassa qualità.

### 6.3 Significato operativo

Il quality gate non migliora direttamente il modello. Riduce invece:

- inferenze eseguite su immagini quasi certamente inutilizzabili;
- falsi positivi prodotti da motion blur o low-light;
- dati poco affidabili nei log;
- carico computazionale medio, se una quota significativa dei frame viene scartata.

Le soglie sono empiriche e dipendono da ottica, esposizione, illuminazione, risoluzione e scena. Devono essere tarate sul setup reale.

---

## 7. Inferenza Hailo

### 7.1 VDevice condiviso

`DualModelDetector` crea un solo `VDevice` e configura al suo interno entrambi i modelli HEF.

La condivisione evita di creare due dispositivi logici indipendenti e centralizza la gestione dell’acceleratore.

La sequenza è:

```text
VDevice
├── network group pallet
└── network group barcode
```

Ogni modello dispone poi di un proprio `HailoPicameraRunner`.

### 7.2 Preprocessing del runner

`HailoPicameraRunner.preprocess()` applica:

1. resize con mantenimento dell’aspect ratio;
2. padding letterbox con valore 114;
3. conversione BGR → RGB;
4. conversione a `uint8`;
5. aggiunta della dimensione batch in `infer_raw()`.

Il formato finale è:

```text
(1, model_h, model_w, 3)
```

I modelli sono gestiti come reti con ingresso nominale `640 × 640`.

### 7.3 Esecuzione

Per ogni modello:

1. il network group viene attivato;
2. viene creato un contesto `InferVStreams`;
3. viene eseguita `infer()`;
4. gli output vengono restituiti in un dizionario indicizzato con i nomi originali dei layer HEF;
5. l’eventuale dimensione batch viene rimossa.

La pipeline esegue prima il modello pallet e poi il modello barcode. Le due inferenze sono quindi sequenziali.

### 7.4 Nomi dei layer

Il post-processing utilizza nomi hardcoded.

Per il modello pallet:

```text
best_pallet/conv41   best_pallet/conv42
best_pallet/conv52   best_pallet/conv53
best_pallet/conv62   best_pallet/conv63
```

Per il modello barcode:

```text
best_barcode/conv41  best_barcode/conv42
best_barcode/conv52  best_barcode/conv53
best_barcode/conv62  best_barcode/conv63
```

Le tre coppie rappresentano le scale con stride:

```text
8, 16, 32
```

La sostituzione dei file HEF con modelli che espongono nomi diversi richiede un aggiornamento del codice.

---

## 8. Post-processing YOLOv8

Il modulo `yolov8_postprocess.py` implementa il decode di una detection head YOLOv8 con Distribution Focal Loss.

### 8.1 Tensori attesi

Per ogni scala:

```text
reg_tensor  = (H, W, 4 × reg_max)
conf_tensor = (H, W, 1) oppure (H, W, nc)
```

Con `reg_max = 16`, il tensore di regressione ha 64 canali.

### 8.2 Decode

Il procedimento è:

1. applicazione della sigmoid ai logits di confidenza;
2. selezione delle celle sopra soglia;
3. reshape del tensore di regressione in `(H, W, 4, 16)`;
4. softmax sui 16 bin;
5. calcolo del valore atteso della distribuzione;
6. ricostruzione delle distanze sinistra, alto, destra e basso;
7. conversione in coordinate `xyxy` nello spazio modello;
8. clipping entro i limiti dell’ingresso.

### 8.3 Soglie pallet dipendenti dalla scala

La soglia pallet viene modificata in funzione dello stride:

| Stride | Moltiplicatore |
|---:|---:|
| 8 | `conf_pallet × 1.20` |
| 16 | `conf_pallet × 1.00` |
| 32 | `conf_pallet × 0.85` |

L’obiettivo è rendere più severa la scala fine e più permissiva la scala grossolana.

### 8.4 Non-Maximum Suppression

La NMS è class-agnostic e ordina le box per confidenza decrescente.

Limiti impostati:

- massimo 300 pallet;
- massimo 80 barcode.

Le box con IoU superiore alla soglia rispetto a una box già selezionata vengono eliminate.

### 8.5 Rimappatura inverse-letterbox

Le coordinate ottenute sono riferite allo spazio `640 × 640` con padding. `_map_bbox_from_letterbox()`:

1. sottrae il padding laterale e superiore;
2. divide per il fattore di scala;
3. arrotonda a interi;
4. limita le coordinate ai bordi dell’immagine originale;
5. scarta box degeneri.

---

## 9. Filtri geometrici sui barcode

Dopo la NMS, le detection barcode vengono filtrate in base a dimensione e forma.

Valori della versione principale:

```text
area minima  = 0.0002 × area immagine
area massima = 0.10   × area immagine
aspect ratio minimo = 1.2
aspect ratio massimo = 15.0
```

Questi vincoli sono adatti soprattutto a barcode monodimensionali, generalmente più larghi che alti.

Conseguenze:

- box enormi vengono eliminate;
- box microscopiche vengono eliminate;
- forme quasi quadrate vengono eliminate;
- artefatti estremamente allungati vengono eliminati.

Per supportare QR Code o Data Matrix, il codice stesso suggerisce di abbassare l’aspect ratio minimo e aumentare l’area massima consentita.

---

## 10. Associazione barcode–pallet

Il matching avviene dopo entrambe le inferenze.

### 10.1 Primo criterio: containment

Viene calcolato il centro del barcode. Se il centro cade all’interno della bounding box di un pallet, l’associazione è considerata valida con distanza zero.

```text
px1 <= barcode_center_x <= px2
py1 <= barcode_center_y <= py2
```

### 10.2 Secondo criterio: pallet più vicino

Se nessun pallet contiene il centro del barcode:

1. viene calcolata la distanza euclidea tra il centro del barcode e il centro di ogni pallet;
2. si seleziona il pallet più vicino;
3. si applica un gate massimo per evitare associazioni arbitrarie.

Nella versione base il gate è:

```text
max(80 px, 0.8 × diagonale del barcode)
```

Nella variante `feature` è più permissivo:

```text
max(200 px, 2.0 × diagonale del barcode)
```

Se la distanza supera il gate, il barcode rimane senza pallet associato.

### 10.3 Limiti del matching

Il metodo è leggero e adatto al real-time, ma non è un tracker e non usa:

- prospettiva della scena;
- segmentazione del pallet;
- overlap tra box oltre al test sul centro;
- conoscenza della disposizione fisica delle etichette;
- identità persistenti apprese nel tempo.

In scene dense, pallet sovrapposti o box imprecise, il centro del barcode può essere associato al pallet sbagliato.

---

## 11. Lettura del barcode

Nel repository sono presenti due implementazioni differenti.

### 11.1 Implementazione principale in `inference/barcode_reader.py`

La strategia prevista è una cascata:

```text
pyzbar → se fallisce → Tesseract OCR
```

#### Simbologie supportate da pyzbar

- CODE128;
- CODE39;
- CODE93;
- EAN13;
- EAN8;
- QR Code.

#### Tentativi pyzbar

Il crop viene:

1. convertito in scala di grigi;
2. sottoposto ad autocontrast;
3. ingrandito fino a circa 600 pixel di larghezza, se necessario;
4. decodificato direttamente;
5. decodificato dopo sogliatura binaria;
6. decodificato in versione invertita;
7. opzionalmente ruotato di 90°, 270° e 180°.

Il processo usa early exit: termina al primo risultato valido.

#### OCR Tesseract di fallback

Se pyzbar non restituisce un payload:

1. il crop viene convertito in grigio;
2. viene ridotto il margine laterale;
3. viene stimata la fascia contenente il testo human-readable;
4. la fascia viene sfocata leggermente e ingrandita;
5. vengono provate sogliatura Otsu e adaptive threshold;
6. il testo viene limitato ai caratteri `A–Z` e `0–9`;
7. una funzione di scoring rifiuta stringhe troppo corte o poco plausibili.

Se pyzbar decodifica correttamente, il payload viene usato direttamente come testo e Tesseract non viene chiamato.

### 11.2 Implementazione evoluta in `inference/feature/barcode_reader.py`

La variante `feature` estende la cascata:

```text
pyzbar → RapidOCR → Tesseract opzionale
```

Aggiunge:

- CLAHE per aumentare il contrasto locale;
- ingrandimento fino a circa 700 pixel;
- Otsu e adaptive threshold, normali e invertiti;
- identificazione della zona contenente le barre tramite deviazione standard per riga;
- piccoli angoli di rotazione opzionali per test statici;
- OCR bottom-first, che privilegia la zona inferiore del barcode;
- RapidOCR inizializzato come singleton;
- warm-up OCR all’import del modulo;
- scoring più articolato del testo;
- Tesseract disattivato di default nel live per limitarne il costo.

### 11.3 Quiet zone e cache della variante `feature`

Il detector `feature`:

- espande il crop del barcode del 25% per includere la quiet zone;
- conserva una cache indicizzata dalla bounding box;
- riutilizza testo e payload per un massimo di `cache_max_age` frame;
- evita di rieseguire OCR su box stabili.

Questo è particolarmente importante perché pyzbar è normalmente economico, mentre un OCR completo può richiedere molto più tempo.

---

## 12. Smoothing temporale delle detection

`TemporalSmoother` implementa una stabilizzazione logica delle bounding box.

### 12.1 Matching tra frame

Ogni track esistente viene associato in modo greedy alla detection con IoU maggiore, purché:

```text
IoU >= ts_iou
```

Valore predefinito:

```text
ts_iou = 0.2
```

### 12.2 Exponential Moving Average

La nuova box viene aggiornata con:

```text
bbox_smoothed = alpha × bbox_precedente + (1 - alpha) × bbox_corrente
```

Con il valore predefinito `alpha = 0.6`, il 60% della posizione deriva dallo stato precedente e il 40% dalla nuova detection.

### 12.3 Persistenza e conferma

- `min_hits = 2`: una detection viene mostrata solo dopo almeno due associazioni;
- `max_age = 10`: un track può sopravvivere fino a dieci frame senza match.

Questo riduce box intermittenti e jitter, ma può introdurre ritardo e mantenere temporaneamente detection non più presenti.

### 12.4 Applicazione separata

La pipeline usa due smoother indipendenti:

- uno per i pallet;
- uno per i barcode.

Dopo lo smoothing dei barcode, la variante finale prova a riallineare i barcode contenuti nei `matches` alle nuove box attraverso un ulteriore confronto IoU.

---

## 13. Stabilizzazione video

`VideoStabilizer` opera sul frame già annotato e non sul frame usato per l’inferenza.

Questa scelta evita che la trasformazione geometrica alteri direttamente l’immagine fornita ai modelli.

### 13.1 Algoritmo

1. conversione del frame in grigio;
2. estrazione di corner con `goodFeaturesToTrack()`;
3. optical flow Lucas–Kanade tra frame precedente e corrente;
4. stima di una trasformazione affine parziale;
5. conservazione delle ultime trasformazioni in una coda;
6. media delle matrici;
7. applicazione della trasformazione tramite `warpAffine()`.

### 13.2 Parametri

| Parametro | Default | Significato |
|---|---:|---|
| `smoothing_radius` | 30 | Numero di trasformazioni mediate |
| `max_corners` | 120 | Numero massimo di feature |
| `downscale` | 0.5 | Scala usata per l’optical flow |
| `frame_skip` | 1 | Aggiornamento della trasformazione ogni N frame |

### 13.3 Considerazioni

La stabilizzazione è “light” e pensata per ridurre il jitter, non per correggere movimenti ampi o rolling shutter.

Nel codice corrente la traslazione stimata sul frame ridotto non viene riscalata prima di essere applicata al frame full-resolution. Inoltre la trasformazione stimata tra frame precedente e corrente viene applicata direttamente, mentre una stabilizzazione classica richiede normalmente una trasformazione correttiva o inversa. Il comportamento deve quindi essere validato sperimentalmente sul dispositivo.

---

## 14. Controllo della frequenza

### 14.1 `--infer-every`

La variante finale può eseguire inferenza solo ogni N frame:

```text
1 = tutti i frame
2 = un frame ogni due
3 = un frame ogni tre
```

Nei frame intermedi vengono riutilizzati gli ultimi risultati disponibili.

Vantaggio:

- riduzione del carico Hailo e del costo di lettura barcode.

Limite:

- le box rimangono ferme fino all’inferenza successiva;
- non viene applicata compensazione del movimento;
- in scene dinamiche il risultato può essere visivamente e semanticamente obsoleto.

### 14.2 `FpsRateController`

Il rate controller misura il tempo impiegato dal loop e dorme per il tempo residuo rispetto al periodo target:

```text
periodo = 1 / fps_target
sleep   = periodo - tempo_elaborazione
```

Serve soprattutto a evitare video accelerati quando il writer usa un FPS fisso e la pipeline produce frame più rapidamente.

Non può aumentare gli FPS se l’elaborazione è più lenta del target: in quel caso non viene effettuato alcuno sleep.

---

## 15. Profilazione della pipeline

`PipelineProfiler` misura le seguenti fasi:

| Etichetta | Fase |
|---|---|
| `A_capture` | Acquisizione e conversione del frame |
| `Q_quality` | Calcolo metriche e quality gate |
| `B_infer_total` | Doppia inferenza e lettura barcode |
| `C_smooth` | Smoothing temporale |
| `D_draw` | Disegno delle annotazioni |
| `E_overlay_stab` | Overlay qualità e stabilizzazione |
| `F_log` | Video e logging |
| `G_preview` | Visualizzazione OpenCV |
| `H_rate_sleep` | Attesa per il rate limiting |
| `TOTAL` | Tempo totale del frame |

Caratteristiche:

- warm-up iniziale di 30 frame;
- accumulo dei tempi medi;
- stampa ogni `print_every` frame;
- stima degli FPS su una finestra mobile di 120 frame.

Esempio concettuale:

```text
[PROF] frame=120 | FPS~18.7 | A_capture=4.1ms Q_quality=1.2ms
B_infer_total=42.0ms C_smooth=0.3ms D_draw=1.5ms TOTAL=53.4ms
```

---

## 16. Identità del pallet

La variante finale implementa un identificativo “sticky”.

Per ogni pallet associato a un barcode:

1. confronta la nuova box con le box già registrate;
2. cerca la box con IoU maggiore;
3. se l’IoU è almeno `0.70`, riusa l’ID esistente;
4. altrimenti usa il numero del frame corrente come nuovo ID.

Questo ID viene salvato come:

```text
pallet_id
id_pallet_associato
```

Non si tratta di un tracking completo. Le chiavi storiche non vengono aggiornate né rimosse e un pallet che si sposta abbastanza può ricevere un nuovo ID.

---

## 17. Conversione pixel-centimetri

`MetricScale` applica un fattore fisso:

```text
w_cm = w_px × cm_per_px
h_cm = h_px × cm_per_px
area_cm2 = w_cm × h_cm
```

La conversione è attiva solo se:

```text
cm_per_px > 0
```

È una stima operativa, non una misura metrologica. È valida solo se rimangono quasi costanti:

- distanza camera-oggetto;
- orientamento della camera;
- prospettiva;
- posizione del pallet nel campo visivo.

In una scena prospettica reale, un singolo fattore `cm_per_px` non può produrre misure uniformemente corrette in tutta l’immagine.

---

## 18. Annotazioni grafiche

`draw_results()` genera:

- box verdi spesse per i pallet;
- box blu per i barcode;
- confidenza del pallet;
- testo del barcode, se disponibile;
- altrimenti confidenza del barcode;
- linea gialla dal barcode al pallet associato;
- contatori globali:
  - `P`: pallet;
  - `B`: barcode;
  - `Match`: associazioni valide.

La pipeline aggiunge inoltre:

- blur, luminanza e deviazione standard;
- stato `INFER: ON` oppure `INFER: OFF (LOW QUALITY)`;
- messaggio `PAUSED` durante la pausa;
- messaggio `SKIP: LOW QUALITY` sui frame scartati.

---

## 19. Interazione durante il live

Quando la preview è attiva:

| Tasto | Azione |
|---|---|
| `q` | Termina il programma |
| `s` | Salva uno screenshot annotato |
| `SPACE` | Attiva o disattiva la pausa |

Durante la pausa:

- la camera continua ad acquisire;
- inferenza e logging vengono sospesi;
- viene mostrato il frame corrente con la scritta `PAUSED`;
- alla sospensione vengono azzerati i temporal smoother.

In modalità `--no-preview`, l’arresto previsto è `Ctrl+C`.

---

## 20. Output prodotti

La directory predefinita della variante finale è:

```text
src/outputs/live_qt/
```

### 20.1 `frames.csv`

Contiene una riga per ogni frame registrato.

Colonne:

| Colonna | Significato |
|---|---|
| `data_ora` | Timestamp con millisecondi |
| `id_frame` | Numero progressivo del frame |
| `fps_impostati` | FPS target |
| `tempo_inferenza_ms` | Tempo misurato della fase di inferenza |
| `pallet_rilevati` | Numero di pallet |
| `barcode_rilevati` | Numero di barcode |
| `barcode_abbinati_a_pallet` | Numero di match validi |
| `file_video` | Nome del video associato |

### 20.2 `rilevamenti.csv`

Contiene una riga per ciascun pallet e barcode.

Colonne:

| Colonna | Significato |
|---|---|
| `data_ora` | Timestamp |
| `id_frame` | Frame di origine |
| `tipo_oggetto` | `pallet` oppure `barcode` |
| `id_oggetto` | Indice dell’oggetto nel frame |
| `confidenza` | Confidence del detector |
| `x1`, `y1`, `x2`, `y2` | Bounding box |
| `larghezza_px` | Larghezza in pixel |
| `altezza_px` | Altezza in pixel |
| `area_px2` | Area in pixel quadrati |
| `id_pallet_associato` | Collegamento barcode-pallet |
| `testo_barcode` | Payload o testo OCR |
| `larghezza_cm` | Stima larghezza pallet |
| `altezza_cm` | Stima altezza pallet |
| `area_cm2` | Stima area pallet |

I CSV usano:

- separatore `;`;
- codifica `utf-8-sig`, compatibile con l’apertura diretta in Excel in ambiente italiano.

### 20.3 `report.xlsx`

Alla chiusura viene creato un workbook con:

- foglio `Frames`;
- foglio `Rilevamenti`;
- tabelle Excel con righe alternate;
- intestazioni bloccate;
- larghezza colonne impostata a 18.

### 20.4 Video

Con `--save-video` viene creato:

```text
detection_qt_YYYYMMDD_HHMMSS.avi
```

Codec:

```text
MJPG
```

Il video contiene l’output quadrato annotato e, se attiva, la stabilizzazione visiva.

### 20.5 Screenshot

Con il tasto `s`:

```text
screenshot_000123.jpg
```

---

## 21. Dirty benchmark

Il modulo `tools/dirty_benchmark.py` genera una versione degradata di un insieme di immagini reali.

### 21.1 Degradazioni

- motion blur;
- rumore gaussiano;
- low-light con gain e gamma;
- artefatti JPEG.

### 21.2 Configurazione predefinita

Motion blur:

```text
lunghezze = 7, 11, 15
angoli    = 0, 15, 30, 45, 60, 75, 90
```

Rumore:

```text
sigma = 5, 10, 18
```

Low-light:

```text
gain  = 0.60, 0.45, 0.35
gamma = 1.20, 1.40, 1.60
```

JPEG:

```text
quality = 70, 50, 35
```

Per ogni immagine di ingresso vengono prodotte:

- 1 copia clean;
- 21 varianti motion blur;
- 3 varianti noise;
- 9 varianti low-light;
- 3 varianti JPEG.

Totale:

```text
37 immagini per ogni immagine di ingresso
```

### 21.3 Avvio previsto

Eseguendo dal padre della directory `src/`:

```bash
python -m src.tools.make_dirty_benchmark \
  --in-dir src/data_test \
  --out-dir src/outputs/dirty_benchmark \
  --seed 1
```

Il seed rende riproducibile il rumore casuale.

---

## 22. Dipendenze ricavate dal codice

### 22.1 Componenti di sistema

- Raspberry Pi OS o ambiente Linux compatibile con Picamera2;
- stack libcamera/Picamera2;
- HailoRT e binding Python `hailo_platform` compatibili con l’acceleratore;
- libreria ZBar richiesta da pyzbar;
- motore Tesseract opzionale;
- ambiente grafico solo se si usa la preview.

### 22.2 Dipendenze Python

Obbligatorie per la pipeline principale:

```text
numpy
opencv / cv2
picamera2
hailo_platform
Pillow
pyzbar
openpyxl
```

Opzionali o dipendenti dalla variante:

```text
pytesseract
rapidocr_onnxruntime
```

Il codice utilizza annotazioni del tipo `tuple[int, ...]`; è quindi opportuno usare Python 3.9 o superiore.

Non è presente un file `requirements.txt` o `pyproject.toml`. Le versioni devono essere scelte in accordo con l’immagine Raspberry Pi OS, la versione di Picamera2 e la release HailoRT installata sul dispositivo.

---

## 23. Avvio previsto della pipeline finale

Dopo aver collocato l’archivio come directory `src/` dentro una cartella di progetto e dopo le correzioni di integrazione indicate più avanti, il comando previsto è:

```bash
python -m src.cli.hailo_picamera2_live_qt_f
```

Esempio completo:

```bash
python -m src.cli.hailo_picamera2_live_qt_f \
  --model-dir src/model \
  --hef-pallet best_pallet.hef \
  --hef-barcode best_barcode.hef \
  --conf-pallet 0.30 \
  --conf-barcode 0.70 \
  --iou-pallet 0.50 \
  --iou-barcode 0.45 \
  --quality-gate \
  --temporal-smooth \
  --stabilize \
  --save-video \
  --fps 30 \
  --width 1280 \
  --height 960 \
  --out-dir src/outputs/live_qt
```

Esempio headless:

```bash
python -m src.cli.hailo_picamera2_live_qt_f \
  --no-preview \
  --quality-gate \
  --temporal-smooth \
  --infer-every 2 \
  --log-every 2
```

Esempio senza lettura del barcode:

```bash
python -m src.cli.hailo_picamera2_live_qt_f --no-read-text
```

---

## 24. Parametri della variante finale

### 24.1 Modelli e detection

| Parametro | Default | Descrizione |
|---|---:|---|
| `--model-dir` | `src/model` | Directory dei modelli |
| `--hef-pallet` | `best_pallet.hef` | Modello pallet |
| `--hef-barcode` | `best_barcode.hef` | Modello barcode |
| `--conf-pallet` | `0.30` | Soglia base pallet |
| `--conf-barcode` | `0.70` | Soglia barcode |
| `--iou-pallet` | `0.50` | IoU NMS pallet |
| `--iou-barcode` | `0.45` | IoU NMS barcode |
| `--no-read-text` | disattivo | Disabilita lettura barcode |
| `--barcode-blur-min` | `30.0` | Soglia dichiarata per il blur locale del crop |
| `--infer-every` | `1` | Inferenza ogni N frame |

### 24.2 Output e runtime

| Parametro | Default | Descrizione |
|---|---:|---|
| `--save-video` | disattivo | Registra AVI/MJPG |
| `--out-dir` | `src/outputs/live_qt` | Directory output |
| `--fps` | `30` | FPS camera, writer e rate limiter |
| `--cm-per-px` | `0.0` | Scala pixel-centimetri |
| `--no-preview` | disattivo | Modalità headless |
| `--swap-rb` | disattivo | Scambio canali rosso/blu |
| `--log-every` | `1` | Logging ogni N frame |
| `--print-every` | `30` | Stato e profiler ogni N frame |

### 24.3 Stabilizzazione

| Parametro | Default |
|---|---:|
| `--stabilize` | disattivo |
| `--stabilize-radius` | `30` |
| `--stabilize-downscale` | `0.5` |
| `--stabilize-skip` | `1` |

### 24.4 Quality gate

| Parametro | Default |
|---|---:|
| `--quality-gate` | disattivo |
| `--blur-min` | `60.0` |
| `--luma-min` | `25.0` |
| `--std-min` | `8.0` |
| `--quality-resize` | `320` |

### 24.5 Temporal smoothing

| Parametro | Default |
|---|---:|
| `--temporal-smooth` | disattivo |
| `--ts-alpha` | `0.6` |
| `--ts-iou` | `0.2` |
| `--ts-max-age` | `10` |
| `--ts-min-hits` | `2` |

### 24.6 Camera

| Parametro | Default |
|---|---:|
| `--width` | `1280` |
| `--height` | `960` |
| `--square` | disattivo |

---

## 25. Stato effettivo del codice presente nell’archivio

L’archivio descrive chiaramente l’architettura finale, ma **non è eseguibile senza alcune correzioni di integrazione**.

### 25.1 Import errati dei logger

I tre CLI importano:

```python
from src.inference.csv_logger import ...
from src.inference.excel_exporter import ...
```

I file reali sono invece:

```text
src/inference/logger/csv_logger.py
src/inference/logger/excel_exporter.py
```

Gli import corretti sono:

```python
from src.inference.logger.csv_logger import append_frame_row, append_detections_rows
from src.inference.logger.excel_exporter import export_csvs_to_excel
```

### 25.2 Funzione barcode mancante nel detector principale

`inference/dual_model_detector.py` importa:

```python
from .barcode_reader import read_barcode_from_crop
```

Tale funzione non è definita in `inference/barcode_reader.py`.

L’API realmente disponibile è:

```python
read_text_and_or_decode_from_crop(...)
```

Di conseguenza, il modulo principale genera un errore di import prima ancora dell’inizializzazione Hailo.

### 25.3 Implementazione `feature` non collegata

`inference/feature/dual_model_detector.py` è coerente con i campi attesi dalla variante finale e usa l’API evoluta del barcode reader, ma contiene import relativi come:

```python
from .hailo_picamera_runner import ...
from .yolov8_postprocess import ...
```

Quei moduli non esistono nella directory `feature/`; si trovano nella directory superiore `inference/`.

Gli import dovrebbero usare `..`:

```python
from ..hailo_picamera_runner import HailoPicameraRunner, HailoPicameraConfig
from ..yolov8_postprocess import decode_yolov8_detection_level, nms_boxes
```

Inoltre il CLI finale importa ancora il detector principale e non quello `feature`.

### 25.4 Campi attesi ma non prodotti

`hailo_picamera2_live_qt_f.py` legge campi quali:

```text
testo_barcode
decoded
crop_blur
```

Il detector principale non produce stabilmente tali campi. Il detector `feature` produce `testo_barcode` e `decoded`, ma non `crop_blur`.

### 25.5 Quality gate locale sul crop non attivo

Il CLI finale definisce:

```python
barcode_crop_blur(...)
```

ed espone:

```text
--barcode-blur-min
```

Tuttavia né la funzione né il parametro vengono usati nel loop o nel detector. La soglia locale sul crop è quindi solo dichiarata, non operativa.

Inoltre il commento afferma che la lettura del testo verrà eseguita dopo il gate locale, ma la chiamata effettiva è:

```python
results = detector.detect(
    frame_square,
    read_barcode_text=read_barcode_text
)
```

La lettura avviene quindi internamente al detector, prima che il CLI possa ispezionare il crop.

### 25.6 Filtro barcode non applicato alla scrittura

Il codice crea:

```python
BarcodeLogFilter(keep_only_matched=True)
```

ma passa comunque a `append_detections_rows()` la lista completa:

```python
barcodes=results.get("barcodes", [])
```

Il filtro viene usato per il contatore console, non per la scrittura effettiva. Per loggare solo i barcode associati occorre passare:

```python
barcodes_for_log = barcode_filter.filter_barcodes_for_log(results)
```

### 25.7 Tempo di inferenza dei frame saltati

Nel ramo `infer-every`, il codice assegna inizialmente `inference_ms = 0.0`, ma subito dopo ricalcola comunque il tempo trascorso. Nei frame senza inferenza il valore sarà molto piccolo, ma non necessariamente zero.

### 25.8 File CSV non creati all’avvio

I CSV vengono creati alla prima append. Se nessun frame viene loggato, per esempio perché tutti i frame vengono scartati dal quality gate, l’esportazione Excel finale può fallire per file mancanti.

Il logger espone già:

```python
ensure_log_files(frames_csv, detections_csv)
```

ma il CLI non lo chiama all’avvio.

### 25.9 Debug Hailo molto invasivo

`HailoPicameraRunner.infer_raw()` stampa a ogni inferenza:

- chiavi di tutti gli output;
- shape;
- dtype;
- minimo e massimo di ogni tensore.

Questo genera molto output e può influire sulle prestazioni e sulla leggibilità dei log. Le stampe dovrebbero essere abilitate solo in modalità debug.

### 25.10 Creazione ripetuta degli InferVStreams

Il runner crea il contesto `InferVStreams` dentro ogni chiamata a `infer_raw()`. Una pipeline persistente potrebbe ridurre l’overhead, compatibilmente con il ciclo di vita richiesto dalla versione HailoRT installata.

### 25.11 Cleanup incompleto

`HailoPicameraRunner.close()` stampa il rilascio delle risorse, ma i blocchi relativi a network group e device contengono solo `pass`. Il rilascio effettivo dipende quindi soprattutto dalla distruzione degli oggetti e dai context manager usati durante l’inferenza.

### 25.12 Stato delle directory package

Il codice presuppone che la directory analizzata sia chiamata `src` e che il comando venga eseguito dalla cartella padre. Lanciando direttamente uno script da dentro `src/`, gli import assoluti `src.*` possono fallire.

---

## 26. Integrazione minima consigliata

Per ottenere una versione coerente con il CLI finale, il percorso più lineare è usare i moduli `feature` come implementazione attiva.

### 26.1 Correggere gli import del CLI

In `hailo_picamera2_live_qt_f.py`:

```python
from src.inference.feature.dual_model_detector import DualModelDetector
from src.inference.logger.csv_logger import (
    ensure_log_files,
    append_frame_row,
    append_detections_rows,
)
from src.inference.logger.excel_exporter import export_csvs_to_excel
```

### 26.2 Correggere gli import nel detector `feature`

```python
from ..hailo_picamera_runner import HailoPicameraRunner, HailoPicameraConfig
from .barcode_reader import read_text_and_or_decode_from_crop
```

Nei due metodi di post-processing:

```python
from ..yolov8_postprocess import decode_yolov8_detection_level, nms_boxes
```

### 26.3 Creare i log all’avvio

Dopo la definizione dei percorsi:

```python
ensure_log_files(frames_csv, detections_csv)
```

### 26.4 Applicare davvero il filtro barcode

```python
barcodes_for_log = barcode_filter.filter_barcodes_for_log(results)

append_detections_rows(
    detections_csv,
    frame_id=frame_id,
    pallets=results.get("pallets", []),
    barcodes=barcodes_for_log,
    matches=results.get("matches", []),
)
```

### 26.5 Integrare il blur locale

La soluzione più pulita è aggiungere al detector un parametro `barcode_blur_min` e, prima della lettura di ogni crop:

```python
gray = cv2.cvtColor(bc_crop, cv2.COLOR_BGR2GRAY)
crop_blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
bc["crop_blur"] = crop_blur

if barcode_blur_min > 0 and crop_blur < barcode_blur_min:
    self._set_barcode_text(bc, match, "", [])
    continue
```

In questo modo la decisione viene presa nello stesso punto in cui il crop è già disponibile.

---

## 27. Limiti architetturali

### 27.1 Due inferenze complete per frame

Pallet e barcode vengono elaborati da due modelli indipendenti sull’intero frame. È semplice e modulare, ma raddoppia il numero di inferenze.

Possibili alternative:

- un singolo modello multi-classe;
- detection pallet sull’intero frame e barcode solo nelle ROI dei pallet;
- inferenza barcode meno frequente;
- scheduling asincrono, se supportato dall’architettura finale.

### 27.2 Barcode piccoli

Il barcode può occupare pochi pixel. Il detector può trovarne la posizione, ma la decodifica richiede dettaglio sufficiente. Upscaling e OCR non ricreano informazioni perse a causa di:

- motion blur;
- fuori fuoco;
- compressione;
- distanza eccessiva;
- sovraesposizione;
- riflessi.

### 27.3 Soglie statiche

Confidence, IoU, quality gate, aspect ratio e distanza di matching sono valori statici. Un’unica configurazione può non funzionare allo stesso modo in tutte le condizioni.

### 27.4 Assenza di tracking robusto

Temporal smoothing e sticky ID non sostituiscono un tracker multi-oggetto. Mancano gestione delle occlusioni, re-identification e identità persistenti robuste.

### 27.5 Misura metrica semplificata

`cm_per_px` non corregge prospettiva né distorsione ottica.

### 27.6 Hardcoding dei layer HEF

Il post-processing è strettamente legato ai nomi degli output dei due modelli inclusi.

### 27.7 Gestione delle eccezioni

Alcune eccezioni barcode vengono catturate in modo generico e trasformate in testo vuoto. Questo mantiene il live attivo, ma può nascondere problemi di configurazione.

---

## 28. Taratura consigliata

### 28.1 Confidence

- diminuire `conf-pallet` se molti pallet reali non vengono rilevati;
- aumentarla se compaiono molti falsi positivi;
- mantenere `conf-barcode` relativamente alta, perché i falsi barcode generano tentativi di decode/OCR costosi.

### 28.2 Quality gate

Raccogliere per alcune sequenze reali:

- `blur_var` su frame nitidi;
- `blur_var` durante vibrazioni;
- luminanza in condizioni normali e low-light;
- deviazione standard in presenza di nebbia, riflessi o sovraesposizione.

Scegliere soglie sulla distribuzione reale, non solo su un singolo frame.

### 28.3 Temporal smoothing

- aumentare `alpha` per box più ferme ma meno reattive;
- diminuire `alpha` per seguire movimenti più rapidi;
- aumentare `min_hits` per ridurre falsi positivi intermittenti;
- diminuire `max_age` per rimuovere più rapidamente oggetti scomparsi.

### 28.4 Inferenza ogni N frame

- `1` per scene dinamiche o massima precisione temporale;
- `2` per un compromesso;
- `3` o più solo per scene quasi statiche o quando è accettabile una latenza visiva maggiore.

### 28.5 Lettura barcode

- mantenere pyzbar come primo tentativo;
- usare OCR solo quando necessario;
- abilitare rotazioni e piccoli angoli solo se il costo è sostenibile;
- usare cache temporale;
- scartare crop troppo mossi;
- aumentare la dimensione apparente del barcode tramite ottica e posizionamento, non soltanto via software.

---

## 29. Troubleshooting

### Errore `No module named src`

Causa probabile: comando eseguito dalla directory sbagliata.

Struttura richiesta:

```text
project/
└── src/
```

Eseguire dalla directory `project/`:

```bash
python -m src.cli.hailo_picamera2_live_qt_f
```

### Errore sugli import `csv_logger` o `excel_exporter`

Correggere i percorsi verso `src.inference.logger.*`.

### Errore `cannot import name read_barcode_from_crop`

Il detector principale richiama una funzione non presente. Usare l’API `read_text_and_or_decode_from_crop` oppure collegare correttamente il detector `feature`.

### Errore `Missing hailo_platform`

I binding Python HailoRT non sono disponibili nell’ambiente attivo o non sono compatibili con l’installazione del dispositivo.

### HEF non trovato

Verificare:

```text
src/model/best_pallet.hef
src/model/best_barcode.hef
```

oppure specificare `--model-dir`, `--hef-pallet` e `--hef-barcode`.

### pyzbar non decodifica nulla

Verificare:

- installazione della libreria di sistema ZBar;
- nitidezza e dimensione del crop;
- presenza della quiet zone;
- simbologia effettiva;
- orientamento;
- riflessi e contrasto.

### Preview con colori errati

Provare `--swap-rb`, verificando però che la precisione del modello non peggiori.

### Video accelerato

Assicurarsi che il rate controller sia attivo e che il valore passato al writer corrisponda alla cadenza reale. Se la pipeline è più lenta del target, ridurre gli FPS del writer o aumentare `--infer-every`.

### Report Excel non creato

Verificare che i CSV esistano. Chiamare `ensure_log_files()` all’avvio evita il problema nel caso in cui nessun frame venga registrato.

### Console sommersa da output Hailo

Rimuovere o proteggere con un flag debug le stampe presenti in `infer_raw()`.

---

## 30. Miglioramenti futuri

Una possibile evoluzione del progetto può includere:

1. normalizzazione della struttura package e aggiunta di `pyproject.toml`;
2. file di configurazione YAML o TOML al posto di numerosi argomenti CLI;
3. test unitari per decode YOLO, NMS, matching e logger;
4. test d’integrazione con output Hailo registrati;
5. pipeline Hailo persistente invece di ricreare gli stream a ogni frame;
6. logging strutturato con livelli debug/info/warning;
7. tracking multi-oggetto con identità persistenti;
8. associazione barcode-pallet basata su overlap, geometria e cronologia;
9. calibrazione camera e omografia per misure metriche;
10. ROI inference: barcode cercati principalmente dentro i pallet;
11. decodifica asincrona dei crop barcode;
12. cache OCR basata su IoU anziché sulla box esatta;
13. qualità locale realmente integrata;
14. esposizione automatica controllata e illuminazione dedicata;
15. benchmark automatico clean/dirty con metriche aggregate;
16. salvataggio opzionale dei crop non decodificati per analisi successiva.

---

## 31. Sintesi conclusiva

Il codice descrive una pipeline embedded completa per il monitoraggio logistico di pallet e barcode:

```text
Camera
→ controllo qualità
→ detector pallet
→ detector barcode
→ post-processing YOLOv8
→ associazione barcode-pallet
→ decode/OCR
→ smoothing
→ annotazione
→ logging e report
```

Gli aspetti più significativi sono:

- utilizzo di due modelli HEF distinti su un VDevice Hailo condiviso;
- post-processing YOLOv8 implementato manualmente;
- associazione geometrica tra barcode e pallet;
- lettura a cascata del barcode;
- mitigazione di blur, jitter e falsi positivi intermittenti;
- esecuzione con preview o headless;
- produzione di dati strutturati per l’analisi sperimentale.

La variante `hailo_picamera2_live_qt_f.py` e i moduli nella directory `feature/` rappresentano l’architettura più evoluta. L’archivio, tuttavia, conserva file provenienti da stadi diversi dello sviluppo e richiede una breve fase di consolidamento degli import e delle API prima dell’esecuzione.

Una volta risolte le incongruenze indicate, la base progettuale è adatta a una dimostrazione real-time su Raspberry Pi con accelerazione Hailo e costituisce una piattaforma estendibile per rilevamento, tracciamento e identificazione automatica di unità logistiche.

---

## 32. Appendice: codice storico in `backup/` e `deprecated/`

Le directory storiche permettono di ricostruire l’evoluzione tecnica del progetto. Non sono semplici duplicati: contengono backend, pipeline e API appartenenti a fasi precedenti, alcune delle quali spiegano le incompatibilità presenti nei file attivi.

### 32.1 `backup/inference/barcode_reader.py`

È una versione precedente del lettore barcode basata esclusivamente su pyzbar.

Espone effettivamente la funzione:

```python
read_barcode_from_crop(...)
```

che il detector principale attivo tenta ancora di importare.

Questo indica che `inference/dual_model_detector.py` è stato originariamente sviluppato insieme a questo barcode reader e che, successivamente, il reader attivo è stato sostituito con la nuova API `read_text_and_or_decode_from_crop()` senza aggiornare il detector.

La versione storica applica:

- conversione BGR → PIL RGB;
- scala di grigi e autocontrast;
- upscale a circa 400 pixel;
- pyzbar diretto;
- rotazioni di 90° e 270°;
- sogliatura binaria di fallback.

Non include OCR Tesseract o RapidOCR.

### 32.2 `backup/inference/dual_model_detector.py`

È una versione precedente del dual detector che condivide il VDevice e coordina due network group. La documentazione interna cita esplicitamente correzioni sul preprocessing del runner e sulla trasformazione delle coordinate.

Rappresenta una fase intermedia tra:

- le pipeline separate pallet/barcode;
- il detector attivo;
- il detector evoluto nella directory `feature/`.

### 32.3 Backend GStreamer

Sono presenti tre strategie alternative per l’esecuzione Hailo tramite GStreamer.

#### `gst_hailo_backend.py`

Costruisce una pipeline:

```text
appsrc
→ videoconvert
→ videoscale
→ videorate
→ hailonet
→ hailofilter
→ appsink
```

`hailofilter` usa una libreria condivisa di post-processing, tipicamente fornita da TAPPAS. Il codice cerca automaticamente file come `libyolo_post.so` in percorsi di sistema comuni.

Questa soluzione delega a GStreamer:

- scheduling dei buffer;
- conversione video;
- inferenza Hailo;
- post-processing nativo;
- trasporto delle detection come metadata.

#### `gst_hailo_python_backend.py`

Sostituisce `hailofilter` con `hailopython`:

```text
appsrc
→ hailonet
→ hailopython
→ appsink
```

Il post-processing viene eseguito da un modulo Python personalizzato, indicato dal parametro `postprocess_py`.

#### `gst_hailo_raw_backend.py`

Espone i tensori Hailo grezzi attraverso una pipeline GStreamer e li restituisce come dizionario. È utile quando si vuole conservare GStreamer per l’esecuzione, ma implementare il decode completamente nel codice Python.

Questi backend sono stati successivamente abbandonati in favore dell’uso diretto di HailoRT nel runner attivo, probabilmente per avere maggiore controllo sui nomi dei layer e sul post-processing.

### 32.4 `yolov8_bbox_from_seg.py`

È un modulo destinato all’elemento `hailopython`.

Il modello storico era un YOLOv8 segmentation con ingresso `960 × 960`. Il modulo:

- legge i tensori grezzi dalla ROI Hailo;
- decodifica le tre scale `120 × 120`, `60 × 60` e `30 × 30`;
- usa stride 8, 16 e 32;
- ignora coefficienti delle maschere e prototipi;
- converte il risultato in sole bounding box;
- applica NMS;
- reinserisce le detection nella ROI per gli elementi GStreamer successivi.

Il codice converte alcuni output quantizzati `uint8` in float dividendo per 255. Questa è un’approssimazione: un decode corretto dovrebbe usare scala e zero-point effettivi dei tensori.

### 32.5 `hailort_runner.py`

È un runner HailoRT low-level precedente all’attuale `hailo_picamera_runner.py`.

Caratteristiche:

- crea autonomamente un VDevice per ogni istanza;
- configura un network group;
- crea input e output vstream dentro ogni inferenza;
- usa stream quantizzati;
- riceve manualmente ogni output;
- stampa shape e tipo dei tensori.

Questa impostazione è adatta a test isolati, ma meno adatta al dual model simultaneo, perché ogni runner possiede il proprio dispositivo logico.

### 32.6 `hailo_detector.py`

È un wrapper sopra `GstHailoRunner` e restituisce detection normalizzate nel formato:

```python
{
    "bbox": (x1, y1, x2, y2),
    "conf": float,
    "class_id": int,
    "label": str
}
```

Dipende dalla presenza di una libreria di post-processing TAPPAS compatibile.

### 32.7 `hailo_segmenter.py`

È un wrapper storico per un modello YOLOv8-seg.

Chiama un post-processing di segmentazione e restituisce detection. Il metodo `close()` contiene però:

```python
close()
```

senza riferimento a un metodo o a una funzione definita; dovrebbe presumibilmente chiamare:

```python
self.runner.close()
```

### 32.8 `hailo_utils.py`

Contiene utility generiche della prima architettura:

- letterbox;
- preprocessing YOLO normalizzato in float e formato NCHW;
- post-processing euristico di output già aggregati;
- disegno delle bounding box.

Questa pipeline di preprocessing differisce da quella attiva, che invia al runner immagini RGB `uint8` in formato NHWC. Le due modalità non sono intercambiabili senza verificare il formato atteso dal relativo HEF.

### 32.9 `deprecated/main_pipeline.py`

È una pipeline più generale basata su sorgente webcam o file video e organizzata in sottocomandi.

Modalità previste:

- sola segmentazione pallet;
- sola detection barcode;
- esecuzione combinata;
- esecuzione combinata con maschere;
- lettura testo barcode opzionale;
- salvataggio di frame annotati, crop e CSV.

I modelli storici hanno nomi predefiniti diversi:

```text
pallet_seg.hef
barcode_det.hef
```

Questa pipeline appartiene quindi a una fase in cui il pallet era trattato come problema di segmentazione e non come il detector bbox-only attuale.

Gli import `from src.deprecated import HailoSegmenter` e `HailoDetector` non sono supportati dal file `deprecated/__init__.py`, che è vuoto. Anche questa pipeline richiede quindi correzioni prima dell’esecuzione.

### 32.10 `deprecated/batch_detection.py`

Implementa inferenza batch su immagini statiche con esecuzione sequenziale dei modelli.

Il commento interno evidenzia l’obiettivo della versione:

```text
Un solo VDevice alla volta
```

La classe `BatchDetector`:

1. carica il modello pallet;
2. esegue tutte le operazioni necessarie;
3. rilascia il runner;
4. carica il modello barcode;
5. elabora la stessa immagine;
6. disegna e salva i risultati.

La strategia evita conflitti di dispositivo, ma aumenta notevolmente l’overhead di caricamento.

Il file fa inoltre riferimento a:

```python
decode_yolov8_seg_level
```

che non è presente nel `yolov8_postprocess.py` attivo. È quindi legato a una versione storica del post-processing.

### 32.11 `deprecated/batch_test.py`

È un test batch del dual detector su immagini esistenti. È stato usato per verificare la precisione delle bounding box e la correzione delle coordinate dopo resize/crop.

Il suo ruolo è sperimentale e non costituisce un entry point di produzione.

### 32.12 `deprecated/batch_unified.py`

Tenta di riconoscere automaticamente il tipo di modello analizzando shape e nomi dei tensori:

- detection;
- segmentation;
- numero di classi;
- struttura dei tensori di confidenza.

L’obiettivo è avere un unico batch runner capace di adattarsi a HEF diversi. L’approccio è utile per diagnostica, ma il riconoscimento euristico può essere ambiguo e richiede la verifica degli output del modello.

### 32.13 Interpretazione complessiva del codice storico

L’evoluzione del progetto può essere sintetizzata così:

```text
Pipeline GStreamer/TAPPAS
        ↓
Post-processing Python per modello segmentation
        ↓
Runner HailoRT low-level e batch sequenziale
        ↓
Runner Picamera2 con accesso diretto ai layer
        ↓
Dual model con VDevice condiviso
        ↓
Quality gate e temporal smoothing
        ↓
Barcode cascade, cache, profiler e logging evoluto
```

La presenza contemporanea di queste generazioni spiega perché alcune API e alcuni import non coincidono. I file attivi sono stati aggiornati in momenti diversi, mentre parti del codice chiamante conservano ancora contratti definiti nelle versioni di backup.
