# SPEC: AstroHunter — Pipeline de Descubrimiento Astronómico con Aprendizaje Continuo

## 1. Objetivo y Alcance

Construir una aplicación local en Python de bajo consumo de disco (procesamiento en RAM y consultas remotas por API) que:

1. Escanee datos públicos de **TESS (Plan A)**, **Gaia DR4 (Plan B)** y ejecute un **Motor Multi-Vista con Fusión RRF (Plan C)** para detectar señales candidatas a exoplanetas (incluyendo tránsitos únicos de período largo), estrellas variables, sistemas binarios y anomalías astrométricas o morfológicas no catalogadas.
2. Ejecute filtros físicos automáticos (vetting) y verificación contra catálogos oficiales (SIMBAD, VSX, NASA Exoplanet Archive).
3. Aprenda progresivamente mediante **Positive-Unlabeled (PU) Learning** y feedback *Human-in-the-Loop*, mejorando el ranking y reduciendo falsos positivos en escaneos futuros.
4. Ofrezca una **Interfaz de Terminal (TUI) profesional** construida con caracteres ASCII/box-drawing (estética minimalista tipo CLI moderno, **sin emojis**), con gráficos integrados en la propia terminal y apertura de una ventana gráfica de alta resolución bajo demanda para inspección detallada.

---

## 2. Decisiones de Arquitectura (Inmutables)

* **Base de datos local:** SQLite (`data/astrohunter.db`) gestionada con `sqlite3` estándar (sin ORM pesado).
* **Política de disco (< 100 MB totales):**
  * Prohibido almacenar archivos `.fits` permanentes. Configurar el directorio temporal de `lightkurve` en un `tempfile.TemporaryDirectory()` o borrar cada archivo descargado inmediatamente en un bloque `finally`.
  * Guardar únicamente los arreglos reducidos (downsampled) de las curvas de candidatos aprobados para renderizado instantáneo (~20 KB por candidato).
* **Resiliencia de red:** Toda llamada externa (MAST, Gaia, SIMBAD, VizieR, NASA Archive) debe pasar por un wrapper con:
  * Timeout de 30 segundos.
  * Hasta 3 reintentos con espera exponencial (2s, 4s, 8s) ante errores de red / HTTP 429 / 500 / 503.
  * Pausa configurable (`API_DELAY_SEC = 0.5`) entre consultas de cross-match para evitar bloqueos por rate-limit.
  * Si falla una estrella individual, loguear el error en `logs/scan.log`, marcarla como `error` en `scanned_targets` y continuar con la siguiente sin abortar el lote.
* **Estética estricta:** Prohibido el uso de emojis en toda la interfaz, logs, tablas y reportes. Usar exclusivamente caracteres ASCII, bordes box-drawing (`┌─┐│└┘`), etiquetas en corchetes (`[OK]`, `[WARN]`, `[PENDING]`, `[FP]`) y colores ANSI sobrios.

---

## 3. Stack Tecnológico (`requirements.txt`)

```text
python>=3.10
numpy>=1.26
pandas>=2.1
scipy>=1.11
scikit-learn>=1.4
lightgbm>=4.3
stumpy>=1.12
joblib>=1.3
astropy>=6.0
astroquery>=0.4.7
lightkurve>=2.4
textual>=0.70
rich>=13.7
plotext>=5.2
matplotlib>=3.8
tenacity>=8.2
requests>=2.31
```

*(Notas técnicas: Usar `astropy.timeseries.BoxLeastSquares` y `LombScargle` en lugar de `transitleastsquares` para evitar problemas de compilación con `numba`. Usar `sklearn.neural_network.MLPRegressor` para el Autoencoder liviano en CPU sin requerir PyTorch ni GPU.)*

---

## 4. Esquema de Base de Datos (`data/astrohunter.db`)

El agente debe inicializar automáticamente estas tablas al arrancar (`db.py`):

### Tabla `scanned_targets` (evita re-escanear estrellas ya procesadas)
* `target_id` TEXT PRIMARY KEY (ej: `"TIC 12345678"` o `"GAIA 5823..."`)
* `source` TEXT (`"TESS"` | `"GAIA"` | `"TESS_MULTIVIEW"`)
* `ra` REAL
* `dec` REAL
* `scanned_at` TEXT (ISO-8601)
* `outcome` TEXT (`"candidate"` | `"no_signal"` | `"known_object"` | `"vetted_out"` | `"error"`)

### Tabla `candidates`
* `id` INTEGER PRIMARY KEY AUTOINCREMENT
* `target_id` TEXT UNIQUE
* `source` TEXT (`"TESS"` | `"GAIA"` | `"TESS_MULTIVIEW"`)
* `ra` REAL
* `dec` REAL
* `mag` REAL (`Tmag` en TESS o `phot_g_mean_mag` en Gaia)
* `signal_type` TEXT (`"exoplanet_candidate"` | `"single_transit_candidate"` | `"eclipsing_binary"` | `"variable_star"` | `"astrometric_anomaly"` | `"morphological_anomaly"`)
* `period_days` REAL (NULL si no aplica)
* `t0_bjd` REAL (época del primer tránsito/mínimo, NULL si no aplica)
* `depth_or_amp` REAL (profundidad relativa o amplitud en fracción de flujo)
* `heuristic_score` REAL (0.0 a 1.0, normalizado; en Plan C corresponde al `rrf_score` normalizado)
* `ml_score` REAL (probabilidad 0.0 a 1.0 del modelo aprendido; NULL en cold-start)
* `final_score` REAL (score combinado usado para ordenar la TUI)
* `features_json` TEXT (diccionario JSON con el vector numérico exacto para ML)
* `plot_data_json` TEXT (diccionario JSON con arrays reducidos + ventanas `discord`/`motif`)
* `crossmatch_json` TEXT (resultado resumido de SIMBAD, VSX y NASA Archive)
* `user_status` TEXT DEFAULT `"PENDING"` (`"PENDING"` | `"CONFIRMED_PLANET"` | `"CONFIRMED_VARIABLE"` | `"CONFIRMED_ANOMALY"` | `"FP_NOISE"` | `"FP_BINARY"` | `"FP_CONTAMINATION"` | `"FP_OTHER"`)
* `user_notes` TEXT
* `created_at` TEXT
* `reviewed_at` TEXT

### Tabla `pu_seeds` (semillas positivas iniciales para PU Learning)
* `target_id` TEXT PRIMARY KEY
* `seed_type` TEXT (`"TOI_PLANET"` | `"VSX_VARIABLE"`)
* `features_json` TEXT
* `created_at` TEXT

### Tabla `model_runs` (historial de aprendizaje)
* `id` INTEGER PRIMARY KEY AUTOINCREMENT
* `source` TEXT (`"TESS"` | `"GAIA"` | `"TESS_MULTIVIEW"`)
* `trained_at` TEXT
* `n_samples` INTEGER
* `n_positives` INTEGER
* `n_negatives` INTEGER
* `cv_roc_auc` REAL
* `cv_precision` REAL
* `cv_recall` REAL
* `model_path` TEXT

---

## 5. Plan A: Escáner TESS Clásico (`pipelines/tess_scanner.py`)

### 5.1. Selección de Objetivos
1. Recibir por CLI o `config.py` un centro de búsqueda `(ra, dec, radius_deg=2.0)` o regiones predefinidas de baja densidad galáctica ($|b| > 20^\circ$).
2. Consultar el catálogo **TIC** vía `astroquery.mast.Catalogs.query_region` filtrando:
   * `Tmag`: `[11.0, 13.5]`
   * `objType`: `"STAR"`
   * `contratio`: `< 0.5`
3. Filtrar en memoria los `TIC` ya presentes en `scanned_targets`.
4. Para cada `TIC` hasta alcanzar `--limit`: buscar curvas con `lightkurve.search_lightcurve(f"TIC {tic_id}", mission="TESS")` (priorizar `SPOC`, luego `QLP`), descargar en directorio temporal, convertir a NumPy y eliminar el `.fits`.

### 5.2. Procesamiento y Detección Dual
1. **Limpieza:** Eliminar `NaN`, aplicar `remove_outliers(sigma_lower=10, sigma_upper=5)` y normalizar flujo alrededor de `1.0`.
2. **Detector 1 — Variabilidad (Lomb-Scargle):** Períodos `0.1` a `15.0` días. Pasa si `fap < 1e-6` y amplitud pico-a-pico (`percentile(95) - percentile(5)`) `> 0.005`.
3. **Detector 2 — Tránsitos / Eclipses (Box Least Squares):** Aplicar `lc.flatten(...)` (~1 día). Correr `BoxLeastSquares` (períodos `0.5` a `12.0` días, duraciones `0.02` a `0.25` días). Pasa si `sde > 7.5`, `snr > 8.0` y `n_transits >= 3`.

### 5.3. Vetting Automático y Features (TESS)
Guardar en `features_json`: `tmag`, `contratio`, `lc_std`, `lc_points`, `baseline_days`, `ls_period`, `ls_power`, `ls_log_fap`, `ls_amplitude`, `bls_period`, `bls_sde`, `bls_snr`, `bls_depth`, `bls_duration_ratio`, `bls_n_transits`, `odd_even_diff_ratio`, `secondary_eclipse_snr`, `v_shape_metric`.

**Clasificación inicial (`signal_type`):**
* BLS con `bls_depth <= 0.03`, `odd_even_diff_ratio < 0.30` y `secondary_eclipse_snr < 4.0` → `"exoplanet_candidate"`.
* BLS que incumple lo anterior → `"eclipsing_binary"`.
* Solo Lomb-Scargle → `"variable_star"`.

### 5.4. Compresión para Gráficos (`plot_data_json`)
* `raw_time`, `raw_flux`: máx. 1,200 puntos.
* `folded_phase`, `folded_flux`: fase `[-0.5, 0.5]` reducida a 300 puntos + curva binned de 50 puntos.
* `periodogram_period`, `periodogram_power`: máx. 500 puntos.

---

## 6. Plan B: Escáner Gaia DR4 (`pipelines/gaia_scanner.py`)

### 6.1. Consulta ADQL Remota
Configurar `GAIA_TABLE = "gaiadr4.gaia_source"` en `config.py` (con verificación TAP y fallback configurable a `"gaiadr3.gaia_source"`).

```sql
SELECT TOP 2000
    source_id, ra, dec, parallax, parallax_over_error,
    phot_g_mean_mag, bp_rp, ruwe,
    astrometric_excess_noise, astrometric_excess_noise_sig,
    phot_g_mean_flux_over_error, phot_bp_mean_flux_over_error,
    phot_rp_mean_flux_over_error, radial_velocity_error
FROM gaiadr4.gaia_source
WHERE parallax_over_error > 10
  AND phot_g_mean_mag BETWEEN 10.0 AND 15.0
  AND ruwe BETWEEN 1.4 AND 10.0
  AND astrometric_excess_noise_sig > 2.0
  AND ra BETWEEN {ra_min} AND {ra_max}
```

### 6.2. Detección de Anomalías y Features (Gaia)
1. Magnitud Absoluta: $M_G = G + 5 \log_{10}(\text{parallax\_mas}) - 10$.
2. Features (`features_json`): `ruwe`, `astrometric_excess_noise`, `astrometric_excess_noise_sig`, `parallax`, `phot_g_mean_mag`, `bp_rp`, `abs_mag_g`, `flux_scatter_proxy` (`1 / phot_g_mean_flux_over_error`), `rv_error`.
3. Aplicar `StandardScaler` + `IsolationForest(contamination=0.03, random_state=42)` para aislar el 3% más anómalo y normalizar `decision_function` a `[0, 1]` como `heuristic_score`.
4. Guardar en `plot_data_json` una muestra de fondo de 400 estrellas del lote (`bg_bp_rp`, `bg_abs_mag_g`) para el Diagrama H-R.

---

## 7. Plan C: Motor Multi-Vista + Fusión RRF (`pipelines/multiview_scanner.py`)

Diseñado para detectar señales que los pipelines clásicos pierden: **tránsitos únicos de exoplanetas de período largo**, **eclipses asimétricos** y **anomalías morfológicas raras** en curvas de luz de TESS.

Sobre cada lote de $N$ curvas de luz limpias (misma selección TIC y limpieza temporal que Plan A), ejecutar **tres vistas ortogonales**:

### Vista 1: Física Clásica
* Reutilizar `BLS` y `Lomb-Scargle` del Plan A.
* `score_physical = max(normalized_bls_sde, normalized_ls_power)`.

### Vista 2: Morfológica — Matrix Profile (`stumpy`)
* Re-muestrear/interpolar la curva de luz a una grilla uniforme de `L = 1000` puntos (ignorando gaps grandes).
* Calcular `stumpy.stump(flux_uniform, m=window_size)` con `window_size = 25` (~6–12 horas).
* Extraer:
  * **Discord Score (`mp_discord_score`):** `np.max(mp[:, 0])`. Detecta **eventos únicos anómalos** (tránsito único profundo o transitorio). Guardar `discord_idx`.
  * **Motif Score (`mp_motif_score`):** `1 / (np.min(mp[:, 0]) + 1e-6)`. Detecta **patrones repetitivos de cualquier geometría**. Guardar `(motif_idx_1, motif_idx_2)`.
* `score_morph = max(z_score(mp_discord_score), z_score(mp_motif_score))`.

### Vista 3: Estructural — Autoencoder + Isolation Forest
* Resumir cada curva del lote en un vector de características estructurales (percentiles, skewness, kurtosis, autocorrelación en 10 lags y energía espectral en 10 bandas).
* Entrenar en memoria sobre el propio lote:
  1. **Autoencoder liviano:** `MLPRegressor(hidden_layer_sizes=(32, 8, 32), max_iter=200, random_state=42)` reconstruyendo $X \to X$. Calcular `ae_mse = mean((X - X_pred)^2)`.
  2. **`IsolationForest(contamination=0.05, random_state=42)`** sobre $X$ para obtener `if_anomaly_score`.
* `score_struct`: promedio normalizado de `ae_mse` e `if_anomaly_score`.

### Fusión de Rankings: Reciprocal Rank Fusion (RRF)
Ordenar las $N$ estrellas del lote de mayor a menor dentro de cada vista (`rank_physical`, `rank_morph`, `rank_struct` desde $1$ hasta $N$) y calcular:

$$\text{rrf\_score}(x) = \frac{w_1}{60 + \text{rank\_physical}(x)} + \frac{w_2}{60 + \text{rank\_morph}(x)} + \frac{w_3}{60 + \text{rank\_struct}(x)}$$

* Pesos configurables en `config.py`: `w_1 = 1.0, w_2 = 1.2, w_3 = 1.0`.
* Seleccionar el **Top 10%** del lote según `rrf_score` (o cualquier objeto en el Top 3 de al menos una vista) y enviarlo a `pipelines/crossmatch.py`.
* Si supera el cross-match, guardar en `candidates` con `source = "TESS_MULTIVIEW"`, `signal_type = "single_transit_candidate"` (si domina `mp_discord_score` con caída negativa) o `"morphological_anomaly"`, guardando en `plot_data_json` las ventanas `discord_window` y `motif_windows`.

---

## 8. Módulo de Verificación Oficial (`pipelines/crossmatch.py`)

Ejecutar **solo** sobre candidatos que pasaron Plan A, B o C. Radio de búsqueda: `15 arcsec` alrededor de `(ra, dec)`.

1. **VSX (AAVSO):** `Vizier(columns=['Name', 'Type', 'Period']).query_region(coord, radius=15*u.arcsec, catalog='B/vsx/vsx')`.
2. **NASA Exoplanet Archive:** Tablas `pscomppars` y `toi` por cono de coordenadas.
3. **SIMBAD:** `Simbad.query_region(coord, radius=15*u.arcsec)` (`MAIN_ID`, `OTYPE`).
   * Descartar si `OTYPE` está en `{'Pl', 'Pl?', 'EB*', 'SB*', 'V*', 'RR*', 'Cep', 'LP*', 'PulsV*', 'RotV*', 'BY*', 'RS*', 'CV*', 'WD*'}`.
   * Aceptar si está ausente o es genérico (`{'*', 'Star', 'PM*', 'HighPM*', 'IR', 'X'}`).

Solo se inserta en `candidates` si no está reportado; caso contrario se marca en `scanned_targets` como `"known_object"`.

---

## 9. Motor de Aprendizaje Continuo (`ml/learner.py` y `ml/pu_learner.py`)

### 9.1. Clasificador Supervisado Estándar (`ml/learner.py` — Plan A y Plan B)
* **Clase Positiva ($y = 1$):** `CONFIRMED_PLANET`, `CONFIRMED_VARIABLE`, `CONFIRMED_ANOMALY`.
* **Clase Negativa ($y = 0$):** `FP_NOISE`, `FP_BINARY`, `FP_CONTAMINATION`, `FP_OTHER`.
* **Umbral Cold-Start:** `n_samples >= 20` (mínimo 5 positivos y 5 negativos).
* **Modelo:** `Pipeline([("imputer", SimpleImputer(strategy="median")), ("clf", RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=42))])` evaluado con `StratifiedKFold`, guardado en `models/{source.lower()}_vetter.joblib`.
* **Score Híbrido:** $\text{final\_score} = 0.35 \cdot \text{heuristic\_score} + 0.65 \cdot \text{ml\_score}$.

### 9.2. Positive-Unlabeled (PU) Learning (`ml/pu_learner.py` — Plan C)
Elimina el Cold-Start vacío en `TESS_MULTIVIEW`:
1. **Bootstrap Automático (`--bootstrap-pu`):** Descarga una sola vez 30 planetas confirmados (TOI) y 30 variables conocidas (VSX), extrae sus features Multi-Vista y los guarda en `pu_seeds`.
2. **Bagging PU (`LightGBM`):**
   * **Positivos ($P$):** `pu_seeds` + `CONFIRMED_*`.
   * **Negativos Explícitos ($N$):** `FP_*` (con `sample_weight = 2.0`).
   * **Sin Etiquetar ($U$):** Muestra aleatoria de `scanned_targets` con `outcome = 'no_signal'`.
   * Entrenar ensamble de 10 `LGBMClassifier(n_estimators=100, max_depth=4, learning_rate=0.05)` promediando probabilidades para `ml_score`.
3. **Score Final Plan C:** $\text{final\_score} = 0.40 \cdot \text{normalized\_rrf} + 0.60 \cdot \text{ml\_score}$.
4. **Reentrenamiento:** Manual desde la TUI/CLI y automático cada 10 nuevas etiquetas.

---

## 10. Interfaz de Usuario en Terminal — TUI (`tui.py`)

Reemplazar cualquier interfaz web por una **aplicación de terminal interactiva (TUI)** construida con **`Textual` + `Rich` + `plotext`**, diseñada con estética de consola técnica (estilo CLI moderno, caracteres ASCII/box-drawing, **cero emojis**, 100% navegable por teclado).

### 10.1. Diseño de Pantalla (Layout)
```text
┌─ ASTROHUNTER v1.0 ───────── [SOURCE: TESS_MULTIVIEW] [PENDING: 14] [ML: READY] ─┐
│ [1] CANDIDATES   [2] ML & LEARNING   [3] EXPORT REPORTS                         │
├──────────────────────────────┬──────────────────────────────────────────────────┤
│ CANDIDATE QUEUE              │ TARGET: TIC 38492011   SCORE: 0.89 (RRF: 0.82)   │
│ > TIC 38492011  [0.89] SINGL │ RA: 150.4123  DEC: -30.1142  Tmag: 12.14         │
│   TIC 38491004  [0.76] VAR   │ TYPE: single_transit_candidate  PERIOD: N/A      │
│   TIC 38488912  [0.71] EXOP  │ RANKS -> PHYS: #12 | MORPH: #1 | STRUCT: #4      │
│   GAIA 5823110  [0.68] ANOM  ├──────────────────────────────────────────────────┤
│                              │ [ ASCII / BRAILLE LIGHT CURVE (plotext) ]        │
│                              │  1.01 ┤   ..  .   .  ..   .  .    ..  .          │
│                              │  1.00 ┼─....─...─...──..─...──...───..──         │
│                              │  0.98 ┤              \  /  <-- DISCORD           │
│                              │  0.97 ┤               \/                         │
│                              │       └───────────────────────────────── Time    │
│                              ├──────────────────────────────────────────────────┤
│                              │ LINKS: [A] Aladin  [E] ExoFOP  [V] VSX           │
├──────────────────────────────┴──────────────────────────────────────────────────┤
│ [g] Pop-out HD Graph  [p] Planet  [v] Variable  [n] FP:Noise  [b] FP:Binary     │
│ [c] FP:Contam  [o] Notes  [r] Retrain ML  [f] Filter/Sort  [q] Quit             │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### 10.2. Gráficos Integrados + Ventana HD Bajo Demanda
1. **Vista Previa Integrada en Terminal (`plotext`):**
   * Al moverse con flechas `↑`/`↓` por la lista de candidatos, el panel derecho renderiza instantáneamente en caracteres Braille/ASCII:
     * **TESS / Plan C:** Curva de luz o curva plegada en fase, marcando con color contrastante la zona del `discord`/`motif` si es Plan C.
     * **GAIA:** Diagrama H-R en ASCII (puntos de fondo en gris + candidato resaltado en rojo).
2. **Ventana Gráfica Integrada de Alta Resolución (`[g] Pop-out HD Graph`):**
   * Al presionar la tecla `g`, lanzar una ventana nativa interactiva de **`matplotlib`** (con zoom, pan y estilo oscuro minimalista, sin emojis) en un subproceso no bloqueante que muestre los 3 paneles completos en alta resolución:
     * **TESS / Plan C:** (1) Curva completa con sombreado rojo en `discord` y azul en `motif`, (2) Curva plegada en fase + binneado, (3) Periodograma o desglose de rangos RRF.
     * **GAIA:** Diagrama H-R completo + métricas astrométricas.

### 10.3. Pestañas y Atajos de Teclado
* **Pestaña `[1] CANDIDATES`:** Lista filtrable (por fuente, estado y ordenamiento incluyendo `"Max Uncertainty"` para Active Learning), panel de métricas, gráfico ASCII, links clickeables/copiables a Aladin/ExoFOP/VSX y etiquetado en un solo toque (`p`, `v`, `a`, `n`, `b`, `c`) que guarda en SQLite y avanza al siguiente candidato.
* **Pestaña `[2] ML & LEARNING`:** Barra ASCII de progreso Cold-Start / estado de semillas PU, tabla histórica de `model_runs` (`ROC-AUC`, `Precision`, `Recall`), gráfico de barras ASCII con el Top 8 de features más importantes y tecla `r` para reentrenar.
* **Pestaña `[3] EXPORT REPORTS`:** Tabla de todos los `CONFIRMED_*` y comando de exportación a `data/report_confirmed.csv` y `data/report_submission.md` (texto limpio sin emojis, listo para ExoFOP-TESS o VSX).

---

## 11. Interfaz CLI (`run_scan.py`)

```bash
# 1. Bootstrap inicial de semillas para PU Learning (una sola vez)
python run_scan.py --bootstrap-pu --limit 30

# 2. Escaneo Plan A (TESS Clásico)
python run_scan.py --mode tess --ra 150.0 --dec -30.0 --radius 2.0 --limit 30

# 3. Escaneo Plan B (Gaia DR4)
python run_scan.py --mode gaia --ra-min 100.0 --ra-max 105.0 --limit 1000

# 4. Escaneo Plan C (TESS Multi-Vista + RRF + PU Learning)
python run_scan.py --mode multiview --ra 150.0 --dec -30.0 --radius 2.0 --limit 40

# 5. Forzar reentrenamiento desde consola
python run_scan.py --retrain

# 6. Abrir la interfaz TUI
python tui.py
```

---

## 12. Estructura de Carpetas

```text
astrohunter/
├── SPEC.md
├── requirements.txt
├── config.py                  # Umbrales, tablas Gaia, pesos RRF y scoring
├── db.py                      # Inicialización SQLite y funciones CRUD
├── utils/
│   ├── net.py                 # Retry con backoff, logging y coordenadas
│   └── hd_plot.py             # Ventana matplotlib oscura bajo demanda (tecla 'g')
├── pipelines/
│   ├── crossmatch.py          # Consultas SIMBAD, VSX (VizieR) y NASA Archive
│   ├── tess_scanner.py        # Plan A: TIC, lightkurve temp, LS/BLS, vetting
│   ├── gaia_scanner.py        # Plan B: ADQL remoto, H-R, IsolationForest
│   └── multiview_scanner.py   # Plan C: Matrix Profile, Autoencoder, RRF
├── ml/
│   ├── learner.py             # RandomForest supervisado (Plan A y B)
│   └── pu_learner.py          # Bagging PU Learning con LightGBM (Plan C)
├── run_scan.py                # Punto de entrada CLI (con barras Rich ASCII)
├── tui.py                     # Interfaz de terminal Textual + plotext
├── data/                      # Ignorado en git (*.db, *.csv, *.md)
├── models/                    # Ignorado en git (*.joblib)
└── logs/                      # Ignorado en git (*.log)
```

---

## 13. Plan de Implementación por Fases

1. **Fase 1 (Base y Red):** Crear `requirements.txt`, `config.py`, `db.py`, `utils/net.py` y `pipelines/crossmatch.py`. Verificar que `TIC 261136679` (Pi Mensae) se detecta como `"known_object"`.
2. **Fase 2 (Plan A — TESS):** Implementar `pipelines/tess_scanner.py` y `run_scan.py --mode tess`. Probar con `--limit 15` verificando limpieza de `.fits`.
3. **Fase 3 (Plan B — Gaia DR4):** Implementar `pipelines/gaia_scanner.py` y `run_scan.py --mode gaia`. Probar con `--limit 500`.
4. **Fase 4 (Plan C — Multi-Vista + RRF + PU Learning):** Implementar `pipelines/multiview_scanner.py`, `ml/learner.py` y `ml/pu_learner.py`. Probar `--mode multiview --limit 20` verificando que `rrf_score` no tenga NaNs y que PU Learning funcione con `0` etiquetas manuales tras el bootstrap.
5. **Fase 5 (Interfaz TUI + Ventana HD):** Implementar `tui.py` (Textual + plotext, cero emojis) y `utils/hd_plot.py` (ventana Matplotlib con tecla `g`). Verificar navegación por teclado, etiquetado rápido y exportación de reportes.