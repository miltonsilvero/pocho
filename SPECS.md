# SPEC: AstroHunter — Pipeline de Descubrimiento Astronómico con Aprendizaje Continuo

## 1. Objetivo y Alcance
Construir una aplicación local en Python de bajo consumo de disco (procesamiento en RAM y consultas remotas por API) que:
1. Escanee datos públicos de **TESS (Plan A)** y **Gaia DR4 (Plan B)** para detectar señales candidatas a exoplanetas, estrellas variables o sistemas binarios/anomalías astrométricas no catalogadas.
2. Ejecute filtros físicos automáticos (vetting) y verificación contra catálogos oficiales (SIMBAD, VSX, NASA Exoplanet Archive).
3. Aprenda progresivamente del feedback del usuario mediante un modelo de Machine Learning supervisado (*Human-in-the-Loop*) que mejora el ranking y reduce falsos positivos en escaneos futuros.
4. Ofrezca un dashboard web local en **Streamlit** para inspeccionar gráficos interactivos, etiquetar resultados, monitorear el aprendizaje del modelo y exportar reportes listos para enviar a plataformas astronómicas.

---

## 2. Decisiones de Arquitectura (Inmutables)
* **Base de datos local:** SQLite (`data/astrohunter.db`) gestionada con `sqlite3` estándar (sin ORM pesado).
* **Política de disco (< 100 MB totales):**
  * Prohibido almacenar archivos `.fits` permanentes. Configurar el directorio temporal de `lightkurve` en un `tempfile.TemporaryDirectory()` o borrar cada archivo descargado inmediatamente en un bloque `finally`.
  * Guardar únicamente los arreglos reducidos (downsampled) de las curvas de candidatos aprobados para renderizado instantáneo en Streamlit (~20 KB por candidato).
* **Resiliencia de red:** Toda llamada externa (MAST, Gaia, SIMBAD, VizieR, NASA Archive) debe pasar por un wrapper con:
  * Timeout de 30 segundos.
  * Hasta 3 reintentos con espera exponencial (2s, 4s, 8s) ante errores de red / HTTP 429 / 500 / 503.
  * Pausa configurable (`API_DELAY_SEC = 0.5`) entre consultas de cross-match para evitar bloqueos por rate-limit.
  * Si falla una estrella individual, loguear el error en `logs/scan.log`, marcarla como `error` en `scanned_targets` y continuar con la siguiente sin abortar el lote.

---

## 3. Stack Tecnológico (`requirements.txt`)
```text
python>=3.10
numpy>=1.26
pandas>=2.1
scipy>=1.11
scikit-learn>=1.4
joblib>=1.3
astropy>=6.0
astroquery>=0.4.7
lightkurve>=2.4
plotly>=5.20
streamlit>=1.35
tenacity>=8.2
requests>=2.31
```
*(Nota: Usar `astropy.timeseries.BoxLeastSquares` y `LombScargle` en lugar de `transitleastsquares` para evitar problemas de compilación con `numba` en entornos locales.)*

---

## 4. Esquema de Base de Datos (`data/astrohunter.db`)

El agente debe inicializar automáticamente estas tablas al arrancar (`db.py`):

### Tabla `scanned_targets` (evita re-escanear estrellas ya procesadas)
* `target_id` TEXT PRIMARY KEY (ej: `"TIC 12345678"` o `"GAIA 5823..."`)
* `source` TEXT (`"TESS"` | `"GAIA"`)
* `ra` REAL
* `dec` REAL
* `scanned_at` TEXT (ISO-8601)
* `outcome` TEXT (`"candidate"` | `"no_signal"` | `"known_object"` | `"vetted_out"` | `"error"`)

### Tabla `candidates`
* `id` INTEGER PRIMARY KEY AUTOINCREMENT
* `target_id` TEXT UNIQUE
* `source` TEXT (`"TESS"` | `"GAIA"`)
* `ra` REAL
* `dec` REAL
* `mag` REAL (Tmag en TESS o `phot_g_mean_mag` en Gaia)
* `signal_type` TEXT (`"exoplanet_candidate"` | `"eclipsing_binary"` | `"variable_star"` | `"astrometric_anomaly"`)
* `period_days` REAL (NULL si no aplica)
* `t0_bjd` REAL (época del primer tránsito/mínimo, NULL si no aplica)
* `depth_or_amp` REAL (profundidad relativa o amplitud en fracción de flujo)
* `heuristic_score` REAL (0.0 a 1.0, normalizado)
* `ml_score` REAL (probabilidad 0.0 a 1.0 del modelo aprendido; NULL en cold-start)
* `final_score` REAL (score combinado usado para ordenar el dashboard)
* `features_json` TEXT (diccionario JSON con el vector numérico exacto para ML)
* `plot_data_json` TEXT (diccionario JSON con arrays reducidos para Plotly)
* `crossmatch_json` TEXT (resultado resumido de SIMBAD, VSX y NASA Archive)
* `user_status` TEXT DEFAULT `"PENDING"` (`"PENDING"` | `"CONFIRMED_PLANET"` | `"CONFIRMED_VARIABLE"` | `"CONFIRMED_ANOMALY"` | `"FP_NOISE"` | `"FP_BINARY"` | `"FP_CONTAMINATION"` | `"FP_OTHER"`)
* `user_notes` TEXT
* `created_at` TEXT
* `reviewed_at` TEXT

### Tabla `model_runs` (historial de aprendizaje)
* `id` INTEGER PRIMARY KEY AUTOINCREMENT
* `source` TEXT (`"TESS"` | `"GAIA"`)
* `trained_at` TEXT
* `n_samples` INTEGER
* `n_positives` INTEGER
* `n_negatives` INTEGER
* `cv_roc_auc` REAL
* `cv_precision` REAL
* `cv_recall` REAL
* `model_path` TEXT

---

## 5. Plan A: Escáner TESS (`pipelines/tess_scanner.py`)

### 5.1. Selección de Objetivos (Cómo elegir estrellas sin saturar MAST)
1. Recibir por CLI o `config.py` un centro de búsqueda `(ra, dec, radius_deg=2.0)` o un listado predefinido de regiones de baja densidad galáctica (latitud galáctica $|b| > 20^\circ$ para reducir contaminación por estrellas vecinas).
2. Consultar el catálogo **TIC** vía `astroquery.mast.Catalogs.query_region` filtrando:
   * `Tmag`: `[11.0, 13.5]`
   * `objType`: `"STAR"`
   * `contratio` (contamination ratio): `< 0.5` (descarta estrellas muy contaminadas por vecinas antes de bajar nada).
3. Filtrar en memoria los `TIC` que ya existan en `scanned_targets`.
4. Para cada `TIC` hasta alcanzar `--limit`:
   * Buscar curvas con `lightkurve.search_lightcurve(f"TIC {tic_id}", mission="TESS")`.
   * Priorizar autor `SPOC`, luego `QLP`. Tomar el sector más reciente (o unir hasta 2 sectores si pesan poco).
   * Descargar en directorio temporal, convertir a arrays NumPy y eliminar el archivo `.fits`.

### 5.2. Procesamiento y Detección Dual
1. **Limpieza:** Eliminar `NaN`, aplicar `remove_outliers(sigma_lower=10, sigma_upper=5)` (conservando caídas hacia abajo, quitando flares hacia arriba) y normalizar el flujo alrededor de `1.0`.
2. **Detector 1 — Variabilidad (Lomb-Scargle):**
   * Rango de períodos: `0.1` a `15.0` días.
   * Calcular `max_power`, `best_period_ls`, `fap` (`false_alarm_probability`) y amplitud pico-a-pico (`percentile(95) - percentile(5)`).
   * Pasa si: `fap < 1e-6` y `amplitud > 0.005` (0.5%).
3. **Detector 2 — Tránsitos / Eclipses (Box Least Squares):**
   * Aplicar detrending con `lc.flatten(window_length=...)` (ventana impar equivalente a ~1 día de cadencia) para aplanar rotación estelar.
   * Correr `BoxLeastSquares` con períodos entre `0.5` y `12.0` días y duraciones entre `0.02` y `0.25` días.
   * Calcular `sde` (Signal Detection Efficiency: `(max_power - median_power) / std_power`), `snr`, `depth`, `duration`, `period_bls`, `t0`, y `n_transits` (cantidad real de tránsitos con datos presentes).
   * Pasa si: `sde > 7.5`, `snr > 8.0` y `n_transits >= 3`.

### 5.3. Vetting Automático y Vector de Features (TESS)
Para cada señal que pase Detector 1 o 2, calcular estas features numéricas (guardarlas en `features_json`):
* `tmag`, `contratio`, `lc_std`, `lc_points`, `baseline_days`
* `ls_period`, `ls_power`, `ls_log_fap`, `ls_amplitude`
* `bls_period`, `bls_sde`, `bls_snr`, `bls_depth`, `bls_duration_ratio` (`duration / period`), `bls_n_transits`
* `odd_even_diff_ratio`: diferencia relativa de profundidad entre tránsitos pares e impares (`|d_odd - d_even| / max(d_odd, d_even)`).
* `secondary_eclipse_snr`: SNR buscado en fase `0.5` (si es > 4, indica binaria eclipsante).
* `v_shape_metric`: relación entre el flujo en el centro del tránsito vs. los bordes (distingue forma en "U" de planeta vs. "V" de binaria).

**Clasificación heurística inicial (`signal_type`):**
* Si pasó BLS con `bls_depth <= 0.03`, `odd_even_diff_ratio < 0.30` y `secondary_eclipse_snr < 4.0` → `"exoplanet_candidate"`.
* Si pasó BLS pero `bls_depth > 0.03` o `odd_even_diff_ratio >= 0.30` o `secondary_eclipse_snr >= 4.0` → `"eclipsing_binary"`.
* Si solo pasó Lomb-Scargle → `"variable_star"`.

### 5.4. Compresión de Datos para Gráficos (`plot_data_json`)
* `raw_time`, `raw_flux`: máximo 1,200 puntos (usando binning o submuestreo uniforme).
* `folded_phase`, `folded_flux`: curva plegada en fase `[-0.5, 0.5]` reducida a 300 puntos + curva binned de 50 puntos.
* `periodogram_period`, `periodogram_power`: máximo 500 puntos centrados en los picos principales.

---

## 6. Plan B: Escáner Gaia DR4 (`pipelines/gaia_scanner.py`)

### 6.1. Consulta ADQL Remota
Configurar `GAIA_TABLE = "gaiadr4.gaia_source"` en `config.py` (con verificación inicial en TAP y fallback configurable a `"gaiadr3.gaia_source"` si el servidor devolviera tabla no disponible temporalmente).

Ejecutar consulta ADQL paginada por ventana de Ascensión Recta (`ra BETWEEN ra_min AND ra_max`) con `TOP {limit}`:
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
1. Calcular Magnitud Absoluta: $M_G = G + 5 \log_{10}(\text{parallax\_mas}) - 10$.
2. Armar matriz de features numéricas (`features_json`):
   * `ruwe`, `astrometric_excess_noise`, `astrometric_excess_noise_sig`, `parallax`, `phot_g_mean_mag`, `bp_rp`, `abs_mag_g`, `flux_scatter_proxy` (`1 / phot_g_mean_flux_over_error`), `rv_error` (imputado con mediana si es NULL).
3. Aplicar `StandardScaler` + `IsolationForest(contamination=0.03, random_state=42)` sobre el lote para aislar el 3% más anómalo.
4. Normalizar el `decision_function` de `IsolationForest` a `[0, 1]` como `heuristic_score`.
5. Guardar en `plot_data_json` una muestra de fondo de 400 estrellas del lote (`bg_bp_rp`, `bg_abs_mag_g`) para graficar el Diagrama Hertzsprung-Russell en Streamlit con el candidato resaltado.

---

## 7. Módulo de Verificación Oficial (`pipelines/crossmatch.py`)
Ejecutar **solo** sobre candidatos que pasaron Plan A o Plan B (ahorra llamadas de red). Radio de búsqueda: `15 arcsec` alrededor de `(ra, dec)`.

1. **VSX (AAVSO):** `Vizier(columns=['Name', 'Type', 'Period']).query_region(coord, radius=15*u.arcsec, catalog='B/vsx/vsx')`.
2. **NASA Exoplanet Archive:** Consultar tabla `pscomppars` y `toi` por cono de coordenadas (`astroquery.ipac.nexsci.nasa_exoplanet_archive`).
3. **SIMBAD:** `Simbad.query_region(coord, radius=15*u.arcsec)` trayendo `MAIN_ID` y `OTYPE`.
   * Lista de `OTYPE` que descartan el objeto por ya estar catalogado como interesante: `{'Pl', 'Pl?', 'EB*', 'SB*', 'V*', 'RR*', 'Cep', 'LP*', 'PulsV*', 'RotV*', 'BY*', 'RS*', 'CV*', 'WD*'}`.
   * Tipos genéricos que **SÍ pasan** (estrella conocida pero sin anomalía/planeta reportado): `{'*', 'Star', 'PM*', 'HighPM*', 'IR', 'X'}` o ausencia total en SIMBAD.

**Resultado:** Solo se inserta en `candidates` si no está en VSX, no está en NASA Archive y SIMBAD no reporta un tipo ya catalogado. Caso contrario, se registra en `scanned_targets` como `"known_object"`.

---

## 8. Motor de Aprendizaje Continuo (`ml/learner.py`)

El software debe mejorar con el uso mediante un ciclo *Human-in-the-Loop* separado por fuente (`TESS` y `GAIA`):

### 8.1. Mapeo de Etiquetas del Usuario
* **Clase Positiva ($y = 1$):** `CONFIRMED_PLANET`, `CONFIRMED_VARIABLE`, `CONFIRMED_ANOMALY`.
* **Clase Negativa ($y = 0$):** `FP_NOISE`, `FP_BINARY` (opcionalmente configurable si el usuario quiere buscar binarias o no), `FP_CONTAMINATION`, `FP_OTHER`.
* Ignorar `PENDING` para entrenamiento.

### 8.2. Estrategia Cold-Start y Entrenamiento
* **Umbral mínimo de activación:** `n_samples >= 20`, con al menos `5` positivos y `5` negativos.
* **Antes del umbral (Cold-Start):** `ml_score = NULL` y `final_score = heuristic_score`.
* **Después del umbral:**
  * Entrenar un `Pipeline([("imputer", SimpleImputer(strategy="median")), ("clf", RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=42))])`.
  * Evaluar con `StratifiedKFold(n_splits=min(5, min_class_count))` para registrar `cv_roc_auc`, `cv_precision` y `cv_recall` en la tabla `model_runs`.
  * Guardar el modelo entrenado en `models/{source.lower()}_vetter.joblib`.
  * Calcular **importancia de características** (`feature_importances_`) para mostrar en Streamlit qué variables están ayudando más a separar ruido de señales reales.

### 8.3. Scoring Híbrido y Actualización
* Cuando existe un modelo entrenado, cada candidato nuevo (y todos los `PENDING` al reentrenar) recibe:
  $$\text{final\_score} = 0.35 \cdot \text{heuristic\_score} + 0.65 \cdot \text{ml\_score}$$
* **Active Learning (Opcional en vista de Streamlit):** Agregar un filtro de ordenamiento llamado `"Máxima incertidumbre (para entrenar más rápido)"` que ordene los `PENDING` por cercanía de `ml_score` a `0.5`, priorizando los casos donde el modelo duda más.
* **Disparador de reentrenamiento:** Botón manual `"Reentrenar modelo ahora"` en Streamlit + reentrenamiento automático cada `10` nuevas etiquetas guardadas.

---

## 9. Interfaz Gráfica (`app.py` en Streamlit)

Organizar en 3 pestañas (`st.tabs`):

### Pestaña 1: Inspección de Candidatos
* **Sidebar de filtros:** Fuente (`TESS` / `GAIA`), Tipo de señal, Estado (`PENDING` por defecto), Orden (`Mayor final_score`, `Mayor incertidumbre ML`, `Más recientes`).
* **Panel Principal del candidato seleccionado:**
  * Tarjetas de métricas: ID, Coordenadas `(RA, Dec)`, Magnitud, Período, Profundidad/RUWE, `heuristic_score`, `ml_score` y `final_score`.
  * **Gráficos interactivos (Plotly):**
    * Si es **TESS**: (1) Curva de luz completa, (2) Curva plegada en fase con puntos individuales + binneado en línea roja, (3) Periodograma con línea vertical en el período detectado.
    * Si es **GAIA**: Diagrama H-R interactivo (fondo gris + estrella candidata en rojo) + tabla de métricas astrométricas.
  * **Verificación visual del entorno:** Links directos generados automáticamente con las coordenadas exactas a **Aladin Lite**, **ExoFOP-TESS** (usando TIC ID), **VSX** y **SIMBAD**.
  * **Panel de Etiquetado (Feedback para ML):** Botones rápidos para marcar `Planeta Candidato`, `Variable Válida`, `Anomalía Real`, `FP: Ruido`, `FP: Binaria`, `FP: Contaminación`, `FP: Otro` + campo de notas. Al hacer clic, actualiza SQLite y avanza automáticamente al siguiente candidato `PENDING`.

### Pestaña 2: Aprendizaje del Modelo (ML)
* Progreso de Cold-Start (barra de cuántos positivos/negativos faltan para activar el modelo).
* Evolución de `ROC-AUC`, `Precision` y `Recall` a lo largo de los reentrenamientos (`model_runs`).
* Gráfico de barras con el Top 8 de features más importantes del clasificador.
* Botón `"Reentrenar y recalcular puntajes"`.

### Pestaña 3: Exportación y Reportes
* Tabla de todos los candidatos marcados como `CONFIRMED_*`.
* Botón para descargar reporte en **CSV** y bloque de texto formateado (Markdown) con todos los campos necesarios para cargar un **CTOI en ExoFOP-TESS** o un reporte en **VSX (AAVSO)** (ID, RA/Dec en sexagesimal y grados, período, época BJD, amplitud/profundidad, notas).

---

## 10. Interfaz CLI (`run_scan.py`)
Debe soportar ejecución modular por consola:
```bash
# Escaneo Plan A (TESS) alrededor de una coordenada
python run_scan.py --mode tess --ra 150.0 --dec -30.0 --radius 2.0 --limit 30

# Escaneo Plan B (Gaia DR4) en una franja de Ascensión Recta
python run_scan.py --mode gaia --ra-min 100.0 --ra-max 105.0 --limit 1000

# Forzar reentrenamiento desde consola
python run_scan.py --retrain
```

---

## 11. Estructura de Carpetas
```text
astrohunter/
├── SPEC.md
├── requirements.txt
├── config.py                  # Umbrales, tablas Gaia, pesos de scoring, regiones por defecto
├── db.py                      # Inicialización SQLite y funciones CRUD limpias
├── utils/
│   └── net.py                 # Retry con backoff, logging y formateo de coordenadas
├── pipelines/
│   ├── crossmatch.py          # Consultas SIMBAD, VSX (VizieR) y NASA Exoplanet Archive
│   ├── tess_scanner.py        # Plan A: TIC query, lightkurve en temp, LS/BLS, vetting
│   └── gaia_scanner.py        # Plan B: ADQL remoto, H-R, IsolationForest
├── ml/
│   └── learner.py             # Entrenamiento, evaluación CV, predicción y persistencia joblib
├── run_scan.py                # Punto de entrada CLI
├── app.py                     # Dashboard Streamlit (3 pestañas)
├── data/                      # Ignorado en git (*.db, *.csv)
├── models/                    # Ignorado en git (*.joblib)
└── logs/                      # Ignorado en git (*.log)
```

---

## 12. Plan de Implementación por Fases (Para el Agente de Código)
Construir y validar en este orden estricto antes de pasar a la fase siguiente:
1. **Fase 1 (Base y Red):** Crear `requirements.txt`, `config.py`, `db.py`, `utils/net.py` y `pipelines/crossmatch.py`. Verificar con un script de prueba que `crossmatch.py` detecta un planeta conocido (ej. `TIC 261136679` / Pi Mensae) como `"known_object"`.
2. **Fase 2 (Plan A — TESS):** Implementar `pipelines/tess_scanner.py` y `run_scan.py --mode tess`. Ejecutar una prueba real con `--limit 15` y confirmar que el directorio temporal queda vacío y SQLite registra resultados.
3. **Fase 3 (Plan B — Gaia DR4):** Implementar `pipelines/gaia_scanner.py` y `run_scan.py --mode gaia`. Ejecutar prueba con `--limit 500` y validar que `IsolationForest` guarda candidatos y datos de fondo H-R.
4. **Fase 4 (ML + Interfaz):** Implementar `ml/learner.py` y `app.py`. Verificar que el etiquetado actualiza `user_status`, que `learner.py` maneja correctamente el estado Cold-Start sin errores y que el reentrenamiento funciona con datos sintéticos o reales.

---

## 13. Referencia de Canales para Reportar Hallazgos Validados
* **Candidatos a Exoplanetas (TESS):** Subir como **CTOI (Community TESS Object of Interest)** en **ExoFOP-TESS** o validar en **Planet Hunters TESS / Exoplanet Watch (NASA)**.
* **Estrellas Variables o Binarias Eclipsantes nuevas:** Reportar en **VSX (AAVSO International Variable Star Index)**.
* **Anomalías estelares / Compañeros invisibles (Gaia DR4):** Publicar nota breve en **RNAAS (Research Notes of the American Astronomical Society)**.