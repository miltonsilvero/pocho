# Pocho -- Pipeline de Descubrimiento Astronomico con Aprendizaje Continuo

**Pocho** es una aplicacion local en Python disenada para explorar datos publicos de misiones espaciales (**NASA TESS** y **ESA Gaia**), detectar senales candidatas no catalogadas (exoplanetas periodicos, transitos unicos de periodo largo, estrellas variables, binarias eclipsantes, anomalias astrometricas y morfologicas), verificarlas automaticamente contra los catalogos astronomicos oficiales y aprender progresivamente mediante **Positive-Unlabeled (PU) Learning** y feedback *Human-in-the-Loop*.

Todo el sistema corre en una computadora personal comun con **consumo minimo de disco (`< 100 MB` totales)**: el procesamiento pesado se ejecuta en memoria RAM, los archivos `.fits` se descargan exclusivamente en directorios temporales y se eliminan inmediatamente al terminar cada estrella, y la interfaz principal es una **TUI de terminal profesional** construida en ASCII/box-drawing (**cero emojis**) con graficos integrados (`plotext`) y ventana grafica de alta resolucion (`matplotlib`) bajo demanda.

---

## 1. Resumen Ejecutivo (para presentar el proyecto a terceros)

| Aspecto | Descripcion |
|---|---|
| **Objetivo** | Descubrir y priorizar senales astronomicas reales no reportadas en catalogos oficiales. |
| **Plan A (TESS Clasico)** | Fotometria TESS (MAST/TIC) con deteccion dual Lomb-Scargle + Box Least Squares (BLS) y 18 features de vetting. |
| **Plan B (Gaia DR4)** | Astrometria Gaia DR4 (con fallback automatico a DR3), diagrama H-R y deteccion de anomalias con `IsolationForest`. |
| **Plan C (TESS Multi-Vista + RRF)** | Tres vistas ortogonales (Fisica + Matrix Profile `stumpy` + Autoencoder `MLPRegressor` / `IsolationForest`) fusionadas con **Reciprocal Rank Fusion (RRF)** para detectar transitos unicos de periodo largo y anomalias morfologicas raras. |
| **Verificacion oficial** | Cross-match en radio de 15" contra **VSX (AAVSO)**, **NASA Exoplanet Archive** (`pscomppars` y `toi`) y **SIMBAD** (con failover automatico de mirrors CDS / Harvard). |
| **Aprendizaje Continuo (ML)** | `RandomForestClassifier` supervisado para Plan A y B + **Bagging PU Learning (`LightGBM`, 10 modelos)** con semillas iniciales (`pu_seeds`) para Plan C, eliminando el Cold-Start vacio. |
| **Interfaz Principal (TUI)** | Aplicacion de terminal **Textual + Rich + plotext** (ASCII/box-drawing, cero emojis, 100% teclado) con ventana **Matplotlib HD** oscura bajo demanda (`tecla g`) y pestana de **Busqueda Manual**. |
| **Uso de disco** | Base local SQLite (`data/pocho.db`). Cero `.fits` permanentes; curvas comprimidas (~20 KB/candidato). |
| **Exportacion** | `data/report_confirmed.csv` y `data/report_submission.md` listos para **ExoFOP-TESS (CTOI)**, **VSX (AAVSO)** o **RNAAS**. |

---

## 2. Flujo General de Trabajo

```mermaid
flowchart TD
    A["Seleccion de objetivos<br/>Plan A: TESS | Plan B: Gaia DR4 | Plan C: TESS Multi-Vista"] --> B["Procesamiento en RAM<br/>(Descarga temporal y borrado inmediato de .fits)"]
    B --> C["Deteccion automatica<br/>Plan A: LS + BLS<br/>Plan B: IsolationForest<br/>Plan C: Fisica + Matrix Profile + Autoencoder/IF -> RRF"]
    C --> D{"Supera filtros o<br/>Top 10% RRF / Top 3 vista?"}
    D -- No --> E["Registrar en scanned_targets<br/>como no_signal (+ features para PU)"]
    D -- Si --> F["Cross-Match oficial (15 arcsec)<br/>VSX + NASA Archive + SIMBAD"]
    F --> G{"Ya catalogado?"}
    G -- Si --> H["Registrar en scanned_targets<br/>como known_object"]
    G -- No --> I["Scoring hibrido (Heuristico/RRF + ML/PU)<br/>y guardar en candidates (PENDING)"]
    I --> J["Inspeccion en Terminal TUI (tui.py)<br/>Graficos ASCII (plotext) + HD Matplotlib (g) + Aladin/ExoFOP/VSX"]
    J --> K["Etiquetado rapido por teclado<br/>p/v/a (CONFIRMED) o n/b/c/x (FP)"]
    K --> L["Reentrenamiento continuo (RF y Bagging PU LightGBM)<br/>Manual [r] o automatico cada 10 etiquetas"]
    L --> I
    K --> M["Exportacion [e] -> CSV + Markdown<br/>para ExoFOP-TESS, VSX o RNAAS"]
```

---

## 3. Datos Astronomicos y los Tres Planes de Escaneo

### Plan A -- Escáner TESS Clasico (`pipelines/tess_scanner.py`)
- **Seleccion TIC:** regiones personalizables `(ra, dec, radius)` o 7 regiones predefinidas de baja densidad galactica ($|b| > 20^\circ$). Filtra en servidor MAST: `Tmag` en `[11.0, 13.5]`, `objType = "STAR"` y `contratio < 0.5`.
- **Curvas de luz temporales:** prioriza autor `SPOC` y luego `QLP` (sector mas reciente o hasta 2 sectores consecutivos). Limpieza asimetrica (`sigma_lower=10`, `sigma_upper=5`) para conservar caidas de transitos eliminando flares hacia arriba.
- **Deteccion dual:**
  - **Lomb-Scargle:** periodos `0.1` a `15.0` dias (`FAP < 1e-6`, amplitud `> 0.5%`, potencia minima calibrada contra deriva orbital).
  - **Box Least Squares (BLS):** sobre curva aplanada (~1 dia) con incertidumbre robusta (MAD) para `SNR` real; periodos `0.5` a `12.0` dias, duraciones `0.02` a `0.25` dias (`SDE > 7.5`, `SNR > 8.0`, `n_transits >= 3`).
- **Vetting automatico (18 features):** `odd_even_diff_ratio`, `secondary_eclipse_snr` (fase 0.5) y `v_shape_metric` (forma U planetaria vs. V de binaria). Clasifica en `exoplanet_candidate`, `eclipsing_binary` o `variable_star`.

### Plan B -- Escáner Gaia DR4 (`pipelines/gaia_scanner.py`)
- **Consulta ADQL remota:** apunta a `gaiadr4.gaia_source` con deteccion automatica de esquema DR4/DR3 (`astrometric_gof_al` en DR4 / `astrometric_excess_noise_sig` en DR3) y fallback automatico a `gaiadr3.gaia_source` si DR4 estuviera indisponible.
- **Filtros remotos:** `parallax_over_error > 10`, `phot_g_mean_mag` en `[10.0, 15.0]`, `ruwe` en `[1.4, 10.0]` y significancia de exceso astrometrico `> 2.0`.
- **Deteccion de anomalias (9 features):** calcula $M_G = G + 5\log_{10}(\text{parallax}_{\text{mas}}) - 10$, proxy de dispersion fotometrica y `rv_error`, aplica `StandardScaler` + `IsolationForest(contamination=0.03)` y guarda una muestra de fondo de 400 estrellas para el Diagrama H-R.

### Plan C -- Motor Multi-Vista + Fusion RRF (`pipelines/multiview_scanner.py`)
Disenado para capturar **transitos unicos de exoplanetas de periodo largo**, eclipses asimetricos y anomalias morfologicas que los algoritmos periodicos pierden:
1. **Vista 1 (Fisica Clasica):** reutiliza BLS y Lomb-Scargle (`score_physical = max(norm_bls_sde, norm_ls_power)`).
2. **Vista 2 (Morfologica -- Matrix Profile via `stumpy`):** re-muestrea la curva a una grilla uniforme `L = 1000` (rellenando gaps > 0.5 d con mediana local) y ejecuta `stumpy.stump(flux, m=25)`:
   - **`mp_discord_score`:** detecta eventos unicos anomalos (transitos solitarios) y guarda `discord_window`.
   - **`mp_motif_score`:** detecta patrones repetitivos de cualquier geometria y guarda `motif_windows`.
3. **Vista 3 (Estructural -- Autoencoder + IsolationForest):** extrae 29 features estructurales (7 percentiles, skewness, kurtosis, autocorrelacion en 10 lags y energia espectral en 10 bandas FFT), entrena en memoria un Autoencoder CPU (`MLPRegressor(hidden_layer_sizes=(32, 8, 32))`) + `IsolationForest(contamination=0.05)` y combina `ae_mse` con `if_anomaly_score`.
4. **Reciprocal Rank Fusion (RRF):**
   $$\text{rrf\_score}(x) = \frac{1.0}{60 + r_{\text{phys}}(x)} + \frac{1.2}{60 + r_{\text{morph}}(x)} + \frac{1.0}{60 + r_{\text{struct}}(x)}$$
   Preselecciona el **Top 10%** por `rrf_score` **o cualquier objeto en el Top 3 de al menos una vista**, lo envia a cross-match y lo clasifica como `single_transit_candidate` (si domina `discord` con caida negativa) o `morphological_anomaly`.

### Verificacion contra Catalogos Oficiales (`pipelines/crossmatch.py`)
Se ejecuta solo sobre candidatos preseleccionados (radio `15 arcsec`):
1. **VSX (AAVSO):** `B/vsx/vsx` via VizieR.
2. **NASA Exoplanet Archive:** `pscomppars` (planetas confirmados) y `toi` (candidatos TESS).
3. **SIMBAD:** `MAIN_ID` y `OTYPE`, descartando tipos catalogados (`Pl`, `Pl?`, `EB*`, `SB*`, `V*`, `RR*`, `Cep`, `LP*`, `PulsV*`, `RotV*`, `BY*`, `RS*`, `CV*`, `WD*`) y aceptando estrellas genericas (`*`, `Star`, `PM*`, `HighPM*`, `IR`, `X`) o ausentes.
4. **Failover automatico de mirrors:** conmuta automaticamente entre CDS Strasbourg (`*.cds.unistra.fr`) y CfA Harvard (`vizier.cfa.harvard.edu` / `simbad.harvard.edu`).

---

## 4. Motor de Aprendizaje Continuo (`ml/learner.py` y `ml/pu_learner.py`)

### Plan A y Plan B: Clasificador Supervisado (`ml/learner.py`)
- Modelos independientes (`models/tess_vetter.joblib` y `models/gaia_vetter.joblib`).
- **Cold-Start:** requiere `n >= 20` etiquetas (al menos 5 `CONFIRMED_*` y 5 `FP_*`). Antes de ese umbral ordena solo por `heuristic_score`.
- **Pipeline:** `SimpleImputer(median)` + `RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced")` evaluado con `StratifiedKFold`.
- **Scoring hibrido:** $\text{final\_score} = 0.35 \cdot \text{heuristic\_score} + 0.65 \cdot \text{ml\_score}$.

### Plan C: Positive-Unlabeled (PU) Learning (`ml/pu_learner.py`)
Elimina el Cold-Start vacio en `TESS_MULTIVIEW`:
1. **Bootstrap inicial (`--bootstrap-pu`):** descarga una sola vez semillas reales de planetas confirmados (`TOI_PLANET`) y estrellas variables conocidas (`VSX_VARIABLE`), extrae sus features Multi-Vista y las persiste en la tabla `pu_seeds`.
2. **Bagging PU con `LightGBM`:** entrena un ensamble de **10 `LGBMClassifier(n_estimators=100, max_depth=4, learning_rate=0.05)`** combinando:
   - **Positivos ($P$):** `pu_seeds` + `CONFIRMED_*`.
   - **Negativos explicitos ($N$):** `FP_*` con `sample_weight = 2.0`.
   - **Sin etiquetar ($U$):** muestra aleatoria de `scanned_targets` con `outcome = 'no_signal'`.
3. **Score final Plan C:** $\text{final\_score} = 0.40 \cdot \text{normalized\_rrf} + 0.60 \cdot \text{ml\_score}$.
4. **Reentrenamiento:** manual (`[r]` en TUI o `--retrain` en CLI) y automatico cada 10 etiquetas nuevas.

---

## 5. Estructura del Proyecto y Base de Datos (`data/pocho.db`)

```text
pocho/
├── SPECS.md / SPECS2.md       # Especificaciones tecnicas
├── README.md                  # Esta guia completa del proyecto
├── requirements.txt           # Dependencias Python
├── config.py                  # Umbrales, tablas Gaia, pesos RRF y scoring ML/PU
├── db.py                      # Esquema SQLite (4 tablas) y operaciones CRUD
├── utils/
│   ├── net.py                 # Retry exponencial (2s/4s/8s), timeout 30s, logs y links
│   └── hd_plot.py             # Ventana Matplotlib oscura HD bajo demanda (tecla 'g')
├── pipelines/
│   ├── crossmatch.py          # VSX, NASA Exoplanet Archive y SIMBAD con failover
│   ├── tess_scanner.py        # Plan A: TESS Clasico (LS + BLS)
│   ├── gaia_scanner.py        # Plan B: Gaia DR4/DR3 (H-R + IsolationForest)
│   └── multiview_scanner.py   # Plan C: Matrix Profile + Autoencoder + RRF
├── ml/
│   ├── learner.py             # RandomForest supervisado (Plan A y B)
│   └── pu_learner.py          # Bagging PU Learning con LightGBM (Plan C)
├── run_scan.py                # Punto de entrada CLI (con tablas Rich ASCII)
├── tui.py                     # Interfaz de terminal Textual + plotext (4 pestanas, cero emojis)
├── app.py                     # Dashboard web alternativo en Streamlit (opcional)
├── tests/                     # Scripts de verificacion por fases
├── data/                      # Ignorado en git (*.db, *.csv, *.md)
├── models/                    # Ignorado en git (*.joblib)
└── logs/                      # Ignorado en git (*.log)
```

### Tablas en `data/pocho.db`
1. **`scanned_targets`**: registro de objetivos ya procesados (`TESS`, `GAIA`, `TESS_MULTIVIEW`), su resultado (`candidate`, `no_signal`, `known_object`, `vetted_out`, `error`) y features de `no_signal` para PU Learning.
2. **`candidates`**: candidatos que superaron los filtros y el cross-match oficial, con puntajes, `features_json`, `plot_data_json` (incluyendo `discord_window`, `motif_windows`, `ranks` o fondo H-R), `crossmatch_json`, `user_status` y `user_notes`.
3. **`pu_seeds`**: semillas positivas iniciales (`TOI_PLANET` y `VSX_VARIABLE`) para PU Learning.
4. **`model_runs`**: historial auditable de entrenamientos (`n_samples`, positivos/negativos, `cv_roc_auc`, `cv_precision`, `cv_recall`, ruta `.joblib`).

---

## 6. Guia de Instalacion y Operacion Diaria

### Instalacion inicial
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Comandos CLI (`run_scan.py`)
```bash
# 1. Bootstrap inicial de semillas para PU Learning (una sola vez)
.venv/bin/python run_scan.py --bootstrap-pu --limit 30

# 2. Escaneo Plan A (TESS Clasico)
.venv/bin/python run_scan.py --mode tess --ra 150.0 --dec -30.0 --radius 2.0 --limit 30

# 3. Escaneo Plan B (Gaia DR4 / fallback DR3)
.venv/bin/python run_scan.py --mode gaia --ra-min 100.0 --ra-max 105.0 --limit 1000

# 3b. Escaneo Profundo en Cono Gaia DR4 + Vetting Estandar Completo (protocolo TYC 1477)
.venv/bin/python run_scan.py --mode deep-gaia --ra 15.0 --dec -30.0 --radius 12.0 --limit 2500

# 4. Escaneo Plan C (TESS Multi-Vista + RRF + PU Learning)
.venv/bin/python run_scan.py --mode multiview --ra 150.0 --dec -30.0 --radius 2.0 --limit 40

# 5. Forzar reentrenamiento de modelos (TESS, GAIA y PU)
.venv/bin/python run_scan.py --retrain

# 6. Abrir la interfaz de terminal (TUI principal) -- ejecutable global instalado
pocho
# (o desde la carpeta del proyecto: ./pocho  o  .venv/bin/python tui.py)
```

### Como operar la Interfaz de Terminal (`pocho` / `tui.py`)

La TUI es 100% navegable por teclado y cuenta con **6 pestanas** ordenadas segun el flujo real de trabajo (teclas `1` a `6`):

- **Pestana `[1] HOME` (Panel Principal de Telemetria):**
  - Banner ASCII `POCHO v2.1`, 4 tarjetas KPI en vivo (estrellas analizadas por fuente, estado de `findings/`, cola de `AUDIT` y etiquetas, estado/AUC de modelos ML + uso de disco `< 100 MB`), resumen de los 4 pipelines de descubrimiento y del protocolo estandar de vetting de 9 capas, mas barra de navegacion rapida.
- **Pestana `[2] AUDIT` (Cola de Auditoria de todos los Escaneos):**
  - Lista todo lo encontrado por los escaneos automaticos y manuales (Plan A, Plan B, Deep-Gaia y Plan C).
  - Muestra grafico ASCII/Braille en vivo (`plotext`), links externos (`[A] Aladin`, `[E] ExoFOP`, `[V] VSX`, `[S] SIMBAD`), ventana HD (`g`) y simulador 3D (`M`).
  - **`Audit -> Findings [u]`**: ejecuta el **vetting estandar completo** (Gaia DR4 vecinas `<10"` + chequeo de companeras co-moviles vs blends, Gaia DR3 por ID o fallback espacial `<3"` + `Teff/logg/R`, 21 tablas NSS/Variabilidad DR3/DR4, LAMOST DR7 + Tycho-2, SIMBAD TAP/bibcodes, VizieR SB9/WDS/VSX, ExoFOP-TESS, fotometria TESS multi-frecuencia 0.08-24 c/d y arXiv). Si resulta `NO_PRIOR_HIT`, **lo promueve automaticamente a `[3] FINDINGS`** (`findings/aaaammdd_<objeto>.md` en estado `SIN_VERIFICAR` + artefactos en `output/aaaammdd_<objeto>/`); si es conocido o blend, lo marca como falso positivo para que el modelo ML aprenda de el.
  - Tambien admite etiquetado manual directo (`p/v/a` confirmar, `n/b/c/x` FP, `o` notas, `f` filtros/Active Learning).
- **Pestana `[3] FINDINGS` (Hallazgos Auditados + Categorias + Simulacion 3D):**
  - Unifica los reportes validados en `findings/` (`aaaammdd_*.md`) con su visor Markdown completo, sus artefactos en `output/aaaammdd_<identificador>/`, control de estado y simulador 3D.
  - **Categorizacion y Sincronizacion con ML:** cada finding se clasifica en **`SIN_VERIFICAR`** (`S/V`, estado por defecto), **`EN_REVISION`** (`REV`, cuando se envia a un observatorio), **`CONFIRMADO`** (`CONF`) o **`DESESTIMADO`** (`DESC`), con filtro desplegable y 4 botones dedicados que actualizan SQLite, el encabezado `.md`, `candidates.user_status` y el reentrenamiento automatico de ML.
  - **Simulador 3D Integrado (`utils/sim3d.py`):** vista ASCII 3D compacta en vivo (`ASCII 3D [m]`) y ventana 3D nativa interactiva (`3D Win [M]`, rotar/zoom con mouse, `Espacio` pausar, `Esc`/`q` cerrar), con selector de hipotesis (`Auto`, `Triple`, `Binary`, `Planet`) y comparacion a escala frente a estrellas/planetas de referencia.
  - Incluye botones `Refresh`, `HD Graph [g]`, `Re-Audit` y `Cutout`.
- **Pestana `[4] ML & LEARNING`:**
  - Muestra estado Cold-Start, pool PU Learning, historial `model_runs` y Top 8 de features mas importantes. Los modelos usan **ensambles regularizados anti-sobreajuste** (`RandomForest + ExtraTrees + LogisticRegression L2` con `RepeatedStratifiedKFold` para TESS/GAIA, y Bagging de 10 `LightGBM` con regularizacion L1/L2 y submuestreo para Plan C PU). Presionar **`r`** para reentrenar.
- **Pestana `[5] MANUAL SCAN`:**
  - Permite configurar modo (`Plan A: TESS`, `Plan B: Gaia`, `Plan B+: Gaia Deep Cone` o `Plan C: Multi-View`), coordenadas, limites, magnitudes, umbrales y categorias, lanzando el escaneo en segundo plano hacia `[2] AUDIT`.
- **Pestana `[6] EXPORT REPORTS`:**
  - Lista los candidatos/findings `CONFIRMED_*` y exporta a `data/report_confirmed.csv` y `data/report_submission.md` (`[e]`).

*(Opcionalmente sigue disponible el dashboard web `streamlit run app.py`, tambien con soporte de Busqueda Manual.)*

---

## 7. Canales Oficiales para Reportar Hallazgos Validados

- **Candidatos a Exoplanetas o Transitos Unicos (TESS / Plan C):** subir como **CTOI** (*Community TESS Object of Interest*) en [ExoFOP-TESS](https://exofop.ipac.caltech.edu/tess/) o contrastar en **Planet Hunters TESS / Exoplanet Watch (NASA)**.
- **Estrellas Variables o Binarias Eclipsantes nuevas:** reportar en [VSX (AAVSO)](https://www.aavso.org/vsx/).
- **Anomalias astrometricas / companeras ocultas (Gaia DR4):** redactar nota breve para **RNAAS** (*Research Notes of the American Astronomical Society*).
