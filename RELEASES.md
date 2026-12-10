# Pocho -- Registro de Versiones (RELEASES)

Historial tecnico de cambios en pipelines, protocolos de verificacion, modelos ML e interfaz TUI.

---

## v2.6 (2026-12-09) -- Vetting Exoplanetario de Estado del Arte (TLS + TPF Diff-Img + Bayes FPP + LightGBM/TreeSHAP + DOIs MAST/IPAC)

### Deteccion y Vetting Avanzado Plan A+ (`pipelines/exoplanet_scanner.py` + `utils/exoplanet_advanced_vet.py` + `utils/exoplanet_vet.py`)
- **Detrending Biweight multi-ventana (`0.5 d`, `1.0 d`, `2.0 d`):** implementado en NumPy puro (estilo Wotan) para preservar profundidad en transitos largos y suprimir modulacion estelar.
- **Refinamiento TLS (`transitleastsquares` 2.3.0):** ajusta curva fisica con oscurecimiento al limbo cuadratico ($R_*, M_*, T_{\rm eff}$) sobre candidatos en `[2] AUDIT`.
- **Capa A completa:** busqueda de eclipse secundario en cualquier fase excentrica (`0.15..0.85`), morfologia trapezoidal (`T23/T14` e impacto `b`), radio planetario corregido por dilucion fotometrica de vecinos Gaia DR4, consistencia de profundidad sector-por-sector, deduplicacion de sectores TESS y busqueda iterativa multi-planeta.
- **Capa B a nivel de pixel (TPF en RAM, cero `.fits` permanentes):** *Difference Imaging* (`TPF_OOT - TPF_in`, offset en arcsec y SNR) + *Aperture Dependence Test* (apertura chica `3x3` vs grande `5x5` px para atrapar NEBs) + test de corrimiento de centroide `MOM_CENTR1/2`.
- **Capa C Validacion Bayesiana (`compute_bayesian_fpp_nfpp`):** calculo estilo TRICERATOPS (Giacalone+2021) de `FPP`, `NFPP` y probabilidades posteriores por escenario (`TP`, `EB`, `EBx2P`, `PEB`, `BEB`, `NEB`).

### ML Explicable, Auditoria Masiva y Provenance de DOIs (`ml/learner.py` + `tui.py` + `utils/dataset_provenance.py`)
- **ML `EXOPLANET` de estado del arte:** `LGBMClassifier` + `StratifiedGroupKFold` por estrella (`TIC ID`, cero fuga), **PR-AUC + IC 95% + Recall@Top-K**, calibracion de probabilidades **Platt/Isotonic** y explicabilidad **TreeSHAP nativa (`pred_contrib=True`)** por candidato.
- **Boton `Auditar Cola Completa (U)` en `[2] AUDIT`:** audita secuencialmente todos los pendientes de la cola hasta vaciarla.
- **Provenance automatico de Datasets y DOIs (`utils/dataset_provenance.py`):** guarda `dataset_provenance.json` y seccion `Datasets & DOIs (MAST / IPAC / Archival)` + macros `\dataset[DOI]{...}` en todos los findings y `metrics_macros.tex`.

---

## v2.5 (2026-12-09) -- Plan A+ Exoplanet Hunter + Taxonomia Unificada + 3D HTML5 + Catalogo DOCX

### Plan A+: Escáner y Auditoria Dedicada de Exoplanetas (`pipelines/exoplanet_scanner.py` + `utils/exoplanet_vet.py`)
- **Streaming rapido SPOC 2-min (AWS S3 en RAM) + Pre-filtro Gaia DR4 (`run_exoplanet_deep_scan`):** descarga indices oficiales STScI SPOC 2-min y lee curvas en memoria paralela (4 hilos, cero `.fits` permanentes), pre-filtrando enanas/subgigantes limpias en batch ADQL (`R* <= 2.0 R_sun`, `RUWE < 1.40`, `IPD <= 5%`).
- **Deteccion BLS de alta resolucion + Monotransito anti-artefactos:** evalua forma U vs V (`u_vs_v_ratio`), consistencia par/impar (`odd_even_sigma`), eclipse secundario en fase `0.5`, modulacion elipsoidal, guardia anti-rampas/gaps de downlink TESS, radio planetario `R_p` (`R_earth` / `R_Jup`), semieje `a`, `T_eq`, insolacion y Zona Habitable.
- **Auditoria personalizada de 10 capas en `[2] AUDIT` (`run_exoplanet_deep_vetting`):** re-ajuste multi-sector TESS (con verificacion de persistencia de SNR y guardia de bordes/gaps), chequeo BEB de vecinos Gaia DR4 en apertura TESS de `42"` (2 pixeles), chequeo astrometrico/RVS/NSS en Gaia DR4, NASA Exoplanet Archive, ExoFOP-TESS (TOI/CTOI), catalogo TESS EB (Prsa+2022), SIMBAD, VizieR y arXiv, con grafico cientifico de 4 paneles `exoplanet_transit_audit.png`.
- **ML y Validacion dedicados (`ml/learner.py` + `utils/validation.py`):** modelo supervisado `EXOPLANET` (`exoplanet_vetter.joblib`) y modo `run_scan.py --mode validate-exoplanets`.

### Taxonomia Unificada, Visor 3D HTML5 y Catalogo DOCX (`utils/taxonomy.py` + `utils/sim3d_html.py` + `utils/docx_catalog.py`)
- **Taxonomia de 3 niveles para todos los findings (`Categoria`, `Subcategoria`, `Particularidades`):** integrada en `db.py`, encabezados de dossiers, filtros y tabla de `[3] FINDINGS` y catalogo DOCX.
- **Visor 3D HTML5 Canvas (60 FPS, `sim3d_interactive.html`):** reemplaza la ventana Matplotlib por la plantilla interactiva Stellar Lab adaptada a los 5 perfiles fisicos con imagen optica real embebida al lado (conservando las animaciones ASCII en `[3] FINDINGS`).
- **Catalogo maestro `findings/pocho_findings_catalog.docx`:** exactamente 1 carilla A4 por finding con fecha/hora, estado, constelacion/cumulo, categoria/subtipo, metricas, foto optica y grafico principal; actualizado automaticamente en cada nuevo finding o cambio de estado.
- **Envio manual a Skydex:** desactivado todo envio automatico de PRs; los paquetes locales se validan offline en `skydex_package/`.

---

## v2.4 (2026-12-09) -- Rigor Estadistico, Provenance SHA-256, Percentiles de Campo, Validacion y Macros LaTeX

### Confiabilidad Remota y Auditoria (`utils/provenance.py` + `utils/deep_vet.py`)
- **Separacion estricta `NO_DATA` vs `QUERY_FAILED` con backoff exponencial:** todas las consultas remotas (Gaia TAP, 21 tablas NSS, `ap_rvs_epoch`, DataLink `EPOCH_PARAMETERS_RVS_SINGLE`, SIMBAD, VizieR, HGCA/Kervella, ExoFOP-TESS y arXiv) reintentan con backoff y distinguen explicitamente `OK`, `NO_DATA` y `QUERY_FAILED`. Un fallo de red **nunca** cuenta como evidencia negativa y fuerza `AUDIT_INCOMPLETE`.
- **Veredicto renombrado a `NO_PRIOR_HIT`:** reemplazado `CLEAN_CANDIDATE` por `NO_PRIOR_HIT` en todo el codigo, salida y documentacion para reflejar exactamente lo que prueba la auditoria de catalogos.
- **Percentiles de variabilidad en muestra de control del mismo campo (`compute_field_variability_percentiles`):** calcula y guarda en `deep_vet_audit.json` los percentiles empiricos de `ruwe`, `rv_renormalised_gof` y `rv_uwe` frente a estrellas del mismo campo con `G_RVS`, `Teff` y `log g` similares (con fallback documentado a `BP-RP`).
- **Piso sistematico `0.05 mas/yr` documentado + comparacion `Tycho-2 -> DR4` (`build_astrometric_comparison`):** justificacion explicita (Lindegren+ 2021; Brandt 2021 HGCA) y reporte conjunto de valor nominal, conservador y corrimiento de ~26.5 anos respecto a Tycho-2.
- **Endurecimiento de `analyze_rv_epochs`:** exige `>= 3` epocas validas (`dof >= 2`) para calcular `reduced_chi2`, aplica un piso sistematico inter-survey de `1.5 km/s` en cuadratura cuando se combinan surveys distintos y marca el Lomb-Scargle RV explicitamente como `EXPLORATORY_ONLY`.

### Escaneos, Validacion, ML y Reproducibilidad (`db.py` + `ml/learner.py` + `utils/validation.py` + `utils/latex_macros.py` + `tests/test_regression.py`)
- **Trials factor y FP esperados por azar (`scan_runs` en `data/pocho.db`):** cada corrida de escaneo (Plan A, B, B+, C) registra `n_stars_examined`, umbrales, estimacion de falsos positivos esperados por azar (`compute_expected_random_fp`), ADQL, semilla, versiones y hash SHA-256 de respuestas crudas.
- **Modo de validacion (`run_scan.py --mode validate [--validate-live]`):** pasa binarias conocidas (Gaia NSS / SB9) y estrellas simples por el filtro fisico y reporta Recall (recuperacion) y FPR en `output/validation_report.json`.
- **ML anti-circularidad + Nested CV + Bootstrap 95% CI (`ml/learner.py`):** nueva auditoria `circularity_audit`, seleccion de umbral sin sesgo via **Nested Stratified K-Fold CV** e intervalos de confianza 95% por **Bootstrap (`B=1000`)**.
- **Exportador automatico de macros LaTeX (`utils/latex_macros.py`):** genera `metrics_macros.tex` (`\newcommand{\Pocho...}{...}`) desde cada `deep_vet_audit.json`.
- **Suite de tests de regresion (`tests/test_regression.py`):** valida offline todos los contratos anteriores incluyendo casos reales de `TYC 1477-344-1` y `CD-34 111`.
- **Exportador e integracion Skydex (`utils/skydex_exporter.py` + `utils/deep_vet.py` + boton `Skydex Pkg/PR` en `[3] FINDINGS`):** genera y valida automaticamente el paquete listo para PR contra `macrogrants/skydex` (`findings/<id>.md` con YAML completo, `cutout.webp` 512x512 <= 150 KB, `figure.webp` <= 150 KB y `audit_summary.json` <= 500 KB sanitizado sin rutas locales), con soporte de envio automatico via `gh` CLI cuando el usuario habilita `POCHO_SKYDEX_AUTO_PR=1` o presiona `Skydex Pkg/PR`.
- **Visor emergente HD PyQt6 (`utils/hd_viewer.py`) y limpieza total de `[2] AUDIT` / `[3] FINDINGS`:** eliminadas imagenes pixeleadas en consola y simulaciones viejas (`utils/sim3d.py`); `[2] AUDIT` incluye boton completo, progreso en vivo `[AUDIT 1/6..6/6]` y corte temprano x3 mas rapido.

---

## v2.3 (2026-12-09) -- Pestana [5] SCAN Autonoma con Botones Preset y Consola en Vivo

### Experiencia de Usuario y Flujo Integrado (`tui.py` + `config.py` + `pipelines/gaia_scanner.py`)
- **Pestana `[5] MANUAL SCAN` transformada en `[5] SCAN`:**
  - **4 botones de escaneo en un clic** con parametros optimos predeterminados (`Plan B+: Deep-Gaia Cone`, `Plan C: TESS Multi-View + PU`, `Plan A: TESS Classic`, `Plan B: Gaia DR4 Strip`).
  - **Rotacion automatica de cielo limpio (`SKY_PRESET_REGIONS`):** 14 regiones curadas de alta latitud galactica (`|b| > 35 deg`, norte y sur) con seleccion inicial aleatoria, rotacion automatica tras cada corrida y boton manual `Rotar Region Auto`.
  - **Consola en tiempo real (`RichLog` `#scan_console_log`) + barra ASCII:** muestra cuantas estrellas se analizan, que candidatos van apareciendo y al finalizar imprime un **resumen legible automatizado** con instrucciones para el siguiente paso.
  - **Separacion limpia `SCAN` -> `AUDIT` -> `FINDINGS`:** los escaneos lanzados desde `[5] SCAN` corren en modo rapido (`run_standard_vet=False`) y depositan todos los candidatos encontrados en **`[2] AUDIT`**. Alli el usuario elige el objetivo y presiona **`Audit -> Findings [u]`** para ejecutar las **10 capas completas**: si pasa `NO_PRIOR_HIT`, se promueve automaticamente a **`[3] FINDINGS`** en estado **`SIN_VERIFICAR`**; si es conocido o blend, se descarta como falso positivo para entrenar los modelos ML.
  - Se conservan debajo los parametros avanzados (`LAUNCH CUSTOM SCAN`) para busquedas por coordenadas especificas.
  - **Traslado automatico y compuerta estricta `AUDIT` -> `FINDINGS` (`db.py` + `utils/deep_vet.py` + `tui.py`):**
    - Ningun objeto ya presente en `findings/` (`hallazgos`) vuelve a aparecer en `[2] AUDIT` (`exclude_in_findings=True`).
    - Un candidato solo se traslada a `[3] FINDINGS` (en estado `SIN_VERIFICAR`) si aprueba el 100% de las 10 capas bloqueantes sin excepciones (incluyendo ahora bloqueo explicito por `ExoFOP TOI/CTOI`, menciones en `arXiv` y guardia `AUDIT_INCOMPLETE` si Gaia/SIMBAD/VizieR no responden por red).
- **Bugfix (`utils/deep_vet.py`):** corregido `IndexError` en `write_hallazgo_dossier` cuando `tess_photometry.top5_peaks` esta vacio (`NO_TESS_DATA`), y agregado `mast_conf.timeout = 20` para evitar bloqueos ante caidas de MAST.
- **Simulador 3D honesto + marcador de candidata (`utils/sim3d.py` + `utils/deep_vet.py`):** corregido el bug que forzaba arquitectura `triple` (3 estrellas) a cualquier `astrometric_anomaly`; ahora el default fisico es `binary` (2 estrellas) y solo usa `triple` si el dossier plantea hipotesis triple. Ademas, en sistemas con >1 cuerpo marca explicitamente cual es la estrella candidata (halo dorado + recuadro `CANDIDATE (...)` + leyenda en 3D HD, y `[A*CAND]`/`[Aa*CAND]` en el 3D ASCII de la TUI).
- **Estandar metodologico y auditoria espectroscopica/astrometrica reforzada (`utils/deep_vet.py`, feedback CONICET/IALP):**
  - **Astrometria intra-DR4 completa + DR3->DR4 conservador:** `query_gaia_deep_isolation_and_nss` descarga `astrometric_n_good_obs_al`, `astrometric_matched_transits`, `astrometric_params` y `astrometric_sigma5d_max`, y separa `dr3_to_dr4_dpm_nominal_ratio` de `dr3_to_dr4_dpm_sigma_conservative` (agregando piso sistematico inter-entrega de `0.05 mas/yr` por eje y advertencia de ventanas solapadas 34m en 66m).
  - **Perfil completo `gaiadr4.all_source_rvs` + `gaiadr4.ap_rvs` + chequeo `ap_rvs_epoch`:** recupera `rv_min/max/amplitude_robust`, `rv_mean_of_errors_robust`, `rv_uwe_robust`, `rv_skewness`, `rv_abbe_value`, `vbroad`, `fraction_double_lined` y parametros calibrados GSP-Spec (`Teff`, `log g`, `[M/H]`, `[alpha/Fe]`).
  - **Cosecha RV multi-survey con control de calidad (`query_lamost_and_aliases` + `analyze_rv_epochs`):** consulta `LAMOST DR7 LRS` (`V/156/dr7slrs`), `LAMOST DR7 MRS` (`V/156/dr7mrs`, solo `coadd=1`), `APOGEE DR17` (`III/284`), `GALAH DR3` (`J/MNRAS/506/150`) y `RAVE DR6` (`III/283`), conservando `MJD`, `e_RV` y `S/N`, descartando espectros con `S/N < 10`, calculando significancia real `delta_rv_sigma` y `chi2_red`, y corriendo Lomb-Scargle RV automatico si hay `>= 6` epocas limpias.

---

## v2.2 (2026-12-09) -- Anti-Leakage ML, Features Gaia DR4, Hemisferio Sur y Pestana RELEASES

### Modelos ML (sin sobreajuste ni leakage)
- **Plan B / Gaia DR4 (`ml/learner.py` + `config.py` + `pipelines/gaia_scanner.py`):**
  - Incorporadas las 3 features fisicas mas discriminantes de Gaia DR4: `ipd_frac_high_gof`, `ipd_gof_harmonic_amplitude` y `rv_renormalised_gof` (backfill real sobre los 42 candidatos Gaia existentes).
  - Ensamble regularizado anti-sobreajuste (`RandomForest` + `ExtraTrees` con `max_depth=5`, `min_samples_leaf=2`, `max_features='sqrt'` + `LogisticRegression L2`) evaluado con `RepeatedStratifiedKFold` (5 repeticiones).
  - Umbral de decision OOF optimizado por F1 bajo desbalance + proteccion dinamica del peso ML (`_effective_ml_weight`) segun madurez (`n_positives`) y AUC honesto.
  - **Resultado real:** `GAIA CV ROC-AUC` subio de **`0.526` -> `0.846`** (`Precision 0.000 -> 0.429`, `Recall 0.000 -> 0.600`) con los mismos 40 datos reales.
- **Plan C / TESS Multi-Vista PU (`ml/pu_learner.py` + `config.py`):**
  - **Corregido data leakage critico:** eliminadas del clasificador PU las 6 features dependientes del lote (`ae_mse`, `if_anomaly_score`, `score_*`, `rrf_score`) que estaban en `0.0` en `pu_seeds` y `> 0` en escaneos. El modelo PU ahora entrena estrictamente sobre `PU_INTRINSIC_FEATURE_COLUMNS` (features fisicas y morfologicas por estrella).
  - Regularizacion L1/L2 (`reg_alpha=0.5`, `reg_lambda=2.0`, `num_leaves=7`, `colsample_bytree=0.75`, `subsample=0.8`) + `RepeatedStratifiedKFold` (3 repeticiones).

### Pipeline y Verificacion
- **Capa 10 de Vetting Estandar (`query_hgca_and_kervella_pma` en `utils/deep_vet.py`):** cruce automatico contra **Kervella+ (2019, `J/A+A/623/A72`)**, **Kervella+ (2022, `J/A+A/657/A7`)** y **Brandt (2021, HGCA `J/ApJS/254/42`)**; descarta automaticamente estrellas Hipparcos que ya tienen aceleracion/binariedad significativa publicada (`Bin==1` o `chi2 >= 11.8`). Ademas se sumo corte temprano en las 21 tablas Gaia NSS para acelerar x4 los descartes.
- **Exportador automatico VSX (AAVSO) (`utils/vsx_exporter.py` + boton `Export VSX (AAVSO)` en `[3] FINDINGS`):** genera `vsx_submission_ready.md` con todos los campos exactos de `submit.direct` (magnitudes calibradas, epoca BJD de maximo/minimo segun tipo de variabilidad, nombres en orden de prioridad VSX y `Remarks` tecnicos) mas 3 graficos PNG `< 1 MB` con eje Y invertido en magnitud (`vsx_fig1_phase_p1.png`, `vsx_fig2_phase_p2.png`, `vsx_fig3_periodogram.png`).
- **Recortes opticos en Hemisferio Sur (`utils/deep_vet.py`):** PanSTARRS-1 solo cubre `Dec > -30 deg`; ahora `download_optical_cutout` usa automaticamente `DSS2 Color` / `DSS2 Red` para `Dec <= -29.5 deg` y valida `std(img) > 3.0` para rechazar cualquier recorte vacio/negro.
- **Plan B clasico (`scan_gaia_strip`):** ahora evita el plano galactico (`ABS(b) > 20 deg`) y descarga `ipd_*` y `rv_renormalised_gof`.

### Interfaz (`tui.py`)
- Nueva pestana **`[7] RELEASES`** leyendo `RELEASES.md` directamente desde la TUI.
- Banner ASCII de **`[1] HOME`** corregido a ancho fijo (`65` cols, alineado a la izquierda en bloque centrado) para verse nitido desde `80x26` en adelante.

---

## v2.1 (2026-12-09) -- Home Dashboard, Flujo Unificado AUDIT -> FINDINGS y Vetting de 9 Capas

### Pipeline y Vetting Estandar (9 Capas)
- Integrado el protocolo completo validado con `TYC 1477-344-1` y `CD-34 111` en `utils/deep_vet.py`:
  1. Vecinas Gaia DR4 `< 10"` + deteccion de **companeras co-moviles** (`pm_sigma < 3`) vs blends fortuitos.
  2. Fallback espacial Gaia DR3 `< 3"` (soporta cambios de `source_id` DR3->DR4) + `dPM` + `Teff/logg/R`.
  3. Cruce contra **21 tablas NSS / Variabilidad / BH / Exoplanetas** de Gaia DR3 y DR4.
  4. LAMOST DR7 (`V/156/dr7slrs`), LAMOST SB1/SB2 y Tycho-2.
  5. SIMBAD TAP indexado + bibcodes + VizieR (`SB9`, `WDS`, `VSX`).
  6. Resolucion automatica de `TIC ID` + **ExoFOP-TESS**.
  7. **Auditoria fotometrica TESS efimera** (pre-whitening Lomb-Scargle de 5 frecuencias `0.08 - 24 c/d`, `skewness`, par/impar, deteccion de pulsadoras hibridas `DSCT+GDOR` vs eclipsantes).
  8. Busqueda automatica de preprints en **arXiv**.
  9. Generacion automatica de `sim3d_preview.png`, `optical_cutout.png`, `deep_vet_audit.json` y dossier en `findings/`.
- Nuevo modo CLI y TUI **`--mode deep-gaia`** (cono espacial HEALPix + filtro fisico IPD/RUWE/RV + vetting de 9 capas).

### Interfaz y Flujo de Trabajo
- Carpeta `hallazgos/` renombrada a **`findings/`** con 4 estados sincronizados con SQLite, Markdown y ML: **`SIN_VERIFICAR`** (default), **`EN_REVISION`**, **`CONFIRMADO`** y **`DESESTIMADO`**.
- Nuevo flujo unificado: **`[1] HOME`** -> **`[2] AUDIT`** (cola de escaneos con boton `Audit -> Findings [u]`) -> **`[3] FINDINGS`** -> **`[4] ML & LEARNING`** -> **`[5] MANUAL SCAN`** -> **`[6] EXPORT REPORTS`**.
- Simulador 3D interactivo (`PyQt6` / `QtAgg`, cierre instantaneo con `Esc`/`q`/`X`, pausa con `Espacio`) y vista ASCII 3D compacta sin desbordes.
- Ejecutable global **`pocho`** (`/home/miltix/.local/bin/pocho`) y lanzador `Pocho.desktop`.

---

## v2.0 (2026-12-08) -- Plan C Multi-Vista, PU Learning y TUI Cero-Emojis (SPECS2)

- Incorporado **Plan C (`TESS_MULTIVIEW`)**: Matrix Profile (`stumpy` con gaps `NaN`), Autoencoder (`MLPRegressor`), `IsolationForest` y fusion `RRF`.
- Incorporado **PU Learning** (`Bagging` de 10 `LightGBM` + `--bootstrap-pu` con semillas reales TOI y VSX).
- Interfaz principal migrada a **Textual TUI** 100% ASCII / cero emojis + ventanas HD Matplotlib (`g`) y almacenamiento subcategorizado `output/aaaammdd_<objeto>/`.

---

## v1.0 (2026-12-08) -- Nucleo Inicial Pocho (SPECS)

- Arquitectura local `< 100 MB` sin `.fits` permanentes (`tempfile.TemporaryDirectory()`).
- **Plan A (`TESS`):** Lomb-Scargle + BLS con `dy=mad_std` y vetting de transitos.
- **Plan B (`GAIA`):** Consulta TAP Gaia DR4/DR3 + Diagrama H-R + `IsolationForest`.
- Base SQLite (`data/pocho.db`), Human-in-the-Loop ML (`RandomForest`) y Busqueda Manual configurable.
