# Tarea: Auditoría de Datasets/DOIs de `TYC 1477-344-1` y Registro Estándar de Provenance en Pocho v2.0

## 1. Reporte inmediato para el formulario de RNAAS (`TYC 1477-344-1`)

Inspeccioná el código, logs y scripts usados para analizar **`TYC 1477-344-1` (`Gaia DR4 1234430539252391168` / `TIC 3993922`)** y devolveme en pantalla una tabla exacta con **todos los datasets consultados**, separando explícitamente los alojados en **MAST** y en **IPAC**:

* **Nombre exacto del dataset / producto** (ej. TESS HLSP QLP Sector 50, Pan-STARRS1 DR1/DR2 cutout, GALEX, 2MASS, AllWISE, ExoFOP-TESS, NASA Exoplanet Archive, Gaia DR4/DR3, LAMOST DR7, SIMBAD, VizieR).
* **Archivo host** (`MAST`, `IPAC`, `ESA/Gaia`, `CDS/VizieR`, `LAMOST`).
* **Endpoint / tabla / servicio exacto** que llamó el código (URL TAP, librería como `lightkurve`/`astroquery`, nombre de tabla o producto descargado).
* **DOI oficial del dataset** (en particular los `10.17909/...` de MAST y los DOIs de IPAC/IRSA; si el código no lo tiene guardado, verificá el DOI oficial exacto de cada colección sin inventar ninguno) y la línea lista en formato AAS LaTeX (`\dataset[DOI]{https://doi.org/DOI}`).

---

## 2. Hacer estándar el guardado automático de datasets y DOIs en Pocho v2.0

Modificar la pipeline de **Pocho v2.0** para que, a partir de ahora, **todo finding nuevo y toda re-ejecución** guarde automáticamente la procedencia completa de datos:

1. **Módulo central de provenance (`utils/dataset_provenance.py`):**
   * Mantener un catálogo interno mapeando cada fuente que usa el pipeline (TESS SPOC, TESS QLP, Pan-STARRS1, GALEX, 2MASS, AllWISE, ExoFOP-TESS, NASA Exoplanet Archive, Gaia DR3/DR4, LAMOST, SIMBAD, VizieR) con su **archivo host** (`MAST` / `IPAC` / `ESA` / `CDS`), **nombre de colección**, **DOI oficial verificado** y plantilla `\dataset[DOI]{...}`.
   * Registrar dinámicamente qué fuentes devolvieron datos reales (o auditoría de cero resultados) durante el análisis de cada candidato.
2. **Persistencia automática por hallazgo:**
   * Guardar `dataset_provenance.json` dentro de cada carpeta `output/<finding_id>/` (y enlazarlo en la base SQLite si corresponde).
   * Incluir automáticamente una sección **"Datasets & DOIs (MAST / IPAC / Archival)"** al final de cada dossier `.md` en `hallasgos/` y en cualquier borrador `.tex` para RNAAS, separando los DOIs de MAST y de IPAC listos para copiar en `aas.msubmit.net`.
3. **Ejecución inicial:**
   * Correr el registro sobre los hallazgos existentes (empezando por `TYC 1477-344-1` y `CD-34 111`) para generar sus `dataset_provenance.json` y actualizar sus dossiers.
