# Tarea: Generador Automático de Envío para VSX (AAVSO) (`utils/vsx_exporter.py`)

Implementar un módulo reutilizable (`utils/vsx_exporter.py`) integrado en el flujo de vetting/findings de **Pocho v2.0** (y accesible desde la TUI en la pestaña de Findings/Hallasgos mediante una acción `Export VSX`) que genere automáticamente:
1. Un archivo `vsx_submission_ready.md` dentro de la carpeta `output/<target_dir>/` con **todos los campos exactos del formulario web de VSX (`submit.direct`)** listos para copiar y pegar.
2. Hasta **3 gráficos PNG (< 1 MB cada uno)** formateados estrictamente según las reglas de moderación de VSX.

---

## 1. Reglas Físicas y de Formato Obligatorias para VSX

1. **Magnitudes calibradas (NO flujo normalizado):**
   * VSX rechaza curvas en flujo relativo (`1.000`). Convertir la curva de luz limpia a magnitud calibrada usando la magnitud de catálogo en la banda correspondiente (`Tmag` para TESS, `G` para Gaia, `V`/`g` para ASAS-SN/ZTF):
     $$m(t) = m_{\text{cat}} - 2.5 \log_{10}\left(\frac{F(t)}{\text{median}(F)}\right)$$
   * Calcular **Maximum magnitude** (estrella en su punto **más brillante** = valor numérico **más chico**, usando percentil 1–2 o ajuste armónico para evitar outliers) y **Minimum magnitude** (punto **más débil** = valor numérico **más grande**, percentil 98–99 o mínimo del ajuste).
   * Calcular también la amplitud pico-a-pico $\Delta m = m_{\min} - m_{\max}$ por si se elige marcar `Minimum is amplitude`.
2. **Época en HJD / BJD según tipo de variabilidad:**
   * Convertir tiempos de TESS (`BTJD`) a `BJD` sumando `2457000.0` (aclarando en `Remarks` que la época está expresada en BJD).
   * **Regla crítica de signo:**
     * Si es **eclipsante** (`EA`, `EB`, `EW`, `E*`): `Epoch` debe ser el instante del **MÍNIMO de brillo** (mayor magnitud).
     * Si es **pulsante o rotante** (`DSCT`, `GDOR`, `DSCT+GDOR`, `RRAB`, `RRC`, `CEP`, `ROT`, `BY`, `RS`): `Epoch` debe ser el instante del **MÁXIMO de brillo** (menor magnitud) derivado del ajuste sinusoidal/armónico del período principal $P_1$.
3. **Eje Y invertido en todos los gráficos de curvas de luz:**
   * En los *phase plots*, el eje X es `Phase` (`0.0` a `1.0`, o `-0.2` a `1.2` mostrando repetición de ciclo) y el eje Y **debe estar en Magnitud con `ax.invert_yaxis()`** (más brillante arriba, más débil abajo).

---

## 2. Estructura Exacta de Salida (`vsx_submission_ready.md`)

El archivo generado debe listar campo por campo en el mismo orden del formulario web de VSX, con los valores ya formateados para copiar y pegar:

* **`Novice discovery`:** `[ ]` (Dejar destildado para hallazgos por data-mining).
* **`Position (J2000.0)`:** Formato sexagesimal Gaia ICRS con precisión sub-arcsec (`HH MM SS.ss +DD MM SS.s`, ej. `00 22 32.09 -33 37 30.4`).
* **`Primary name`:** Identificador principal de catálogo en orden de prioridad (`CD`/`BD`/`HD`/`TYC` > `TIC` > `2MASS J...` > `Gaia DR4 ...`).
* **`Other names` (una designación por línea, respetando prefijos exactos):**
  * Ej: `TIC <id>`
  * `2MASS J<hhmmss.ss+ddmmss.s>` (asegurar siempre la `J` después de `2MASS `)
  * `Gaia DR4 <source_id>`
* **`Standard variable type`:** Código estándar si es de tipo único (ej. `EA`, `EB`, `EW`, `DSCT`, `GDOR`), o `--` si es híbrida/compuesta.
* **`Custom variable type`:** Código compuesto si `Standard` es `--` (ej. `DSCT+GDOR`, `EA+DSCT`), vacío en caso contrario. **`Uncertain`:** `[ ]` (tildar solo si `FAP > 1e-10` o ambigüedad de período).
* **`Spectral type`:** Dejar **vacío** salvo que exista clasificación espectral MK oficial confirmada en SIMBAD/literatura.
* **`Maximum magnitude`:** Valor numérico más brillante (ej. `12.373`) | **`Max. mag. passband`:** `TESS` (o `V` / `g` / `G` según fuente).
* **`Minimum magnitude`:** Valor numérico más débil (ej. `12.381`) | **`Min. mag. passband`:** `TESS` | **`Minimum is amplitude`:** `[ ]` (incluir además en el Markdown el valor de amplitud por separado como alternativa).
* **`Period` (days):** Período dominante $P_1$ con 5–6 decimales significativos (ej. `0.05341`).
* **`Epoch` (HJD):** Época de máximo (pulsantes) o mínimo (eclipsantes) en BJD/HJD con 4–5 decimales (ej. `2460198.4512`).
* **`Rise/eclipse duration` (%):** Vacío para pulsantes sinusoidales; porcentaje de duración de eclipse `(D / P) * 100` si es eclipsante `EA`/`EB`.
* **`Outburst (nova) year`:** Vacío.
* **`Supporting file 1` (PNG < 1 MB):**
  * Ruta: `output/<target_dir>/vsx_fig1_phase_p1.png`
  * **`File title`:** (en inglés, claro y conciso, ej. `TESS Sector 69 Phase Plot (P1 = 0.05341 d)`)
  * **`File description`:** (en inglés, indicando misión, cadencia, período, época y que se muestra la magnitud calibrada).
* **`Supporting file 2` (PNG < 1 MB):**
  * Ruta: `output/<target_dir>/vsx_fig2_periodogram_or_p2.png` (Periodograma multi-sector/multi-survey o *phase plot* pre-blanqueado del segundo período $P_2$).
  * **`File title`:** (en inglés)
  * **`File description`:** (en inglés)
* **`Supporting file 3 (opcional tras guardar Draft)` (PNG < 1 MB):**
  * Ruta: `output/<target_dir>/vsx_fig3_finding_chart.png` (Recorte óptico `2' x 2'` de Pan-STARRS1 / DSS2 con flechas `N` arriba y `E` izquierda, escala en arcsec y cruz en el blanco, útil si hay compañeras cercanas).
* **`Discoverer`:** `Milton Silvero`
* **`Reference name` / `Reference bibcode` / `Reference link`:** Vacíos (descubrimiento original no publicado).
* **`Remarks` (en inglés, técnico y conciso):**
  * Debe incluir: (1) sectores/surveys y rango de años que confirman la señal, (2) frecuencias/períodos secundarios y sus amplitudes en `mmag`, (3) nota explícita sobre la apertura fotométrica de TESS (`~120"`) y cualquier compañera detectada en Gaia DR4 (separación en arcsec, $\Delta G$ y fracción de flujo contaminante), y (4) aclaración de que `Epoch` está en BJD.
* **`Revision comment`:** `Initial submission.`
* **`Draft only`:** `[x] True` (recordatorio explícito de guardar primero como Draft).

---

## 3. Ejecución Inmediata sobre el Candidato Actual

1. Implementar `utils/vsx_exporter.py` con las reglas anteriores y conectarlo al menú/botones de Findings en `tui.py`.
2. Ejecutar inmediatamente el exportador sobre **`GAIA 2315305857256039296` (`CD-34 111` / `TIC 308208337`)** usando los datos ya guardados en `output/20261209_GAIA_2315305857256039296/`, generando:
   * `vsx_submission_ready.md` (con el cálculo exacto de `Maximum magnitude`, `Minimum magnitude` y `Epoch` de máximo en BJD para `f1 = 18.720 c/d`).
   * `vsx_fig1_phase_p1.png` (curva plegada en $P_1 = 0.05341\text{ d}$ con eje Y en magnitud TESS invertida + binning promedio en rojo).
   * `vsx_fig2_phase_p2.png` (curva pre-blanqueada plegada en $P_2 = 0.5237\text{ d}$ con eje Y en magnitud TESS invertida).
   * `vsx_fig3_periodogram.png` (periodogramas Lomb-Scargle comparados de S02, S29 y S69).
3. Imprimir en consola los valores exactos de `Maximum magnitude`, `Minimum magnitude` y `Epoch` para completar de inmediato el formulario web abierto.