# Plan de Accion para Agente: Validacion Final y Publicacion de `TYC 1477-344-1`

**Objetivo:** Completar la auditoria de catalogos pendientes (que fallaron por timeout/403 en la corrida del 2026-12-09) para el candidato **`Gaia DR4 1234430539252391168`** (`TYC 1477-344-1` / `TIC 3993922`) y, si resulta limpio, generar automaticamente la figura cientifica y el paquete final listo para **RNAAS** y seguimiento espectroscopico RV.

---

## 1. Resumen de lo que YA esta hecho (No repetir)
El pipeline (`Pocho v2.0`) ya confirmo y documento lo siguiente:
* **Identificacion y Coordenadas:** `RA = 219.12307 deg`, `Dec = +15.95801 deg` (`14:36:29.54 +15:57:28.8`), `V = 10.70`, `G = 10.37`, `Tmag = 9.75`, $d = 310.5 \pm 2.5\text{ pc}$.
* **Evidencia Astrometrica (DR3 -> DR4):**
  * Crecimiento de `RUWE`: `1.744` -> `2.369` (`astrometric_gof_al = 38.6 sigma`, `excess_noise = 0.273 mas`).
  * Aceleracion de movimiento propio: `0.506 mas/yr` (`14.7 sigma`, $\sim 0.74\text{ km/s}$ transversales).
  * PSF puntual limpia (`ipd_frac_high_gof = 0%`, sin vecinas `< 8"`).
* **Evidencia Espectroscopica (Gaia RVS):** Variabilidad de `56.4 sigma` en 26 transitos DR4 (amplitud robusta `19.31 km/s` en DR3).
* **Fotometria Multi-Mision:** TESS Sector 50 QLP (plana a 0.08%, sin eclipses en 26 dias), GALEX, 2MASS y AllWISE (sin exceso UV ni IR).
* **Auditoria Negativa Completada (0 registros):** Todas las tablas NSS, RV y variabilidad de Gaia DR3 y DR4, mas NASA Exoplanet Archive (`pscomppars` y `toi`).
* **Borrador de Texto:** Abstract y resumen en ingles listos para RNAAS.

---

## 2. Tareas Pendientes para el Agente (Ejecutar en Orden)

### Tarea 1: Auditoria de Catalogos Bloqueantes (Prioridad Maxima)
En la corrida anterior, CDS/SIMBAD devolvieron `404/504` y VSX devolvio `403`. Implementar un script de verificacion dedicada (`verify_tyc1477.py`) con reintentos, cambio de mirror si es necesario y guardado de evidencia en JSON/Markdown:

1. **SIMBAD (`astroquery.simbad`):**
   * Consultar por coordenadas `(219.12307, +15.95801)` con radio `15 arcsec` y tambien por identificador `TYC 1477-344-1`.
   * Extraer `MAIN_ID`, `OTYPE`, `OTYPES` (lista completa) y **todas las referencias bibliograficas (`bibcodes`)** asociadas al objeto.
   * **Criterio de descarte:** Si `OTYPE` incluye `SB*`, `**`, `EB*` o si existe un paper previo reportando orbita espectroscopica / binariedad.
2. **VizieR (`astroquery.vizier`) — Catalogos de Binarias y Variables:**
   * Consultar en radio `15 arcsec` los siguientes catalogos especificos:
     * `B/sb9/main` (9th Catalogue of Spectroscopic Binary Orbits).
     * `B/wds/wds` (Washington Double Star Catalog).
     * `B/vsx/vsx` (AAVSO Variable Star Index — evita el bloqueo Cloudflare 403 de la web de AAVSO).
3. **ExoFOP-TESS:**
   * Consultar la pagina/API de `TIC 3993922` (`https://exofop.ipac.caltech.edu/tess/target.php?id=3993922`) para confirmar que no existan notas de usuarios, espectros RV subidos ni CTOIs.

**Regla de corte:**
* Si alguno de los catalogos anteriores reporta binariedad confirmada u orbita RV -> Actualizar el reporte a `KNOWN_OBJECT` y detener las Tareas 2 y 3.
* Si todos salen limpios (estrella comun sin orbita ni variabilidad reportada) -> Continuar con las Tareas 2 y 3.

---

### Tarea 2: Descarga de Recorte Optico (Control Visual)
* Descargar un recorte de imagen optica de `2 x 2 arcmin` centrado en `(219.12307, +15.95801)` usando la API de **HiPS2FITS (CDS)** o `astroquery.skyview` (survey `DSS2 Red` o `PanSTARRS DR1`).
* Guardar la imagen en `output/tyc1477_cutout.png` con una cruz/circulo de `8 arcsec` de radio centrado en la estrella para documentar visualmente que el campo esta limpio y aislado.

---

### Tarea 3: Generacion de Figura Cientifica para RNAAS (`make_rnaas_figure.py`)
RNAAS (*Research Notes of the American Astronomical Society*) permite una figura principal de alta calidad. Generar una figura compuesta en `matplotlib` (fondo blanco, tipografia limpia, sin emojis, `300 DPI`, formato `PDF` y `PNG` en `output/fig1_tyc1477_rnaas.png`) con **3 paneles**:

* **Panel A (Izquierda) — Diagrama Color-Magnitud (Gaia DR4):**
  * Muestra de fondo de ~1,000 estrellas de campo de Gaia DR4 con buena paralaje ($M_G$ vs. $BP - RP$) en gris tenue.
  * Resaltar `TYC 1477-344-1` ($BP - RP = 1.1636$, $M_G = 2.91$) con un marcador rojo/estrella y etiqueta clara.
* **Panel B (Centro) — Aceleracion de Movimiento Propio (DR3 vs. DR4):**
  * Graficar $(\mu_\alpha^*, \mu_\delta)$ de Gaia DR3 (`-21.978 +/- 0.034`, `-37.079 +/- 0.031`) y Gaia DR4 (`-21.783 +/- 0.016`, `-37.546 +/- 0.013`) con sus barras/elipses de error a $1\sigma$ y $3\sigma$, unidos por una flecha rotulada con $|\Delta\mu| = 0.506\text{ mas/yr}\;(14.7\sigma)$.
* **Panel C (Derecha) — Fotometria TESS + Recorte Optico:**
  * Curva de luz de TESS Sector 50 (QLP, flujo normalizado vs. BTJD) mostrando la estabilidad de `0.08%`, con un recuadro inset del recorte optico (Tarea 2).

---

### Tarea 4: Empaquetado Final para Envio y Contacto
Generar dos archivos finales en `output/`:
1. **`output/rnaas_submission_draft.md`:**
   * Actualizar el borrador en ingles del reporte original reemplazando la seccion de "verificacion pendiente" por los resultados confirmados de SIMBAD, SB9, WDS, VSX y ExoFOP.
   * Agregar el pie de figura (*caption*) tecnico describiendo los 3 paneles de la Tarea 3.
   * Verificar que el texto completo no supere las **1,500 palabras** (limite estricto de RNAAS).
2. **`output/outreach_rv_followup.txt`:**
   * Correo breve y tecnico (en espanol e ingles) listo para enviar a grupos de seguimiento espectroscopico (por ejemplo, OAC/IATE en Cordoba, IAFE, FCAGLP o CASLEO en San Juan), destacando:
     * IDs, coordenadas (`RA 14:36:29.54`, `Dec +15:57:28.8`) y brillo (`V = 10.70`, ideal para telescopios de 0.5-1.5 m).
     * Ventana de observabilidad desde el hemisferio sur/Argentina: marzo a julio.
     * Evidencia resumida (`14.7 sigma` astrometria + `56.4 sigma` RV en Gaia DR4) y ausencia en catalogos NSS/SB9/SIMBAD.