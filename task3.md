# Tarea: Simulación 3D Adaptativa por Tipo de Sistema, Rediseño de Pestaña Findings y Regeneración Total

Actualizar **Pocho v2.0** (`utils/sim3d_renderer.py`, `utils/tui_image_viewer.py` y `tui.py`) corrigiendo la generación de escenas 3D para que reflejen fielmente la arquitectura física de cada candidato, rediseñando la pestaña de **Findings** en consola para integrar imágenes + descripción, y regenerando todas las simulaciones existentes.

---

## 1. Arquitectura 3D Dinámica según el Tipo de Sistema (`utils/sim3d_renderer.py`)

**Corregir el comportamiento anterior que dibujaba 3 estrellas para todos los objetos.** Antes de construir la geometría 3D, inspeccionar los metadatos, clasificación y resultados de vetting del hallazgo (`signal_type`, `var_type`, tablas Gaia DR4, compañeras resueltas y parámetros orbitales) para seleccionar uno de estos **5 perfiles físicos**:

1. **Estrella Única Pulsante o Rotante (`DSCT`, `GDOR`, `DSCT+GDOR`, `RRAB`, `CEP`, `ROT`, `BY`, sin compañeras):**
   * Renderizar **1 sola estrella central** 3D sombreada según su $T_{\text{eff}}$ real (sin compañeros ficticios).
   * Representar visualmente la variabilidad: deformación/anillos de modos de pulsación ($p$/$g$) o manchas estelares rotacionales, eje de rotación inclinado, vector de movimiento propio ($\mu_\alpha^*, \mu_\delta$) y halo fotométrico proporcional a la amplitud observada.
2. **Estrella Primaria + Compañera Visual Co-Móvil Resuelta (ej. `CD-34 111`):**
   * Renderizar exactamente **2 estrellas** (no 3): la primaria (con sus anillos/indicador de pulsación `DSCT+GDOR` si aplica) y la compañera co-móvil real a su separación proyectada y ángulo de posición ($\rho$, $\theta$ en `arcsec` / `UA`), escaladas en brillo y color según $T_{\text{eff}}$ y $\Delta G$, junto con sus vectores de movimiento propio concordantes.
3. **Sistema Binario No Resuelto (Eclipsante `EA`/`EB`/`EW`, Espectroscópico `SB1`/`SB2` o Astrométrico):**
   * Renderizar exactamente **2 estrellas** orbitando alrededor de su **baricentro común** (`+` central), con elipses keplerianas diferenciadas por relación de masas ($q = M_2/M_1$), estelas orbitales luminosas y proyección en el plano de referencia.
   * Si es eclipsante, orientar la inclinación cerca de $i \approx 85^\circ\text{--}90^\circ$ respecto a la línea de visión del observador (indicando dirección hacia la Tierra); si es astrométrico (`RUWE` alto / aceleración), mostrar la órbita del fotocentro.
4. **Candidato a Exoplaneta / Tránsito Subestelar (`EXOPLANET`, `TOI`/`CTOI`, tránsito plano con $R_p \ll R_*$):**
   * Renderizar **1 estrella anfitriona** + **1 planeta compacto** (con tamaño y color diferenciados, sin emisión estelar) en órbita casi de canto ($i \approx 90^\circ$) cruzando el disco estelar hacia el observador.
5. **Sistema Triple Jerárquico (ÚNICAMENTE cuando exista evidencia explícita de 3 cuerpos, ej. binaria RV interna + aceleración astrométrica externa como hipótesis en `TYC 1477-344-1`):**
   * Renderizar **3 cuerpos**: par interno compacto orbitando su sub-baricentro + tercera compañera externa en órbita amplia, etiquetando explícitamente en el HUD que se trata de una arquitectura hipotética de 3 cuerpos (`inner RV pair + outer astrometric companion`).

### Estética y Salidas del Renderizador 3D
* **Estilo visual:** Fondo espacial oscuro (`#050811`), grilla orbital sutil (`#162238`), esferas 3D con sombreado direccional y oscurecimiento al limbo, estelas orbitales con degradado de transparencia y HUD limpio en una esquina con los parámetros físicos reales del objeto y la etiqueta explícita de su arquitectura (`1-Body Pulsator`, `2-Body Wide Pair`, `2-Body Binary`, `Star + Planet`, o `3-Body Hierarchical`).
* **Exportación:** Guardar `sim3d_preview.png` a 300 DPI en cada carpeta `output/<finding_id>/`.

---

## 2. Modificación de la Pestaña Findings en Consola (`tui.py` + `utils/tui_image_viewer.py`)

Modificar libremente el layout de la pestaña de **Findings / Hallasgos** en `tui.py` para que funcione como un visor científico completo dentro de la terminal:

* **Panel Izquierdo / Superior (Visor Gráfico en Consola):**
  * Renderizar imágenes nativamente en terminal mediante **Pillow + Unicode half-blocks (`▀`) con color TrueColor RGB 24-bit (`rich.text.Text`)** y corrección de aspecto `2:1` (o protocolo `Kitty`/`Sixel` si la terminal lo soporta).
  * Permitir alternar rápidamente con teclas o botones entre:
    1. **Simulación 3D (`sim3d_preview.png`)** (y modo rotación 3D interactiva en terminal con flechas si se activa).
    2. **Recorte Óptico (`optical_cutout.png` / `tyc1477_cutout.png`)** con marcadores N/E y círculo de aislamiento `8"`.
* **Panel Derecho / Inferior (Descripción Técnica Estructurada):**
  * Mostrar siempre junto a la imagen una ficha en español generada dinámicamente desde los datos del finding:
    * **Arquitectura detectada:** Tipo de sistema (`Estrella única pulsante`, `Par co-móvil`, `Binaria`, `Exoplaneta`, `Triple jerárquico`) y justificación física.
    * **Identificación y coordenadas:** `Gaia DR4`, `TIC`, `CD`/`TYC`, `RA/Dec`, distancia ($d$) y magnitudes ($G$, $T_{\text{mag}}$, $\Delta G$).
    * **Descripción de la imagen:** Qué muestra exactamente la simulación 3D (número de cuerpos, escalas en `UA`/$R_\odot$, períodos/separaciones) y el estado del campo óptico.

---

## 3. Regeneración en Lote (Batch) de TODOS los Findings Existentes

1. Escribir y ejecutar un script (`regenerate_all_sim3d.py`) —y agregar un botón/acción `Regen All 3D` en la TUI— que recorra **todos los findings existentes** en la base SQLite, en `output/*/` y en `hallasgos/*.md`.
2. Para cada finding existente:
   * Detectar automáticamente su arquitectura real (1, 2 o 3 cuerpos) a partir de sus datos guardados.
   * Sobrescribir su `sim3d_preview.png` (y generar `optical_cutout.png` si alguno no lo tenía).
3. Imprimir al finalizar un resumen en tabla mostrando cada finding procesado, el tipo de sistema asignado (1, 2 o 3 cuerpos) y la ruta del `sim3d_preview.png` regenerado.
