# Nota de Revision Externa (IALP) y Ajustes al Manuscrito -- `TYC 1477-344-1` (`Gaia DR4 1234430539252391168`)

**Objeto afectado:** `TYC 1477-344-1` (`Gaia DR4 1234430539252391168` / `TIC 3993922`) — Candidato a sistema binario o triple jerarquico en Bootes.
**Fuente del feedback:** Investigador/a del Instituto de Astrofisica de La Plata (**IALP / FCAGLP**), en respuesta a la consulta tecnica enviada sobre este candidato.

---

## 1. Mensaje Recibido del IALP (Literal)

> *"He tratado de leer lo que has enviado, pero hay algunos detalles que no entiendo. Por ejemplo, si tenés espectroscopía de muchas épocas, no podés establecer mejor la variabilidad? Todavía no pude leer nada sobre la compatibilidad entre la astrometría del DR3 y el DR4. Lamento no poder ayudarte en esta instancia del trabajo."*

---

## 2. Diagnostico Tecnico (Por que surgieron estas dos dudas)

1. **Malentendido sobre las "26 epocas de Gaia RVS":**
   * Al mencionar *"26 transitos de Gaia RVS"*, el lector interpreto que disponemos de la serie temporal completa $RV(t_1), \dots, RV(t_{26})$ para ajustar la orbita kepleriana por nuestra cuenta.
   * **Aclaracion obligatoria:** Para objetos excluidos de las tablas oficiales de estrellas no-simples (`nss_*`), el archivo publico de Gaia DR4 **no libera las velocidades radiales epoca por epoca**; solo publica las estadisticas agregadas (`rv_renormalised_gof = 56.39 sigma`, `rv_nb_transits = 26`, RV media). Sumado a las **unicas 2 epocas** disponibles en LAMOST DR7 (`+38.22` y `+33.30 km/s`), resulta imposible ajustar una orbita sin nuevas observaciones espectroscopicas desde Tierra.
2. **Rigor metodologico al comparar astrometria DR3 vs. DR4:**
   * Gaia DR3 (34 meses) y Gaia DR4 (66 meses) **no son conjuntos independientes** (DR4 contiene adentro la ventana temporal de DR3) y pueden existir sistematicos de calibracion/marco de referencia entre ambos catalogos que aun estan siendo estudiados por la comunidad.
   * **Aclaracion obligatoria:** El argumento astrometrico principal debe sostenerse sobre los **indicadores internos del propio Gaia DR4** (`RUWE = 2.369`, `astrometric_excess_noise = 0.273 mas`, `astrometric_gof_al = 38.60 sigma` sobre una PSF puntual limpia con `ipd_frac_high_gof = 0%`), presentando el corrimiento de movimiento propio DR3->DR4 (`0.506 mas/yr`) como un indicio secundario complementario y no como prueba aislada.

---

## 3. Instrucciones para el Agente (Archivos a Actualizar)

Actualizar los textos y generadores asociados a **`TYC 1477-344-1`** (`Gaia DR4 1234430539252391168`):

1. **`output/rnaas_submission_draft.md` (Manuscrito en ingles para RNAAS):**
   * En el cuerpo del texto, explicitar claramente que Gaia DR4 no publica series temporales de velocidad radial epoca por epoca para fuentes no incluidas en `nss_*` (liberando solo estadisticas resumen sobre 26 transitos RVS), y que LAMOST DR7 solo cuenta con 2 espectros aislados, motivo por el cual el periodo orbital y $f(M)$ requieren seguimiento RV terrestre.
   * Reordenar el argumento astrometrico para priorizar los parametros internos de **Gaia DR4** (`RUWE = 2.369`, `astrometric_excess_noise = 0.273 mas`, `astrometric_gof_al = 38.6 sigma`, `ipd_frac_high_gof = 0`), acotando el desplazamiento de movimiento propio DR3->DR4 (`0.506 mas/yr`) como consistente pero sujeto al solapamiento de linea de base y posibles sistematicos inter-release.
   * Mantener el limite estricto de **< 1,500 palabras** (actualmente ~1,270 palabras).
2. **`hallasgos/20261209_GAIA_1234430539252391168_TYC_1477-344-1.md` (Dossier interno):**
   * Incorporar estas dos aclaraciones metodologicas en la Seccion 3 (Astrometria y Espectroscopia) para que cualquier futuro contacto institucional o solicitud de tiempo de telescopio tenga el argumento blindado.
3. **`output/outreach_rv_followup.txt` (Plantilla de correo a observatorios):**
   * Asegurar que el texto explicite desde el primer parrafo que Gaia DR4 solo publica estadisticas agregadas de RVS (sin RVs individuales) y que la evidencia astrometrica se basa principalmente en los parametros internos de DR4 (`RUWE`, `excess_noise`, `GOF`).
