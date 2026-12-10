# Guía Técnica: Detección Moderna, Vetting y Machine Learning de Exoplanetas (Auditoría para Pocho v2.0)

> **Objetivo para el Agente de Código:** Este documento resume el estado del arte (2024–2026) en detección eficiente, verificación (*vetting*) y clasificación con Machine Learning (ML) de candidatos a exoplanetas usando datos públicos (especialmente **TESS** y **Gaia DR4**). Al final del documento tenés la consigna concreta para **auditar el código actual de Pocho v2.0**, compararlo contra estas prácticas y proponer mejoras concretas.

---

## 1. Métodos Modernos y Más Eficientes de Detección

Para un pipeline automatizado que trabaja con archivos públicos (TESS FFI/SPOC/QLP + Gaia DR4), los métodos con mejor relación sensibilidad/costo computacional son:

### 1.1. Fotometría de Tránsitos (TESS)

* **Preprocesamiento / Detrending multi-escala (estilo *Wōtan* / *SHERLOCK*):**
  * Antes de buscar tránsitos, la variabilidad estelar (rotación, pulsaciones) y los sistemáticos instrumentales (luz dispersa terrestre en TESS) destruyen la señal.
  * **Recomendación moderna:** En lugar de un solo filtro, aplicar *biweight time-windowed slider* (o *Savitzky-Golay* / *Gaussian Processes* rápidos con `celerite2`) con múltiples longitudes de ventana (ej. `0.5 d`, `1.0 d`, `2.0 d`) y conservar el detrending que maximice la relación señal-ruido ($\mathrm{S/N}$) sin deformar el tránsito.
* **TLS (*Transit Least Squares*) sobre BLS (*Box Least Squares*):**
  * **BLS** asume una caja cuadrada; es rapidísimo para un barrido inicial masivo, pero pierde sensibilidad en planetas pequeños (supertierras/subneptunos) y de períodos largos porque ignora el ingreso/egreso y el oscurecimiento al limbo (*limb darkening*).
  * **TLS (`transitleastsquares`)** ajusta una curva física real con *limb darkening* (usando $R_*$, $M_*$ y $T_{\text{eff}}$ de TIC/Gaia), logrando \~10% más eficiencia de recuperación y mejor estimación de duración y profundidad.
  * **Arquitectura híbrida óptima:** Barrido rápido en **BLS** para descartar ruido puro $\rightarrow$ refinamiento en **TLS** sobre los candidatos con $\mathrm{SDE} \ge 6$ o $\mathrm{S/N} \ge 7$.
* **Búsqueda iterativa (Multi-planeta):**
  * Tras detectar una señal periódica, enmascarar los tránsitos encontrados y volver a correr BLS/TLS (hasta 2–3 iteraciones) para descubrir planetas adicionales en el mismo sistema.
* **Detección de Tránsitos Únicos (*Single-Transit Events*):**
  * En TESS (sectores de \~27 días), los planetas con $P > 15\text{--}20\ \text{d}$ suelen mostrar solo 1 tránsito por sector. Conviene tener un detector específico de caídas aisladas con forma en "U" y duración consistente con órbita kepleriana.

### 1.2. Astrometría de Alta Precisión (Gaia DR4)

* **Aceleración y exceso astrométrico:** Gaia DR4 (66 meses de base temporal) permite detectar gigantes gaseosos en órbitas amplias ($1\text{--}5\ \mathrm{AU}$) y enanas marrones mediante `RUWE`, `astrometric_excess_noise`, `astrometric_gof_al` y las tablas `nss_*` / `gaia_exoplanet_candidates`.
* **Sinergia TESS + Gaia DR4:** Cruzar candidatos de tránsito con `RUWE` y `ipd_frac_high_gof` sirve tanto para descartar binarias contaminantes como para detectar compañeros masivos externos en sistemas con tránsitos.

### 1.3. Variaciones en Tiempos de Tránsito (TTVs)

* Medir el centro de cada tránsito individual ($T_c$) frente a una efeméride lineal ($O - C$). Variaciones sinusoidales en $O - C$ delatan planetas no transitantes adicionales en resonancia de movimiento medio, sin necesidad de espectroscopía.

---

## 2. Protocolo Estándar de Verificación, Vetting y Auditoría

En TESS, **más del 90% de las señales tipo tránsito son falsos positivos** (binarias eclipsantes de fondo o *NEB*, binarias eclipsantes rasantes, o sistemáticos instrumentales). Ningún candidato debe pasar a reporte (*CTOI* en ExoFOP-TESS o nota en *RNAAS*) sin superar estas 4 capas:

### Capa A: Diagnósticos Fotométricos sobre la Curva de Luz

1. **Prueba Par-Impar (*Odd–Even Test*):** Comparar la profundidad media de los tránsitos pares vs. impares. Una diferencia $> 3\sigma$ indica una binaria eclipsante con el doble de período real.
2. **Búsqueda de Eclipse Secundario (*Secondary Eclipse*):** Buscar una caída significativa ($\mathrm{S/N} \ge 3$) en fase $\phi \approx 0.5$ (o cualquier otra fase si es excéntrica). Si existe y es demasiado profunda para ser luz reflejada/emisión térmica, es una binaria estelar.
3. **Morfología en "U" vs. "V" y Radio Físico:**
   * Calcular el parámetro de impacto $b$ y la razón $T_{23}/T_{14}$ (duración del fondo plano vs. duración total). Tránsitos muy en "V" ($b \gtrsim 0.9$) suelen ser binarias rasantes.
   * Calcular $R_p = R_* \sqrt{\delta}$ (corregido por dilución). Si $R_p > 2.0\text{--}2.5\,R_J$ ($> 22\text{--}28\,R_\oplus$), casi con seguridad es una estrella de baja masa o enana marrón, no un planeta.
4. **Consistencia entre Cadencias y Sectores:** Verificar que la profundidad y el $\mathrm{S/N}$ se mantengan consistentes entre distintos sectores de TESS y entre cadencias (ej. 2 min SPOC vs. FFI QLP).

### Capa B: Diagnósticos a Nivel de Píxel (Target Pixel File — TPF)

*(Crítico en TESS por sus píxeles gigantes de $21\arcsec$)*

1. **Desplazamiento de Centroide (*Centroid Shift*):** Comparar la posición del fotocentro dentro y fuera de tránsito (restando el movimiento del satélite). Un corrimiento $> 3\sigma$ indica que la señal viene de una estrella vecina (*Nearby Eclipsing Binary*, NEB).
2. **Imagen de Diferencia (*Difference Imaging*):** Restar el TPF promedio *en tránsito* del TPF *fuera de tránsito*. El centro de masa del flujo faltante debe coincidir con la posición de la estrella objetivo (como implementan SPOC y *SHERLOCK*).
3. **Prueba de Apertura (*Aperture Dependence*):** Extraer la curva de luz con una apertura pequeña y una grande. Si la profundidad del tránsito **aumenta** al agrandar la apertura, la fuente del eclipse está afuera de la estrella objetivo.

### Capa C: Validación Estadística Bayesiana

* **TRICERATOPS (`triceratops`):** Herramienta estándar actual para TESS. Calcula la **FPP** (*False Positive Probability*) y la **NFPP** (*Nearby False Positive Probability*) modelando la curva de luz junto con todas las estrellas vecinas de Gaia dentro de la apertura de TESS.
  * Criterio orientativo de la literatura: $\mathrm{FPP} < 0.015$ y $\mathrm{NFPP} < 10^{-3}$ para validación estadística fuerte (o $\mathrm{FPP} < 0.5$ para priorizar como *Planet Candidate* / CTOI).

### Capa D: Auditoría de Catálogos y Seguimiento

* Cruce obligatorio contra: **ExoFOP-TESS** (TOIs y CTOIs existentes), **NASA Exoplanet Archive** (`pscomppars`), **Gaia DR4/DR3 NSS** y `vari_eclipsing_binary`, **VSX**, **SIMBAD** y **TESS EB Catalog**.
* Verificación de contaminación óptica con **Gaia DR4** (estrellas dentro de $21\arcsec$ y $42\arcsec$, calculando el factor de dilución fotométrica) y recorte óptico (**Pan-STARRS1 / DSS2**).

---

## 3. Recomendaciones de Uso de Machine Learning (ML)

El ML es excelente para **triaje y ranking automático** (*triage & vetting*) de miles de señales, pero **nunca reemplaza** el vetting físico ni la validación bayesiana.

### 3.1. Qué arquitectura elegir según el caso de uso

1. **Nivel 1 — Modelos Tabulares (LightGBM / XGBoost / CatBoost) \[RECOMENDADO PARA POCHO\]:**
   * **Por qué:** Son livianos, corren en CPU en milisegundos dentro de un pipeline en consola, no requieren GPU y son altamente interpretables.
   * **Features de entrada ideales:** Métricas de TLS/BLS ($\mathrm{SDE}$, $\mathrm{S/N}$, profundidad, duración, $T_{23}/T_{14}$), métricas de vetting (significancia odd-even, $\mathrm{S/N}$ de eclipse secundario, corrimiento de centroide), parámetros estelares de Gaia DR4/TIC ($R_*$, $T_{\text{eff}}$, $\log g$, `RUWE`, `ipd_frac_high_gof`, factor de contaminación `contratio`) y radio planetario estimado $R_p$.
2. **Nivel 2 — Redes Neuronales Multi-Rama (estilo *AstroNet-Triage* / *ExoMiner++*):**
   * **Referencia moderna:** *ExoMiner++* (NASA Ames, 2025) es el estado del arte para TESS. En lugar de mirar solo la curva plegada, combina **múltiples ramas convolucionales 1D/2D**:
     * Vista global de la curva plegada (para detectar eclipses secundarios y variabilidad sinusoidal).
     * Vista local (*zoom*) del tránsito (para distinguir forma en U vs. V).
     * Curvas plegadas separadas para tránsitos pares e impares.
     * Serie temporal de centroides e imagen de diferencia (*difference image*).
     * Metadatos escalares estelares.
   * **Uso práctico:** Antes de entrenar una CNN desde cero, evaluar usar inferencia con pesos preentrenados abiertos (como `nasa/ExoMiner` o `AstroNet`) si el hardware lo permite, o destilar sus features en un modelo LightGBM.
3. **Nivel 3 — Aprendizaje No Supervisado (UMAP + K-Medians / Isolation Forest):**
   * Útil para descubrir **anomalías raras** (tránsitos asimétricos, desintegración planetaria, exocometas, tránsitos únicos) que los clasificadores supervisados suelen descartar por no parecerse a los ejemplos de entrenamiento.

### 3.2. Buenas Prácticas Obligatorias al Entrenar y Usar ML

* **Cero fuga de datos (*No Data Leakage*):** Dividir train/validation/test **por estrella (`TIC ID`)**, nunca por evento o sector, para que la misma estrella no aparezca en entrenamiento y test.
* **Desbalance de clases extremo:** Usar métricas adecuadas (**PR-AUC** / *Precision-Recall*, *Recall@Top-K*) en lugar de *Accuracy*, y ajustar pesos de clase o *Focal Loss*.
* **Calibración de probabilidades:** Aplicar *Platt Scaling* o *Isotonic Regression* para que un score de `0.85` signifique realmente \~85% de probabilidad empírica de ser un candidato válido.
* **Explicabilidad (SHAP):** En modelos tabulares, guardar los **valores SHAP** principales por candidato en el dossier para que el usuario sepa *por qué* el modelo subió o bajó el puntaje (ej. `"Penalizado por RUWE=2.8 y diferencia odd-even=3.4σ"`).
* **Regla de oro:** El ML debe actuar como **filtro de priorización y score auxiliar**, jamás como criterio único de publicación.

---

## 4. Consigna para el Agente de Código (Auditoría y Comparación con Pocho v2.0)

Por favor, realizá el siguiente análisis sobre el estado actual del repositorio de **Pocho v2.0**:

1. **Auditoría del código actual:** Inspeccioná los módulos actuales de detección de tránsitos, vetting de exoplanetas y ML (si existen) en el proyecto.
2. **Tabla comparativa (*Gap Analysis*):** Generá una tabla comparando cada punto de las Secciones 1, 2 y 3 de esta guía contra lo que **ya está implementado** en Pocho v2.0, clasificando cada ítem como:
   * `✅ Implementado` (indicando archivo y función).
   * `🟡 Parcial` (qué tiene y qué le falta).
   * `❌ Faltante`.
3. **Propuesta priorizada de mejoras:** Proponé un plan concreto en 3 niveles de prioridad (**Alta / Media / Baja**) indicando qué módulos conviene agregar o mejorar primero para:
   * Reducir falsos positivos en candidatos a exoplanetas de TESS (ej. TLS, odd-even, secondary eclipse, centroid/difference imaging, TRICERATOPS).
   * Integrar un modelo ML liviano e interpretable (ej. LightGBM + SHAP sobre features físicos y de vetting) compatible con la ejecución en consola.
4. **No modifiques código todavía:** Primero entregame el reporte comparativo y el plan priorizado para que lo revisemos juntos antes de implementar.