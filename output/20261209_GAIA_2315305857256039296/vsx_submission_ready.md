# VSX Submission Ready -- CD-34 111 (`GAIA 2315305857256039296`)

Campos ordenados exactamente igual que el formulario web de VSX (`submit.direct`), listos para copiar y pegar:

---

## Campos del Formulario VSX (`submit.direct`)

- **`Novice discovery`:** `[ ]` *(destildado: hallazgo por data-mining)*
- **`Position (J2000.0)`:** `00 22 32.09 -33 37 30.4`
- **`Primary name`:** `CD-34 111`
- **`Other names`** *(una designacion por linea)*:
```text
TIC 308208337
2MASS J00223208-3337303
Gaia DR4 2315305857256039296
Gaia DR3 2315305857254740992
```
- **`Standard variable type`:** `--`
- **`Custom variable type`:** `DSCT+GDOR`
- **`Uncertain`:** `[ ]`
- **`Spectral type`:** *(dejar vacio -- sin clasificacion MK oficial en SIMBAD)*
- **`Maximum magnitude`:** `12.374` | **`Max. mag. passband`:** `TESS`
- **`Minimum magnitude`:** `12.381` | **`Min. mag. passband`:** `TESS` | **`Minimum is amplitude`:** `[ ]`
  - *(Alternativa si tildas `Minimum is amplitude`: amplitud total multi-modo = `0.0068` mag [`6.8` mmag]; amplitud solo P1 = `0.0032` mag [`3.2` mmag])*
- **`Period` (days):** `0.05341`
- **`Epoch` (HJD):** `2460195.7203` *(en BJD = maximo de brillo de P1)*
- **`Rise/eclipse duration` (%):** *(dejar vacio para pulsante sinusoidal)*
- **`Outburst (nova) year`:** *(dejar vacio)*

---

## Archivos de Soporte (`PNG < 1 MB`)

### Supporting file 1 (`511.5 KB`)
- **Ruta:** `/home/miltix/Documents/pocho/output/20261209_GAIA_2315305857256039296/vsx_fig1_phase_p1.png`
- **`File title`:** `TESS Sector 69 Phase Plot (P1 = 0.05341 d)`
- **`File description`:** `Phase-folded TESS-SPOC (200s cadence) light curve of CD-34 111 calibrated to TESS magnitude (Tmag = 12.377), folded at the dominant p-mode period P1 = 0.05341 d (f1 = 18.722 c/d) with maximum-light epoch BJD 2460195.7203. Red points show the phase-binned mean.`

### Supporting file 2 (`514.3 KB`)
- **Ruta:** `/home/miltix/Documents/pocho/output/20261209_GAIA_2315305857256039296/vsx_fig2_phase_p2.png`
- **`File title`:** `Pre-Whitened TESS Sector 69 Phase Plot (P2 = 0.52370 d)`
- **`File description`:** `Pre-whitened TESS-SPOC (200s cadence) calibrated TESS magnitude curve of CD-34 111 after subtracting the dominant p-modes, folded at the secondary g-mode period P2 = 0.52370 d (f2 = 1.909 c/d, epoch BJD 2460195.5060). Red points show the phase-binned mean.`

### Supporting file 3 (`164.2 KB` -- subir tras guardar Draft o como 2do archivo)
- **Ruta:** `/home/miltix/Documents/pocho/output/20261209_GAIA_2315305857256039296/vsx_fig3_periodogram.png`
- **`File title`:** `Multi-Sector TESS Lomb-Scargle Periodograms (2018-2023)`
- **`File description`:** `Comparative Lomb-Scargle periodograms (0.08 to 24 c/d) across 3 TESS-SPOC sectors (Sector 02 (1800s), Sector 29 (600s), Sector 69 (200s)) demonstrating coherent delta Scuti p-modes (f1 = 18.722 c/d) and gamma Doradus g-modes (f2 = 1.909 c/d) over 5 years.`

*(Opcional adicional: finding chart optico en `optical_cutout.png` en la misma carpeta.)*

---

## Metadatos de Envio

- **`Discoverer`:** `Milton Silvero`
- **`Reference name` / `Reference bibcode` / `Reference link`:** *(dejar vacios -- descubrimiento original no publicado)*
- **`Remarks`** *(copiar y pegar tal cual)*:
```text
Hybrid delta Scuti / gamma Doradus pulsator confirmed across 3 TESS-SPOC sectors (Sector 02 (1800s), Sector 29 (600s), Sector 69 (200s); 2018-2023). Pre-whitened frequencies in TESS Sector 69: f1=18.722 c/d (P=0.05341 d, semi-amp=1.60 mmag); f2=1.909 c/d (P=0.52370 d, semi-amp=1.03 mmag); f3=12.573 c/d (P=0.07953 d, semi-amp=0.76 mmag); f4=1.625 c/d (P=0.61550 d, semi-amp=0.69 mmag); f5=2.002 c/d (P=0.49959 d, semi-amp=0.57 mmag). Epoch is in BJD (TESS BTJD + 2457000.0) corresponding to maximum light of P1; magnitudes are calibrated to TIC Tmag=12.377 (multi-mode range 12.374-12.381 TESS, total peak-to-peak 6.8 mmag; P1 alone 3.2 mmag). Gaia DR4 resolves a faint co-moving companion (Gaia DR4 2315305857256039168, G=17.16) at 0.68 arcsec (Delta_G=+4.57 mag, contributing only 1.49% of the flux inside the ~120 arcsec TESS photometric aperture; TIC contratio=0.000469962455).
```
- **`Revision comment`:** `Initial submission.`
- **`Draft only`:** `[x] True` *(guardar primero como Draft y revisar antes de enviar)*
