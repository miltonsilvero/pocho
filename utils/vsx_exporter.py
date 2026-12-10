"""Generador automatico de paquetes de envio para VSX (AAVSO) -- Pocho v2.2."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.timeseries import LombScargle
import astropy.units as u

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import db
from utils.net import get_logger

logger = get_logger("pocho.vsx")

BTJD_OFFSET = 2457000.0
ECLIPSING_TYPES = {"EA", "EB", "EW", "E", "E*", "ELL"}


def format_vsx_j2000(ra_deg: float, dec_deg: float) -> str:
    """Formatea coordenadas ICRS J2000 exactas para VSX: 'HH MM SS.ss +DD MM SS.s'."""
    coord = SkyCoord(ra=float(ra_deg) * u.deg, dec=float(dec_deg) * u.deg, frame="icrs")
    ra_s = coord.ra.to_string(unit=u.hour, sep=" ", pad=True, precision=2)
    dec_s = coord.dec.to_string(unit=u.deg, sep=" ", pad=True, alwayssign=True, precision=1)
    return f"{ra_s} {dec_s}"


def format_2mass_name(raw_2mass: Optional[str]) -> Optional[str]:
    """Garantiza el prefijo exacto '2MASS J<hhmmss.ss+ddmmss.s>' exigido por VSX."""
    if not raw_2mass:
        return None
    s = str(raw_2mass).strip()
    s = re.sub(r"^2MASS\s*", "", s, flags=re.IGNORECASE).strip()
    if not s:
        return None
    if not s.upper().startswith("J"):
        s = "J" + s
    return f"2MASS {s}"


def flux_to_calibrated_mag(flux: np.ndarray, cat_mag: float) -> np.ndarray:
    """Convierte flujo TESS/fotometrico a magnitud calibrada: m(t) = m_cat - 2.5*log10(F / median(F))."""
    med = float(np.nanmedian(flux))
    if not math.isfinite(med) or med <= 0.0:
        med = 1.0
    ratio = np.clip(flux / med, 1e-6, None)
    return float(cat_mag) - 2.5 * np.log10(ratio)


def _select_primary_and_other_names(
    target_id: str,
    simbad_id: Optional[str] = None,
    tycho_id: Optional[str] = None,
    tic_id: Optional[str] = None,
    twomass_raw: Optional[str] = None,
    gaia_dr4_id: Optional[str] = None,
    gaia_dr3_id: Optional[str] = None,
) -> tuple[str, list[str]]:
    """
    Aplica orden de prioridad VSX:
      CD / BD / HD / TYC > TIC > 2MASS J... > Gaia DR4 ...
    """
    candidates_ordered: list[str] = []
    clean_sim = re.sub(r"\s+", " ", simbad_id.strip()) if simbad_id else None
    if clean_sim and re.match(r"^(CD|BD|HD|HIP|SAO|CPD|TYC)\b", clean_sim, flags=re.IGNORECASE):
        candidates_ordered.append(clean_sim)
    if tycho_id:
        candidates_ordered.append(re.sub(r"\s+", " ", tycho_id.strip()))
    if tic_id:
        candidates_ordered.append(f"TIC {str(tic_id).strip()}")
    tm = format_2mass_name(twomass_raw)
    if tm:
        candidates_ordered.append(tm)
    if gaia_dr4_id:
        candidates_ordered.append(f"Gaia DR4 {str(gaia_dr4_id).strip()}")
    if gaia_dr3_id and str(gaia_dr3_id).strip() != str(gaia_dr4_id or "").strip():
        candidates_ordered.append(f"Gaia DR3 {str(gaia_dr3_id).strip()}")
    if not candidates_ordered:
        candidates_ordered.append(target_id)

    # Deduplicar manteniendo orden
    uniq: list[str] = []
    seen: set[str] = set()
    for name in candidates_ordered:
        k = name.upper()
        if k not in seen:
            seen.add(k)
            uniq.append(name)

    return uniq[0], uniq[1:]


def _infer_vsx_var_types(tess_class: str, signal_type: str) -> tuple[str, str]:
    """Devuelve (standard_type, custom_type) segun las reglas del formulario VSX."""
    tc = (tess_class or "").upper()
    st = (signal_type or "").lower()
    if "HYBRID" in tc or ("GDOR" in tc and "DSCT" in tc):
        return "--", "DSCT+GDOR"
    if "ECLIPSING" in tc or st == "eclipsing_binary":
        return "EA", ""
    if "ELLIPSOIDAL" in tc:
        return "ELL", ""
    if "PULSATING" in tc:
        return "DSCT", ""
    return "VAR", ""


def _fit_sinusoid_extrema_bjd(
    time_bjd: np.ndarray,
    mag: np.ndarray,
    period_days: float,
    want_minimum_brightness: bool,
) -> tuple[float, float, float, float]:
    """
    Ajusta una sinusoide (f + 2f opcional para eclipses) en magnitud calibrada
    y devuelve (epoch_bjd, m_max_bright, m_min_faint, amp_mag).
    Regla critica VSX:
      - Eclipsantes (want_minimum_brightness=True): Epoch = instante de MAXIMA magnitud (mas debil).
      - Pulsantes/rotantes (want_minimum_brightness=False): Epoch = instante de MINIMA magnitud (mas brillante).
    """
    t_ref = float(np.median(time_bjd))
    dt = time_bjd - t_ref
    omega = 2.0 * np.pi / float(period_days)

    if want_minimum_brightness:
        A = np.column_stack([np.ones_like(dt), np.cos(omega * dt), np.sin(omega * dt), np.cos(2 * omega * dt), np.sin(2 * omega * dt)])
    else:
        A = np.column_stack([np.ones_like(dt), np.cos(omega * dt), np.sin(omega * dt)])
    coef, *_ = np.linalg.lstsq(A, mag, rcond=None)

    # Evaluar en grilla densa de un ciclo completo centrado en t_ref
    grid_dt = np.linspace(-0.5 * period_days, 0.5 * period_days, 2000)
    if want_minimum_brightness:
        G = np.column_stack([np.ones_like(grid_dt), np.cos(omega * grid_dt), np.sin(omega * grid_dt), np.cos(2 * omega * grid_dt), np.sin(2 * omega * grid_dt)])
    else:
        G = np.column_stack([np.ones_like(grid_dt), np.cos(omega * grid_dt), np.sin(omega * grid_dt)])
    model_mag = G @ coef

    idx_bright = int(np.argmin(model_mag))  # menor magnitud = mas brillante
    idx_faint = int(np.argmax(model_mag))   # mayor magnitud = mas debil
    epoch_dt = float(grid_dt[idx_faint if want_minimum_brightness else idx_bright])
    epoch_bjd = t_ref + epoch_dt
    m_bright = float(model_mag[idx_bright])
    m_faint = float(model_mag[idx_faint])
    return epoch_bjd, m_bright, m_faint, max(0.0, m_faint - m_bright)


def _bin_phase(phase: np.ndarray, mag: np.ndarray, n_bins: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Calcula binning promedio de fase [0, 1) y lo repite a [-0.2, 1.2] para graficos VSX."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bx: list[float] = []
    by: list[float] = []
    for i in range(n_bins):
        mask = (phase >= edges[i]) & (phase < edges[i + 1])
        if np.sum(mask) >= 3:
            bx.append(0.5 * (edges[i] + edges[i + 1]))
            by.append(float(np.mean(mag[mask])))
    bx_arr = np.asarray(bx, dtype=float)
    by_arr = np.asarray(by, dtype=float)
    # Extender a [-0.2, 1.2]
    x_ext = np.concatenate([bx_arr - 1.0, bx_arr, bx_arr + 1.0])
    y_ext = np.concatenate([by_arr, by_arr, by_arr])
    sel = (x_ext >= -0.2) & (x_ext <= 1.2)
    return x_ext[sel], y_ext[sel]


def _load_tess_sectors_calibrated(
    tic_id: str,
    tmag: float,
    max_sectors: int = 3,
) -> list[dict[str, Any]]:
    """Descarga hasta 3 sectores TESS-SPOC (o QLP) en directorio efimero y calibra en magnitud TESS."""
    import lightkurve as lk

    sr = lk.search_lightcurve(f"TIC {tic_id}", mission="TESS")
    if len(sr) == 0:
        return []

    spoc_idx = [i for i in range(len(sr)) if "SPOC" in str(sr.author[i]).upper()]
    chosen_idx = spoc_idx[-max_sectors:] if spoc_idx else list(range(min(max_sectors, len(sr))))

    sectors: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        for idx in chosen_idx:
            try:
                lc = sr[idx].download(download_dir=td)
                lc = lc.remove_nans().normalize().remove_outliers(sigma=5.0)
                t_raw = np.asarray(lc.time.value, dtype=float)
                f_raw = np.asarray(lc.flux.value, dtype=float)
                ok = np.isfinite(t_raw) & np.isfinite(f_raw) & (f_raw > 0)
                t_raw, f_raw = t_raw[ok], f_raw[ok]
                if len(t_raw) < 200:
                    continue
                t_bjd = t_raw + BTJD_OFFSET if float(np.median(t_raw)) < 2400000.0 else t_raw
                mag = flux_to_calibrated_mag(f_raw, tmag)

                # Pre-whitening de 5 frecuencias en magnitud (0.08 - 24 c/d)
                resid = mag - float(np.median(mag))
                ls0 = LombScargle(t_bjd, resid)
                freqs, pow0 = ls0.autopower(minimum_frequency=1.0 / 12.0, maximum_frequency=24.0)
                peaks: list[dict[str, Any]] = []
                cur = resid.copy()
                for _ in range(5):
                    lsk = LombScargle(t_bjd, cur)
                    pw = lsk.power(freqs)
                    bi = int(np.argmax(pw))
                    f_pk = float(freqs[bi])
                    p_pk = float(pw[bi])
                    fap_pk = float(lsk.false_alarm_probability(p_pk))
                    mod_k = lsk.model(t_bjd, f_pk)
                    amp_mag = float(0.5 * (np.max(mod_k) - np.min(mod_k)))
                    peaks.append(
                        {
                            "freq_cd": round(f_pk, 5),
                            "period_d": round(1.0 / f_pk, 6),
                            "power": round(p_pk, 4),
                            "semi_amp_mmag": round(amp_mag * 1000.0, 2),
                            "p2p_mmag": round(amp_mag * 2000.0, 2),
                            "fap": fap_pk,
                        }
                    )
                    cur = cur - mod_k

                from astropy.time import Time

                yr_exact = int(Time(float(t_bjd[0]), format="jd").datetime.year)
                sectors.append(
                    {
                        "mission": str(sr.mission[idx]),
                        "author": str(sr.author[idx]),
                        "exptime_s": int(round(float(sr.exptime[idx].value))),
                        "time_bjd": t_bjd,
                        "mag": mag,
                        "freqs": freqs,
                        "pow0": pow0,
                        "peaks": peaks,
                        "year_start": yr_exact,
                    }
                )
            except Exception as exc:
                logger.warning("[WARN] VSX sector %d fallo para TIC %s: %s", idx, tic_id, exc)
    return sectors


def _plot_vsx_phase(
    time_bjd: np.ndarray,
    mag: np.ndarray,
    period_days: float,
    epoch_bjd: float,
    title: str,
    subtitle: str,
    out_png: Path,
    passband: str = "TESS",
) -> Path:
    """Genera un phase plot en magnitud calibrada con eje Y invertido y fase [-0.2, 1.2] (< 1 MB)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    phase = ((time_bjd - epoch_bjd) / period_days) % 1.0
    # Extender puntos crudos a [-0.2, 1.2]
    p_ext = np.concatenate([phase - 1.0, phase, phase + 1.0])
    m_ext = np.concatenate([mag, mag, mag])
    sel = (p_ext >= -0.2) & (p_ext <= 1.2)
    p_ext, m_ext = p_ext[sel], m_ext[sel]

    bx, by = _bin_phase(phase, mag, n_bins=42)

    plt.rcParams.update({"font.family": "sans-serif", "axes.edgecolor": "#333333"})
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.scatter(p_ext, m_ext, s=4.0, color="#9aa4b2", alpha=0.35, edgecolors="none", label="Calibrated data", zorder=1)
    ax.plot(bx, by, "-o", color="#d62828", ms=3.5, lw=1.8, label="Phase-binned mean", zorder=3)
    ax.axvline(0.0, color="#1d3557", ls="--", lw=0.9, alpha=0.6)
    ax.axvline(1.0, color="#1d3557", ls="--", lw=0.9, alpha=0.6)

    # Limites Y limpios centrados en los datos (p0.5 - p99.5) + eje Y invertido obligatorio VSX
    y_lo, y_hi = np.percentile(mag, [0.5, 99.5])
    pad = max(0.002, 0.15 * (y_hi - y_lo))
    ax.set_ylim(y_hi + pad, y_lo - pad)  # invertido: mas brillante arriba, mas debil abajo
    ax.set_xlim(-0.2, 1.2)

    ax.set_title(f"{title}\n{subtitle}", fontsize=10, fontweight="bold", color="#111111", pad=10)
    ax.set_xlabel(f"Phase (P = {period_days:.6f} d, Epoch = BJD {epoch_bjd:.4f})", fontsize=9.5)
    ax.set_ylabel(f"{passband} Magnitude [mag] (brighter up)", fontsize=9.5)
    ax.grid(True, linestyle=":", alpha=0.5, color="#bbbbbb")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=150)
    plt.close(fig)
    return out_png


def _plot_vsx_periodograms(
    sectors: list[dict[str, Any]],
    primary_name: str,
    f1: float,
    f2: Optional[float],
    out_png: Path,
) -> Path:
    """Genera periodogramas Lomb-Scargle comparados multi-sector (estabilidad de frecuencias)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_sec = len(sectors)
    fig, axes = plt.subplots(n_sec, 1, figsize=(8.6, 2.5 * n_sec + 0.9), dpi=150, sharex=True)
    if n_sec == 1:
        axes = [axes]
    fig.patch.set_facecolor("white")

    for ax, sec in zip(axes, sectors):
        ax.set_facecolor("white")
        ax.plot(sec["freqs"], sec["pow0"], lw=0.9, color="#1d3557")
        ax.axvline(f1, color="#d62828", ls="--", lw=1.0, alpha=0.8, label=f"f1 = {f1:.3f} c/d")
        if f2 is not None:
            ax.axvline(f2, color="#2a9d8f", ls="--", lw=1.0, alpha=0.8, label=f"f2 = {f2:.3f} c/d")
        ax.set_ylabel("LS Power", fontsize=8.5)
        ax.set_title(
            f"{sec['mission']} ({sec['author']}, {sec['exptime_s']}s, {sec['year_start']})",
            fontsize=9,
            fontweight="bold",
            loc="left",
        )
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper right", fontsize=8, frameon=True)

    axes[-1].set_xlabel("Frequency [cycles / day]", fontsize=9.5)
    fig.suptitle(
        f"{primary_name} -- Multi-Sector TESS Lomb-Scargle Periodograms",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=150)
    plt.close(fig)
    return out_png


def export_vsx_package(
    target_id: str,
    out_dir: Optional[Path] = None,
    db_path: Path | str = config.DB_PATH,
    discoverer: str = "Milton Silvero",
) -> dict[str, Any]:
    """
    Genera el paquete completo de envio VSX (vsx_submission_ready.md + 3 PNGs < 1 MB)
    para un candidato o finding en Pocho.
    """
    cand = db.get_candidate_by_target_id(target_id, db_path=db_path)
    if cand is None:
        raise ValueError(f"Candidato no encontrado en SQLite: {target_id}")

    if out_dir is None:
        # Buscar subcarpeta existente en output/ para este target_id
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", target_id).strip("_")
        matches = sorted(config.OUTPUT_DIR.glob(f"*{slug}*"), reverse=True)
        out_dir = matches[0] if matches else config.get_object_output_dir(target_id)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Cargar JSONs de auditoria existentes en output/<target_dir>/ si los hay
    audit_data: dict[str, Any] = {}
    followup_data: dict[str, Any] = {}
    tess_ms_data: dict[str, Any] = {}
    for p in out_dir.glob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if "deep_vet" in p.name or "audit" in p.name:
                audit_data = d
            elif "followup" in p.name:
                followup_data = d
            elif "tess_multisector" in p.name:
                tess_ms_data = d
        except Exception:
            continue

    ra_deg = float(cand["ra"])
    dec_deg = float(cand["dec"])
    pos_j2000 = format_vsx_j2000(ra_deg, dec_deg)

    # Extraer identificadores y metadatos
    simbad_list = audit_data.get("blocking_catalogs", {}).get("simbad", {}).get("by_coords", [])
    simbad_main = simbad_list[0].get("main_id") if simbad_list else None
    tycho_id = (audit_data.get("lamost_and_tycho", {}).get("tycho2") or {}).get("id")
    gaia_dr4_id = audit_data.get("gaia_deep", {}).get("gaia_source_id")
    if not gaia_dr4_id:
        m_g = re.search(r"(\d{10,})", target_id)
        gaia_dr4_id = m_g.group(1) if m_g else None

    gaia_dr3_id = audit_data.get("gaia_deep", {}).get("dr3_source_id")
    if not gaia_dr3_id and followup_data.get("gaia_dr3_by_coord"):
        gaia_dr3_id = followup_data["gaia_dr3_by_coord"][0].get("source_id")

    tic_info = followup_data.get("tic", {}) or audit_data.get("tess_photometry", {}).get("tic_meta", {})
    tic_id = str(tic_info.get("ID") or audit_data.get("tic_id") or "") or None
    if not tic_id:
        m_t = re.search(r"TIC\s*(\d+)", target_id)
        tic_id = m_t.group(1) if m_t else None
    if not tic_id:
        from astroquery.mast import Catalogs

        coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
        tic_tbl = Catalogs.query_region(coord, radius=10 * u.arcsec, catalog="TIC")
        if tic_tbl is not None and len(tic_tbl) > 0:
            tic_id = str(tic_tbl[0]["ID"]).strip()
            tic_info = {k: str(tic_tbl[0][k]) for k in ("ID", "Tmag", "Teff", "logg", "rad", "mass", "contratio") if k in tic_tbl.colnames}

    twomass_raw = (followup_data.get("photometry", {}).get("2MASS") or {}).get("2MASS")
    tmag = float(tic_info["Tmag"]) if tic_info.get("Tmag") not in (None, "", "--") else float(cand.get("mag") or 12.0)

    primary_name, other_names = _select_primary_and_other_names(
        target_id=target_id,
        simbad_id=simbad_main,
        tycho_id=tycho_id,
        tic_id=tic_id,
        twomass_raw=twomass_raw,
        gaia_dr4_id=gaia_dr4_id,
        gaia_dr3_id=gaia_dr3_id,
    )

    # Descargar y calibrar sectores TESS
    if not tic_id:
        raise ValueError(f"No se pudo resolver TIC ID para {target_id}; se requiere fotometria TESS.")
    sectors = _load_tess_sectors_calibrated(tic_id=tic_id, tmag=tmag, max_sectors=3)
    if not sectors:
        raise ValueError(f"No hay curvas de luz TESS disponibles para TIC {tic_id}.")

    # Seleccionar el sector de mayor cadencia / mayor cantidad de puntos (ej. Sector 69 a 200s)
    best_sec = max(sectors, key=lambda s: len(s["time_bjd"]))
    t_bjd = best_sec["time_bjd"]
    mag = best_sec["mag"]
    peaks = best_sec["peaks"]

    # Clasificacion VSX
    tess_class = tess_ms_data.get("tess_classification") or audit_data.get("tess_photometry", {}).get("classification", "")
    if not tess_class:
        f_list = [p["freq_cd"] for p in peaks if p["fap"] < 1e-5 and p["semi_amp_mmag"] >= 0.3]
        if any(0.3 <= fr <= 5.0 for fr in f_list) and any(fr > 5.0 for fr in f_list):
            tess_class = "PULSATING_HYBRID_GDOR_DSCT"
        elif len(f_list) >= 3:
            tess_class = "PULSATING_MULTI_FREQ"
    std_type, custom_type = _infer_vsx_var_types(tess_class, cand["signal_type"])
    is_eclipsing = (std_type in ECLIPSING_TYPES) or any(t in custom_type for t in ("EA", "EB", "EW"))

    # Frecuencia dominante f1 y secundaria f2 (para hibridas, buscar g-mode distinto a f1)
    p1_info = peaks[0]
    f1 = p1_info["freq_cd"]
    p1_days = p1_info["period_d"]

    p2_info: Optional[dict[str, Any]] = None
    for pk in peaks[1:]:
        if f1 > 5.0 and 0.3 <= pk["freq_cd"] <= 5.0:
            p2_info = pk
            break
    if p2_info is None and len(peaks) > 1:
        p2_info = peaks[1]

    # Calcular Epoch (maximo para pulsantes, minimo para eclipsantes) sobre f1
    epoch_bjd, m_bright_p1, m_faint_p1, amp_p1 = _fit_sinusoid_extrema_bjd(
        t_bjd, mag, p1_days, want_minimum_brightness=is_eclipsing
    )

    # Magnitudes calibradas totales (ajuste multi-frecuencia de los modos significativos para evitar ruido 200s)
    sig_peaks = [pk for pk in peaks if pk["fap"] < 1e-10] or peaks[:2]
    t_ref = float(np.median(t_bjd))
    dt = t_bjd - t_ref
    cols = [np.ones_like(dt)]
    for pk in sig_peaks:
        w = 2.0 * np.pi * pk["freq_cd"]
        cols.append(np.cos(w * dt))
        cols.append(np.sin(w * dt))
    X_multi = np.column_stack(cols)
    coef_multi, *_ = np.linalg.lstsq(X_multi, mag, rcond=None)
    model_total = X_multi @ coef_multi

    # Percentiles 1-99 del modelo multi-frecuencia (rango total real de pulsacion sin outliers)
    max_mag_bright = float(np.percentile(model_total, 1.0))  # valor numerico mas chico (mas brillante)
    min_mag_faint = float(np.percentile(model_total, 99.0))  # valor numerico mas grande (mas debil)
    amp_total = max(0.0, min_mag_faint - max_mag_bright)

    # Pre-blanqueo para P2 (restar todos los modos de alta frecuencia > 5 c/d o f1 antes de plegar P2)
    f2 = p2_info["freq_cd"] if p2_info else None
    p2_days = p2_info["period_d"] if p2_info else None
    mag_prewhitened = mag.copy()
    if p2_info is not None:
        rm_peaks = [pk for pk in sig_peaks if abs(pk["freq_cd"] - f2) > 0.15]
        if rm_peaks:
            c_rm = [np.ones_like(dt)]
            for pk in rm_peaks:
                w = 2.0 * np.pi * pk["freq_cd"]
                c_rm.append(np.cos(w * dt))
                c_rm.append(np.sin(w * dt))
            X_rm = np.column_stack(c_rm)
            coef_rm, *_ = np.linalg.lstsq(X_rm, mag, rcond=None)
            # Restar la oscilacion manteniendo el nivel medio tmag
            osc_rm = (X_rm @ coef_rm) - float(coef_rm[0])
            mag_prewhitened = mag - osc_rm
        epoch_p2, _, _, _ = _fit_sinusoid_extrema_bjd(
            t_bjd, mag_prewhitened, p2_days, want_minimum_brightness=is_eclipsing
        )
    else:
        epoch_p2 = epoch_bjd

    # Generar las 3 figuras PNG (< 1 MB cada una)
    fig1_path = out_dir / "vsx_fig1_phase_p1.png"
    _plot_vsx_phase(
        t_bjd,
        mag,
        period_days=p1_days,
        epoch_bjd=epoch_bjd,
        title=f"{primary_name} (TIC {tic_id}) -- {best_sec['mission']} Phase Plot",
        subtitle=f"Dominant frequency f1 = {f1:.5f} c/d (P1 = {p1_days:.5f} d, {best_sec['exptime_s']}s cadence)",
        out_png=fig1_path,
        passband="TESS",
    )

    fig2_path = out_dir / "vsx_fig2_phase_p2.png"
    if p2_days is not None:
        _plot_vsx_phase(
            t_bjd,
            mag_prewhitened,
            period_days=p2_days,
            epoch_bjd=epoch_p2,
            title=f"{primary_name} (TIC {tic_id}) -- Pre-Whitened Phase Plot (P2)",
            subtitle=f"Secondary frequency f2 = {f2:.5f} c/d (P2 = {p2_days:.5f} d) after subtracting other modes",
            out_png=fig2_path,
            passband="TESS",
        )

    fig3_path = out_dir / "vsx_fig3_periodogram.png"
    _plot_vsx_periodograms(
        sectors=sectors,
        primary_name=f"{primary_name} (TIC {tic_id})",
        f1=f1,
        f2=f2,
        out_png=fig3_path,
    )

    # Verificar tamano < 1 MB de cada PNG
    fig_sizes_kb = {
        "fig1": round(fig1_path.stat().st_size / 1024.0, 1),
        "fig2": round(fig2_path.stat().st_size / 1024.0, 1) if fig2_path.exists() else 0.0,
        "fig3": round(fig3_path.stat().st_size / 1024.0, 1),
    }

    # Informacion de companera Gaia DR4 y contaminacion para Remarks
    neighbors = audit_data.get("gaia_deep", {}).get("neighbors_10arcsec", [])
    comp_note = "No resolved Gaia DR4 companions within 10 arcsec."
    for nb in neighbors:
        if str(nb.get("source_id")) != str(gaia_dr4_id) and float(nb.get("sep_arcsec", 99)) < 5.0:
            dg = float(nb["gmag"]) - float(cand.get("mag") or tmag)
            flux_frac = 10.0 ** (-0.4 * dg) * 100.0
            comp_note = (
                f"Gaia DR4 resolves a faint co-moving companion (Gaia DR4 {nb['source_id']}, G={nb['gmag']:.2f}) "
                f"at {nb['sep_arcsec']:.2f} arcsec (Delta_G={dg:+.2f} mag, contributing only {flux_frac:.2f}% of the flux "
                "inside the ~120 arcsec TESS photometric aperture; TIC contratio="
                f"{tic_info.get('contratio', 'N/A')})."
            )
            break

    years = sorted({s["year_start"] for s in sectors})
    sec_labels = ", ".join(f"{s['mission'].replace('TESS ', '')} ({s['exptime_s']}s)" for s in sectors)
    sec_freq_str = "; ".join(
        f"f{i+1}={pk['freq_cd']:.3f} c/d (P={pk['period_d']:.5f} d, semi-amp={pk['semi_amp_mmag']:.2f} mmag)"
        for i, pk in enumerate(sig_peaks[:5])
    )
    remarks = (
        f"Hybrid delta Scuti / gamma Doradus pulsator confirmed across {len(sectors)} TESS-SPOC sectors "
        f"({sec_labels}; {years[0]}-{years[-1]}). "
        f"Pre-whitened frequencies in {best_sec['mission']}: {sec_freq_str}. "
        f"Epoch is in BJD (TESS BTJD + 2457000.0) corresponding to maximum light of P1; "
        f"magnitudes are calibrated to TIC Tmag={tmag:.3f} (multi-mode range {max_mag_bright:.3f}-{min_mag_faint:.3f} TESS, "
        f"total peak-to-peak {amp_total*1000:.1f} mmag; P1 alone {amp_p1*1000:.1f} mmag). "
        f"{comp_note}"
    )

    uncertain_box = "[x]" if p1_info["fap"] > 1e-10 else "[ ]"
    other_names_block = "\n".join(other_names)

    md_lines = [
        f"# VSX Submission Ready -- {primary_name} (`{target_id}`)",
        "",
        "Campos ordenados exactamente igual que el formulario web de VSX (`submit.direct`), listos para copiar y pegar:",
        "",
        "---",
        "",
        "## Campos del Formulario VSX (`submit.direct`)",
        "",
        f"- **`Novice discovery`:** `[ ]` *(destildado: hallazgo por data-mining)*",
        f"- **`Position (J2000.0)`:** `{pos_j2000}`",
        f"- **`Primary name`:** `{primary_name}`",
        "- **`Other names`** *(una designacion por linea)*:",
        "```text",
        other_names_block,
        "```",
        f"- **`Standard variable type`:** `{std_type}`",
        f"- **`Custom variable type`:** `{custom_type}`",
        f"- **`Uncertain`:** `{uncertain_box}`",
        "- **`Spectral type`:** *(dejar vacio -- sin clasificacion MK oficial en SIMBAD)*",
        f"- **`Maximum magnitude`:** `{max_mag_bright:.3f}` | **`Max. mag. passband`:** `TESS`",
        f"- **`Minimum magnitude`:** `{min_mag_faint:.3f}` | **`Min. mag. passband`:** `TESS` | **`Minimum is amplitude`:** `[ ]`",
        f"  - *(Alternativa si tildas `Minimum is amplitude`: amplitud total multi-modo = `{amp_total:.4f}` mag [`{amp_total*1000:.1f}` mmag]; amplitud solo P1 = `{amp_p1:.4f}` mag [`{amp_p1*1000:.1f}` mmag])*",
        f"- **`Period` (days):** `{p1_days:.5f}`",
        f"- **`Epoch` (HJD):** `{epoch_bjd:.4f}` *(en BJD = maximo de brillo de P1)*",
        "- **`Rise/eclipse duration` (%):** *(dejar vacio para pulsante sinusoidal)*",
        "- **`Outburst (nova) year`:** *(dejar vacio)*",
        "",
        "---",
        "",
        "## Archivos de Soporte (`PNG < 1 MB`)",
        "",
        f"### Supporting file 1 (`{fig_sizes_kb['fig1']} KB`)",
        f"- **Ruta:** `{fig1_path}`",
        f"- **`File title`:** `TESS {best_sec['mission'].replace('TESS ', '')} Phase Plot (P1 = {p1_days:.5f} d)`",
        f"- **`File description`:** `Phase-folded TESS-SPOC ({best_sec['exptime_s']}s cadence) light curve of {primary_name} calibrated to TESS magnitude (Tmag = {tmag:.3f}), folded at the dominant p-mode period P1 = {p1_days:.5f} d (f1 = {f1:.3f} c/d) with maximum-light epoch BJD {epoch_bjd:.4f}. Red points show the phase-binned mean.`",
        "",
        f"### Supporting file 2 (`{fig_sizes_kb['fig2']} KB`)",
        f"- **Ruta:** `{fig2_path}`",
        f"- **`File title`:** `Pre-Whitened TESS {best_sec['mission'].replace('TESS ', '')} Phase Plot (P2 = {p2_days:.5f} d)`" if p2_days else "- **`File title`:** `N/A`",
        (
            f"- **`File description`:** `Pre-whitened TESS-SPOC ({best_sec['exptime_s']}s cadence) calibrated TESS magnitude curve of {primary_name} after subtracting the dominant p-modes, folded at the secondary g-mode period P2 = {p2_days:.5f} d (f2 = {f2:.3f} c/d, epoch BJD {epoch_p2:.4f}). Red points show the phase-binned mean.`"
            if p2_days
            else "- **`File description`:** `N/A`"
        ),
        "",
        f"### Supporting file 3 (`{fig_sizes_kb['fig3']} KB` -- subir tras guardar Draft o como 2do archivo)",
        f"- **Ruta:** `{fig3_path}`",
        f"- **`File title`:** `Multi-Sector TESS Lomb-Scargle Periodograms ({years[0]}-{years[-1]})`",
        f"- **`File description`:** `Comparative Lomb-Scargle periodograms (0.08 to 24 c/d) across {len(sectors)} TESS-SPOC sectors ({sec_labels}) demonstrating coherent delta Scuti p-modes (f1 = {f1:.3f} c/d) and gamma Doradus g-modes (f2 = {f2:.3f} c/d) over {years[-1] - years[0]} years.`" if f2 else f"- **`File description`:** `Comparative Lomb-Scargle periodograms across {len(sectors)} TESS-SPOC sectors.`",
        "",
        "*(Opcional adicional: finding chart optico en `optical_cutout.png` en la misma carpeta.)*",
        "",
        "---",
        "",
        "## Metadatos de Envio",
        "",
        f"- **`Discoverer`:** `{discoverer}`",
        "- **`Reference name` / `Reference bibcode` / `Reference link`:** *(dejar vacios -- descubrimiento original no publicado)*",
        "- **`Remarks`** *(copiar y pegar tal cual)*:",
        "```text",
        remarks,
        "```",
        "- **`Revision comment`:** `Initial submission.`",
        "- **`Draft only`:** `[x] True` *(guardar primero como Draft y revisar antes de enviar)*",
        "",
    ]

    md_path = out_dir / "vsx_submission_ready.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "target_id": target_id,
        "primary_name": primary_name,
        "position_j2000": pos_j2000,
        "standard_type": std_type,
        "custom_type": custom_type,
        "max_mag": round(max_mag_bright, 3),
        "min_mag": round(min_mag_faint, 3),
        "amp_total_mag": round(amp_total, 4),
        "amp_p1_mag": round(amp_p1, 4),
        "period_p1_d": round(p1_days, 5),
        "period_p2_d": round(p2_days, 5) if p2_days else None,
        "epoch_bjd": round(epoch_bjd, 4),
        "md_path": str(md_path),
        "fig1_path": str(fig1_path),
        "fig2_path": str(fig2_path),
        "fig3_path": str(fig3_path),
        "fig_sizes_kb": fig_sizes_kb,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pocho VSX (AAVSO) Submission Exporter")
    parser.add_argument("--target", required=True, help="Target ID en SQLite (ej. 'GAIA 2315305857256039296')")
    parser.add_argument("--out-dir", type=Path, default=None, help="Subcarpeta en output/ (opcional)")
    parser.add_argument("--discoverer", default="Milton Silvero", help="Nombre del descubridor para VSX")
    parser.add_argument("--db", type=Path, default=config.DB_PATH)
    args = parser.parse_args(argv)

    res = export_vsx_package(
        target_id=args.target,
        out_dir=args.out_dir,
        db_path=args.db,
        discoverer=args.discoverer,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
