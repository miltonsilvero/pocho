"""
Plan A+: Escáner Exclusivo de Exoplanetas en Tránsito (TESS + Pre-filtro Gaia DR4).

Aplica el mismo rigor científico y trazabilidad que Plan B+ al dominio de tránsitos:
  1. Pre-selección TIC + cono batch en Gaia DR4 (`RUWE < 1.4`, `IPD <= 5%`, `R_* <= 2.0 R_sun`)
     para descartar binarias/blends antes de descargar curvas TESS.
  2. Descarga temporal en `/tmp` (cero `.fits` permanentes), detrending conservador de tránsitos,
     BLS de alta resolución (0.5-20 d) + detector de tránsito único (monotránsito).
  3. Filtros físicos rápidos: `R_p <= 22 R_earth`, forma U vs V, test odd/even,
     ausencia de eclipse secundario en fase 0.5 y chequeo de modulación elipsoidal.
  4. Pre-cruce `NO_PRIOR_HIT` contra NASA Exoplanet Archive, ExoFOP-TESS (TOI/CTOI),
     Gaia DR4 exoplanets/EBs y VSX.
  5. Guarda sobrevivientes limpios en la cola general de `[2] AUDIT` con `source = "EXOPLANET"`
     y registra `scan_runs` con `n_stars_examined`, `expected_random_fp` y provenance SHA-256.
"""

from __future__ import annotations

import math
import re
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

import lightkurve as lk
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.timeseries import BoxLeastSquares
from astroquery.mast import Catalogs

import config
import db
from pipelines.crossmatch import check_official_catalogs
from utils.net import get_logger, rate_limit_pause
from utils.provenance import (
    collect_environment_provenance,
    compute_expected_random_fp,
    retry_remote_query,
    sha256_payload,
)

logger = get_logger("pocho.exoplanet")

RSUN_TO_REARTH = 109.076
REARTH_TO_RJUP = 1.0 / 11.209
AU_IN_RSUN = 215.032


def _sf(val: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        s = str(val).strip()
        if not s or s in ("None", "nan", "NaN", "--", "N/A", "masked"):
            return default
        f = float(s)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def detrend_biweight_slider(
    time_arr: np.ndarray,
    flux_arr: np.ndarray,
    window_days: float = 1.0,
    c_val: float = 5.0,
    n_iter: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Filtro Tukey Biweight deslizante en tiempo (estilo Wotan; Hippke et al. 2019) en NumPy puro.
    Preserva transitos profundos sin sobre-aplanarlos porque los puntos negativos de transito
    reciben peso nulo tras las iteraciones biweight.
    """
    t = np.asarray(time_arr, dtype=float)
    f = np.asarray(flux_arr, dtype=float)
    n = len(t)
    if n < 20:
        return f / (float(np.nanmedian(f)) or 1.0), np.ones_like(f)

    half_w = 0.5 * max(0.15, float(window_days))
    # Submuestrear nodos cada ~0.04 d para velocidad O(N) y luego interpolar linealmente
    step_d = max(0.03, min(0.12, half_w / 8.0))
    t_nodes = np.arange(float(t[0]), float(t[-1]) + step_d, step_d)
    if len(t_nodes) < 4:
        t_nodes = np.linspace(float(t[0]), float(t[-1]), 4)

    trend_nodes = np.empty(len(t_nodes), dtype=float)
    left_i = np.searchsorted(t, t_nodes - half_w, side="left")
    right_i = np.searchsorted(t, t_nodes + half_w, side="right")
    global_med = float(np.nanmedian(f)) or 1.0

    for k in range(len(t_nodes)):
        lo, hi = int(left_i[k]), int(right_i[k])
        if hi - lo < 5:
            trend_nodes[k] = global_med
            continue
        seg = f[lo:hi]
        m = float(np.nanmedian(seg))
        mad = float(np.nanmedian(np.abs(seg - m))) * 1.4826
        if mad <= 1e-8:
            trend_nodes[k] = m
            continue
        for _ in range(n_iter):
            u = (seg - m) / (c_val * mad)
            w = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
            w_sum = float(np.sum(w))
            if w_sum <= 1e-12:
                break
            m = float(np.sum(w * seg) / w_sum)
        trend_nodes[k] = m if (math.isfinite(m) and m > 0.1 * global_med) else global_med

    trend = np.interp(t, t_nodes, trend_nodes)
    trend = np.where(trend > 0.1 * global_med, trend, global_med)
    return f / trend, trend


def detrend_multi_window_biweight(
    time_arr: np.ndarray,
    flux_arr: np.ndarray,
    windows_days: tuple[float, ...] = (0.5, 1.0, 2.0),
) -> tuple[np.ndarray, float]:
    """
    Detrending multi-escala (0.5 d, 1.0 d, 2.0 d) estilo Wotan/SHERLOCK:
    evalua cada ventana biweight y conserva la que maximiza el contraste de transito
    (profundidad de dips coherentes / dispersion robusta OOT) sin deformar transitos largos.
    """
    t = np.asarray(time_arr, dtype=float)
    f = np.asarray(flux_arr, dtype=float)
    if len(t) < 40:
        med = float(np.nanmedian(f)) or 1.0
        return f / med, 1.0

    dt = float(np.nanmedian(np.diff(np.sort(t))))
    win_pts = max(3, min(18, int(round(0.10 / max(dt, 1e-3)))))
    best_flat = None
    best_w = 1.0
    best_score = -1.0

    for w_d in windows_days:
        flat, _ = detrend_biweight_slider(t, f, window_days=w_d)
        med = float(np.nanmedian(flat)) or 1.0
        mad = max(1e-5, float(np.nanmedian(np.abs(flat - med))) * 1.4826)
        if len(flat) > win_pts * 2:
            cs = np.cumsum(np.insert(1.0 - flat, 0, 0.0))
            d_roll = (cs[win_pts:] - cs[:-win_pts]) / win_pts
            p995 = float(np.nanpercentile(d_roll, 99.5))
        else:
            p995 = 0.0
        # Penalizar ligeramente ventanas muy cortas (0.5d) si no mejoran S/N significativamente
        snr_proxy = (max(0.0, p995) / mad) * (0.94 if w_d < 0.75 else 1.0)
        if snr_proxy > best_score or best_flat is None:
            best_score = snr_proxy
            best_flat = flat
            best_w = float(w_d)

    return best_flat, best_w


def compute_planet_physical_params(
    *,
    depth_frac: float,
    period_days: Optional[float],
    r_star_rsun: float,
    teff_k: float,
    m_star_msun: Optional[float] = None,
    dilution_factor: float = 1.0,
) -> dict[str, Any]:
    """Deriva R_p corregido por dilucion (R_earth / R_Jup), semieje a [UA], T_eq [K], insolacion y Zona Habitable."""
    r_star = max(0.15, float(r_star_rsun))
    teff = max(2600.0, float(teff_k))
    m_star = float(m_star_msun) if (m_star_msun and m_star_msun > 0.08) else max(0.12, min(2.2, r_star ** 0.85))
    dil = max(1.0, float(dilution_factor or 1.0))
    depth = max(1e-6, float(depth_frac) * dil)

    rp_rstar = math.sqrt(depth)
    rp_rearth = rp_rstar * r_star * RSUN_TO_REARTH
    rp_rjup = rp_rearth * REARTH_TO_RJUP

    a_au: Optional[float] = None
    teq_k: Optional[float] = None
    insol_earth: Optional[float] = None
    in_hz = False

    if period_days is not None and period_days > 0:
        p_yr = float(period_days) / 365.25
        a_au = (m_star * (p_yr ** 2)) ** (1.0 / 3.0)
        a_rsun = max(1.2 * r_star, a_au * AU_IN_RSUN)
        # Albedo de Bond A_B = 0.3, redistribucion completa f = 0.25 -> factor ~ 0.915 * sqrt(R*/(2a))
        teq_k = teff * ((1.0 - 0.3) ** 0.25) * math.sqrt(r_star / (2.0 * a_rsun))
        l_star_lsun = (r_star ** 2) * ((teff / 5778.0) ** 4)
        insol_earth = l_star_lsun / max(1e-6, a_au ** 2)
        in_hz = 0.25 <= insol_earth <= 1.75

    return {
        "rp_rstar": round(rp_rstar, 5),
        "rp_rearth": round(rp_rearth, 2),
        "rp_rjup": round(rp_rjup, 3),
        "dilution_factor": round(dil, 4),
        "depth_corrected_ppm": round(depth * 1e6, 1),
        "a_au": round(a_au, 4) if a_au is not None else None,
        "teq_k": round(teq_k, 1) if teq_k is not None else None,
        "insol_earth": round(insol_earth, 2) if insol_earth is not None else None,
        "in_habitable_zone": bool(in_hz),
    }


def analyze_transit_morphology(
    time_arr: np.ndarray,
    flux_arr: np.ndarray,
    period_days: float,
    t0: float,
    duration_days: float,
    depth_frac: float,
) -> dict[str, Any]:
    """
    Ejecuta pruebas fisicas de morfologia de transito:
      - U-shape vs V-shape (flat_bottom_ratio)
      - Odd vs Even (par/impar) en sigmas
      - Eclipse secundario en fase 0.5
      - Modulacion elipsoidal fuera de transito (fase 2*phi)
      - Conteo de transitos observados
    """
    t = np.asarray(time_arr, dtype=float)
    f = np.asarray(flux_arr, dtype=float)
    med = float(np.nanmedian(f))
    if med <= 0:
        med = 1.0
    fn = f / med
    depth = max(1e-5, float(depth_frac))

    # Fase centrada en 0 en [-0.5, 0.5]
    phase = ((t - t0 + 0.5 * period_days) % period_days) / period_days - 0.5
    half_dur_ph = min(0.22, max(0.003, 0.5 * duration_days / period_days))

    in_tr = np.abs(phase) <= half_dur_ph
    out_tr = (np.abs(phase) >= max(half_dur_ph * 2.2, 0.05)) & (np.abs(phase - 0.5) >= 0.05) & (np.abs(phase + 0.5) >= 0.05)
    oot_std = float(np.nanstd(fn[out_tr])) if np.sum(out_tr) >= 20 else float(np.nanstd(fn))
    oot_std = max(oot_std, 1e-5)

    # Conteo de epocas de transito con puntos dentro del transito
    epoch_idx = np.round((t[in_tr] - t0) / period_days).astype(int) if np.any(in_tr) else np.array([], dtype=int)
    unique_epochs = sorted(set(epoch_idx.tolist()))
    n_transits = len(unique_epochs)

    # 1. Odd vs Even
    odd_depths, even_depths = [], []
    if np.any(in_tr):
        for ep in unique_epochs:
            m_ep = in_tr & (np.round((t - t0) / period_days).astype(int) == ep)
            if np.sum(m_ep) >= 2:
                d_ep = 1.0 - float(np.nanmedian(fn[m_ep]))
                if ep % 2 == 0:
                    even_depths.append(d_ep)
                else:
                    odd_depths.append(d_ep)
    if odd_depths and even_depths:
        d_odd = float(np.mean(odd_depths))
        d_even = float(np.mean(even_depths))
        err_odd = oot_std / math.sqrt(max(1, len(odd_depths) * 3))
        err_even = oot_std / math.sqrt(max(1, len(even_depths) * 3))
        odd_even_sigma = abs(d_odd - d_even) / max(1e-6, math.hypot(err_odd, err_even))
        odd_even_diff = abs(d_odd - d_even) / max(depth, 1e-5)
    else:
        d_odd = depth
        d_even = depth
        odd_even_sigma = 0.0
        odd_even_diff = 0.0

    # 2. Eclipse secundario en fase +-0.5 + barrido de eclipse secundario excentrico (0.15..0.85)
    sec_mask = (np.abs(phase - 0.5) <= half_dur_ph) | (np.abs(phase + 0.5) <= half_dur_ph)
    if np.sum(sec_mask) >= 3:
        sec_depth = max(0.0, 1.0 - float(np.nanmedian(fn[sec_mask])))
        sec_err = oot_std / math.sqrt(float(np.sum(sec_mask)))
        secondary_snr = sec_depth / max(sec_err, 1e-6)
    else:
        sec_depth = 0.0
        secondary_snr = 0.0

    # Barrido excentrico: fase en [0, 1), excluir ventana primaria [0..0.12] y [0.88..1.0]
    ph01 = ((t - t0) % period_days) / period_days
    ecc_sec_snr = 0.0
    ecc_sec_phase = 0.5
    ecc_sec_depth = 0.0
    if int(np.sum(out_tr)) >= 30:
        grid_ph = np.linspace(0.15, 0.85, 71)
        for phi_c in grid_ph:
            m_ec = np.abs(ph01 - phi_c) <= half_dur_ph
            n_ec = int(np.sum(m_ec))
            if n_ec >= 4:
                d_ec = max(0.0, 1.0 - float(np.nanmedian(fn[m_ec])))
                snr_ec = d_ec / max(oot_std / math.sqrt(n_ec), 1e-6)
                if snr_ec > ecc_sec_snr:
                    ecc_sec_snr = snr_ec
                    ecc_sec_phase = float(phi_c)
                    ecc_sec_depth = d_ec

    # 3. Forma U vs V + estimador trapezoidal T23/T14 y parametro de impacto b
    if np.sum(in_tr) >= 6:
        inner_core = np.abs(phase) <= (0.55 * half_dur_ph)
        wings = (np.abs(phase) > (0.55 * half_dur_ph)) & in_tr
        d_core = max(1e-6, 1.0 - float(np.nanmedian(fn[inner_core]))) if np.any(inner_core) else depth
        d_wing = max(0.0, 1.0 - float(np.nanmedian(fn[wings]))) if np.any(wings) else depth * 0.5
        u_vs_v_ratio = min(1.5, d_wing / max(d_core, 1e-6))
        # Estimacion directa de fraccion plana T23/T14 (puntos en transito con profundidad >= 80% del core)
        deep_pts = np.abs(phase[in_tr])[1.0 - fn[in_tr] >= 0.78 * d_core]
        t23_t14_ratio = float(min(0.98, max(0.0, (float(np.percentile(deep_pts, 85)) / half_dur_ph)))) if len(deep_pts) >= 3 else min(0.95, max(0.0, u_vs_v_ratio))
    else:
        u_vs_v_ratio = 0.65
        t23_t14_ratio = 0.65

    # Parametro de impacto b aproximado desde T23/T14 y R_p/R_* = sqrt(depth)
    k_rp = math.sqrt(depth)
    if t23_t14_ratio > 0.05 and k_rp > 1e-4:
        r2 = t23_t14_ratio ** 2
        num_b = ((1.0 - k_rp) ** 2) - r2 * ((1.0 + k_rp) ** 2)
        den_b = max(1e-6, 1.0 - r2)
        b_sq = max(0.0, num_b / den_b)
        impact_param_b = min(1.15, math.sqrt(b_sq))
    else:
        impact_param_b = 0.95

    shape_class = "U_SHAPE" if u_vs_v_ratio >= 0.55 else ("BORDERLINE" if u_vs_v_ratio >= 0.35 else "V_SHAPE")

    # 4. Modulacion elipsoidal (semiamplitud en 2*pi*2*phase fuera de transito)
    if np.sum(out_tr) >= 30:
        ph_o = phase[out_tr]
        fl_o = fn[out_tr] - 1.0
        c2 = np.cos(4.0 * np.pi * ph_o)
        s2 = np.sin(4.0 * np.pi * ph_o)
        A = np.column_stack([c2, s2, np.ones_like(c2)])
        coef, *_ = np.linalg.lstsq(A, fl_o, rcond=None)
        ellip_amp = float(math.hypot(coef[0], coef[1]))
    else:
        ellip_amp = 0.0
    ellip_to_depth = ellip_amp / max(depth, 1e-5)

    # SNR real del transito acumulado
    n_in = int(np.sum(in_tr))
    transit_snr = (depth / oot_std) * math.sqrt(max(1, n_in))

    # Guardia anti-pulsaciones/manchas estelares: contar cuantos eventos OOT distintos
    # tienen profundidad >= 70% del transito candidato (ej. gamma Dor / delta Sct)
    oot_deep_dips = 0
    if int(np.sum(out_tr)) >= 30 and depth > 0:
        t_o = t[out_tr]
        f_o = fn[out_tr]
        dt_o = float(np.nanmedian(np.diff(np.sort(t_o))))
        w_o = max(3, min(18, int(round(0.10 / max(dt_o, 1e-3)))))
        if len(f_o) > w_o * 2:
            cs_o = np.cumsum(np.insert(1.0 - f_o, 0, 0.0))
            d_roll = (cs_o[w_o:] - cs_o[:-w_o]) / w_o
            t_roll = t_o[w_o // 2 : w_o // 2 + len(d_roll)]
            hits = np.where(d_roll >= 0.70 * depth)[0]
            if len(hits) > 0:
                last_t = -1e9
                for hi in hits:
                    if float(t_roll[hi]) - last_t >= 0.35:
                        oot_deep_dips += 1
                        last_t = float(t_roll[hi])

    return {
        "n_transits": int(n_transits),
        "n_in_transit_pts": n_in,
        "oot_std_ppm": round(oot_std * 1e6, 1),
        "depth_ppm": round(depth * 1e6, 1),
        "transit_snr": round(transit_snr, 2),
        "odd_depth_ppm": round(d_odd * 1e6, 1),
        "even_depth_ppm": round(d_even * 1e6, 1),
        "odd_even_sigma": round(odd_even_sigma, 2),
        "odd_even_diff": round(odd_even_diff, 3),
        "secondary_depth_ppm": round(sec_depth * 1e6, 1),
        "secondary_snr": round(secondary_snr, 2),
        "eccentric_secondary_snr": round(ecc_sec_snr, 2),
        "eccentric_secondary_phase": round(ecc_sec_phase, 3),
        "eccentric_secondary_depth_ppm": round(ecc_sec_depth * 1e6, 1),
        "u_vs_v_ratio": round(u_vs_v_ratio, 3),
        "t23_t14_ratio": round(t23_t14_ratio, 3),
        "impact_param_b": round(impact_param_b, 3),
        "shape_class": shape_class,
        "ellipsoidal_ratio": round(ellip_to_depth, 3),
        "oot_deep_dips": int(oot_deep_dips),
    }


def search_iterative_multiplanet(
    time_arr: np.ndarray,
    flux_arr: np.ndarray,
    primary_period: float,
    primary_t0: float,
    primary_duration: float,
    *,
    max_extra_planets: int = 2,
    min_sde: float = config.EXO_BLS_MIN_SDE,
    min_snr: float = config.EXO_BLS_MIN_SNR,
) -> list[dict[str, Any]]:
    """
    Busqueda iterativa multi-planeta: enmascara los transitos del planeta principal
    (+-1.5 * duracion) y re-ejecuta BLS hasta `max_extra_planets` veces para hallar
    planetas adicionales en el mismo sistema.
    """
    t = np.asarray(time_arr, dtype=float)
    f = np.asarray(flux_arr, dtype=float)
    mask = np.ones(len(t), dtype=bool)
    known = [(primary_period, primary_t0, primary_duration)]
    extras: list[dict[str, Any]] = []

    for _ in range(int(max_extra_planets)):
        for p_k, t0_k, d_k in known:
            if p_k <= 0:
                continue
            ph = ((t - t0_k + 0.5 * p_k) % p_k) - 0.5 * p_k
            mask &= np.abs(ph) > max(0.03, 1.5 * d_k)
        if int(np.sum(mask)) < 80:
            break
        tm, fm = t[mask], f[mask]
        bl = float(tm[-1] - tm[0])
        if bl < 3.0:
            break
        max_p = min(20.0, max(2.0, bl * 0.48))
        bls = BoxLeastSquares(tm, fm)
        pg = bls.power(np.geomspace(0.5, max_p, 2500), np.linspace(0.03, 0.22, 6))
        pw = np.asarray(pg.power, dtype=float)
        if not np.any(np.isfinite(pw)):
            break
        bi = int(np.nanargmax(pw))
        sde = float((pw[bi] - np.nanmedian(pw)) / max(float(np.nanstd(pw)), 1e-9))
        p_new = float(pg.period[bi])
        t0_new = float(pg.transit_time[bi])
        d_new = float(pg.duration[bi])
        dep_new = float(pg.depth[bi])
        if sde < min_sde or dep_new < (config.EXO_MIN_DEPTH_PPM / 1e6):
            break
        m_new = analyze_transit_morphology(tm, fm, p_new, t0_new, d_new, dep_new)
        if m_new["transit_snr"] < min_snr or m_new["n_transits"] < 2 or int(m_new.get("oot_deep_dips", 0)) >= 3:
            break
        extras.append(
            {
                "period_days": round(p_new, 5),
                "t0_btjd": round(t0_new, 5),
                "duration_days": round(d_new, 5),
                "depth_ppm": m_new["depth_ppm"],
                "bls_sde": round(sde, 2),
                "transit_snr": m_new["transit_snr"],
                "n_transits": m_new["n_transits"],
                "shape_class": m_new["shape_class"],
            }
        )
        known.append((p_new, t0_new, d_new))
    return extras


def compute_tess_centroid_shift(
    time: np.ndarray,
    centr1: Optional[np.ndarray],
    centr2: Optional[np.ndarray],
    period_days: float,
    t0: float,
    duration_days: float,
    depth_frac: float,
) -> dict[str, Any]:
    """
    Test de corrimiento de centroide TESS (MOM_CENTR1 / MOM_CENTR2) in-transit vs out-of-transit.
    Resta la mediana local fuera de transito en cada ventana para cancelar deriva orbital/multi-sector.
    Calcula:
      - shift_px, shift_arcsec (1 px TESS = 21.0")
      - shift_sigma (significancia estadistica robusta via MAD)
      - implied_offset_arcsec = shift_arcsec / depth_frac (distancia estimada al eclipsante real)
      - off_target = True si shift_sigma >= 4.0, shift_px >= 0.0015 e implied_offset_arcsec >= 4.0"
    """
    empty = {
        "status": "NO_DATA",
        "n_in": 0,
        "n_out": 0,
        "dc1_px": 0.0,
        "dc2_px": 0.0,
        "shift_px": 0.0,
        "shift_arcsec": 0.0,
        "shift_sigma": 0.0,
        "implied_offset_arcsec": 0.0,
        "off_target": False,
    }
    if centr1 is None or centr2 is None or period_days <= 0 or duration_days <= 0:
        return empty
    t = np.asarray(time, dtype=float)
    c1 = np.asarray(centr1, dtype=float)
    c2 = np.asarray(centr2, dtype=float)
    ok = np.isfinite(t) & np.isfinite(c1) & np.isfinite(c2)
    if int(np.sum(ok)) < 30:
        return empty
    t, c1, c2 = t[ok], c1[ok], c2[ok]

    half_in = max(0.015, 0.45 * duration_days)
    out_lo = max(0.03, 0.75 * duration_days)
    out_hi = max(0.35, min(1.2, 3.0 * duration_days))

    k_min = int(math.floor((float(t.min()) - t0) / period_days)) - 1
    k_max = int(math.ceil((float(t.max()) - t0) / period_days)) + 1
    in_c1_list, in_c2_list = [], []
    out_c1_list, out_c2_list = [], []

    for k in range(k_min, k_max + 1):
        tk = t0 + k * period_days
        dt = np.abs(t - tk)
        in_m = dt <= half_in
        out_m = (dt > out_lo) & (dt <= out_hi)
        if int(np.sum(in_m)) >= 2 and int(np.sum(out_m)) >= 6:
            med1 = float(np.nanmedian(c1[out_m]))
            med2 = float(np.nanmedian(c2[out_m]))
            in_c1_list.append(c1[in_m] - med1)
            in_c2_list.append(c2[in_m] - med2)
            out_c1_list.append(c1[out_m] - med1)
            out_c2_list.append(c2[out_m] - med2)

    if not in_c1_list or not out_c1_list:
        return empty

    in1 = np.concatenate(in_c1_list)
    in2 = np.concatenate(in_c2_list)
    out1 = np.concatenate(out_c1_list)
    out2 = np.concatenate(out_c2_list)
    n_in = int(len(in1))
    n_out = int(len(out1))
    if n_in < 4 or n_out < 12:
        return empty

    dc1 = float(np.nanmedian(in1) - np.nanmedian(out1))
    dc2 = float(np.nanmedian(in2) - np.nanmedian(out2))

    def _rob_sig(arr: np.ndarray) -> float:
        m = float(np.nanmedian(arr))
        mad = float(np.nanmedian(np.abs(arr - m))) * 1.4826
        s = mad if mad > 1e-7 else float(np.nanstd(arr))
        return max(s, 1e-5)

    sig1 = _rob_sig(out1)
    sig2 = _rob_sig(out2)
    scale = math.sqrt(1.0 / n_in + 1.0 / n_out) * 1.253
    err1 = max(sig1 * scale, 1e-6)
    err2 = max(sig2 * scale, 1e-6)

    shift_px = math.hypot(dc1, dc2)
    shift_arcsec = shift_px * 21.0
    shift_sigma = math.hypot(dc1 / err1, dc2 / err2)
    implied_offset_arcsec = shift_arcsec / max(float(depth_frac), 1e-4)
    off_target = bool(
        (shift_sigma >= 4.0 and shift_px >= 0.0015 and implied_offset_arcsec >= 4.0)
        or (shift_sigma >= 3.5 and shift_arcsec >= 1.5)
    )
    return {
        "status": "OK",
        "n_in": n_in,
        "n_out": n_out,
        "dc1_px": round(dc1, 5),
        "dc2_px": round(dc2, 5),
        "shift_px": round(shift_px, 5),
        "shift_arcsec": round(shift_arcsec, 3),
        "shift_sigma": round(shift_sigma, 2),
        "implied_offset_arcsec": round(implied_offset_arcsec, 2),
        "off_target": off_target,
    }


def _detect_single_transit(time_arr: np.ndarray, flux_arr: np.ndarray) -> Optional[dict[str, Any]]:
    """Detector ligero de monotransito (evento unico profundo y simetrico de 1.5-10 h)."""
    t = np.asarray(time_arr, dtype=float)
    f = np.asarray(flux_arr, dtype=float)
    if len(t) < 80:
        return None
    med = float(np.nanmedian(f))
    if med <= 0:
        return None
    fn = f / med
    std = float(np.nanstd(fn))
    if std <= 1e-6:
        return None

    # Buscar ventana deslizante de ~3 horas (~0.125 d) con mayor SNR negativo
    best = None
    dt_med = float(np.nanmedian(np.diff(np.sort(t))))
    if dt_med <= 0 or dt_med > 0.05:
        return None
    win_pts = max(4, min(60, int(round(0.12 / dt_med))))
    if len(fn) < win_pts * 3:
        return None

    # Promedio movil rapido
    cs = np.cumsum(np.insert(1.0 - fn, 0, 0.0))
    win_depths = (cs[win_pts:] - cs[:-win_pts]) / win_pts
    idx = int(np.argmax(win_depths))
    depth = float(win_depths[idx])
    snr = (depth / std) * math.sqrt(win_pts)
    if snr >= 9.0 and (config.EXO_MIN_DEPTH_PPM / 1e6) <= depth <= (config.EXO_MAX_DEPTH_PPM / 1e6):
        t_center = float(np.median(t[idx : idx + win_pts]))
        dur_d = float(t[idx + win_pts - 1] - t[idx])
        # Descartar rampas de borde/downlink TESS: exigir continuo limpio antes y despues del dip
        if (t_center - float(t[0])) < 0.40 or (float(t[-1]) - t_center) < 0.40:
            return None
        left_ok = int(np.sum((t >= t_center - 0.45) & (t <= t_center - max(0.08, dur_d * 0.7))))
        right_ok = int(np.sum((t >= t_center + max(0.08, dur_d * 0.7)) & (t <= t_center + 0.45)))
        if left_ok < 5 or right_ok < 5:
            return None
        # Verificar que no haya un gap > 0.25 d pegado al dip
        near_t = t[(t >= t_center - 0.35) & (t <= t_center + 0.35)]
        if len(near_t) < win_pts + 4 or float(np.max(np.diff(near_t))) > 0.25:
            return None
        if 0.04 <= dur_d <= 0.60:
            best = {
                "t0": t_center,
                "duration_days": dur_d,
                "depth_frac": depth,
                "snr": round(snr, 2),
            }
    return best


def _query_gaia_dr4_clean_map(ra_deg: float, dec_deg: float, radius_deg: float) -> dict[str, Any]:
    """
    Pre-filtro batch en Gaia DR4 para un cono completo: obtiene RUWE e IPD de todas
    las estrellas brillantes del campo en UNA sola consulta ADQL para filtrar blends/binarias
    antes de descargar curvas TESS.
    """
    from astroquery.gaia import Gaia

    adql = (
        f"SELECT TOP 1500 source_id, ra, dec, phot_g_mean_mag, bp_rp, ruwe, "
        f"ipd_frac_high_gof, ipd_gof_harmonic_amplitude, parallax, parallax_over_error, rv_renormalised_gof "
        f"FROM gaiadr4.gaia_source "
        f"WHERE CONTAINS(POINT(ra, dec), CIRCLE({ra_deg:.6f}, {dec_deg:.6f}, {radius_deg:.4f})) = 1 "
        f"AND phot_g_mean_mag BETWEEN 8.0 AND 13.5 "
        f"AND parallax_over_error > 20.0 "
        f"ORDER BY phot_g_mean_mag ASC"
    )

    def _run():
        job = Gaia.launch_job(adql)
        tbl = job.get_results()
        if tbl is None or len(tbl) == 0:
            return None
        rows = []
        for r in tbl:
            gmag = _sf(r["phot_g_mean_mag"])
            plx = _sf(r["parallax"])
            abs_mg = (gmag + 5.0 * math.log10(plx / 100.0)) if (gmag is not None and plx is not None and plx > 0) else None
            rows.append({
                "source_id": str(r["source_id"]),
                "ra": float(r["ra"]),
                "dec": float(r["dec"]),
                "gmag": gmag,
                "bp_rp": _sf(r["bp_rp"]),
                "abs_mg": abs_mg,
                "ruwe": _sf(r["ruwe"]),
                "ipd_hi": _sf(r["ipd_frac_high_gof"], 0.0),
                "ipd_amp": _sf(r["ipd_gof_harmonic_amplitude"], 0.0),
                "parallax": plx,
                "rv_gof": _sf(r["rv_renormalised_gof"]),
            })
        return rows

    res = retry_remote_query(_run, max_attempts=2)
    return {"status": res["status"], "rows": res["data"] or [], "adql": adql, "hash": sha256_payload(res["data"] or [])}


def _match_gaia_row(ra: float, dec: float, gaia_rows: list[dict[str, Any]], max_arcsec: float = 4.0) -> Optional[dict[str, Any]]:
    if not gaia_rows:
        return None
    cos_d = math.cos(math.radians(dec))
    best = None
    best_sep = max_arcsec
    for r in gaia_rows:
        ddec = abs(r["dec"] - dec) * 3600.0
        if ddec > max_arcsec:
            continue
        dra = abs(r["ra"] - ra) * cos_d * 3600.0
        if dra > max_arcsec:
            continue
        sep = math.hypot(dra, ddec)
        if sep < best_sep:
            best_sep = sep
            best = r
    return best


def _build_exo_plot_data(
    time_arr: np.ndarray,
    flux_arr: np.ndarray,
    period_days: float,
    t0: float,
    duration_days: float,
    morph: dict[str, Any],
    phys: dict[str, Any],
    star_meta: dict[str, Any],
) -> dict[str, Any]:
    """Construye plot_data comprimido enfocado en el zoom del transito [-0.15, +0.15]."""
    t = np.asarray(time_arr, dtype=float)
    f = np.asarray(flux_arr, dtype=float)
    med = float(np.nanmedian(f)) or 1.0
    fn = f / med

    step = max(1, len(t) // 450)
    raw_t = [round(float(x), 4) for x in t[::step]]
    raw_f = [round(float(y), 6) for y in fn[::step]]

    phase = ((t - t0 + 0.5 * period_days) % period_days) / period_days - 0.5
    zoom_mask = np.abs(phase) <= 0.15
    zp = phase[zoom_mask]
    zf = fn[zoom_mask]
    order = np.argsort(zp)
    zp = zp[order]
    zf = zf[order]
    zstep = max(1, len(zp) // 320)
    folded_phase = [round(float(x), 5) for x in zp[::zstep]]
    folded_flux = [round(float(y), 6) for y in zf[::zstep]]

    # Binned curve sobre [-0.15, 0.15] (40 bins)
    bins = np.linspace(-0.15, 0.15, 41)
    bp, bf = [], []
    for i in range(len(bins) - 1):
        m = (zp >= bins[i]) & (zp < bins[i + 1])
        if np.sum(m) >= 2:
            bp.append(round(float(0.5 * (bins[i] + bins[i + 1])), 5))
            bf.append(round(float(np.nanmedian(zf[m])), 6))

    return {
        "raw_time": raw_t,
        "raw_flux": raw_f,
        "folded_phase": folded_phase,
        "folded_flux": folded_flux,
        "binned_phase": bp,
        "binned_flux": bf,
        "transit_window_phase": [-0.15, 0.15],
        "duration_days": round(float(duration_days), 5),
        "morphology": morph,
        "planet_physics": phys,
        "star_meta": star_meta,
    }


def _compute_exo_heuristic_score(morph: dict[str, Any], phys: dict[str, Any], ruwe: Optional[float]) -> float:
    snr_s = min(1.0, max(0.0, (morph["transit_snr"] - 6.0) / 16.0))
    shape_s = 1.0 if morph["shape_class"] == "U_SHAPE" else (0.55 if morph["shape_class"] == "BORDERLINE" else 0.15)
    oe_s = max(0.0, 1.0 - morph["odd_even_sigma"] / 4.0)
    sec_s = max(0.0, 1.0 - morph["secondary_snr"] / 4.5)
    rp_re = phys.get("rp_rearth") or 12.0
    rp_s = 1.0 if rp_re <= 15.0 else max(0.25, 1.0 - (rp_re - 15.0) / 10.0)
    ruwe_s = 1.0 if (ruwe is None or ruwe <= 1.25) else max(0.2, 1.0 - (ruwe - 1.25))
    score = 0.30 * snr_s + 0.22 * shape_s + 0.16 * oe_s + 0.14 * sec_s + 0.10 * rp_s + 0.08 * ruwe_s
    return round(min(0.99, max(0.05, score)), 4)


def _spoc_filename_to_s3_url(fname: str) -> Optional[str]:
    """Convierte un nombre oficial TESS SPOC `_lc.fits` a su URL publica en AWS Open Data (STScI)."""
    m = re.match(r"^tess\d+-(s\d{4})-(\d{4})(\d{4})(\d{4})(\d{4})-\d+-s_lc\.fits$", fname.strip())
    if not m:
        return None
    sec, p1, p2, p3, p4 = m.groups()
    return f"https://stpubdata.s3.amazonaws.com/tess/public/tid/{sec}/{p1}/{p2}/{p3}/{p4}/{fname.strip()}"


def _fetch_stsci_sector_lc_urls(sector: int) -> list[tuple[str, str, str]]:
    """
    Descarga en ~1s el indice oficial `tesscurl_sector_XX_lc.sh` de STScI y retorna
    tuplas `(tic_id, s3_url, mast_url)` para todas las curvas SPOC de 2-min del sector.
    """
    import urllib.request

    url = f"https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{int(sector):02d}_lc.sh"
    req = urllib.request.Request(url, headers={"User-Agent": "Pocho/2.5"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        txt = resp.read().decode("utf-8", errors="ignore")
    out: list[tuple[str, str, str]] = []
    for line in txt.splitlines():
        if "_lc.fits" not in line:
            continue
        parts = line.split()
        fname = next((p for p in parts if p.endswith("_lc.fits") and not p.startswith("http")), None)
        mast_url = next((p for p in parts if p.startswith("http")), None)
        if not fname or not mast_url:
            continue
        m_tic = re.search(r"-s\d{4}-0*(\d+)-\d+-s_lc\.fits$", fname)
        if not m_tic:
            continue
        s3_url = _spoc_filename_to_s3_url(fname) or mast_url
        out.append((m_tic.group(1), s3_url, mast_url))
    return out


def _download_spoc_fits_in_memory(s3_url: str, mast_url: str, timeout: int = 18) -> Optional[dict[str, Any]]:
    """Descarga una curva SPOC 2-min 100% en RAM (cero .fits en disco) y extrae arrays y metadatos."""
    import io
    import urllib.request
    from astropy.io import fits
    from scipy.ndimage import median_filter

    raw = None
    for u_try in (s3_url, mast_url):
        try:
            req = urllib.request.Request(u_try, headers={"User-Agent": "Pocho/2.5"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
            if raw and len(raw) > 2000:
                break
        except Exception:
            continue
    if not raw:
        return None

    with fits.open(io.BytesIO(raw)) as hdul:
        h0 = hdul[0].header
        d1 = hdul[1].data
        if d1 is None or "TIME" not in d1.names:
            return None
        t = np.asarray(d1["TIME"], dtype=float)
        fcol = "PDCSAP_FLUX" if "PDCSAP_FLUX" in d1.names else ("SAP_FLUX" if "SAP_FLUX" in d1.names else None)
        if fcol is None:
            return None
        f = np.asarray(d1[fcol], dtype=float)
        q = np.asarray(d1["QUALITY"], dtype=int) if "QUALITY" in d1.names else np.zeros(len(t), dtype=int)
        has_centr = ("MOM_CENTR1" in d1.names) and ("MOM_CENTR2" in d1.names)
        c1_raw = np.asarray(d1["MOM_CENTR1"], dtype=float) if has_centr else None
        c2_raw = np.asarray(d1["MOM_CENTR2"], dtype=float) if has_centr else None
        ok = np.isfinite(t) & np.isfinite(f) & (f > 0) & (q == 0)
        if np.sum(ok) < 120:
            return None
        t = t[ok]
        f = f[ok]
        c1 = c1_raw[ok] if c1_raw is not None else None
        c2 = c2_raw[ok] if c2_raw is not None else None
        t0_b = float(t[0])
        bin_w = 10.0 / (24.0 * 60.0)
        b_idx = np.floor((t - t0_b) / bin_w).astype(int)
        uniq_b, inv = np.unique(b_idx, return_inverse=True)
        if len(uniq_b) >= 80:
            cnt = np.maximum(1, np.bincount(inv))
            t_bin = np.bincount(inv, weights=t) / cnt
            f_bin = np.bincount(inv, weights=f) / cnt
            if c1 is not None and c2 is not None:
                c1_ok = np.isfinite(c1) & np.isfinite(c2)
                c1_cnt = np.bincount(inv[c1_ok], minlength=len(uniq_b))
                c1_bin = np.where(c1_cnt > 0, np.bincount(inv[c1_ok], weights=c1[c1_ok], minlength=len(uniq_b)) / np.maximum(1, c1_cnt), np.nan)
                c2_bin = np.where(c1_cnt > 0, np.bincount(inv[c1_ok], weights=c2[c1_ok], minlength=len(uniq_b)) / np.maximum(1, c1_cnt), np.nan)
            else:
                c1_bin, c2_bin = None, None
        else:
            t_bin, f_bin, c1_bin, c2_bin = t, f, c1, c2

        med = float(np.nanmedian(f_bin)) or 1.0
        fn = f_bin / med
        f_flat, best_win_d = detrend_multi_window_biweight(t_bin, fn, windows_days=(0.5, 1.0, 2.0))
        st = float(np.nanstd(f_flat)) or 1e-4
        keep = (f_flat < 1.0 + 4.5 * st) & (f_flat > 0.5)
        t_clean = t_bin[keep]
        f_clean = f_flat[keep]
        c1_clean = c1_bin[keep] if c1_bin is not None else None
        c2_clean = c2_bin[keep] if c2_bin is not None else None
        if len(t_clean) < 80:
            return None

        return {
            "tic_id": str(h0.get("TICID") or ""),
            "ra": _sf(h0.get("RA_OBJ")),
            "dec": _sf(h0.get("DEC_OBJ")),
            "tmag": _sf(h0.get("TESSMAG"), 11.0),
            "r_star": _sf(h0.get("RADIUS")),
            "teff_k": _sf(h0.get("TEFF")),
            "sector": h0.get("SECTOR"),
            "detrend_window_days": best_win_d,
            "time": t_clean,
            "flux": f_clean,
            "centr1": c1_clean,
            "centr2": c2_clean,
        }


def _batch_gaia_dr4_by_coords(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Consulta Gaia DR4 en lote para obtener RUWE, IPD, M_G, R* y Teff en una sola llamada ADQL."""
    from astroquery.gaia import Gaia

    clauses = []
    for it in items:
        if it.get("ra") is not None and it.get("dec") is not None:
            clauses.append(f"CONTAINS(POINT(ra, dec), CIRCLE({it['ra']:.6f}, {it['dec']:.6f}, 0.0014)) = 1")
    if not clauses:
        return {}
    adql = (
        "SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, ruwe, "
        "ipd_frac_high_gof, rv_renormalised_gof "
        "FROM gaiadr4.gaia_source WHERE " + " OR ".join(clauses)
    )
    res = retry_remote_query(lambda: Gaia.launch_job(adql).get_results(), max_attempts=2)
    if res["status"] != "OK" or res["data"] is None:
        return {}
    rows = []
    for r in res["data"]:
        gmag = _sf(r["phot_g_mean_mag"])
        plx = _sf(r["parallax"])
        abs_mg = (gmag + 5.0 * math.log10(plx / 100.0)) if (gmag is not None and plx is not None and plx > 0) else None
        bp_rp = _sf(r["bp_rp"])
        teff_est = max(3100.0, min(8500.0, 8800.0 - 3200.0 * bp_rp)) if bp_rp is not None else 5778.0
        r_est = max(0.25, min(15.0, (10.0 ** (0.2 * (4.83 - abs_mg))) * ((5778.0 / teff_est) ** 2))) if abs_mg is not None else 1.0
        rows.append({
            "source_id": str(r["source_id"]),
            "ra": float(r["ra"]),
            "dec": float(r["dec"]),
            "gmag": gmag,
            "abs_mg": abs_mg,
            "ruwe": _sf(r["ruwe"]),
            "ipd_hi": _sf(r["ipd_frac_high_gof"], 0.0),
            "rv_gof": _sf(r["rv_renormalised_gof"]),
            "teff_est": round(teff_est, 1),
            "r_est": round(r_est, 3),
        })
    matched: dict[str, dict[str, Any]] = {}
    for it in items:
        if it.get("ra") is None or it.get("dec") is None:
            continue
        gm = _match_gaia_row(it["ra"], it["dec"], rows, max_arcsec=6.0)
        if gm:
            matched[it["tic_id"]] = gm
    return matched


def run_exoplanet_deep_scan(
    ra: float,
    dec: float,
    radius_deg: float = config.EXO_DEFAULT_RADIUS_DEG,
    limit: int = config.EXO_MAX_TARGETS_PER_SCAN,
    *,
    tmag_min: float = config.EXO_TMAG_MIN,
    tmag_max: float = config.EXO_TMAG_MAX,
    max_rstar: float = config.EXO_MAX_RSTAR_RSUN,
    max_contratio: float = config.EXO_MAX_CONTRATIO,
    max_ruwe: float = config.EXO_MAX_GAIA_RUWE,
    sector: Optional[int] = None,
    db_path: Path | str = config.DB_PATH,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """
    Ejecuta Plan A+: Escaneo exclusivo de exoplanetas (indice oficial STScI SPOC 2-min +
    mirror publico AWS S3 en RAM + pre-filtro Gaia DR4 + BLS fijo + monotransito).
    Los candidatos NO_PRIOR_HIT se insertan en `candidates` (source='EXOPLANET') para `[2] AUDIT`.
    """
    import concurrent.futures
    import random
    import socket

    db.init_db(db_path)
    socket.setdefaulttimeout(22)

    def _emit(msg: str) -> None:
        logger.info(msg)
        if progress_callback:
            try:
                progress_callback(msg)
            except Exception:
                pass

    sec_num = int(sector) if sector else (75 + int(abs(round(ra + dec)) % 12))
    _emit(f"[PLAN A+] Descargando indice oficial TESS SPOC 2-min (Sector {sec_num}) desde STScI...")

    sec_entries: list[tuple[str, str, str]] = []
    for try_sec in (sec_num, 86, 85, 84, 83):
        try:
            sec_entries = _fetch_stsci_sector_lc_urls(try_sec)
            if sec_entries:
                sec_num = try_sec
                break
        except Exception:
            continue

    if not sec_entries:
        _emit("[PLAN A+] No se pudo obtener el indice STScI SPOC.")
        return {"source": "EXOPLANET", "mode": "exoplanet-deep", "n_stars_examined": 0, "candidates": 0, "status": "QUERY_FAILED"}

    already_scanned = db.get_scanned_target_ids("EXOPLANET", db_path=db_path)
    unscanned = [e for e in sec_entries if f"TIC {e[0]}" not in already_scanned]
    rng = random.Random(int(round(abs(ra * 10 + dec * 10))) + sec_num)
    rng.shuffle(unscanned)
    picked = unscanned[: max(1, int(limit))]
    _emit(f"[PLAN A+] Sector {sec_num}: {len(sec_entries)} curvas SPOC disponibles. Descargando {len(picked)} en RAM (AWS S3, 4 hilos, cero .fits)...")

    downloaded: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(_download_spoc_fits_in_memory, s3u, mu): tic for tic, s3u, mu in picked}
        for fut in concurrent.futures.as_completed(futs):
            try:
                d = fut.result()
                if d and d.get("tic_id") and d.get("ra") is not None and d.get("dec") is not None:
                    downloaded.append(d)
            except Exception:
                continue

    _emit(f"[PLAN A+] {len(downloaded)}/{len(picked)} curvas SPOC cargadas en RAM. Pre-filtrando con Gaia DR4 batch (RUWE<{max_ruwe}, IPD<={config.EXO_MAX_GAIA_IPD_HI}%, R*<={max_rstar})...")
    gaia_map = _batch_gaia_dr4_by_coords(downloaded)

    stats = {
        "source": "EXOPLANET",
        "mode": "exoplanet-deep",
        "cone": f"TESS Sector {sec_num} (SPOC 2-min AWS S3)",
        "fetched": len(downloaded),
        "rejected_gaia_prefilter": 0,
        "rejected_giant_prefilter": 0,
        "n_stars_examined": 0,
        "candidates": 0,
        "known_objects": 0,
        "vetted_out": 0,
        "no_signal": 0,
        "errors": 0,
        "saved_targets": [],
    }

    for d in downloaded:
        tic_id = d["tic_id"]
        tid = f"TIC {tic_id}"
        gm = gaia_map.get(tic_id)
        ruwe = gm.get("ruwe") if gm else None
        ipd_hi = gm.get("ipd_hi") if gm else None
        r_star = d.get("r_star") or (gm.get("r_est") if gm else 1.0)
        teff_k = d.get("teff_k") or (gm.get("teff_est") if gm else 5600.0)
        tmag = d.get("tmag") or (gm.get("gmag") if gm else 11.0)

        if ruwe is not None and ruwe >= max_ruwe:
            stats["rejected_gaia_prefilter"] += 1
            db.record_scanned_target(tid, "EXOPLANET", d["ra"], d["dec"], "VETTED_OUT", db_path=db_path)
            continue
        if ipd_hi is not None and ipd_hi > config.EXO_MAX_GAIA_IPD_HI:
            stats["rejected_gaia_prefilter"] += 1
            db.record_scanned_target(tid, "EXOPLANET", d["ra"], d["dec"], "VETTED_OUT", db_path=db_path)
            continue
        if r_star > max_rstar or (gm and gm.get("abs_mg") is not None and gm["abs_mg"] < 2.8):
            stats["rejected_giant_prefilter"] += 1
            db.record_scanned_target(tid, "EXOPLANET", d["ra"], d["dec"], "VETTED_OUT", db_path=db_path)
            continue

        stats["n_stars_examined"] += 1
        t_cat = d["time"]
        f_cat = d["flux"]
        baseline = float(t_cat[-1] - t_cat[0])
        try:
            max_p = min(config.EXO_BLS_MAX_PERIOD_DAYS, max(2.0, baseline * 0.48))
            durations = np.linspace(0.03, min(0.24, max_p * 0.12), 8)
            periods = np.geomspace(config.EXO_BLS_MIN_PERIOD_DAYS, max_p, 3500)
            bls = BoxLeastSquares(t_cat, f_cat)
            pgrid = bls.power(periods, durations)
            powers = np.asarray(pgrid.power, dtype=float)
            valid_p = np.isfinite(powers)
            if not np.any(valid_p):
                db.record_scanned_target(tid, "EXOPLANET", d["ra"], d["dec"], "NO_SIGNAL", db_path=db_path)
                stats["no_signal"] += 1
                continue

            best_i = int(np.nanargmax(powers))
            p_med = float(np.nanmedian(powers[valid_p]))
            p_std = float(np.nanstd(powers[valid_p])) or 1e-6
            sde = (float(powers[best_i]) - p_med) / p_std
            period_d = float(pgrid.period[best_i])
            t0 = float(pgrid.transit_time[best_i])
            dur_d = float(pgrid.duration[best_i])
            depth_frac = float(pgrid.depth[best_i])

            morph = analyze_transit_morphology(t_cat, f_cat, period_d, t0, dur_d, depth_frac)
            signal_type = "exoplanet_candidate"

            passed_bls = (
                sde >= config.EXO_BLS_MIN_SDE
                and morph["transit_snr"] >= config.EXO_BLS_MIN_SNR
                and morph["n_transits"] >= config.EXO_BLS_MIN_TRANSITS
                and config.EXO_MIN_DEPTH_PPM <= morph["depth_ppm"] <= config.EXO_MAX_DEPTH_PPM
            )
            if not passed_bls:
                mono = _detect_single_transit(t_cat, f_cat)
                if mono is None:
                    db.record_scanned_target(tid, "EXOPLANET", d["ra"], d["dec"], "NO_SIGNAL", db_path=db_path)
                    stats["no_signal"] += 1
                    continue
                signal_type = "single_transit_candidate"
                period_d = max(15.0, baseline)
                t0 = mono["t0"]
                dur_d = mono["duration_days"]
                depth_frac = mono["depth_frac"]
                morph = analyze_transit_morphology(t_cat, f_cat, period_d, t0, dur_d, depth_frac)
                morph["n_transits"] = 1
                morph["transit_snr"] = mono["snr"]

            phys = compute_planet_physical_params(
                depth_frac=depth_frac,
                period_days=period_d if signal_type == "exoplanet_candidate" else None,
                r_star_rsun=r_star,
                teff_k=teff_k,
            )

            centr = compute_tess_centroid_shift(
                t_cat,
                d.get("centr1"),
                d.get("centr2"),
                period_d,
                t0,
                dur_d,
                depth_frac,
            )

            reject_reason = None
            if phys["rp_rearth"] > config.EXO_MAX_PLANET_REARTH:
                reject_reason = f"R_p={phys['rp_rearth']:.1f} Re > {config.EXO_MAX_PLANET_REARTH} Re"
            elif centr.get("off_target"):
                reject_reason = (
                    f"Corrimiento de centroide TESS off-target ({centr['shift_sigma']:.1f} sigma, "
                    f"offset~{centr['implied_offset_arcsec']:.1f}\")"
                )
            elif morph["odd_even_sigma"] > config.EXO_MAX_ODD_EVEN_SIGMA:
                reject_reason = f"Odd/Even mismatch {morph['odd_even_sigma']:.1f} sigma"
            elif morph["secondary_snr"] > config.EXO_MAX_SECONDARY_SNR:
                reject_reason = f"Eclipse secundario {morph['secondary_snr']:.1f} sigma"
            elif float(morph.get("eccentric_secondary_snr", 0.0)) > (config.EXO_MAX_SECONDARY_SNR + 0.5):
                reject_reason = (
                    f"Eclipse secundario excentrico {morph['eccentric_secondary_snr']:.1f} sigma "
                    f"(fase {morph.get('eccentric_secondary_phase', 0.5):.2f})"
                )
            elif morph["u_vs_v_ratio"] < 0.35 or (morph["shape_class"] == "V_SHAPE" and phys["rp_rearth"] > 8.0):
                reject_reason = f"Eclipse rasante en V (u/v={morph['u_vs_v_ratio']:.2f}, Rp={phys['rp_rearth']:.1f} Re)"
            elif morph["ellipsoidal_ratio"] > 0.65:
                reject_reason = f"Modulacion elipsoidal ({morph['ellipsoidal_ratio']:.2f})"
            elif int(morph.get("oot_deep_dips", 0)) >= 3:
                reject_reason = f"Variabilidad/pulsacion estelar ({morph['oot_deep_dips']} dips OOT >= 70% profundidad)"

            if reject_reason:
                _emit(f"  [VETTED_OUT] {tid}: {reject_reason}")
                db.record_scanned_target(tid, "EXOPLANET", d["ra"], d["dec"], "VETTED_OUT", db_path=db_path)
                stats["vetted_out"] += 1
                continue

            cm = check_official_catalogs(d["ra"], d["dec"], radius_arcsec=15.0, delay_sec=0.3)
            if cm.get("is_known_object"):
                reason_str = "; ".join(cm.get("reasons", [])) or "catalog match"
                _emit(f"  [KNOWN] {tid}: {reason_str}")
                db.record_scanned_target(tid, "EXOPLANET", d["ra"], d["dec"], "KNOWN", db_path=db_path)
                stats["known_objects"] += 1
                continue

            extra_planets = (
                search_iterative_multiplanet(t_cat, f_cat, period_d, t0, dur_d, max_extra_planets=2)
                if signal_type == "exoplanet_candidate"
                else []
            )
            features = {
                "bls_sde": round(sde, 3),
                "transit_snr": morph["transit_snr"],
                "depth_ppm": morph["depth_ppm"],
                "duration_days": round(dur_d, 5),
                "period_days": round(period_d, 5),
                "n_transits": morph["n_transits"],
                "odd_even_sigma": morph["odd_even_sigma"],
                "odd_even_diff": morph["odd_even_diff"],
                "secondary_snr": morph["secondary_snr"],
                "eccentric_secondary_snr": morph.get("eccentric_secondary_snr", 0.0),
                "u_vs_v_ratio": morph["u_vs_v_ratio"],
                "t23_t14_ratio": morph.get("t23_t14_ratio", morph["u_vs_v_ratio"]),
                "impact_param_b": morph.get("impact_param_b", 0.5),
                "ellipsoidal_ratio": morph["ellipsoidal_ratio"],
                "oot_deep_dips": morph.get("oot_deep_dips", 0),
                "centroid_shift_sigma": centr.get("shift_sigma", 0.0),
                "implied_offset_arcsec": centr.get("implied_offset_arcsec", 0.0),
                "dilution_factor": phys.get("dilution_factor", 1.0),
                "rp_rearth": phys["rp_rearth"],
                "rp_rstar": phys["rp_rstar"],
                "r_star_rsun": round(r_star, 3),
                "teff_k": round(teff_k, 1),
                "teq_k": phys["teq_k"],
                "tmag": round(tmag, 3),
                "contratio": 0.0,
                "gaia_ruwe": ruwe,
                "gaia_ipd_hi": ipd_hi,
                "gaia_rv_gof": gm.get("rv_gof") if gm else None,
                "n_sectors": 1,
                "n_extra_planets": len(extra_planets),
            }
            h_score = _compute_exo_heuristic_score(morph, phys, ruwe)
            ml_score, final_score = None, h_score
            try:
                from ml.learner import score_features

                ml_score, final_score = score_features("EXOPLANET", features, h_score)
            except Exception:
                pass

            plot_data = _build_exo_plot_data(
                t_cat,
                f_cat,
                period_d,
                t0,
                dur_d,
                morph,
                phys,
                star_meta={
                    "tic_id": tic_id,
                    "gaia_source_id": gm["source_id"] if gm else None,
                    "r_star_rsun": r_star,
                    "teff_k": teff_k,
                    "tmag": tmag,
                    "gaia_ruwe": ruwe,
                    "sector": sec_num,
                    "n_sectors": 1,
                },
            )
            cand_row = {
                "target_id": tid,
                "source": "EXOPLANET",
                "ra": d["ra"],
                "dec": d["dec"],
                "mag": tmag,
                "signal_type": signal_type,
                "period_days": round(period_d, 5),
                "t0_bjd": round(t0 + 2457000.0, 5),
                "depth_or_amp": round(depth_frac, 6),
                "heuristic_score": h_score,
                "ml_score": ml_score,
                "final_score": final_score,
                "features": features,
                "plot_data": plot_data,
                "crossmatch": cm,
                "user_status": "PENDING",
            }
            cid = db.insert_candidate(cand_row, db_path=db_path)
            db.record_scanned_target(tid, "EXOPLANET", d["ra"], d["dec"], "CANDIDATE", features_json=features, db_path=db_path)
            if cid is not None:
                stats["candidates"] += 1
                stats["saved_targets"].append(tid)
                _emit(
                    f"  -> [CANDIDATO -> AUDIT] {tid} | P={period_d:.3f}d | depth={morph['depth_ppm']:.0f}ppm | "
                    f"Rp={phys['rp_rearth']:.1f} Re | SNR={morph['transit_snr']:.1f} | {morph['shape_class']}"
                )
        except Exception as exc:
            logger.warning("[PLAN A+] Error en %s: %s", tid, exc)
            stats["errors"] += 1

    thresholds_used = {
        "sector": sec_num,
        "max_rstar_rsun": max_rstar,
        "max_gaia_ruwe": max_ruwe,
        "bls_min_snr": config.EXO_BLS_MIN_SNR,
        "bls_min_sde": config.EXO_BLS_MIN_SDE,
        "max_planet_rearth": config.EXO_MAX_PLANET_REARTH,
    }
    expected_fp = compute_expected_random_fp(
        n_examined=max(1, stats["n_stars_examined"]),
        mode="exoplanet-deep",
        thresholds=thresholds_used,
    )
    prov = collect_environment_provenance(
        adql_queries=[f"STScI SPOC Sector {sec_num} AWS S3 + Gaia DR4 batch"],
        raw_response_hashes={"stsci_sector_batch": sha256_payload([t for t, _, _ in picked])},
    )
    stats["expected_random_fp"] = expected_fp
    stats["provenance"] = prov
    stats["scan_run_id"] = db.insert_scan_run(
        {
            "source": "EXOPLANET",
            "mode": "exoplanet-deep",
            "region": stats["cone"],
            "n_stars_examined": stats["n_stars_examined"],
            "n_candidates": stats["candidates"],
            "thresholds_used": thresholds_used,
            "expected_random_fp": expected_fp,
            "adql_query": f"STScI SPOC Sector {sec_num}",
            "provenance": prov,
        },
        db_path=db_path,
    )
    _emit(
        f"[PLAN A+] Escaneo finalizado (Sector {sec_num}): {stats['fetched']} curvas bajadas | "
        f"{stats['rejected_giant_prefilter']} gigantes + {stats['rejected_gaia_prefilter']} binarias/blends Gaia descartadas | "
        f"{stats['n_stars_examined']} enanas limpias analizadas | {stats['candidates']} candidatos enviados a [2] AUDIT | "
        f"{stats['known_objects']} conocidos | {stats['vetted_out']} descartados."
    )
    return stats
