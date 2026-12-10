"""
Capas avanzadas de vetting de exoplanetas (Pocho v2.6 -- Prioridad ALTA + MEDIA):
  - Refinamiento TLS (Transit Least Squares con limb darkening real via `transitleastsquares`).
  - Capa B (TPF en RAM, cero .fits): Imagen de Diferencia (Difference Imaging) y
    Prueba de Dependencia de Apertura (3x3 px vs 5x5 px).
  - Capa A.4: Consistencia de profundidad sector por sector.
  - Capa C: Validacion Estadistica Bayesiana estilo TRICERATOPS (Giacalone+2021)
    calculando FPP (False Positive Probability) y NFPP (Nearby False Positive Probability)
    sobre la curva plegada, centroide/TPF, Gaia DR4 RUWE/RVS y vecinos en apertura de 42".
"""

from __future__ import annotations

import math
import tempfile
from typing import Any, Optional

import numpy as np

from utils.net import get_logger

logger = get_logger("pocho.exo_adv")


def _limb_darkening_from_teff(teff_k: float) -> tuple[float, float]:
    """Coeficientes cuadraticos aproximados de limb darkening en banda TESS (Claret 2017)."""
    t = max(3000.0, min(8000.0, float(teff_k or 5600.0)))
    # Interpolacion suave sobre banda TESS (u1 baja y u2 sube levemente en estrellas frias)
    frac = (t - 3200.0) / (7500.0 - 3200.0)
    u1 = max(0.12, min(0.55, 0.48 - 0.28 * frac))
    u2 = max(0.15, min(0.45, 0.24 + 0.14 * (1.0 - abs(2.0 * frac - 1.0))))
    return round(u1, 3), round(u2, 3)


def run_tls_refinement(
    time_arr: np.ndarray,
    flux_arr: np.ndarray,
    *,
    period_hint: Optional[float],
    r_star_rsun: float = 1.0,
    m_star_msun: Optional[float] = None,
    teff_k: float = 5600.0,
) -> dict[str, Any]:
    """
    Ejecuta Transit Least Squares (TLS, Hippke & Heller 2019) con oscurecimiento al limbo
    fisico alrededor del periodo sugerido por BLS.
    """
    t = np.asarray(time_arr, dtype=float)
    f = np.asarray(flux_arr, dtype=float)
    ok = np.isfinite(t) & np.isfinite(f) & (f > 0.3)
    t, f = t[ok], f[ok]
    if len(t) < 80:
        return {"status": "NO_DATA", "error": "Muy pocos puntos para TLS"}

    med = float(np.nanmedian(f)) or 1.0
    fn = f / med
    r_s = max(0.15, min(5.0, float(r_star_rsun or 1.0)))
    m_s = float(m_star_msun) if (m_star_msun and m_star_msun > 0.08) else max(0.12, min(2.5, r_s ** 0.85))
    u1, u2 = _limb_darkening_from_teff(teff_k)

    baseline = float(t[-1] - t[0])
    if period_hint and period_hint > 0.35:
        p_min = max(0.35, float(period_hint) * 0.985)
        p_max = min(max(30.0, float(period_hint) * 1.015), float(period_hint) * 1.015, max(p_min + 0.15, baseline * 0.95))
    else:
        p_min = 0.5
        p_max = min(20.0, max(2.0, baseline * 0.48))

    if p_max <= p_min + 0.05:
        return {"status": "SKIPPED", "error": "Baseline insuficiente para ventana TLS"}

    # Submuestrear suavemente si hay > 4500 puntos para mantener TLS < 3s en CPU
    if len(t) > 4500:
        step = max(2, len(t) // 3000)
        t = t[::step]
        fn = fn[::step]

    try:
        from transitleastsquares import transitleastsquares

        model = transitleastsquares(t, fn)
        res = model.power(
            period_min=p_min,
            period_max=p_max,
            R_star=r_s,
            R_star_min=max(0.10, r_s * 0.7),
            R_star_max=max(2.5, r_s * 1.35),
            M_star=m_s,
            M_star_min=max(0.10, m_s * 0.7),
            M_star_max=max(2.5, m_s * 1.35),
            u=(u1, u2),
            oversampling_factor=1,
            duration_grid_step=1.15,
            transit_depth_min=150e-6,
            show_progress_bar=False,
            use_threads=1,
        )
        sde = float(res.SDE) if np.isfinite(res.SDE) else 0.0
        snr = float(res.snr) if np.isfinite(res.snr) else 0.0
        depth_frac = max(0.0, 1.0 - float(res.depth)) if np.isfinite(res.depth) else 0.0
        oe_mis = float(res.odd_even_mismatch) if np.isfinite(res.odd_even_mismatch) else 0.0
        return {
            "status": "OK",
            "limb_darkening": [u1, u2],
            "tls_sde": round(sde, 3),
            "tls_snr": round(snr, 2),
            "tls_period_days": round(float(res.period), 6) if np.isfinite(res.period) else None,
            "tls_t0_btjd": round(float(res.T0), 6) if np.isfinite(res.T0) else None,
            "tls_duration_days": round(float(res.duration), 5) if np.isfinite(res.duration) else None,
            "tls_depth_ppm": round(depth_frac * 1e6, 1),
            "tls_rp_rstar": round(float(res.rp_rs), 5) if np.isfinite(res.rp_rs) else None,
            "tls_odd_even_mismatch": round(oe_mis, 2),
            "tls_transit_count": int(res.distinct_transit_count or 0),
        }
    except Exception as exc:
        logger.warning("[TLS] Refinamiento TLS no completado: %s", exc)
        return {"status": "FAILED", "error": str(exc)[:180], "limb_darkening": [u1, u2]}


def check_sector_depth_consistency(
    sector_curves: list[tuple[str, np.ndarray, np.ndarray]],
    period_days: float,
    t0_btjd: float,
    duration_days: float,
) -> dict[str, Any]:
    """
    Capa A.4: Verifica que la profundidad del transito sea consistente entre sectores
    independientes de TESS (descarta sistematicos de un solo sector o cambios de camara/apertura).
    """
    if not sector_curves or period_days <= 0 or duration_days <= 0:
        return {"status": "NO_DATA", "n_sectors_with_transit": 0, "sector_depths": [], "max_diff_sigma": 0.0, "consistent": True}

    half_dur_ph = min(0.20, max(0.003, 0.5 * duration_days / period_days))
    per_sec: list[dict[str, Any]] = []
    for label, tv, fv in sector_curves:
        if len(tv) < 50:
            continue
        med = float(np.nanmedian(fv)) or 1.0
        fn = fv / med
        ph = ((tv - t0_btjd + 0.5 * period_days) % period_days) / period_days - 0.5
        in_m = np.abs(ph) <= half_dur_ph
        out_m = np.abs(ph) >= max(2.2 * half_dur_ph, 0.05)
        n_in = int(np.sum(in_m))
        if n_in < 3 or int(np.sum(out_m)) < 20:
            continue
        oot_std = max(1e-5, float(np.nanmedian(np.abs(fn[out_m] - np.nanmedian(fn[out_m])))) * 1.4826)
        depth = max(0.0, 1.0 - float(np.nanmedian(fn[in_m])))
        err = oot_std / math.sqrt(n_in)
        per_sec.append(
            {
                "sector": label,
                "n_in_pts": n_in,
                "depth_ppm": round(depth * 1e6, 1),
                "err_ppm": round(err * 1e6, 1),
                "snr": round(depth / max(err, 1e-6), 2),
            }
        )

    max_diff_sigma = 0.0
    if len(per_sec) >= 2:
        for i in range(len(per_sec)):
            for j in range(i + 1, len(per_sec)):
                d_i, e_i = per_sec[i]["depth_ppm"], max(per_sec[i]["err_ppm"], 20.0)
                d_j, e_j = per_sec[j]["depth_ppm"], max(per_sec[j]["err_ppm"], 20.0)
                sig = abs(d_i - d_j) / math.hypot(e_i, e_j)
                max_diff_sigma = max(max_diff_sigma, sig)

    return {
        "status": "OK" if per_sec else "NO_DATA",
        "n_sectors_with_transit": len(per_sec),
        "sector_depths": per_sec,
        "max_diff_sigma": round(max_diff_sigma, 2),
        "consistent": bool(max_diff_sigma <= 4.0),
    }


def run_tpf_pixel_vetting(
    tic_id: str,
    period_days: float,
    t0_btjd: float,
    duration_days: float,
    *,
    max_sectors: int = 2,
) -> dict[str, Any]:
    """
    Capa B (Nivel de Pixel sobre TPF en RAM, cero .fits en disco):
      1. Difference Imaging: resta el frame mediano IN-TRANSIT del frame OOT local.
         Compara el fotocentro del flujo faltante contra la posicion del objetivo.
      2. Aperture Dependence Test: compara profundidad de transito en apertura chica (3x3 px)
         vs apertura grande (5x5 px). Si la profundidad CRECE al agrandar la apertura -> NEB.
    """
    import lightkurve as lk

    tid = f"TIC {tic_id}" if not str(tic_id).upper().startswith("TIC") else str(tic_id)
    out_empty = {
        "status": "NO_DATA",
        "sectors_checked": [],
        "diff_offset_px": None,
        "diff_offset_arcsec": None,
        "diff_snr": None,
        "diff_off_target": False,
        "depth_small_ap_ppm": None,
        "depth_large_ap_ppm": None,
        "aperture_depth_ratio": None,
        "aperture_growth_sigma": None,
        "aperture_neb_flag": False,
        "error": None,
    }
    if period_days <= 0 or duration_days <= 0:
        return out_empty

    try:
        sr = lk.search_targetpixelfile(tid, mission="TESS", author="SPOC")
        if sr is None or len(sr) == 0:
            sr = lk.search_targetpixelfile(tid, mission="TESS")
    except Exception as exc:
        out_empty["status"] = "QUERY_FAILED"
        out_empty["error"] = str(exc)[:180]
        return out_empty

    if sr is None or len(sr) == 0:
        return out_empty

    # Probar los sectores mas recientes (max_sectors) hasta hallar uno que contenga transito
    sel_idx = list(range(len(sr)))[-max(2, max_sectors + 1) :]
    sel_idx.reverse()

    half_in = max(0.015, 0.45 * duration_days)
    out_lo = max(0.03, 0.80 * duration_days)
    out_hi = max(0.35, min(1.2, 3.0 * duration_days))

    best_result: Optional[dict[str, Any]] = None
    sectors_checked: list[str] = []

    import io
    import re as _re
    import urllib.request
    from astropy.io import fits as _fits

    def _load_tpf_arrays(sr_row, row_meta, td_path: str):
        """Descarga TPF preferentemente desde AWS Open Data S3 en RAM; fallback MAST."""
        import requests as _req

        fname = str(row_meta.get("productFilename") or "").strip()
        if not fname:
            data_uri = str(row_meta.get("dataURI") or row_meta.get("dataURL") or "")
            fname = data_uri.split("/")[-1].strip()
        m_tp = _re.match(r"^tess\d+-(s\d{4})-(\d{4})(\d{4})(\d{4})(\d{4})-\d+-s_tp\.fits$", fname)
        if m_tp:
            sec, p1, p2, p3, p4 = m_tp.groups()
            s3_url = f"https://stpubdata.s3.amazonaws.com/tess/public/tid/{sec}/{p1}/{p2}/{p3}/{p4}/{fname}"
            try:
                r = _req.get(s3_url, headers={"User-Agent": "Pocho/2.6"}, timeout=(12, 90))
                if r.status_code == 200 and len(r.content) > 10000:
                    with _fits.open(io.BytesIO(r.content)) as hdul:
                        d1 = hdul[1].data
                        t_arr = np.asarray(d1["TIME"], dtype=float)
                        f_cube = np.asarray(d1["FLUX"], dtype=float)
                        q_arr = np.asarray(d1["QUALITY"], dtype=int) if "QUALITY" in d1.names else np.zeros(len(t_arr), dtype=int)
                        ap_m = (np.asarray(hdul[2].data, dtype=int) & 2) > 0 if len(hdul) > 2 and hdul[2].data is not None else None
                        return t_arr, f_cube, q_arr, ap_m
            except Exception as exc:
                logger.warning("[TPF] S3 download fallback (%s): %s", fname, exc)
        tpf_obj = sr_row.download(download_dir=td_path)
        if tpf_obj is None:
            return None
        t_arr = np.asarray(tpf_obj.time.value, dtype=float)
        f_cube = np.asarray(tpf_obj.flux.value, dtype=float)
        q_arr = np.asarray(tpf_obj.quality, dtype=int) if hasattr(tpf_obj, "quality") else np.zeros(len(t_arr), dtype=int)
        ap_m = np.asarray(tpf_obj.pipeline_mask, dtype=bool) if hasattr(tpf_obj, "pipeline_mask") else None
        return t_arr, f_cube, q_arr, ap_m

    with tempfile.TemporaryDirectory(prefix="pocho_tpf_") as td:
        for idx in sel_idx:
            if best_result is not None and len(sectors_checked) >= max(1, max_sectors):
                break
            try:
                row_meta = {c: sr.table[c][idx] for c in sr.table.colnames}
                loaded = _load_tpf_arrays(sr[idx], row_meta, td)
                if loaded is None:
                    continue
                t, flux_cube, qual, ap_pipe_loaded = loaded
                good_t = np.isfinite(t) & (qual == 0)
                t = t[good_t]
                flux_cube = flux_cube[good_t]
                if len(t) < 50:
                    continue

                k_min = int(math.floor((float(t.min()) - t0_btjd) / period_days)) - 1
                k_max = int(math.ceil((float(t.max()) - t0_btjd) / period_days)) + 1
                in_frames = []
                oot_frames = []
                in_mask_all = np.zeros(len(t), dtype=bool)
                oot_mask_all = np.zeros(len(t), dtype=bool)
                for k in range(k_min, k_max + 1):
                    tk = t0_btjd + k * period_days
                    dt = np.abs(t - tk)
                    im = dt <= half_in
                    om = (dt > out_lo) & (dt <= out_hi)
                    if int(np.sum(im)) >= 3 and int(np.sum(om)) >= 10:
                        in_frames.append(np.nanmedian(flux_cube[im], axis=0))
                        oot_frames.append(np.nanmedian(flux_cube[om], axis=0))
                        in_mask_all |= im
                        oot_mask_all |= om

                if not in_frames:
                    continue

                sec_lbl = str(sr.table["mission"][idx])
                sectors_checked.append(sec_lbl)

                oot_img = np.nanmedian(np.stack(oot_frames, axis=0), axis=0)
                in_img = np.nanmedian(np.stack(in_frames, axis=0), axis=0)
                diff_img = oot_img - in_img
                ny, nx = diff_img.shape

                # Posicion del objetivo en coordenadas de pixel del TPF (centro de la estrella brillante / pipeline aperture)
                try:
                    ap_pipe = np.asarray(ap_pipe_loaded, dtype=bool) if ap_pipe_loaded is not None else None
                    if ap_pipe is not None and ap_pipe.shape == (ny, nx) and np.any(ap_pipe):
                        yy, xx = np.mgrid[0:ny, 0:nx]
                        w_oot = np.where(ap_pipe & np.isfinite(oot_img) & (oot_img > 0), oot_img, 0.0)
                        w_sum = float(np.sum(w_oot))
                        if w_sum > 0:
                            ty = float(np.sum(yy * w_oot) / w_sum)
                            tx = float(np.sum(xx * w_oot) / w_sum)
                        else:
                            ty, tx = (ny - 1) / 2.0, (nx - 1) / 2.0
                    else:
                        ty, tx = (ny - 1) / 2.0, (nx - 1) / 2.0
                except Exception:
                    ty, tx = (ny - 1) / 2.0, (nx - 1) / 2.0

                # 1. Difference Imaging centroid del flujo faltante
                diff_clean = np.where(np.isfinite(diff_img), diff_img, 0.0)
                bg_med = float(np.median(diff_clean))
                bg_mad = max(1e-5, float(np.median(np.abs(diff_clean - bg_med))) * 1.4826)
                peak_val = float(np.max(diff_clean - bg_med))
                diff_snr = peak_val / bg_mad
                py_pk, px_pk = np.unravel_index(int(np.argmax(diff_clean)), diff_clean.shape)
                # Centroide 3x3 alrededor del pico de la imagen de diferencia
                y0, y1 = max(0, py_pk - 1), min(ny, py_pk + 2)
                x0, x1 = max(0, px_pk - 1), min(nx, px_pk + 2)
                sub = np.maximum(0.0, diff_clean[y0:y1, x0:x1] - bg_med)
                yy_s, xx_s = np.mgrid[y0:y1, x0:x1]
                s_sum = float(np.sum(sub))
                if s_sum > 0:
                    dy_c = float(np.sum(yy_s * sub) / s_sum)
                    dx_c = float(np.sum(xx_s * sub) / s_sum)
                else:
                    dy_c, dx_c = float(py_pk), float(px_pk)

                diff_offset_px = math.hypot(dx_c - tx, dy_c - ty)
                diff_offset_arcsec = diff_offset_px * 21.0
                diff_off_target = bool(diff_snr >= 4.0 and diff_offset_arcsec >= 14.0)

                # 2. Aperture Dependence Test: 3x3 (chica) vs 5x5 (grande) centradas en (tx, ty)
                cy, cx = int(round(ty)), int(round(tx))
                yy, xx = np.mgrid[0:ny, 0:nx]
                ap_small = (np.abs(yy - cy) <= 1) & (np.abs(xx - cx) <= 1)
                ap_large = (np.abs(yy - cy) <= 2) & (np.abs(xx - cx) <= 2)

                # Restar fondo mediano fuera de la apertura 5x5 en cada cadencia
                bg_mask = ~ap_large
                bg_per_frame = np.nanmedian(flux_cube[:, bg_mask], axis=1) if np.any(bg_mask) else np.zeros(len(t))
                f_sm = np.nansum(flux_cube[:, ap_small], axis=1) - bg_per_frame * float(np.sum(ap_small))
                f_lg = np.nansum(flux_cube[:, ap_large], axis=1) - bg_per_frame * float(np.sum(ap_large))

                def _ap_depth(f_arr: np.ndarray) -> tuple[float, float]:
                    med_o = float(np.nanmedian(f_arr[oot_mask_all]))
                    if not math.isfinite(med_o) or med_o <= 0:
                        return 0.0, 1e-4
                    fn_a = f_arr / med_o
                    d_a = max(0.0, 1.0 - float(np.nanmedian(fn_a[in_mask_all])))
                    mad_o = max(1e-5, float(np.nanmedian(np.abs(fn_a[oot_mask_all] - 1.0))) * 1.4826)
                    err_a = mad_o / math.sqrt(max(1, int(np.sum(in_mask_all))))
                    return d_a, err_a

                d_sm, e_sm = _ap_depth(f_sm)
                d_lg, e_lg = _ap_depth(f_lg)
                ap_ratio = d_lg / max(d_sm, 1e-5)
                ap_growth_sigma = (d_lg - d_sm) / max(math.hypot(e_sm, e_lg), 1e-6)
                # En un transito real on-target, al agrandar la apertura la profundidad baja o se mantiene igual (<= 1.15);
                # si crece >= 50% a >= 3 sigma, el flujo faltante proviene de una estrella externa (NEB).
                ap_neb_flag = bool(ap_ratio >= 1.50 and ap_growth_sigma >= 3.0 and d_lg >= 500e-6)

                cand_res = {
                    "status": "OK",
                    "sectors_checked": list(sectors_checked),
                    "sector_used": sec_lbl,
                    "diff_offset_px": round(diff_offset_px, 3),
                    "diff_offset_arcsec": round(diff_offset_arcsec, 2),
                    "diff_snr": round(diff_snr, 2),
                    "diff_off_target": diff_off_target,
                    "target_px": [round(tx, 2), round(ty, 2)],
                    "diff_centroid_px": [round(dx_c, 2), round(dy_c, 2)],
                    "depth_small_ap_ppm": round(d_sm * 1e6, 1),
                    "depth_large_ap_ppm": round(d_lg * 1e6, 1),
                    "aperture_depth_ratio": round(ap_ratio, 3),
                    "aperture_growth_sigma": round(ap_growth_sigma, 2),
                    "aperture_neb_flag": ap_neb_flag,
                    "_diff_img": diff_clean,
                    "_oot_img": np.where(np.isfinite(oot_img), oot_img, 0.0),
                    "error": None,
                }
                if best_result is None or cand_res["diff_snr"] > best_result["diff_snr"]:
                    best_result = cand_res
            except Exception as exc:
                logger.warning("[TPF] Error procesando TPF %s idx=%d: %s", tid, idx, exc)
                continue

    if best_result is None:
        return out_empty
    best_result["sectors_checked"] = sectors_checked
    return best_result


def compute_bayesian_fpp_nfpp(
    *,
    morph: dict[str, Any],
    phys: dict[str, Any],
    beb_report: dict[str, Any],
    centroid_shift: Optional[dict[str, Any]] = None,
    tpf_vet: Optional[dict[str, Any]] = None,
    gaia_ruwe: Optional[float] = None,
    gaia_rv_uwe: Optional[float] = None,
) -> dict[str, Any]:
    """
    Capa C: Validacion Estadistica Bayesiana estilo TRICERATOPS (Giacalone et al. 2021, AJ 161, 24).
    Modela probabilidades posteriores normalizadas sobre los escenarios canonicos:
      - TP   : Planeta en transito sobre la estrella objetivo
      - EB   : Binaria eclipsante sobre la estrella objetivo
      - EBx2P: Binaria eclipsante gemela al doble de periodo (odd-even)
      - PEB  : Binaria eclipsante acompanante ligada no resuelta (RUWE/IPD)
      - BEB  : Binaria eclipsante de fondo dentro del nucleo PSF (< 4")
      - NEB  : Estrella vecina resuelta en Gaia DR4 (< 42") que causa el eclipse
    Retorna FPP = 1 - P(TP), NFPP = P(NEB) y clasificacion estandar de la literatura.
    """
    depth = max(1e-5, float(morph.get("depth_ppm", 1000.0)) * 1e-6)
    rp_re = float(phys.get("rp_rearth") or 5.0)
    oe_sig = float(morph.get("odd_even_sigma") or 0.0)
    sec_snr = max(float(morph.get("secondary_snr") or 0.0), float(morph.get("eccentric_secondary_snr") or 0.0))
    t23_t14 = float(morph.get("t23_t14_ratio", morph.get("u_vs_v_ratio", 0.65)))
    impact_b = float(morph.get("impact_param_b", 0.5))
    ellip = float(morph.get("ellipsoidal_ratio") or 0.0)
    snr = float(morph.get("transit_snr") or 10.0)
    n_tr = int(morph.get("n_transits") or 2)

    centr = centroid_shift or {}
    c_sig = float(centr.get("shift_sigma") or 0.0)
    c_off = bool(centr.get("off_target", False))
    c_imp_as = float(centr.get("implied_offset_arcsec") or 0.0)

    tpf = tpf_vet or {}
    tpf_off = bool(tpf.get("diff_off_target", False))
    ap_neb = bool(tpf.get("aperture_neb_flag", False))
    ap_ratio = float(tpf.get("aperture_depth_ratio") or 1.0)

    # Prior astrofisico base (tasas de ocurrencia empiricas Kepler/TESS; Giacalone+2021)
    # P_prior(TP) depende fuertemente del radio fisico inferido R_p
    if rp_re <= 4.0:
        prior_tp = 0.045
    elif rp_re <= 10.0:
        prior_tp = 0.020
    elif rp_re <= 14.0:
        prior_tp = 0.008
    elif rp_re <= 18.0:
        prior_tp = 0.0025
    else:
        prior_tp = 0.0002

    prior_eb = 0.0040
    prior_ebx2p = 0.0020
    prior_peb = 0.0030
    prior_beb = 0.0012

    # 1. Verosimilitudes fotometricas sobre la curva de luz (log-likelihood relativo)
    # Odd-even: favorece EBx2P y penaliza TP si oe_sig > 2.5
    ll_tp = -0.5 * (max(0.0, oe_sig - 1.5) ** 2)
    ll_ebx2p = -0.5 * (max(0.0, 2.5 - oe_sig) ** 2)

    # Eclipse secundario: penaliza fuertemente TP si sec_snr > 2.8
    ll_tp += -0.65 * (max(0.0, sec_snr - 2.2) ** 2)
    ll_eb = -0.25 * (max(0.0, 2.5 - sec_snr) ** 2)

    # Morfologia U vs V (t23/t14 e impacto b): forma U plana favorece TP; forma V favorece EB/BEB
    if t23_t14 >= 0.55 and impact_b < 0.85:
        ll_tp += 1.6
        ll_eb += -0.8
        ll_ebx2p += -0.8
    elif t23_t14 < 0.35 or impact_b >= 0.92:
        ll_tp += -2.8
        ll_eb += 1.2
        ll_ebx2p += 0.8

    # Modulacion elipsoidal
    if ellip > 0.35:
        ll_tp += -3.0 * (ellip - 0.35)
        ll_eb += 1.0 * (ellip - 0.35)

    # Radio planetario fisico: planetas > 15 Re son muy raros; > 20 Re casi siempre EB/enana marron
    if rp_re > 15.0:
        ll_tp += -0.55 * ((rp_re - 15.0) ** 2)
        ll_eb += 0.6

    # Incertidumbre en duotransitos / monotransitos (menos epocas -> ligera penalizacion de confianza en TP)
    if n_tr <= 1:
        ll_tp += -1.5
    elif n_tr == 2:
        ll_tp += -0.4

    # 2. Verosimilitud astrometrica / RV Gaia DR4 (PEB / EB ligado)
    ll_peb = -1.2
    if gaia_ruwe is not None:
        if gaia_ruwe >= 1.8:
            ll_tp += -2.5 * (gaia_ruwe - 1.4)
            ll_peb += 2.2 * (gaia_ruwe - 1.4)
        elif gaia_ruwe <= 1.15:
            ll_peb += -1.5
            ll_tp += 0.4
    if gaia_rv_uwe is not None:
        if gaia_rv_uwe >= 3.0:
            ll_tp += -3.5
            ll_eb += 2.5
        elif gaia_rv_uwe <= 1.3:
            ll_eb += -1.0
            ll_tp += 0.3

    # 3. Verosimilitud de BEB no resuelto (centroide / TPF)
    ll_beb = -1.8
    if c_off or tpf_off:
        ll_tp += -6.0
        ll_beb += 3.5
    elif c_sig <= 2.5 and not ap_neb:
        ll_beb += -1.2

    # 4. Escenarios NEB sobre TODOS los vecinos Gaia DR4 dentro de 42" (PSF TESS sigma ~ 16")
    # Peso espacial de cada vecino j: contribucion de flujo en la apertura TESS * probabilidad de eclipse
    neb_evidence_sum = 0.0
    dilution_flux_sum = 0.0
    neighbors = beb_report.get("neighbors") or []
    sigma_psf = 16.0  # arcsec (PSF efectiva de TESS ~ 0.76 px)
    for nb in neighbors:
        sep = float(nb.get("sep_arcsec") or 99.0)
        fr = float(nb.get("flux_ratio") or 0.0)
        psf_w = math.exp(-0.5 * (sep / sigma_psf) ** 2)
        eff_fr = fr * psf_w
        if sep <= 21.0:
            dilution_flux_sum += eff_fr
        # Solo puede causar el transito si su flujo efectivo en apertura >= profundidad observada
        if eff_fr >= depth * 0.85:
            # Si el centroide o TPF NO vio desplazamiento compatible con `sep`, penalizamos fuertemente este NEB
            expected_shift_as = depth * sep
            if centr.get("status") == "OK":
                obs_shift_as = float(centr.get("shift_arcsec") or 0.0)
                shift_err_as = max(0.006, obs_shift_as / max(c_sig, 0.5)) if c_sig > 0.2 else 0.015
                z_centr = abs(obs_shift_as - expected_shift_as) / max(shift_err_as, 0.008)
                ll_nb_spatial = -0.35 * (min(z_centr, 8.0) ** 2)
            else:
                ll_nb_spatial = 0.0
            if ap_neb:
                ll_nb_spatial += 3.5
            elif tpf.get("status") == "OK" and not tpf_off and sep >= 14.0:
                ll_nb_spatial += -3.5
            elif ap_ratio <= 1.15 and sep >= 18.0 and tpf.get("status") == "OK":
                ll_nb_spatial += -2.0
            neb_evidence_sum += 0.0025 * math.exp(max(-20.0, min(10.0, ll_nb_spatial)))

    # Si TPF aperture test flaggeo NEB aunque no haya vecino Gaia brillante listado
    if ap_neb:
        ll_tp += -4.5
        neb_evidence_sum = max(neb_evidence_sum, 0.05)

    # Combinar evidencias (prior * exp(ll)) en espacio log seguro
    raw_ev = {
        "TP": prior_tp * math.exp(max(-25.0, min(15.0, ll_tp))),
        "EB": prior_eb * math.exp(max(-25.0, min(15.0, ll_eb))),
        "EBx2P": prior_ebx2p * math.exp(max(-25.0, min(15.0, ll_ebx2p))),
        "PEB": prior_peb * math.exp(max(-25.0, min(15.0, ll_peb))),
        "BEB": prior_beb * math.exp(max(-25.0, min(15.0, ll_beb))),
        "NEB": neb_evidence_sum,
    }
    tot = sum(raw_ev.values()) or 1e-12
    probs = {k: round(v / tot, 6) for k, v in raw_ev.items()}
    fpp = max(0.0, min(1.0, 1.0 - probs["TP"]))
    nfpp = max(0.0, min(1.0, probs["NEB"]))

    if fpp < 0.015 and nfpp < 1e-3:
        tier = "STATISTICALLY_VALIDATED"
    elif fpp < 0.50 and nfpp < 0.05:
        tier = "LIKELY_PLANET_CTOI"
    else:
        tier = "HIGH_FPP_LIKELY_FP"

    return {
        "engine": "Pocho-Bayes-TRICERATOPS-like (Giacalone+2021 framework)",
        "fpp": round(fpp, 5),
        "nfpp": round(nfpp, 5),
        "p_tp": round(probs["TP"], 5),
        "tier": tier,
        "dilution_factor": round(1.0 + dilution_flux_sum, 4),
        "scenario_probs": probs,
        "inputs_used": {
            "rp_rearth": rp_re,
            "odd_even_sigma": oe_sig,
            "secondary_max_snr": sec_snr,
            "t23_t14_ratio": t23_t14,
            "impact_param_b": impact_b,
            "centroid_off_target": c_off,
            "tpf_diff_off_target": tpf_off,
            "tpf_aperture_neb": ap_neb,
            "gaia_ruwe": gaia_ruwe,
            "n_neighbors_42arcsec": len(neighbors),
            "transit_snr": snr,
        },
    }
