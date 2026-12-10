"""Plan C: Motor Multi-Vista (Fisica + Matrix Profile stumpy + Autoencoder/IF) con Fusion RRF."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import stumpy
from scipy.stats import kurtosis, skew
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import config
import db
from pipelines.crossmatch import check_official_catalogs
from pipelines.tess_scanner import (
    BTJD_OFFSET,
    _build_plot_data,
    _clean_float,
    _download_lc_to_arrays,
    _extract_tic_targets,
    _flatten_lightcurve,
    _query_tic_region,
    _run_bls,
    _run_lomb_scargle,
    _search_tess_lightcurves,
    _select_search_rows,
)
from utils.net import get_logger

logger = get_logger("pocho.multiview")


def _resample_uniform_lightcurve(
    time_arr: np.ndarray,
    flux_arr: np.ndarray,
    length: int = config.MULTIVIEW_UNIFORM_LEN,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Re-muestrea la curva de luz a una grilla uniforme de L puntos ignorando gaps grandes
    (rellena gaps > 0.5 dias con la mediana local para no crear rampas falsas en stumpy).
    """
    t0 = float(time_arr[0])
    t1 = float(time_arr[-1])
    if t1 <= t0 or len(time_arr) < 10:
        t_grid = np.linspace(t0, t0 + 1.0, length)
        ones = np.ones(length, dtype=float)
        return t_grid, ones, ones.copy()

    t_grid = np.linspace(t0, t1, length)
    f_interp = np.interp(t_grid, time_arr, flux_arr)
    med = float(np.nanmedian(flux_arr))

    # Detectar gaps grandes (> 0.5 dias) entre puntos consecutivos originales:
    # marcar con NaN para que stumpy.stump ignore ventanas de gap y no cree discords/motifs constantes falsos.
    f_for_mp = f_interp.copy()
    diffs = np.diff(time_arr)
    gap_indices = np.where(diffs > 0.5)[0]
    for g_idx in gap_indices:
        g_start = time_arr[g_idx]
        g_end = time_arr[g_idx + 1]
        in_gap = (t_grid > g_start) & (t_grid < g_end)
        f_interp[in_gap] = med
        f_for_mp[in_gap] = np.nan

    f_interp = np.where(np.isfinite(f_interp), f_interp, med)
    return t_grid, f_interp, f_for_mp


def _compute_matrix_profile_view(
    t_grid: np.ndarray,
    f_uniform: np.ndarray,
    window_size: int = config.MULTIVIEW_MP_WINDOW,
) -> dict[str, Any]:
    """Vista 2: Matrix Profile via stumpy (detecta discords unicos y motifs repetitivos)."""
    m = max(8, min(int(window_size), len(f_uniform) // 4))
    series = np.asarray(f_uniform, dtype=np.float64).copy()

    # Evitar varianza cero exacta en segmentos validos (stumpy requiere ventanas con std > 0)
    valid_vals = series[np.isfinite(series)]
    if len(valid_vals) < m * 2 or float(np.std(valid_vals)) < 1e-10:
        rng = np.random.default_rng(42)
        series = np.where(np.isfinite(series), series, 1.0) + rng.normal(0.0, 1e-6, size=len(series))

    try:
        mp = stumpy.stump(series, m=m)
        dists = np.asarray(mp[:, 0], dtype=float)
        nn_idx = np.asarray(mp[:, 1], dtype=int)
        # stumpy devuelve inf en ventanas que tocan NaN -> filtrarlas
        dists = np.where(np.isfinite(dists), dists, np.nan)
    except Exception as exc:
        logger.warning("[WARN] Fallback Matrix Profile por error stumpy: %s", exc)
        dists = np.zeros(max(1, len(series) - m + 1), dtype=float)
        nn_idx = np.zeros_like(dists, dtype=int)

    finite_mask = np.isfinite(dists)
    if not np.any(finite_mask):
        return {
            "mp_discord_score": 0.0,
            "mp_motif_score": 0.0,
            "mp_discord_depth": 0.0,
            "discord_idx": 0,
            "motif_idx_1": 0,
            "motif_idx_2": min(m, len(series) - m),
            "window_size": m,
            "discord_window": {},
            "motif_windows": [],
        }

    med_d = float(np.median(dists[finite_mask]))
    clean_d = np.where(finite_mask, dists, med_d)

    discord_idx = int(np.argmax(clean_d))
    mp_discord_score = float(clean_d[discord_idx])

    motif_idx_1 = int(np.argmin(clean_d))
    min_d = float(clean_d[motif_idx_1])
    motif_idx_2 = int(nn_idx[motif_idx_1]) if 0 <= int(nn_idx[motif_idx_1]) < len(clean_d) else motif_idx_1
    mp_motif_score = float(1.0 / (max(min_d, 0.0) + 1e-6))
    # Acotar motif_score extremo para evitar dominancia numerica en z-scores
    mp_motif_score = min(mp_motif_score, 1e4)

    # Profundidad de caida negativa dentro de la ventana discord (para distinguir transitos unicos)
    d_slice = series[discord_idx : discord_idx + m]
    baseline_med = float(np.nanmedian(series))
    d_min = float(np.nanmin(d_slice)) if np.any(np.isfinite(d_slice)) else baseline_med
    mp_discord_depth = float(max(0.0, baseline_med - d_min))

    discord_window = {
        "start_idx": discord_idx,
        "end_idx": discord_idx + m - 1,
        "t_start": round(float(t_grid[discord_idx]), 6),
        "t_end": round(float(t_grid[min(len(t_grid) - 1, discord_idx + m - 1)]), 6),
        "time": [round(float(v), 6) for v in t_grid[discord_idx : discord_idx + m]],
        "flux": [
            round(float(v), 6) if math.isfinite(float(v)) else round(baseline_med, 6)
            for v in series[discord_idx : discord_idx + m]
        ],
    }

    motif_windows = []
    for m_idx in (motif_idx_1, motif_idx_2):
        end_i = min(len(t_grid) - 1, m_idx + m - 1)
        motif_windows.append(
            {
                "start_idx": int(m_idx),
                "end_idx": int(end_i),
                "t_start": round(float(t_grid[m_idx]), 6),
                "t_end": round(float(t_grid[end_i]), 6),
            }
        )

    return {
        "mp_discord_score": _clean_float(mp_discord_score, 0.0),
        "mp_motif_score": _clean_float(mp_motif_score, 0.0),
        "mp_discord_depth": _clean_float(mp_discord_depth, 0.0),
        "discord_idx": discord_idx,
        "motif_idx_1": motif_idx_1,
        "motif_idx_2": motif_idx_2,
        "window_size": m,
        "discord_window": discord_window,
        "motif_windows": motif_windows,
    }


def _compute_structural_vector(f_uniform: np.ndarray) -> dict[str, float]:
    """Extrae 29 features estructurales: percentiles, skew, kurtosis, autocorr (10) y FFT (10)."""
    y = np.asarray(f_uniform, dtype=float)
    y = np.where(np.isfinite(y), y, 1.0)
    feats: dict[str, float] = {}

    for p, name in (
        (5, "p05"),
        (10, "p10"),
        (25, "p25"),
        (50, "p50"),
        (75, "p75"),
        (90, "p90"),
        (95, "p95"),
    ):
        feats[name] = _clean_float(np.percentile(y, p), 1.0)

    feats["skewness"] = _clean_float(skew(y, nan_policy="omit"), 0.0)
    feats["kurtosis"] = _clean_float(kurtosis(y, nan_policy="omit"), 0.0)

    # Autocorrelacion en 10 lags
    y_centered = y - float(np.mean(y))
    denom = float(np.dot(y_centered, y_centered))
    for lag in range(1, config.MULTIVIEW_AUTOCORR_LAGS + 1):
        if denom > 1e-12 and lag < len(y_centered):
            ac = float(np.dot(y_centered[:-lag], y_centered[lag:]) / denom)
        else:
            ac = 0.0
        feats[f"autocorr_lag_{lag}"] = _clean_float(ac, 0.0)

    # Energia espectral en 10 bandas FFT normalizadas
    fft_pow = np.abs(np.fft.rfft(y_centered)) ** 2
    if len(fft_pow) > 1:
        fft_pow = fft_pow[1:]  # excluir componente DC
    total_energy = float(np.sum(fft_pow))
    bands = np.array_split(fft_pow, config.MULTIVIEW_SPECTRAL_BANDS)
    for idx, band in enumerate(bands, start=1):
        energy = float(np.sum(band)) / total_energy if total_energy > 1e-15 else 0.0
        feats[f"spec_band_{idx}"] = _clean_float(energy, 0.0)

    return feats


def extract_single_curve_multiview_features(
    time_arr: np.ndarray,
    flux_arr: np.ndarray,
    tmag: float = 12.0,
    contratio: float = 0.05,
) -> dict[str, Any]:
    """
    Extrae todas las features individuales de una curva de luz (Fisica + Matrix Profile + Estructurales).
    Reutilizado tanto por el escaneo Multi-Vista como por el bootstrap de PU Learning.
    """
    baseline_days = float(time_arr[-1] - time_arr[0])
    lc_std = float(np.nanstd(flux_arr))
    lc_points = int(len(time_arr))

    # Vista 1: Fisica clasica
    ls_res = _run_lomb_scargle(time_arr, flux_arr)
    flat_flux = _flatten_lightcurve(time_arr, flux_arr)
    bls_res = _run_bls(time_arr, flat_flux)

    # Vista 2: Matrix Profile (stumpy) sobre grilla uniforme L=1000 (ignorando gaps NaN)
    t_grid, f_uniform, f_for_mp = _resample_uniform_lightcurve(
        time_arr, flat_flux, length=config.MULTIVIEW_UNIFORM_LEN
    )
    mp_res = _compute_matrix_profile_view(
        t_grid, f_for_mp, window_size=config.MULTIVIEW_MP_WINDOW
    )

    # Vista 3: Vector estructural (29 features)
    struct_feats = _compute_structural_vector(f_uniform)

    bls_period = _clean_float(bls_res.get("period"), 0.0)
    bls_duration = _clean_float(bls_res.get("duration"), 0.0)

    features: dict[str, float] = {
        "tmag": _clean_float(tmag, 12.0),
        "contratio": _clean_float(contratio, 0.0),
        "lc_std": _clean_float(lc_std, 0.0),
        "lc_points": float(lc_points),
        "baseline_days": _clean_float(baseline_days, 0.0),
        "ls_period": _clean_float(ls_res.get("period"), 0.0),
        "ls_power": _clean_float(ls_res.get("power"), 0.0),
        "ls_log_fap": _clean_float(ls_res.get("log_fap"), 0.0),
        "ls_amplitude": _clean_float(ls_res.get("amplitude"), 0.0),
        "bls_period": bls_period,
        "bls_sde": _clean_float(bls_res.get("sde"), 0.0),
        "bls_snr": _clean_float(bls_res.get("snr"), 0.0),
        "bls_depth": _clean_float(bls_res.get("depth"), 0.0),
        "bls_duration_ratio": (bls_duration / bls_period) if bls_period > 0 else 0.0,
        "bls_n_transits": float(bls_res.get("n_transits", 0)),
        "odd_even_diff_ratio": _clean_float(bls_res.get("odd_even_diff_ratio"), 0.0),
        "secondary_eclipse_snr": _clean_float(bls_res.get("secondary_eclipse_snr"), 0.0),
        "v_shape_metric": _clean_float(bls_res.get("v_shape_metric"), 1.0),
        "mp_discord_score": mp_res["mp_discord_score"],
        "mp_motif_score": mp_res["mp_motif_score"],
        "mp_discord_depth": mp_res["mp_discord_depth"],
        "ae_mse": 0.0,
        "if_anomaly_score": 0.0,
        "score_physical": 0.0,
        "score_morph": 0.0,
        "score_struct": 0.0,
        "rrf_score": 0.0,
    }
    features.update(struct_feats)

    return {
        "features": features,
        "ls_res": ls_res,
        "bls_res": bls_res,
        "mp_res": mp_res,
        "flat_flux": flat_flux,
        "t_grid": t_grid,
        "f_uniform": f_uniform,
    }


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    a = np.where(np.isfinite(a), a, 0.0)
    lo = float(np.min(a))
    hi = float(np.max(a))
    if hi - lo < 1e-12:
        return np.zeros_like(a)
    return (a - lo) / (hi - lo)


def _zscore_safe(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    a = np.where(np.isfinite(a), a, 0.0)
    std = float(np.std(a))
    if std < 1e-12:
        return np.zeros_like(a)
    return (a - float(np.mean(a))) / std


def _ranks_desc(scores: np.ndarray) -> np.ndarray:
    """Devuelve rankings enteros 1..N ordenados de mayor a menor (1 = mejor)."""
    order = np.argsort(-np.asarray(scores, dtype=float))
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def _maybe_score_pu(features: dict[str, Any], norm_rrf: float) -> tuple[Optional[float], float]:
    try:
        from ml.pu_learner import score_multiview_features

        return score_multiview_features(features, norm_rrf)
    except Exception:
        return None, round(float(norm_rrf), 4)


def compute_multiview_rrf_batch(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Calcula las 3 vistas ortogonales (Fisica, Matrix Profile, Autoencoder + IsolationForest)
    y la fusion Reciprocal Rank Fusion (RRF) sobre un lote en memoria.
    Garantiza cero NaNs en todos los scores y rankings.
    """
    n = len(items)
    if n == 0:
        return []

    # --- Vista 1: Fisica Clasica ---
    bls_sdes = np.array([it["features"]["bls_sde"] for it in items], dtype=float)
    ls_pows = np.array([it["features"]["ls_power"] for it in items], dtype=float)
    score_physical = np.maximum(_minmax_norm(bls_sdes), _minmax_norm(ls_pows))

    # --- Vista 2: Morfologica (Matrix Profile) ---
    discords = np.array([it["features"]["mp_discord_score"] for it in items], dtype=float)
    motifs = np.array([it["features"]["mp_motif_score"] for it in items], dtype=float)
    z_discord = _zscore_safe(discords)
    z_motif = _zscore_safe(motifs)
    score_morph = np.maximum(z_discord, z_motif)

    # --- Vista 3: Estructural (Autoencoder MLPRegressor + IsolationForest) ---
    X_struct = np.array(
        [[it["features"][col] for col in config.MULTIVIEW_STRUCTURAL_COLUMNS] for it in items],
        dtype=float,
    )
    X_struct = np.where(np.isfinite(X_struct), X_struct, 0.0)

    if n >= 4:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_struct)
        X_scaled = np.where(np.isfinite(X_scaled), X_scaled, 0.0)

        ae = MLPRegressor(
            hidden_layer_sizes=config.MULTIVIEW_AE_HIDDEN,
            max_iter=config.MULTIVIEW_AE_MAX_ITER,
            random_state=config.MULTIVIEW_IF_RANDOM_STATE,
        )
        ae.fit(X_scaled, X_scaled)
        X_pred = ae.predict(X_scaled)
        ae_mse = np.mean((X_scaled - X_pred) ** 2, axis=1)

        iso = IsolationForest(
            contamination=min(0.45, max(config.MULTIVIEW_IF_CONTAMINATION, 1.0 / n)),
            random_state=config.MULTIVIEW_IF_RANDOM_STATE,
        )
        iso.fit(X_scaled)
        if_anom = -iso.decision_function(X_scaled)
    else:
        ae_mse = np.zeros(n, dtype=float)
        if_anom = np.zeros(n, dtype=float)

    score_struct = 0.5 * _minmax_norm(ae_mse) + 0.5 * _minmax_norm(if_anom)

    # --- Reciprocal Rank Fusion (RRF) ---
    rank_phys = _ranks_desc(score_physical)
    rank_morph = _ranks_desc(score_morph)
    rank_struct = _ranks_desc(score_struct)

    w1, w2, w3 = config.MULTIVIEW_RRF_WEIGHTS
    k = float(config.MULTIVIEW_RRF_K)
    rrf_raw = (w1 / (k + rank_phys)) + (w2 / (k + rank_morph)) + (w3 / (k + rank_struct))
    rrf_norm = _minmax_norm(rrf_raw) if n > 1 else np.ones(n, dtype=float)

    for i, it in enumerate(items):
        ft = it["features"]
        ft["ae_mse"] = _clean_float(ae_mse[i], 0.0)
        ft["if_anomaly_score"] = _clean_float(if_anom[i], 0.0)
        ft["score_physical"] = _clean_float(score_physical[i], 0.0)
        ft["score_morph"] = _clean_float(score_morph[i], 0.0)
        ft["score_struct"] = _clean_float(score_struct[i], 0.0)
        ft["rrf_score"] = _clean_float(rrf_raw[i], 0.0)

        it["ranks"] = {
            "physical": int(rank_phys[i]),
            "morph": int(rank_morph[i]),
            "struct": int(rank_struct[i]),
        }
        it["z_discord"] = _clean_float(z_discord[i], 0.0)
        it["z_motif"] = _clean_float(z_motif[i], 0.0)
        it["rrf_raw"] = _clean_float(rrf_raw[i], 0.0)
        it["rrf_norm"] = round(float(min(1.0, max(0.0, rrf_norm[i]))), 4)

    return items


def scan_multiview_region(
    ra: Optional[float] = None,
    dec: Optional[float] = None,
    radius_deg: float = config.TESS_DEFAULT_RADIUS_DEG,
    limit: int = 40,
    db_path: Path | str = config.DB_PATH,
    tmag_min: float = config.TESS_TMAG_MIN,
    tmag_max: float = config.TESS_TMAG_MAX,
    max_contratio: float = config.TESS_MAX_CONTRATIO,
    target_categories: Optional[set[str]] = None,
    run_standard_vet: bool = True,
    progress_callback: Any = None,
) -> dict[str, Any]:
    """
    Ejecuta el Plan C (TESS Multi-Vista + RRF + PU Learning) sobre un lote de curvas TESS.
    """
    db.init_db(db_path)

    allowed_categories = (
        set(target_categories)
        if target_categories is not None
        else {"single_transit_candidate", "morphological_anomaly"}
    )

    if ra is not None and dec is not None:
        regions = [{"name": f"Custom ({ra:.2f}, {dec:+.2f})", "ra": ra, "dec": dec, "radius_deg": radius_deg}]
    else:
        regions = list(config.TESS_DEFAULT_REGIONS)

    scanned_ids = db.get_scanned_target_ids("TESS_MULTIVIEW", db_path=db_path)
    summary = {
        "source": "TESS_MULTIVIEW",
        "processed": 0,
        "curves_loaded": 0,
        "shortlisted": 0,
        "candidates": 0,
        "known_objects": 0,
        "vetted_out": 0,
        "clean_hallazgos": 0,
        "hallazgos_files": [],
        "no_signal": 0,
        "errors": 0,
    }

    batch_items: list[dict[str, Any]] = []

    for region in regions:
        if summary["processed"] >= limit:
            break

        if progress_callback:
            progress_callback(0.05, f"[MULTIVIEW] Consultando TIC en {region['name']}...")

        logger.info(
            "[MULTIVIEW] Consultando TIC en %s: RA=%.3f, Dec=%.3f, r=%.2f deg",
            region["name"],
            region["ra"],
            region["dec"],
            region["radius_deg"],
        )
        try:
            tic_table = _query_tic_region(
                region["ra"],
                region["dec"],
                region["radius_deg"],
                tmag_min=tmag_min,
                tmag_max=tmag_max,
                max_contratio=max_contratio,
            )
        except Exception as exc:
            logger.error("[ERROR] Error consultando TIC en %s: %s", region["name"], exc)
            continue

        targets = _extract_tic_targets(tic_table, scanned_ids, max_contratio=max_contratio)
        logger.info("[MULTIVIEW] Objetivos elegibles: %d", len(targets))

        for target in targets:
            if summary["processed"] >= limit:
                break

            target_id = target["target_id"]
            ra_t = target["ra"]
            dec_t = target["dec"]
            summary["processed"] += 1
            scanned_ids.add(target_id)

            if progress_callback:
                frac = 0.08 + 0.62 * (summary["processed"] / max(1, limit))
                progress_callback(frac, f"[MULTIVIEW {summary['processed']}/{limit}] Extrayendo vistas de {target_id}...")

            logger.info("[%d/%d] [MULTIVIEW] Descargando y procesando %s", summary["processed"], limit, target_id)

            try:
                search_res = _search_tess_lightcurves(target_id)
                subset = _select_search_rows(search_res)
                if subset is None or len(subset) == 0:
                    db.record_scanned_target(target_id, "TESS_MULTIVIEW", ra_t, dec_t, "no_signal", db_path=db_path)
                    summary["no_signal"] += 1
                    continue

                lc_data = _download_lc_to_arrays(subset)
                if lc_data is None:
                    db.record_scanned_target(target_id, "TESS_MULTIVIEW", ra_t, dec_t, "no_signal", db_path=db_path)
                    summary["no_signal"] += 1
                    continue

                time_arr, flux_arr, is_btjd = lc_data
                extracted = extract_single_curve_multiview_features(
                    time_arr,
                    flux_arr,
                    tmag=target["tmag"],
                    contratio=target["contratio"],
                )
                extracted.update(
                    {
                        "target": target,
                        "time_arr": time_arr,
                        "flux_arr": flux_arr,
                        "is_btjd": is_btjd,
                    }
                )
                batch_items.append(extracted)
                summary["curves_loaded"] += 1
            except Exception as exc:
                logger.exception("[ERROR] Fallo en %s (Plan C): %s", target_id, exc)
                db.record_scanned_target(target_id, "TESS_MULTIVIEW", ra_t, dec_t, "error", db_path=db_path)
                summary["errors"] += 1

    if not batch_items:
        logger.warning("[WARN] No se cargaron curvas validas en el lote Multi-Vista.")
        return summary

    if progress_callback:
        progress_callback(0.75, f"[MULTIVIEW] Ejecutando Autoencoder, IsolationForest y fusion RRF sobre {len(batch_items)} curvas...")

    scored_items = compute_multiview_rrf_batch(batch_items)
    scored_items.sort(key=lambda x: x["rrf_raw"], reverse=True)

    # Seleccionar Top 10% por RRF o cualquier estrella en Top 3 de alguna vista
    top_n = max(1, math.ceil(config.MULTIVIEW_TOP_FRACTION * len(scored_items)))
    shortlisted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for rank_idx, it in enumerate(scored_items, start=1):
        r = it["ranks"]
        in_top_rrf = rank_idx <= top_n
        in_top_view = min(r["physical"], r["morph"], r["struct"]) <= config.MULTIVIEW_VIEW_TOP_K
        if in_top_rrf or in_top_view:
            shortlisted.append(it)
        else:
            rejected.append(it)

    # Guardar no seleccionados como no_signal CON features_json para alimentar conjunto U de PU Learning
    for it in rejected:
        t = it["target"]
        db.record_scanned_target(
            t["target_id"],
            "TESS_MULTIVIEW",
            t["ra"],
            t["dec"],
            "no_signal",
            db_path=db_path,
            features_json=it["features"],
        )
        summary["no_signal"] += 1

    summary["shortlisted"] = len(shortlisted)
    logger.info(
        "[MULTIVIEW] Fusion RRF completa: %d curvas -> %d preseleccionadas para cross-match.",
        len(scored_items),
        len(shortlisted),
    )

    for idx, it in enumerate(shortlisted, start=1):
        t = it["target"]
        target_id = t["target_id"]
        ra_t = t["ra"]
        dec_t = t["dec"]

        if progress_callback:
            frac = 0.78 + 0.20 * (idx / max(1, len(shortlisted)))
            progress_callback(frac, f"[MULTIVIEW] Cross-match [{idx}/{len(shortlisted)}]: {target_id}...")

        try:
            # Clasificacion Plan C: single_transit_candidate si domina discord con caida negativa
            if it["z_discord"] >= it["z_motif"] and it["features"]["mp_discord_depth"] > 0.002:
                signal_type = "single_transit_candidate"
            else:
                signal_type = "morphological_anomaly"

            if signal_type not in allowed_categories:
                db.record_scanned_target(
                    target_id,
                    "TESS_MULTIVIEW",
                    ra_t,
                    dec_t,
                    "vetted_out",
                    db_path=db_path,
                    features_json=it["features"],
                )
                summary["vetted_out"] += 1
                continue

            cm = check_official_catalogs(ra_t, dec_t)
            if cm["is_known_object"]:
                logger.info(
                    "[KNOWN] %s descartado por cross-match: %s",
                    target_id,
                    "; ".join(cm["reasons"]),
                )
                db.record_scanned_target(
                    target_id,
                    "TESS_MULTIVIEW",
                    ra_t,
                    dec_t,
                    "known_object",
                    db_path=db_path,
                    features_json=it["features"],
                )
                summary["known_objects"] += 1
                continue

            # Determinar periodo/t0/profundidad representativos para la ficha
            bls_res = it["bls_res"]
            ls_res = it["ls_res"]
            mp_res = it["mp_res"]
            time_arr = it["time_arr"]
            flux_arr = it["flux_arr"]
            flat_flux = it["flat_flux"]

            if signal_type == "single_transit_candidate":
                period_days = None
                dw = mp_res["discord_window"]
                t0_raw = 0.5 * (dw.get("t_start", float(time_arr[0])) + dw.get("t_end", float(time_arr[0])))
                depth_or_amp = it["features"]["mp_discord_depth"]
                fold_period = _clean_float(bls_res.get("period"), 1.0) or 1.0
                pg_periods = bls_res.get("periods", ls_res.get("periods", np.array([])))
                pg_powers = bls_res.get("powers", ls_res.get("powers", np.array([])))
                det = "MULTIVIEW_DISCORD"
            else:
                if bls_res.get("passed"):
                    period_days = _clean_float(bls_res.get("period"), 0.0) or None
                    t0_raw = _clean_float(bls_res.get("t0"), float(time_arr[0]))
                    depth_or_amp = _clean_float(bls_res.get("depth"), it["features"]["ls_amplitude"])
                    fold_period = period_days or 1.0
                    pg_periods = bls_res.get("periods", np.array([]))
                    pg_powers = bls_res.get("powers", np.array([]))
                    det = "MULTIVIEW_BLS"
                else:
                    period_days = _clean_float(ls_res.get("period"), 0.0) or None
                    t0_raw = float(time_arr[int(np.nanargmin(flux_arr))])
                    depth_or_amp = _clean_float(ls_res.get("amplitude"), it["features"]["mp_discord_depth"])
                    fold_period = period_days or 1.0
                    pg_periods = ls_res.get("periods", np.array([]))
                    pg_powers = ls_res.get("powers", np.array([]))
                    det = "MULTIVIEW_MORPH"

            t0_bjd = t0_raw + BTJD_OFFSET if (it["is_btjd"] or t0_raw < 2400000.0) else t0_raw

            plot_data = _build_plot_data(
                time_arr=time_arr,
                flux_arr=flux_arr,
                flat_flux=flat_flux,
                period=fold_period,
                t0=t0_raw,
                detector=det,
                pg_periods=np.asarray(pg_periods, dtype=float),
                pg_powers=np.asarray(pg_powers, dtype=float),
            )
            plot_data.update(
                {
                    "discord_window": mp_res["discord_window"],
                    "motif_windows": mp_res["motif_windows"],
                    "ranks": it["ranks"],
                    "rrf_score": it["rrf_raw"],
                    "rrf_norm": it["rrf_norm"],
                    "z_discord": it["z_discord"],
                    "z_motif": it["z_motif"],
                }
            )

            heuristic_score = it["rrf_norm"]
            ml_score, final_score = _maybe_score_pu(it["features"], heuristic_score)

            # Vetting estandar completo para candidatos destacados de Plan C
            if run_standard_vet and (signal_type == "single_transit_candidate" or final_score >= 0.75):
                try:
                    from utils.deep_vet import run_standard_candidate_vetting

                    vet = run_standard_candidate_vetting(
                        target_id=target_id,
                        source="TESS_MULTIVIEW",
                        ra_deg=ra_t,
                        dec_deg=dec_t,
                        mag=t["tmag"],
                        signal_type=signal_type,
                        tic_id=t["tic_id"],
                        auto_create_hallazgo=True,
                        db_path=db_path,
                    )
                    cm["standard_vetting"] = {
                        "verdict": vet["verdict"],
                        "discard_reasons": vet["discard_reasons"],
                        "alias": vet.get("alias"),
                        "hallazgo_md": vet.get("hallazgo_md"),
                        "output_dir": vet.get("output_dir"),
                    }
                    if vet["verdict"] == "BLENDED_NEIGHBOR":
                        db.record_scanned_target(
                            target_id, "TESS_MULTIVIEW", ra_t, dec_t, "vetted_out",
                            db_path=db_path, features_json=it["features"],
                        )
                        summary["vetted_out"] += 1
                        continue
                    if vet["verdict"] == "KNOWN_OBJECT":
                        db.record_scanned_target(
                            target_id, "TESS_MULTIVIEW", ra_t, dec_t, "known_object",
                            db_path=db_path, features_json=it["features"],
                        )
                        summary["known_objects"] += 1
                        continue
                    if vet.get("hallazgo_md"):
                        summary["clean_hallazgos"] += 1
                        summary["hallazgos_files"].append(vet["hallazgo_md"])
                except Exception as vet_exc:
                    logger.warning("[WARN] Error en vetting estandar Plan C para %s: %s", target_id, vet_exc)

            db.insert_candidate(
                {
                    "target_id": target_id,
                    "source": "TESS_MULTIVIEW",
                    "ra": ra_t,
                    "dec": dec_t,
                    "mag": t["tmag"],
                    "signal_type": signal_type,
                    "period_days": round(float(period_days), 6) if period_days is not None else None,
                    "t0_bjd": round(float(t0_bjd), 6),
                    "depth_or_amp": round(float(depth_or_amp), 6),
                    "heuristic_score": heuristic_score,
                    "ml_score": ml_score,
                    "final_score": final_score,
                    "features_json": it["features"],
                    "plot_data_json": plot_data,
                    "crossmatch_json": cm,
                },
                db_path=db_path,
            )
            db.record_scanned_target(
                target_id,
                "TESS_MULTIVIEW",
                ra_t,
                dec_t,
                "candidate",
                db_path=db_path,
                features_json=it["features"],
            )
            summary["candidates"] += 1
            logger.info(
                "[OK] NUEVO CANDIDATO MULTIVIEW: %s | tipo=%s | RRF=%.3f | score=%.3f | ranks=P#%d/M#%d/S#%d",
                target_id,
                signal_type,
                heuristic_score,
                final_score,
                it["ranks"]["physical"],
                it["ranks"]["morph"],
                it["ranks"]["struct"],
            )
        except Exception as exc:
            logger.exception("[ERROR] Fallo procesando preseleccionado %s: %s", target_id, exc)
            db.record_scanned_target(target_id, "TESS_MULTIVIEW", ra_t, dec_t, "error", db_path=db_path)
            summary["errors"] += 1

    from utils.provenance import (
        DEFAULT_RANDOM_SEED,
        POCHO_VERSION,
        collect_environment_provenance,
        compute_expected_random_fp,
    )

    thresholds_used = {
        "tmag_min": tmag_min,
        "tmag_max": tmag_max,
        "max_contratio": max_contratio,
        "ls_max_fap": config.LS_MAX_FAP,
        "bls_min_sde": config.BLS_MIN_SDE,
        "rrf_top_fraction": config.MULTIVIEW_TOP_FRACTION,
    }
    n_exam = int(summary.get("processed", 0))
    exp_fp = compute_expected_random_fp(n_exam, "tess-multiview", thresholds_used)
    prov = collect_environment_provenance(seed=DEFAULT_RANDOM_SEED)
    summary["n_stars_examined"] = n_exam
    summary["thresholds_used"] = thresholds_used
    summary["expected_random_fp"] = exp_fp
    summary["provenance"] = prov
    try:
        summary["scan_run_id"] = db.insert_scan_run(
            {
                "source": "TESS_MULTIVIEW",
                "mode": "tess-multiview",
                "region": f"RA={ra:.2f}, Dec={dec:+.2f}, r={radius_deg:.1f} deg" if (ra is not None and dec is not None) else "default_regions",
                "n_stars_examined": n_exam,
                "n_candidates": int(summary["candidates"]),
                "thresholds_used": thresholds_used,
                "expected_random_fp": exp_fp,
                "adql_query": None,
                "random_seed": DEFAULT_RANDOM_SEED,
                "pocho_version": POCHO_VERSION,
                "provenance": prov,
            },
            db_path=db_path,
        )
    except Exception:
        pass

    if progress_callback:
        progress_callback(1.0, f"[OK] Escaneo Multi-Vista finalizado: N={n_exam} examinadas, {summary['candidates']} candidatos.")
    logger.info("[OK] Escaneo Multi-Vista finalizado: %s", summary)
    return summary
