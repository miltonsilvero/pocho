"""Plan A: Escáner TESS (TIC query, lightkurve en temp, Lomb-Scargle + BLS, vetting y compresión)."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any, Optional

import lightkurve as lk
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.timeseries import BoxLeastSquares, LombScargle
from astroquery.mast import Catalogs

import config
import db
from pipelines.crossmatch import check_official_catalogs
from utils.net import get_logger, with_network_retry

logger = get_logger("pocho.tess")

BTJD_OFFSET = 2457000.0


def _clean_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _maybe_score_ml(source: str, features: dict[str, Any], heuristic_score: float) -> tuple[Optional[float], float]:
    """Intenta aplicar el modelo ML entrenado si ya existe; sino retorna cold-start."""
    try:
        from ml.learner import score_features

        return score_features(source, features, heuristic_score)
    except Exception:
        return None, float(heuristic_score)


@with_network_retry
def _query_tic_region(
    ra: float,
    dec: float,
    radius_deg: float,
    tmag_min: float = config.TESS_TMAG_MIN,
    tmag_max: float = config.TESS_TMAG_MAX,
    max_contratio: float = config.TESS_MAX_CONTRATIO,
):
    Catalogs.TIMEOUT = config.NETWORK_TIMEOUT_SEC
    coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
    table = Catalogs.query_criteria(
        coordinates=coord,
        radius=radius_deg * u.deg,
        catalog="TIC",
        Tmag=[float(tmag_min), float(tmag_max)],
        objType=config.TESS_OBJ_TYPE,
        contratio=[0.0, float(max_contratio)],
    )
    return table


@with_network_retry
def _search_tess_lightcurves(tic_label: str):
    return lk.search_lightcurve(tic_label, mission="TESS")


def _select_search_rows(search_result: Any) -> Any:
    """Prioriza SPOC, luego QLP, y toma los sectores más recientes (hasta TESS_MAX_SECTORS)."""
    if search_result is None or len(search_result) == 0:
        return None

    table = search_result.table
    authors = [str(a).upper() for a in table["author"]]

    selected_indices: list[int] = []
    for preferred in config.TESS_PREFERRED_AUTHORS:
        idxs = [i for i, a in enumerate(authors) if preferred in a]
        if idxs:
            selected_indices = idxs
            break

    if not selected_indices:
        selected_indices = list(range(len(table)))

    # Ordenar por fecha de observación / misión descendente para tomar sectores más recientes
    def _sort_key(idx: int) -> tuple[float, int]:
        try:
            t_min = float(table["t_min"][idx])
        except Exception:
            t_min = 0.0
        return (t_min, idx)

    selected_indices.sort(key=_sort_key, reverse=True)
    chosen = [selected_indices[0]]
    # Solo unir un 2do sector si es consecutivo (< 45 días de diferencia) para evitar gaps de años
    if len(selected_indices) > 1 and config.TESS_MAX_SECTORS >= 2:
        try:
            t0 = float(table["t_min"][selected_indices[0]])
            t1 = float(table["t_min"][selected_indices[1]])
            if abs(t0 - t1) <= 45.0:
                chosen.append(selected_indices[1])
        except Exception:
            pass
    return search_result[chosen]


@with_network_retry
def _download_lc_to_arrays(search_subset: Any) -> Optional[tuple[np.ndarray, np.ndarray, bool]]:
    """
    Descarga curvas en un directorio temporal aislado, extrae arrays NumPy limpios
    y garantiza la eliminación inmediata de cualquier archivo .fits al salir.
    """
    with tempfile.TemporaryDirectory(prefix="pocho_tess_") as tmpdir:
        tmp_path = Path(tmpdir)
        try:
            if len(search_subset) == 1:
                lc = search_subset[0].download(download_dir=str(tmp_path))
            else:
                collection = search_subset.download_all(download_dir=str(tmp_path))
                if collection is None or len(collection) == 0:
                    return None
                lc = collection.stitch()

            if lc is None:
                return None

            lc = lc.remove_nans()
            if len(lc.time) < config.TESS_MIN_POINTS:
                return None

            # Conservar caídas hacia abajo (tránsitos/eclipses), quitar flares hacia arriba
            lc = lc.remove_outliers(
                sigma_lower=config.TESS_SIGMA_LOWER,
                sigma_upper=config.TESS_SIGMA_UPPER,
            )
            lc = lc.normalize()

            time_arr = np.asarray(lc.time.value, dtype=float)
            flux_arr = np.asarray(lc.flux.value, dtype=float)
            is_btjd = getattr(lc.time, "format", "").lower() == "btjd"

            mask = np.isfinite(time_arr) & np.isfinite(flux_arr)
            time_arr = time_arr[mask]
            flux_arr = flux_arr[mask]
            if len(time_arr) < config.TESS_MIN_POINTS:
                return None

            order = np.argsort(time_arr)
            time_arr = time_arr[order]
            flux_arr = flux_arr[order]
            # Re-normalizar alrededor de 1.0 por seguridad tras el filtrado
            med = float(np.nanmedian(flux_arr))
            if med > 0:
                flux_arr = flux_arr / med

            return time_arr, flux_arr, is_btjd
        finally:
            # Limpieza explícita defensiva antes del cleanup automático de TemporaryDirectory
            for fits_file in tmp_path.rglob("*.fits"):
                try:
                    fits_file.unlink(missing_ok=True)
                except OSError:
                    pass


def _flatten_lightcurve(time_arr: np.ndarray, flux_arr: np.ndarray) -> np.ndarray:
    """Aplana rotación estelar con lightkurve.LightCurve.flatten usando ventana ~1 día."""
    lc = lk.LightCurve(time=time_arr, flux=flux_arr)
    diffs = np.diff(time_arr)
    positive_diffs = diffs[diffs > 0]
    cadence_days = float(np.nanmedian(positive_diffs)) if len(positive_diffs) > 0 else (2.0 / 1440.0)
    cadence_days = max(cadence_days, 1e-4)

    win = int(round(1.0 / cadence_days))
    if win % 2 == 0:
        win += 1
    win = max(11, win)
    max_win = len(time_arr) - 1 if len(time_arr) % 2 == 0 else len(time_arr) - 2
    if max_win < 11:
        return flux_arr.copy()
    win = min(win, max_win)
    if win % 2 == 0:
        win -= 1
    win = max(5, win)

    try:
        flat_lc = lc.flatten(window_length=win)
        flat_flux = np.asarray(flat_lc.flux.value, dtype=float)
        mask = np.isfinite(flat_flux)
        if np.sum(mask) < config.TESS_MIN_POINTS:
            return flux_arr.copy()
        flat_flux = np.where(mask, flat_flux, 1.0)
        return flat_flux
    except Exception:
        return flux_arr.copy()


def _run_lomb_scargle(
    time_arr: np.ndarray,
    flux_arr: np.ndarray,
    min_period: float = config.LS_MIN_PERIOD_DAYS,
    max_period: float = config.LS_MAX_PERIOD_DAYS,
    max_fap: float = config.LS_MAX_FAP,
    min_amplitude: float = config.LS_MIN_AMPLITUDE,
) -> dict[str, Any]:
    """Detector 1: Variabilidad periódica con Lomb-Scargle."""
    min_freq = 1.0 / float(max_period)
    max_freq = 1.0 / float(min_period)
    baseline = max(1.0, float(time_arr[-1] - time_arr[0]))

    ls = LombScargle(time_arr, flux_arr)
    est_n = int(min(10000, max(1000, 5.0 * baseline * (max_freq - min_freq))))
    freq = np.linspace(min_freq, max_freq, est_n)
    power = ls.power(freq)
    if len(power) == 0:
        return {"passed": False}

    best_idx = int(np.nanargmax(power))
    max_power = _clean_float(power[best_idx], 0.0)
    best_period = _clean_float(1.0 / freq[best_idx], 1.0)

    try:
        fap = float(ls.false_alarm_probability(max_power))
    except Exception:
        fap = 1.0
    if not math.isfinite(fap):
        fap = 1.0
    fap_clamped = max(fap, 1e-300)
    log_fap = math.log10(fap_clamped)

    amplitude = float(np.percentile(flux_arr, 95) - np.percentile(flux_arr, 5))
    passed = (
        (fap < float(max_fap))
        and (amplitude > float(min_amplitude))
        and (max_power >= config.LS_MIN_POWER)
    )

    periods = 1.0 / freq
    return {
        "passed": bool(passed),
        "period": best_period,
        "power": max_power,
        "fap": fap,
        "log_fap": log_fap,
        "amplitude": amplitude,
        "periods": periods,
        "powers": np.asarray(power, dtype=float),
    }


def _bin_for_bls(time_arr: np.ndarray, flux_arr: np.ndarray, bin_days: float = 10.0 / 1440.0) -> tuple[np.ndarray, np.ndarray]:
    """Si la cadencia es muy alta (> 6000 pts, ej. 20s o 2min), binea a ~10 min para BLS veloz."""
    if len(time_arr) <= 6000:
        return time_arr, flux_arr
    t0 = time_arr[0]
    bin_ids = np.floor((time_arr - t0) / bin_days).astype(np.int64)
    unique_bins, inverse = np.unique(bin_ids, return_inverse=True)
    counts = np.bincount(inverse)
    t_binned = np.bincount(inverse, weights=time_arr) / counts
    f_binned = np.bincount(inverse, weights=flux_arr) / counts
    return t_binned, f_binned


def _run_bls(
    time_arr: np.ndarray,
    flat_flux: np.ndarray,
    min_period: float = config.BLS_MIN_PERIOD_DAYS,
    max_period_cfg: float = config.BLS_MAX_PERIOD_DAYS,
    min_sde: float = config.BLS_MIN_SDE,
    min_snr: float = config.BLS_MIN_SNR,
    min_transits: int = config.BLS_MIN_TRANSITS,
) -> dict[str, Any]:
    """Detector 2: Tránsitos y eclipses con Box Least Squares."""
    baseline = float(time_arr[-1] - time_arr[0])
    max_period = min(float(max_period_cfg), baseline / 2.0)
    if max_period <= float(min_period) * 1.1:
        return {"passed": False}

    durations = np.linspace(config.BLS_MIN_DURATION_DAYS, config.BLS_MAX_DURATION_DAYS, 8)
    durations = durations[durations < 0.45 * float(min_period)]
    if len(durations) == 0:
        return {"passed": False}

    bls_t, bls_f = _bin_for_bls(time_arr, flat_flux)
    # Estimación robusta del ruido fotométrico (MAD) para que BoxLeastSquares calcule depth_err y SNR reales
    mad_std = 1.4826 * float(np.nanmedian(np.abs(bls_f - np.nanmedian(bls_f))))
    dy = np.full_like(bls_f, max(mad_std, 1e-5))
    bls = BoxLeastSquares(bls_t, bls_f, dy=dy)
    # Grilla acotada para garantizar <2s por estrella incluso en baselines largos
    n_periods = int(min(2500, max(600, baseline * 50.0)))
    period_grid = np.geomspace(float(min_period), max_period, n_periods)
    results = bls.power(period_grid, durations)

    power = np.asarray(results.power, dtype=float)
    periods = np.asarray(results.period, dtype=float)
    finite_mask = np.isfinite(power)
    if not np.any(finite_mask):
        return {"passed": False}

    best_idx = int(np.nanargmax(power))
    max_power = float(power[best_idx])
    med_power = float(np.nanmedian(power[finite_mask]))
    std_power = float(np.nanstd(power[finite_mask]))
    sde = (max_power - med_power) / max(std_power, 1e-12)

    best_period = float(periods[best_idx])
    best_t0 = float(results.transit_time[best_idx])
    best_duration = float(results.duration[best_idx])
    best_depth = _clean_float(results.depth[best_idx], 0.0)

    stats = bls.compute_stats(best_period, best_duration, best_t0)

    # Cantidad real de tránsitos con datos presentes
    per_transit = stats.get("per_transit_count", [])
    n_transits = int(sum(1 for c in per_transit if c > 0))

    # SNR del tránsito
    depth_err = _clean_float(stats.get("depth", (best_depth, np.nan))[1], np.nan)
    depth_val = _clean_float(stats.get("depth", (best_depth, np.nan))[0], best_depth)
    if math.isfinite(depth_err) and depth_err > 0:
        snr = depth_val / depth_err
    else:
        # Fallback empírico si compute_stats no entregó incertidumbre
        phase = ((time_arr - best_t0 + 0.5 * best_period) % best_period) - 0.5 * best_period
        in_tr = np.abs(phase) <= 0.5 * best_duration
        oot = ~in_tr
        oot_std = float(np.nanstd(flat_flux[oot])) if np.sum(oot) > 10 else float(np.nanstd(flat_flux))
        n_in = max(1, int(np.sum(in_tr)))
        snr = depth_val / max(oot_std / math.sqrt(n_in), 1e-9)

    # Odd / Even depth difference ratio
    d_odd = _clean_float(stats.get("depth_odd", (depth_val, 0.0))[0], depth_val)
    d_even = _clean_float(stats.get("depth_even", (depth_val, 0.0))[0], depth_val)
    denom = max(abs(d_odd), abs(d_even), 1e-9)
    odd_even_diff_ratio = abs(d_odd - d_even) / denom

    # Secondary eclipse SNR en fase 0.5
    phase_01 = ((time_arr - best_t0) / best_period) % 1.0
    half_dur_phase = (0.5 * best_duration) / best_period
    sec_mask = np.abs(phase_01 - 0.5) <= max(half_dur_phase, 0.005)
    oot_mask = (
        (phase_01 > max(half_dur_phase * 2.0, 0.05))
        & (phase_01 < (0.5 - max(half_dur_phase * 2.0, 0.05)))
    ) | (
        (phase_01 > (0.5 + max(half_dur_phase * 2.0, 0.05)))
        & (phase_01 < (1.0 - max(half_dur_phase * 2.0, 0.05)))
    )
    if np.sum(sec_mask) >= 3 and np.sum(oot_mask) >= 20:
        oot_med = float(np.nanmedian(flat_flux[oot_mask]))
        oot_std = float(np.nanstd(flat_flux[oot_mask]))
        sec_med = float(np.nanmedian(flat_flux[sec_mask]))
        sec_depth = max(0.0, oot_med - sec_med)
        secondary_eclipse_snr = sec_depth / max(oot_std / math.sqrt(float(np.sum(sec_mask))), 1e-9)
    else:
        secondary_eclipse_snr = 0.0

    # V-shape metric: relación profundidad centro del tránsito vs bordes (U ~ 1.0, V > 1.5)
    phase_signed = ((time_arr - best_t0 + 0.5 * best_period) % best_period) / best_period - 0.5
    center_mask = np.abs(phase_signed) <= (0.25 * best_duration / best_period)
    edge_mask = (np.abs(phase_signed) > (0.25 * best_duration / best_period)) & (
        np.abs(phase_signed) <= (0.55 * best_duration / best_period)
    )
    if np.sum(center_mask) >= 2 and np.sum(edge_mask) >= 2:
        oot_base = float(np.nanmedian(flat_flux[oot_mask])) if np.sum(oot_mask) >= 10 else 1.0
        center_dip = max(0.0, oot_base - float(np.nanmedian(flat_flux[center_mask])))
        edge_dip = max(1e-6, oot_base - float(np.nanmedian(flat_flux[edge_mask])))
        v_shape_metric = min(10.0, center_dip / edge_dip)
    else:
        v_shape_metric = 1.0

    passed = (
        (sde > float(min_sde))
        and (snr > float(min_snr))
        and (n_transits >= int(min_transits))
        and (depth_val > 0)
    )

    return {
        "passed": bool(passed),
        "period": best_period,
        "t0": best_t0,
        "duration": best_duration,
        "depth": depth_val,
        "sde": sde,
        "snr": snr,
        "n_transits": n_transits,
        "odd_even_diff_ratio": _clean_float(odd_even_diff_ratio, 0.0),
        "secondary_eclipse_snr": _clean_float(secondary_eclipse_snr, 0.0),
        "v_shape_metric": _clean_float(v_shape_metric, 1.0),
        "periods": periods,
        "powers": power,
    }


def _compute_tess_heuristic_score(
    signal_type: str,
    ls_res: dict[str, Any],
    bls_res: dict[str, Any],
) -> float:
    """Calcula score heurístico normalizado en [0.0, 1.0]."""
    if signal_type in ("exoplanet_candidate", "eclipsing_binary"):
        sde_norm = min(1.0, max(0.0, (bls_res.get("sde", 0.0) - 5.0) / 15.0))
        snr_norm = min(1.0, max(0.0, (bls_res.get("snr", 0.0) - 6.0) / 20.0))
        odd_even_pen = max(0.0, 1.0 - bls_res.get("odd_even_diff_ratio", 0.0))
        sec_pen = max(0.0, 1.0 - bls_res.get("secondary_eclipse_snr", 0.0) / 8.0)
        score = 0.40 * sde_norm + 0.35 * snr_norm + 0.15 * odd_even_pen + 0.10 * sec_pen
        if signal_type == "eclipsing_binary":
            score *= 0.85
    else:
        power_norm = min(1.0, max(0.0, ls_res.get("power", 0.0)))
        amp_norm = min(1.0, max(0.0, ls_res.get("amplitude", 0.0) / 0.10))
        fap_norm = min(1.0, max(0.0, -ls_res.get("log_fap", 0.0) / 20.0))
        score = 0.45 * power_norm + 0.25 * amp_norm + 0.30 * fap_norm
    return round(float(min(1.0, max(0.0, score))), 4)


def _downsample_xy(x: np.ndarray, y: np.ndarray, max_points: int) -> tuple[list[float], list[float]]:
    if len(x) <= max_points:
        return [round(float(v), 6) for v in x], [round(float(v), 6) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(v), 6) for v in x[idx]], [round(float(v), 6) for v in y[idx]]


def _downsample_periodogram(
    periods: np.ndarray,
    powers: np.ndarray,
    max_points: int,
) -> tuple[list[float], list[float]]:
    """Reduce el periodograma a <= max_points conservando los picos principales."""
    mask = np.isfinite(periods) & np.isfinite(powers)
    p = periods[mask]
    pw = powers[mask]
    if len(p) == 0:
        return [], []

    order = np.argsort(p)
    p = p[order]
    pw = pw[order]

    if len(p) <= max_points:
        return [round(float(v), 6) for v in p], [round(float(v), 6) for v in pw]

    # Preservar el top 40 de picos + muestreo uniforme del resto
    n_peaks = min(40, max_points // 5)
    peak_idx = np.argpartition(pw, -n_peaks)[-n_peaks:]
    grid_idx = np.linspace(0, len(p) - 1, max_points - n_peaks, dtype=int)
    combined = np.unique(np.concatenate([peak_idx, grid_idx]))
    if len(combined) > max_points:
        combined = combined[:max_points]
    combined.sort()
    return [round(float(v), 6) for v in p[combined]], [round(float(v), 6) for v in pw[combined]]


def _build_plot_data(
    time_arr: np.ndarray,
    flux_arr: np.ndarray,
    flat_flux: np.ndarray,
    period: float,
    t0: float,
    detector: str,
    pg_periods: np.ndarray,
    pg_powers: np.ndarray,
) -> dict[str, Any]:
    raw_t, raw_f = _downsample_xy(time_arr, flux_arr, config.PLOT_RAW_MAX_POINTS)

    # Curva plegada en fase [-0.5, 0.5]
    use_flux = flat_flux if detector == "BLS" else flux_arr
    phase = ((time_arr - t0 + 0.5 * period) % period) / period - 0.5
    order = np.argsort(phase)
    phase_sorted = phase[order]
    flux_sorted = use_flux[order]

    folded_p, folded_f = _downsample_xy(phase_sorted, flux_sorted, config.PLOT_FOLDED_POINTS)

    # Curva binned de 50 puntos
    edges = np.linspace(-0.5, 0.5, config.PLOT_FOLDED_BINS + 1)
    binned_p: list[float] = []
    binned_f: list[float] = []
    for i in range(config.PLOT_FOLDED_BINS):
        in_bin = (phase_sorted >= edges[i]) & (phase_sorted < edges[i + 1])
        if np.any(in_bin):
            binned_p.append(round(float(0.5 * (edges[i] + edges[i + 1])), 5))
            binned_f.append(round(float(np.nanmedian(flux_sorted[in_bin])), 6))

    pg_p, pg_pw = _downsample_periodogram(pg_periods, pg_powers, config.PLOT_PERIODOGRAM_MAX_POINTS)

    return {
        "detector": detector,
        "best_period": round(float(period), 6),
        "raw_time": raw_t,
        "raw_flux": raw_f,
        "folded_phase": folded_p,
        "folded_flux": folded_f,
        "binned_phase": binned_p,
        "binned_flux": binned_f,
        "periodogram_period": pg_p,
        "periodogram_power": pg_pw,
    }


def _extract_tic_targets(
    tic_table: Any,
    scanned_ids: set[str],
    max_contratio: float = config.TESS_MAX_CONTRATIO,
) -> list[dict[str, Any]]:
    if tic_table is None or len(tic_table) == 0:
        return []

    targets: list[dict[str, Any]] = []
    colnames = set(tic_table.colnames)
    for row in tic_table:
        tic_id = str(row["ID"]).strip()
        target_id = f"TIC {tic_id}"
        if target_id in scanned_ids:
            continue

        contratio = _clean_float(row["contratio"], np.nan) if "contratio" in colnames else 0.0
        if not math.isfinite(contratio) or contratio >= float(max_contratio):
            continue

        tmag = _clean_float(row["Tmag"], np.nan)
        ra = _clean_float(row["ra"], np.nan)
        dec = _clean_float(row["dec"], np.nan)
        if not (math.isfinite(tmag) and math.isfinite(ra) and math.isfinite(dec)):
            continue

        targets.append(
            {
                "target_id": target_id,
                "tic_id": tic_id,
                "ra": ra,
                "dec": dec,
                "tmag": tmag,
                "contratio": contratio,
            }
        )
    return targets


def scan_tess_region(
    ra: Optional[float] = None,
    dec: Optional[float] = None,
    radius_deg: float = config.TESS_DEFAULT_RADIUS_DEG,
    limit: int = 30,
    db_path: Path | str = config.DB_PATH,
    tmag_min: float = config.TESS_TMAG_MIN,
    tmag_max: float = config.TESS_TMAG_MAX,
    max_contratio: float = config.TESS_MAX_CONTRATIO,
    target_categories: Optional[set[str]] = None,
    ls_min_period: float = config.LS_MIN_PERIOD_DAYS,
    ls_max_period: float = config.LS_MAX_PERIOD_DAYS,
    ls_max_fap: float = config.LS_MAX_FAP,
    ls_min_amplitude: float = config.LS_MIN_AMPLITUDE,
    bls_min_period: float = config.BLS_MIN_PERIOD_DAYS,
    bls_max_period: float = config.BLS_MAX_PERIOD_DAYS,
    bls_min_sde: float = config.BLS_MIN_SDE,
    bls_min_snr: float = config.BLS_MIN_SNR,
    bls_min_transits: int = config.BLS_MIN_TRANSITS,
    vet_exoplanet_max_depth: float = config.VET_EXOPLANET_MAX_DEPTH,
    vet_max_odd_even_diff: float = config.VET_MAX_ODD_EVEN_DIFF,
    vet_max_secondary_snr: float = config.VET_MAX_SECONDARY_SNR,
    run_standard_vet: bool = True,
    progress_callback: Any = None,
) -> dict[str, Any]:
    """
    Ejecuta el escaneo Plan A (TESS) sobre una región o regiones predefinidas |b| > 20°.
    Acepta overrides de parámetros y categorías para la búsqueda manual desde la interfaz.
    """
    db.init_db(db_path)

    allowed_categories = (
        set(target_categories)
        if target_categories is not None
        else {"exoplanet_candidate", "eclipsing_binary", "variable_star"}
    )

    if ra is not None and dec is not None:
        regions = [{"name": f"Custom ({ra:.2f}, {dec:+.2f})", "ra": ra, "dec": dec, "radius_deg": radius_deg}]
    else:
        regions = list(config.TESS_DEFAULT_REGIONS)

    scanned_ids = db.get_scanned_target_ids("TESS", db_path=db_path)
    summary = {
        "source": "TESS",
        "processed": 0,
        "candidates": 0,
        "known_objects": 0,
        "vetted_out": 0,
        "clean_hallazgos": 0,
        "hallazgos_files": [],
        "no_signal": 0,
        "errors": 0,
    }

    for region in regions:
        if summary["processed"] >= limit:
            break

        if progress_callback:
            progress_callback(0.05, f"Consultando catálogo TIC en {region['name']}...")

        logger.info(
            "Consultando TIC en región %s: RA=%.3f, Dec=%.3f, r=%.2f deg (Tmag=[%.1f, %.1f], contratio<%.2f)",
            region["name"],
            region["ra"],
            region["dec"],
            region["radius_deg"],
            tmag_min,
            tmag_max,
            max_contratio,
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
            logger.error("Error consultando catálogo TIC en %s: %s", region["name"], exc)
            continue

        targets = _extract_tic_targets(tic_table, scanned_ids, max_contratio=max_contratio)
        logger.info("TIC candidatos elegibles (no escaneados, contratio<%.2f): %d", max_contratio, len(targets))

        for target in targets:
            if summary["processed"] >= limit:
                break

            target_id = target["target_id"]
            ra_t = target["ra"]
            dec_t = target["dec"]
            summary["processed"] += 1
            scanned_ids.add(target_id)
            if progress_callback:
                frac = 0.10 + 0.88 * (summary["processed"] / max(1, limit))
                progress_callback(frac, f"[{summary['processed']}/{limit}] Analizando {target_id} (Tmag={target['tmag']:.2f})...")
            logger.info("[%d/%d] Procesando %s (Tmag=%.2f, contratio=%.3f)", summary["processed"], limit, target_id, target["tmag"], target["contratio"])

            try:
                search_res = _search_tess_lightcurves(target_id)
                subset = _select_search_rows(search_res)
                if subset is None or len(subset) == 0:
                    db.record_scanned_target(target_id, "TESS", ra_t, dec_t, "no_signal", db_path=db_path)
                    summary["no_signal"] += 1
                    continue

                lc_data = _download_lc_to_arrays(subset)
                if lc_data is None:
                    db.record_scanned_target(target_id, "TESS", ra_t, dec_t, "no_signal", db_path=db_path)
                    summary["no_signal"] += 1
                    continue

                time_arr, flux_arr, is_btjd = lc_data
                baseline_days = float(time_arr[-1] - time_arr[0])
                lc_std = float(np.nanstd(flux_arr))
                lc_points = int(len(time_arr))

                # Detector 1: Lomb-Scargle
                ls_res = _run_lomb_scargle(
                    time_arr,
                    flux_arr,
                    min_period=ls_min_period,
                    max_period=ls_max_period,
                    max_fap=ls_max_fap,
                    min_amplitude=ls_min_amplitude,
                )

                # Detector 2: BLS sobre curva aplanada
                flat_flux = _flatten_lightcurve(time_arr, flux_arr)
                bls_res = _run_bls(
                    time_arr,
                    flat_flux,
                    min_period=bls_min_period,
                    max_period_cfg=bls_max_period,
                    min_sde=bls_min_sde,
                    min_snr=bls_min_snr,
                    min_transits=bls_min_transits,
                )

                if not ls_res.get("passed") and not bls_res.get("passed"):
                    db.record_scanned_target(target_id, "TESS", ra_t, dec_t, "no_signal", db_path=db_path)
                    summary["no_signal"] += 1
                    continue

                # Clasificación heurística inicial
                if bls_res.get("passed"):
                    if (
                        bls_res["depth"] <= float(vet_exoplanet_max_depth)
                        and bls_res["odd_even_diff_ratio"] < float(vet_max_odd_even_diff)
                        and bls_res["secondary_eclipse_snr"] < float(vet_max_secondary_snr)
                    ):
                        signal_type = "exoplanet_candidate"
                    else:
                        signal_type = "eclipsing_binary"
                    detector_used = "BLS"
                    period_days = bls_res["period"]
                    t0_raw = bls_res["t0"]
                    depth_or_amp = bls_res["depth"]
                    pg_periods = bls_res["periods"]
                    pg_powers = bls_res["powers"]
                else:
                    signal_type = "variable_star"
                    detector_used = "LS"
                    period_days = ls_res["period"]
                    # Época del mínimo en la curva para plegado visual
                    t0_raw = float(time_arr[int(np.nanargmin(flux_arr))])
                    depth_or_amp = ls_res["amplitude"]
                    pg_periods = ls_res["periods"]
                    pg_powers = ls_res["powers"]

                # Filtrado por categorías elegidas en Búsqueda Manual
                if signal_type not in allowed_categories:
                    logger.info(
                        "%s descartado por categoría fuera de filtro manual (%s no en %s)",
                        target_id,
                        signal_type,
                        sorted(allowed_categories),
                    )
                    db.record_scanned_target(target_id, "TESS", ra_t, dec_t, "vetted_out", db_path=db_path)
                    summary["vetted_out"] += 1
                    continue

                t0_bjd = t0_raw + BTJD_OFFSET if (is_btjd or t0_raw < 2400000.0) else t0_raw

                # Verificación oficial contra VSX, NASA Archive y SIMBAD
                cm = check_official_catalogs(ra_t, dec_t)
                if cm["is_known_object"]:
                    logger.info(
                        "%s descartado por cross-match (known_object): %s",
                        target_id,
                        "; ".join(cm["reasons"]),
                    )
                    db.record_scanned_target(target_id, "TESS", ra_t, dec_t, "known_object", db_path=db_path)
                    summary["known_objects"] += 1
                    continue

                # Vector de 18 features exactas según especificación
                bls_period = _clean_float(bls_res.get("period"), 0.0)
                bls_duration = _clean_float(bls_res.get("duration"), 0.0)
                features = {
                    "tmag": target["tmag"],
                    "contratio": target["contratio"],
                    "lc_std": lc_std,
                    "lc_points": lc_points,
                    "baseline_days": baseline_days,
                    "ls_period": _clean_float(ls_res.get("period"), 0.0),
                    "ls_power": _clean_float(ls_res.get("power"), 0.0),
                    "ls_log_fap": _clean_float(ls_res.get("log_fap"), 0.0),
                    "ls_amplitude": _clean_float(ls_res.get("amplitude"), 0.0),
                    "bls_period": bls_period,
                    "bls_sde": _clean_float(bls_res.get("sde"), 0.0),
                    "bls_snr": _clean_float(bls_res.get("snr"), 0.0),
                    "bls_depth": _clean_float(bls_res.get("depth"), 0.0),
                    "bls_duration_ratio": (bls_duration / bls_period) if bls_period > 0 else 0.0,
                    "bls_n_transits": int(bls_res.get("n_transits", 0)),
                    "odd_even_diff_ratio": _clean_float(bls_res.get("odd_even_diff_ratio"), 0.0),
                    "secondary_eclipse_snr": _clean_float(bls_res.get("secondary_eclipse_snr"), 0.0),
                    "v_shape_metric": _clean_float(bls_res.get("v_shape_metric"), 1.0),
                }

                heuristic_score = _compute_tess_heuristic_score(signal_type, ls_res, bls_res)
                ml_score, final_score = _maybe_score_ml("TESS", features, heuristic_score)

                # Vetting estandar completo para candidatos destacados de Plan A
                if run_standard_vet and (signal_type == "exoplanet_candidate" or final_score >= 0.75):
                    try:
                        from utils.deep_vet import run_standard_candidate_vetting

                        vet = run_standard_candidate_vetting(
                            target_id=target_id,
                            source="TESS",
                            ra_deg=ra_t,
                            dec_deg=dec_t,
                            mag=target["tmag"],
                            signal_type=signal_type,
                            tic_id=target["tic_id"],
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
                            db.record_scanned_target(target_id, "TESS", ra_t, dec_t, "vetted_out", db_path=db_path)
                            summary["vetted_out"] += 1
                            continue
                        if vet["verdict"] == "KNOWN_OBJECT":
                            db.record_scanned_target(target_id, "TESS", ra_t, dec_t, "known_object", db_path=db_path)
                            summary["known_objects"] += 1
                            continue
                        if vet.get("hallazgo_md"):
                            summary["clean_hallazgos"] += 1
                            summary["hallazgos_files"].append(vet["hallazgo_md"])
                    except Exception as vet_exc:
                        logger.warning("[WARN] Error en vetting estandar TESS para %s: %s", target_id, vet_exc)

                plot_data = _build_plot_data(
                    time_arr=time_arr,
                    flux_arr=flux_arr,
                    flat_flux=flat_flux,
                    period=period_days,
                    t0=t0_raw,
                    detector=detector_used,
                    pg_periods=pg_periods,
                    pg_powers=pg_powers,
                )

                db.insert_candidate(
                    {
                        "target_id": target_id,
                        "source": "TESS",
                        "ra": ra_t,
                        "dec": dec_t,
                        "mag": target["tmag"],
                        "signal_type": signal_type,
                        "period_days": round(float(period_days), 6),
                        "t0_bjd": round(float(t0_bjd), 6),
                        "depth_or_amp": round(float(depth_or_amp), 6),
                        "heuristic_score": heuristic_score,
                        "ml_score": ml_score,
                        "final_score": final_score,
                        "features_json": features,
                        "plot_data_json": plot_data,
                        "crossmatch_json": cm,
                    },
                    db_path=db_path,
                )
                db.record_scanned_target(target_id, "TESS", ra_t, dec_t, "candidate", db_path=db_path)
                summary["candidates"] += 1
                logger.info(
                    "NUEVO CANDIDATO TESS: %s | tipo=%s | P=%.4fd | score=%.3f",
                    target_id,
                    signal_type,
                    period_days,
                    final_score,
                )

            except Exception as exc:
                logger.exception("Error procesando %s: %s", target_id, exc)
                db.record_scanned_target(target_id, "TESS", ra_t, dec_t, "error", db_path=db_path)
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
        "ls_min_power": config.LS_MIN_POWER,
        "bls_min_sde": config.BLS_MIN_SDE,
        "bls_min_snr": config.BLS_MIN_SNR,
    }
    n_exam = int(summary.get("processed", 0))
    exp_fp = compute_expected_random_fp(n_exam, "tess-classic", thresholds_used)
    prov = collect_environment_provenance(seed=DEFAULT_RANDOM_SEED)
    summary["n_stars_examined"] = n_exam
    summary["thresholds_used"] = thresholds_used
    summary["expected_random_fp"] = exp_fp
    summary["provenance"] = prov
    try:
        summary["scan_run_id"] = db.insert_scan_run(
            {
                "source": "TESS",
                "mode": "tess-classic",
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
        progress_callback(1.0, f"Escaneo TESS finalizado: N={n_exam} examinadas, {summary['candidates']} nuevos candidatos.")
    logger.info("Escaneo TESS finalizado: %s", summary)
    return summary
