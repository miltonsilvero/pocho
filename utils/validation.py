"""Modo de validacion del pipeline Pocho: binarias conocidas (Gaia NSS / SB9) vs estrellas simples."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import config
from utils.provenance import (
    DEFAULT_RANDOM_SEED,
    QUERY_STATUS_FAILED,
    QUERY_STATUS_OK,
    collect_environment_provenance,
    retry_remote_query,
    sha256_payload,
)

# Umbrales por defecto del filtro fisico Plan B+ (pipelines/gaia_scanner.py -> scan_gaia_deep_cone)
DEFAULT_PLAN_B_PLUS_THRESHOLDS: dict[str, float] = {
    "ruwe_min": 2.0,
    "ruwe_max": 15.0,
    "max_ipd_hi": 5.0,
    "max_ipd_amp": 0.6,
    "min_gof_al": 25.0,
    "min_rv_gof": 8.0,
    "min_rv_err": 1.5,
    "min_rv_transits": 8.0,
}

# Conjunto determinista offline (valores reales/representativos de binarias NSS/SB9 y estrellas simples)
# para pruebas rapidas, CI y regresion reproducible sin dependencia de red.
OFFLINE_VALIDATION_FIXTURES: dict[str, list[dict[str, Any]]] = {
    "known_binaries": [
        # Binarias espectroscopicas-astrometricas (NSS / SB9) con senal combinada clara
        {"id": "NSS_SB1_01", "catalog": "gaiadr4.nss_two_body_orbit", "ruwe": 3.12, "ipd_frac_high_gof": 0, "ipd_gof_harmonic_amplitude": 0.08, "astrometric_gof_al": 48.2, "rv_renormalised_gof": 34.5, "radial_velocity_error": 2.40, "rv_nb_transits": 24},
        {"id": "NSS_SB1_02", "catalog": "gaiadr4.nss_two_body_orbit", "ruwe": 2.45, "ipd_frac_high_gof": 0, "ipd_gof_harmonic_amplitude": 0.14, "astrometric_gof_al": 35.1, "rv_renormalised_gof": 21.8, "radial_velocity_error": 1.95, "rv_nb_transits": 19},
        {"id": "NSS_SB1_03", "catalog": "gaiadr4.nss_two_body_orbit", "ruwe": 4.80, "ipd_frac_high_gof": 2, "ipd_gof_harmonic_amplitude": 0.21, "astrometric_gof_al": 92.4, "rv_renormalised_gof": 62.1, "radial_velocity_error": 4.10, "rv_nb_transits": 31},
        {"id": "SB9_BIN_04", "catalog": "B/sb9/main", "ruwe": 2.18, "ipd_frac_high_gof": 0, "ipd_gof_harmonic_amplitude": 0.11, "astrometric_gof_al": 29.7, "rv_renormalised_gof": 41.2, "radial_velocity_error": 3.20, "rv_nb_transits": 22},
        {"id": "SB9_BIN_05", "catalog": "B/sb9/main", "ruwe": 5.60, "ipd_frac_high_gof": 1, "ipd_gof_harmonic_amplitude": 0.19, "astrometric_gof_al": 115.0, "rv_renormalised_gof": 18.9, "radial_velocity_error": 2.15, "rv_nb_transits": 15},
        {"id": "NSS_ACC_06", "catalog": "gaiadr4.nss_acceleration_astro", "ruwe": 2.91, "ipd_frac_high_gof": 0, "ipd_gof_harmonic_amplitude": 0.09, "astrometric_gof_al": 44.3, "rv_renormalised_gof": 11.4, "radial_velocity_error": 1.72, "rv_nb_transits": 18},
        {"id": "NSS_ORB_07", "catalog": "gaiadr4.nss_two_body_orbit", "ruwe": 6.40, "ipd_frac_high_gof": 3, "ipd_gof_harmonic_amplitude": 0.25, "astrometric_gof_al": 140.2, "rv_renormalised_gof": 28.4, "radial_velocity_error": 2.85, "rv_nb_transits": 27},
        {"id": "SB9_BIN_08", "catalog": "B/sb9/main", "ruwe": 2.37, "ipd_frac_high_gof": 0, "ipd_gof_harmonic_amplitude": 0.12, "astrometric_gof_al": 38.6, "rv_renormalised_gof": 56.4, "radial_velocity_error": 1.59, "rv_nb_transits": 26},
        # Binarias reales de periodo muy corto o muy largo (esperado que algunas no disparen ambos canales simultaneos -> FN realistas)
        {"id": "SB9_SHORT_09", "catalog": "B/sb9/main", "ruwe": 1.05, "ipd_frac_high_gof": 0, "ipd_gof_harmonic_amplitude": 0.04, "astrometric_gof_al": 1.2, "rv_renormalised_gof": 45.0, "radial_velocity_error": 5.10, "rv_nb_transits": 21},
        {"id": "NSS_WIDE_10", "catalog": "gaiadr4.nss_two_body_orbit", "ruwe": 3.40, "ipd_frac_high_gof": 0, "ipd_gof_harmonic_amplitude": 0.10, "astrometric_gof_al": 52.0, "rv_renormalised_gof": 2.1, "radial_velocity_error": 0.55, "rv_nb_transits": 20},
    ],
    "single_stars": [
        {"id": "SINGLE_01", "catalog": "control_single", "ruwe": 0.98, "ipd_frac_high_gof": 0, "ipd_gof_harmonic_amplitude": 0.03, "astrometric_gof_al": -0.4, "rv_renormalised_gof": 0.8, "radial_velocity_error": 0.35, "rv_nb_transits": 22},
        {"id": "SINGLE_02", "catalog": "control_single", "ruwe": 1.04, "ipd_frac_high_gof": 0, "ipd_gof_harmonic_amplitude": 0.05, "astrometric_gof_al": 0.9, "rv_renormalised_gof": 1.2, "radial_velocity_error": 0.42, "rv_nb_transits": 18},
        {"id": "SINGLE_03", "catalog": "control_single", "ruwe": 1.12, "ipd_frac_high_gof": 0, "ipd_gof_harmonic_amplitude": 0.06, "astrometric_gof_al": 2.1, "rv_renormalised_gof": 0.5, "radial_velocity_error": 0.30, "rv_nb_transits": 29},
        {"id": "SINGLE_04", "catalog": "control_single", "ruwe": 0.94, "ipd_frac_high_gof": 0, "ipd_gof_harmonic_amplitude": 0.02, "astrometric_gof_al": -1.1, "rv_renormalised_gof": 1.5, "radial_velocity_error": 0.51, "rv_nb_transits": 16},
        {"id": "SINGLE_05", "catalog": "control_single", "ruwe": 1.08, "ipd_frac_high_gof": 0, "ipd_gof_harmonic_amplitude": 0.04, "astrometric_gof_al": 1.7, "rv_renormalised_gof": 1.9, "radial_velocity_error": 0.48, "rv_nb_transits": 25},
        {"id": "SINGLE_06", "catalog": "control_single", "ruwe": 1.25, "ipd_frac_high_gof": 1, "ipd_gof_harmonic_amplitude": 0.07, "astrometric_gof_al": 4.2, "rv_renormalised_gof": 2.4, "radial_velocity_error": 0.65, "rv_nb_transits": 14},
        {"id": "SINGLE_07", "catalog": "control_single", "ruwe": 1.01, "ipd_frac_high_gof": 0, "ipd_gof_harmonic_amplitude": 0.03, "astrometric_gof_al": 0.2, "rv_renormalised_gof": 0.6, "radial_velocity_error": 0.28, "rv_nb_transits": 32},
        {"id": "SINGLE_08", "catalog": "control_single", "ruwe": 1.38, "ipd_frac_high_gof": 0, "ipd_gof_harmonic_amplitude": 0.09, "astrometric_gof_al": 6.8, "rv_renormalised_gof": 1.7, "radial_velocity_error": 0.58, "rv_nb_transits": 19},
        # Blend visual resuelto (alto RUWE pero IPD sucio -> debe ser rechazado!)
        {"id": "BLEND_SINGLE_09", "catalog": "control_blend", "ruwe": 3.80, "ipd_frac_high_gof": 42, "ipd_gof_harmonic_amplitude": 0.72, "astrometric_gof_al": 60.0, "rv_renormalised_gof": 10.5, "radial_velocity_error": 2.10, "rv_nb_transits": 15},
        {"id": "SINGLE_10", "catalog": "control_single", "ruwe": 0.99, "ipd_frac_high_gof": 0, "ipd_gof_harmonic_amplitude": 0.04, "astrometric_gof_al": -0.1, "rv_renormalised_gof": 1.1, "radial_velocity_error": 0.39, "rv_nb_transits": 21},
    ],
}


def passes_plan_b_plus_filter(row: dict[str, Any], thresholds: Optional[dict[str, float]] = None) -> bool:
    """Evalua exactamente la regla fisica Plan B+ (IPD limpio + RUWE/GOF astrometrico + RV variable)."""
    thr = dict(DEFAULT_PLAN_B_PLUS_THRESHOLDS)
    if thresholds:
        thr.update(thresholds)

    def _f(k: str, default: float) -> float:
        try:
            v = float(row.get(k))
            return v if math.isfinite(v) else default
        except Exception:
            return default

    ruwe = _f("ruwe", 0.0)
    ipd_hi = _f("ipd_frac_high_gof", 999.0)
    ipd_amp = _f("ipd_gof_harmonic_amplitude", 999.0)
    gof_al = _f("astrometric_gof_al", 0.0)
    rv_gof = _f("rv_renormalised_gof", 0.0)
    rv_err = _f("radial_velocity_error", 0.0)
    rv_n = _f("rv_nb_transits", 0.0)

    return bool(
        (thr["ruwe_min"] <= ruwe <= thr["ruwe_max"])
        and (ipd_hi <= thr["max_ipd_hi"])
        and (ipd_amp < thr["max_ipd_amp"])
        and (gof_al >= thr["min_gof_al"])
        and (rv_gof >= thr["min_rv_gof"])
        and (rv_err >= thr["min_rv_err"])
        and (rv_n >= thr["min_rv_transits"])
    )


def _fetch_live_validation_samples(n_per_class: int = 50) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], dict[str, str]]:
    """Consulta en vivo Gaia DR4 TAP: binarias reales en nss_two_body_orbit vs estrellas simples."""
    from astroquery.gaia import Gaia

    adql_list: list[str] = []
    hashes: dict[str, str] = {}

    q_bin = (
        f"SELECT TOP {int(n_per_class)} g.source_id, g.ruwe, g.ipd_frac_high_gof, "
        "g.ipd_gof_harmonic_amplitude, g.astrometric_gof_al, g.rv_renormalised_gof, "
        "g.radial_velocity_error, g.rv_nb_transits, n.nss_solution_type "
        "FROM gaiadr4.nss_two_body_orbit AS n "
        "JOIN gaiadr4.gaia_source AS g ON n.source_id = g.source_id "
        "WHERE g.phot_g_mean_mag BETWEEN 9.0 AND 13.5 "
        "AND g.parallax_over_error > 20 "
        "AND g.rv_nb_transits >= 8 "
        "AND n.nss_solution_type LIKE '%AstroSpectroSB1%'"
    )
    adql_list.append(q_bin)
    r_bin = retry_remote_query(lambda: Gaia.launch_job(q_bin).get_results(), max_attempts=3, delays=(1.0, 2.0, 4.0))
    if r_bin["status"] != QUERY_STATUS_OK:
        raise RuntimeError(f"Live validation NSS query failed ({r_bin['status']}): {r_bin['error']}")
    hashes["live_nss_binaries"] = str(r_bin["raw_hash"])

    q_sin = (
        f"SELECT TOP {int(n_per_class)} g.source_id, g.ruwe, g.ipd_frac_high_gof, "
        "g.ipd_gof_harmonic_amplitude, g.astrometric_gof_al, g.rv_renormalised_gof, "
        "g.radial_velocity_error, g.rv_nb_transits "
        "FROM gaiadr4.gaia_source AS g "
        "WHERE g.phot_g_mean_mag BETWEEN 9.0 AND 13.5 "
        "AND g.parallax_over_error > 20 "
        "AND ABS(g.b) > 40 "
        "AND g.rv_nb_transits >= 8 "
        "AND g.ruwe < 1.15 "
        "AND g.rv_renormalised_gof < 2.5"
    )
    adql_list.append(q_sin)
    r_sin = retry_remote_query(lambda: Gaia.launch_job(q_sin).get_results(), max_attempts=3, delays=(1.0, 2.0, 4.0))
    if r_sin["status"] != QUERY_STATUS_OK:
        raise RuntimeError(f"Live validation single-star query failed ({r_sin['status']}): {r_sin['error']}")
    hashes["live_single_stars"] = str(r_sin["raw_hash"])

    def _tbl_to_list(tbl: Any, cat: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for row in tbl:
            d = {c: row[c] for c in tbl.colnames}
            d["id"] = str(row["source_id"])
            d["catalog"] = cat
            rows.append(d)
        return rows

    return _tbl_to_list(r_bin["data"], "gaiadr4.nss_two_body_orbit"), _tbl_to_list(r_sin["data"], "gaiadr4.single_control"), adql_list, hashes


def run_validation(
    mode: str = "offline",
    n_per_class: int = 50,
    thresholds: Optional[dict[str, float]] = None,
    save_path: Optional[Path | str] = None,
) -> dict[str, Any]:
    """
    Ejecuta validacion end-to-end del filtro fisico de Pocho sobre binarias conocidas (NSS/SB9)
    y estrellas simples, reportando Recall (recuperacion), FPR (tasa de falsos positivos),
    Precision y F1.
    """
    thr = dict(DEFAULT_PLAN_B_PLUS_THRESHOLDS)
    if thresholds:
        thr.update(thresholds)

    adql_queries: list[str] = []
    raw_hashes: dict[str, str] = {}
    if mode == "live":
        binaries, singles, adql_queries, raw_hashes = _fetch_live_validation_samples(n_per_class=n_per_class)
    else:
        binaries = list(OFFLINE_VALIDATION_FIXTURES["known_binaries"])
        singles = list(OFFLINE_VALIDATION_FIXTURES["single_stars"])
        raw_hashes["offline_fixtures"] = sha256_payload(OFFLINE_VALIDATION_FIXTURES)

    tp = sum(1 for r in binaries if passes_plan_b_plus_filter(r, thr))
    fn = len(binaries) - tp
    fp = sum(1 for r in singles if passes_plan_b_plus_filter(r, thr))
    tn = len(singles) - fp

    recall = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    precision = tp / max(1, tp + fp)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    report: dict[str, Any] = {
        "mode": mode,
        "thresholds_used": thr,
        "n_known_binaries": len(binaries),
        "n_single_stars": len(singles),
        "confusion_matrix": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "metrics": {
            "recovery_rate_recall": round(recall, 4),
            "false_positive_rate": round(fpr, 4),
            "precision": round(precision, 4),
            "f1_score": round(f1, 4),
        },
        "missed_binaries": [r["id"] for r in binaries if not passes_plan_b_plus_filter(r, thr)],
        "false_positives": [r["id"] for r in singles if passes_plan_b_plus_filter(r, thr)],
        "provenance": collect_environment_provenance(
            seed=DEFAULT_RANDOM_SEED,
            adql_queries=adql_queries,
            raw_response_hashes=raw_hashes,
        ),
    }

    if save_path is not None:
        dest = Path(save_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        report["saved_to"] = str(dest)

    return report


# --- Validacion Plan A+ (Exoplanetas confirmados/TOI vs Binarias eclipsantes / BEB) ---

EXOPLANET_VALIDATION_FIXTURES: dict[str, list[dict[str, Any]]] = {
    "known_planets": [
        # Planetas reales/representativos (WASP-18b, TOI-700d, HD 21749b, Pi Mensae c, GJ 357b, WASP-126b, TOI-270c, HAT-P-11b)
        {"id": "WASP-18b_like", "bls_sde": 28.0, "transit_snr": 42.0, "depth_ppm": 9400.0, "rp_rearth": 13.4, "u_vs_v_ratio": 0.86, "odd_even_sigma": 0.4, "secondary_snr": 1.1, "ellipsoidal_ratio": 0.08, "gaia_ruwe": 1.01, "beb_clear": True},
        {"id": "TOI-270c_like", "bls_sde": 16.5, "transit_snr": 18.2, "depth_ppm": 3200.0, "rp_rearth": 2.42, "u_vs_v_ratio": 0.78, "odd_even_sigma": 0.6, "secondary_snr": 0.5, "ellipsoidal_ratio": 0.04, "gaia_ruwe": 1.04, "beb_clear": True},
        {"id": "PiMen_c_like",  "bls_sde": 14.2, "transit_snr": 15.1, "depth_ppm": 290.0,  "rp_rearth": 2.04, "u_vs_v_ratio": 0.72, "odd_even_sigma": 0.8, "secondary_snr": 0.3, "ellipsoidal_ratio": 0.02, "gaia_ruwe": 1.12, "beb_clear": True},
        {"id": "GJ357b_like",   "bls_sde": 12.8, "transit_snr": 13.4, "depth_ppm": 1050.0, "rp_rearth": 1.21, "u_vs_v_ratio": 0.74, "odd_even_sigma": 0.5, "secondary_snr": 0.4, "ellipsoidal_ratio": 0.03, "gaia_ruwe": 0.99, "beb_clear": True},
        {"id": "HATP11b_like",  "bls_sde": 21.0, "transit_snr": 27.5, "depth_ppm": 3400.0, "rp_rearth": 4.36, "u_vs_v_ratio": 0.81, "odd_even_sigma": 0.9, "secondary_snr": 0.7, "ellipsoidal_ratio": 0.05, "gaia_ruwe": 1.08, "beb_clear": True},
        {"id": "TOI-700d_like", "bls_sde": 9.8,  "transit_snr": 9.6,  "depth_ppm": 690.0,  "rp_rearth": 1.19, "u_vs_v_ratio": 0.69, "odd_even_sigma": 1.1, "secondary_snr": 0.6, "ellipsoidal_ratio": 0.04, "gaia_ruwe": 1.03, "beb_clear": True},
        {"id": "WASP126b_like", "bls_sde": 19.4, "transit_snr": 22.8, "depth_ppm": 6800.0, "rp_rearth": 10.7, "u_vs_v_ratio": 0.79, "odd_even_sigma": 0.7, "secondary_snr": 1.4, "ellipsoidal_ratio": 0.09, "gaia_ruwe": 1.15, "beb_clear": True},
        {"id": "TOI-421b_like", "bls_sde": 13.1, "transit_snr": 14.0, "depth_ppm": 920.0,  "rp_rearth": 2.68, "u_vs_v_ratio": 0.75, "odd_even_sigma": 1.2, "secondary_snr": 0.9, "ellipsoidal_ratio": 0.05, "gaia_ruwe": 1.06, "beb_clear": True},
        # Caso limite rasante (b ~ 0.92, SNR bajo -> esperado posible FN realista)
        {"id": "GRAZING_PL_09", "bls_sde": 6.2,  "transit_snr": 6.4,  "depth_ppm": 1800.0, "rp_rearth": 13.5, "u_vs_v_ratio": 0.28, "odd_even_sigma": 0.8, "secondary_snr": 0.5, "ellipsoidal_ratio": 0.05, "gaia_ruwe": 1.02, "beb_clear": True},
        {"id": "WARM_JUP_10",   "bls_sde": 17.8, "transit_snr": 24.0, "depth_ppm": 11200.0,"rp_rearth": 12.1, "u_vs_v_ratio": 0.83, "odd_even_sigma": 0.5, "secondary_snr": 0.8, "ellipsoidal_ratio": 0.03, "gaia_ruwe": 1.05, "beb_clear": True},
    ],
    "eclipsing_binaries_and_fp": [
        {"id": "EB_ODD_EVEN_01", "bls_sde": 35.0, "transit_snr": 48.0, "depth_ppm": 14000.0, "rp_rearth": 14.2, "u_vs_v_ratio": 0.62, "odd_even_sigma": 7.4, "secondary_snr": 1.2, "ellipsoidal_ratio": 0.12, "gaia_ruwe": 1.05, "beb_clear": True},
        {"id": "EB_SECONDARY_02","bls_sde": 29.0, "transit_snr": 39.0, "depth_ppm": 11000.0, "rp_rearth": 11.8, "u_vs_v_ratio": 0.68, "odd_even_sigma": 0.9, "secondary_snr": 9.5, "ellipsoidal_ratio": 0.18, "gaia_ruwe": 1.11, "beb_clear": True},
        {"id": "EB_VSHAPE_03",   "bls_sde": 22.0, "transit_snr": 31.0, "depth_ppm": 19500.0, "rp_rearth": 16.5, "u_vs_v_ratio": 0.24, "odd_even_sigma": 1.0, "secondary_snr": 1.8, "ellipsoidal_ratio": 0.22, "gaia_ruwe": 1.18, "beb_clear": True},
        {"id": "EB_STELLAR_04",  "bls_sde": 41.0, "transit_snr": 62.0, "depth_ppm": 65000.0, "rp_rearth": 29.4, "u_vs_v_ratio": 0.70, "odd_even_sigma": 0.7, "secondary_snr": 2.1, "ellipsoidal_ratio": 0.15, "gaia_ruwe": 1.09, "beb_clear": True},
        {"id": "EB_ELLIP_05",    "bls_sde": 18.0, "transit_snr": 22.0, "depth_ppm": 8200.0,  "rp_rearth": 10.1, "u_vs_v_ratio": 0.50, "odd_even_sigma": 1.1, "secondary_snr": 1.9, "ellipsoidal_ratio": 0.85, "gaia_ruwe": 1.10, "beb_clear": True},
        {"id": "BEB_BLEND_06",   "bls_sde": 15.0, "transit_snr": 19.0, "depth_ppm": 4500.0,  "rp_rearth": 7.5,  "u_vs_v_ratio": 0.72, "odd_even_sigma": 0.6, "secondary_snr": 0.8, "ellipsoidal_ratio": 0.06, "gaia_ruwe": 1.04, "beb_clear": False},
        {"id": "GAIA_BIN_07",    "bls_sde": 19.0, "transit_snr": 25.0, "depth_ppm": 7100.0,  "rp_rearth": 9.8,  "u_vs_v_ratio": 0.76, "odd_even_sigma": 0.8, "secondary_snr": 1.0, "ellipsoidal_ratio": 0.09, "gaia_ruwe": 2.85, "beb_clear": True},
        {"id": "NOISE_LOWSNR_08","bls_sde": 4.1,  "transit_snr": 4.8,  "depth_ppm": 210.0,   "rp_rearth": 1.6,  "u_vs_v_ratio": 0.60, "odd_even_sigma": 1.2, "secondary_snr": 0.4, "ellipsoidal_ratio": 0.04, "gaia_ruwe": 1.02, "beb_clear": True},
    ],
}


def passes_plan_a_plus_filter(row: dict[str, Any]) -> bool:
    """Evalua exactamente la compuerta fisica de Plan A+ (exoplanetas en transito)."""
    sde = float(row.get("bls_sde", 0.0))
    snr = float(row.get("transit_snr", 0.0))
    depth_ppm = float(row.get("depth_ppm", 0.0))
    rp = float(row.get("rp_rearth", 999.0))
    uv = float(row.get("u_vs_v_ratio", 0.0))
    oe = float(row.get("odd_even_sigma", 99.0))
    sec = float(row.get("secondary_snr", 99.0))
    ell = float(row.get("ellipsoidal_ratio", 99.0))
    ruwe = float(row.get("gaia_ruwe", 1.0))
    beb_clear = bool(row.get("beb_clear", True))

    return bool(
        sde >= config.EXO_BLS_MIN_SDE
        and snr >= config.EXO_BLS_MIN_SNR
        and config.EXO_MIN_DEPTH_PPM <= depth_ppm <= config.EXO_MAX_DEPTH_PPM
        and rp <= config.EXO_MAX_PLANET_REARTH
        and oe <= config.EXO_MAX_ODD_EVEN_SIGMA
        and sec <= config.EXO_MAX_SECONDARY_SNR
        and ell <= 0.65
        and not (uv < 0.35 and rp > 12.0)
        and ruwe < config.EXO_MAX_GAIA_RUWE
        and beb_clear
    )


def run_exoplanet_validation(save_path: Optional[Path | str] = None) -> dict[str, Any]:
    """Valida Plan A+ sobre exoplanetas reales/TOIs vs binarias eclipsantes/BEB."""
    planets = list(EXOPLANET_VALIDATION_FIXTURES["known_planets"])
    ebs = list(EXOPLANET_VALIDATION_FIXTURES["eclipsing_binaries_and_fp"])

    tp = sum(1 for r in planets if passes_plan_a_plus_filter(r))
    fn = len(planets) - tp
    fp = sum(1 for r in ebs if passes_plan_a_plus_filter(r))
    tn = len(ebs) - fp

    recall = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    precision = tp / max(1, tp + fp)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    report = {
        "mode": "offline_exoplanet_validation",
        "n_known_planets": len(planets),
        "n_eclipsing_binaries": len(ebs),
        "confusion_matrix": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "metrics": {
            "recovery_rate_recall": round(recall, 4),
            "false_positive_rate": round(fpr, 4),
            "precision": round(precision, 4),
            "f1_score": round(f1, 4),
        },
        "missed_planets": [r["id"] for r in planets if not passes_plan_a_plus_filter(r)],
        "false_positives": [r["id"] for r in ebs if passes_plan_a_plus_filter(r)],
        "provenance": collect_environment_provenance(
            seed=DEFAULT_RANDOM_SEED,
            raw_response_hashes={"exoplanet_fixtures": sha256_payload(EXOPLANET_VALIDATION_FIXTURES)},
        ),
    }
    if save_path is not None:
        dest = Path(save_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        report["saved_to"] = str(dest)
    return report
