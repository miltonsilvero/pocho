"""Utilidades de reproducibilidad, provenance SHA-256, backoff de red y calculo de trials/FP por azar."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from datetime import datetime, timezone
from importlib import metadata
from typing import Any, Callable, Iterable, Optional

POCHO_VERSION = "2.6.0"
DEFAULT_RANDOM_SEED = 42

# Estados canonicos de consultas remotas (un fallo de red NUNCA equivale a evidencia negativa)
QUERY_STATUS_OK = "OK"
QUERY_STATUS_NO_DATA = "NO_DATA"
QUERY_STATUS_FAILED = "QUERY_FAILED"


def sha256_payload(payload: Any) -> str:
    """Devuelve el hash SHA-256 determinista de una respuesta cruda (bytes, str, JSON o tabla)."""
    if payload is None:
        raw = b""
    elif isinstance(payload, bytes):
        raw = payload
    elif isinstance(payload, str):
        raw = payload.encode("utf-8", errors="replace")
    else:
        try:
            raw = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False).encode("utf-8")
        except Exception:
            raw = repr(payload).encode("utf-8", errors="replace")
    return hashlib.sha256(raw).hexdigest()


def get_package_versions(
    packages: Iterable[str] = (
        "astropy",
        "astroquery",
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "lightgbm",
        "matplotlib",
        "textual",
    )
) -> dict[str, str]:
    """Recopila versiones exactas instaladas para trazabilidad por corrida."""
    out: dict[str, str] = {}
    for pkg in packages:
        try:
            out[pkg] = metadata.version(pkg)
        except Exception:
            out[pkg] = "not_installed"
    return out


def collect_environment_provenance(
    seed: int = DEFAULT_RANDOM_SEED,
    adql_queries: Optional[list[str]] = None,
    raw_response_hashes: Optional[dict[str, str]] = None,
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Construye bloque estandar de provenance/reproducibilidad por corrida."""
    prov: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "pocho_version": POCHO_VERSION,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "random_seed": int(seed),
        "package_versions": get_package_versions(),
        "adql_queries": list(adql_queries or []),
        "raw_response_hashes": dict(raw_response_hashes or {}),
    }
    if extra:
        prov["extra"] = extra
    return prov


def retry_remote_query(
    fn: Callable[[], Any],
    *,
    is_empty: Optional[Callable[[Any], bool]] = None,
    max_attempts: int = 3,
    delays: tuple[float, ...] = (1.0, 2.0, 4.0),
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """
    Ejecuta una consulta remota con reintentos y backoff exponencial distinguiendo estrictamente:
      - OK: respuesta valida con datos.
      - NO_DATA: respuesta valida del servidor con 0 registros (evidencia negativa real).
      - QUERY_FAILED: timeout, cierre de conexion, HTTP 5xx o error de red (NUNCA evidencia negativa).
    """
    last_err: Optional[str] = None
    attempts = 0
    for idx in range(max(1, int(max_attempts))):
        attempts = idx + 1
        try:
            res = fn()
            empty = bool(is_empty(res)) if is_empty is not None else (res is None or (hasattr(res, "__len__") and len(res) == 0))
            return {
                "status": QUERY_STATUS_NO_DATA if empty else QUERY_STATUS_OK,
                "data": res,
                "attempts": attempts,
                "error": None,
                "raw_hash": sha256_payload(res),
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:220]}"
            if idx + 1 < max_attempts:
                delay = delays[min(idx, len(delays) - 1)]
                if delay > 0:
                    sleep_fn(delay)

    return {
        "status": QUERY_STATUS_FAILED,
        "data": None,
        "attempts": attempts,
        "error": last_err or "Unknown remote query error",
        "raw_hash": None,
    }


def _one_sided_normal_sf(z: float) -> float:
    """Cola superior P(Z >= z) para N(0, 1) usando erfc (sin dependencias externas)."""
    if z <= 0.0:
        return 0.5
    return 0.5 * math.erfc(float(z) / math.sqrt(2.0))


def compute_expected_random_fp(
    n_examined: int,
    mode: str,
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    """
    Estima el numero de falsos positivos esperados por azar (look-elsewhere / trials factor)
    dado N estrellas examinadas y los umbrales aplicados en el escaneo.
    """
    n = max(0, int(n_examined))
    mode_low = (mode or "").lower()

    if mode_low in ("deep-gaia", "gaia-deep", "plan_b_plus"):
        g_thr = float(thresholds.get("min_gof_al", 25.0))
        rv_thr = float(thresholds.get("min_rv_gof", 8.0))
        # Bajo H0 gaussiana estricta, ambos estadisticos son z-scores unilaterales;
        # dado que los residuos de Gaia tienen colas pesadas (no gaussianas), reportamos tanto
        # el limite gaussiano ideal como una cota conservadora con cola exponencial (Student-t/heavy-tail).
        p_astro_gauss = _one_sided_normal_sf(g_thr)
        p_rv_gauss = _one_sided_normal_sf(rv_thr)
        p_comb_gauss = p_astro_gauss * p_rv_gauss
        # Cota empirica conservadora de colas pesadas (1 / (1 + z^2)) como upper bound de referencia
        p_heavy_tail_bound = (1.0 / (1.0 + g_thr * g_thr)) * (1.0 / (1.0 + rv_thr * rv_thr))
        return {
            "n_stars_examined": n,
            "mode": mode,
            "p_null_gaussian_single_star": p_comb_gauss,
            "expected_fp_gaussian": n * p_comb_gauss,
            "p_null_heavy_tail_upper_bound": p_heavy_tail_bound,
            "expected_fp_heavy_tail_upper_bound": round(n * p_heavy_tail_bound, 6),
            "note": (
                "Gaussian null expectation is vanishingly small for extreme GOF thresholds; "
                "real Gaia false positives are dominated by non-Gaussian systematics/blends "
                "(approximated by heavy-tail upper bound and audited via field percentiles)."
            ),
        }

    if mode_low in ("gaia-strip", "plan_b", "gaia"):
        g_thr = float(thresholds.get("excess_noise_sig_min", 2.0))
        contam = float(thresholds.get("isolation_contamination", 0.05))
        p_gauss = _one_sided_normal_sf(g_thr)
        return {
            "n_stars_examined": n,
            "mode": mode,
            "p_null_gaussian_single_star": p_gauss,
            "expected_fp_gaussian": round(n * p_gauss, 4),
            "expected_fp_isolation_tail": round(n * contam, 4),
            "note": "IsolationForest flags top contamination fraction after astrometric_gof_al/excess_noise_sig cut.",
        }

    if mode_low in ("tess-classic", "plan_a", "tess"):
        ls_fap = float(thresholds.get("ls_max_fap", 1e-6))
        bls_sde = float(thresholds.get("bls_min_sde", 7.5))
        p_bls = _one_sided_normal_sf(bls_sde)
        return {
            "n_stars_examined": n,
            "mode": mode,
            "expected_fp_lomb_scargle": n * ls_fap,
            "expected_fp_bls_gaussian": n * p_bls,
            "expected_fp_total_null": n * (ls_fap + p_bls),
            "note": "Sum of per-star Lomb-Scargle FAP and Gaussian BLS SDE tail multiplied by N_examined.",
        }

    # Plan C: TESS Multi-View (Lomb-Scargle + BLS + Matrix Profile + IsolationForest/AE)
    ls_fap = float(thresholds.get("ls_max_fap", 1e-6))
    bls_sde = float(thresholds.get("bls_min_sde", 7.5))
    top_frac = float(thresholds.get("rrf_top_fraction", 0.05))
    p_bls = _one_sided_normal_sf(bls_sde)
    return {
        "n_stars_examined": n,
        "mode": mode,
        "expected_fp_periodic_null": n * (ls_fap + p_bls),
        "expected_rrf_tail_selected": round(n * top_frac, 3),
        "note": "Multi-view RRF selects top anomaly tail; periodic null expectation uses LS FAP + BLS SDE.",
    }
