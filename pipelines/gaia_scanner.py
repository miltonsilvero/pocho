"""Plan B: Escáner Gaia DR4 (con fallback a DR3), diagrama H-R y IsolationForest."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from astroquery.gaia import Gaia
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

import config
import db
from pipelines.crossmatch import check_official_catalogs
from utils.net import get_logger, with_network_retry
from utils.provenance import (
    DEFAULT_RANDOM_SEED,
    POCHO_VERSION,
    collect_environment_provenance,
    compute_expected_random_fp,
    sha256_payload,
)

logger = get_logger("pocho.gaia")


def _clean_float(val: Any, default: float = float("nan")) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _maybe_score_ml(source: str, features: dict[str, Any], heuristic_score: float) -> tuple[Optional[float], float]:
    try:
        from ml.learner import score_features

        return score_features(source, features, heuristic_score)
    except Exception:
        return None, float(heuristic_score)


@with_network_retry
def _run_adql_sync(query: str) -> pd.DataFrame:
    Gaia.ROW_LIMIT = -1
    job = Gaia.launch_job(query)
    table = job.get_results()
    return table.to_pandas()


def resolve_gaia_table(preferred_table: Optional[str] = None) -> str:
    """Verifica disponibilidad de GAIA_TABLE en TAP; hace fallback a GAIA_FALLBACK_TABLE."""
    primary = preferred_table or config.GAIA_TABLE
    fallback = config.GAIA_FALLBACK_TABLE
    if primary == fallback:
        return fallback
    try:
        test_q = f"SELECT TOP 1 source_id FROM {primary}"
        _run_adql_sync(test_q)
        logger.info("Tabla Gaia TAP activa verificada: %s", primary)
        return primary
    except Exception as exc:
        logger.warning(
            "Tabla Gaia %s no disponible temporalmente en TAP (%s). Usando fallback: %s",
            primary,
            exc,
            fallback,
        )
        return fallback


def _table_has_column(table_name: str, col_name: str) -> bool:
    """Inspecciona columnas de una tabla Gaia TAP (maneja diferencias de esquema DR4 vs DR3)."""
    try:
        meta = Gaia.load_table(table_name)
        return any(c.name.lower() == col_name.lower() for c in meta.columns)
    except Exception:
        return "dr3" in table_name.lower()


def _build_adql_query(
    table_name: str,
    ra_min: float,
    ra_max: float,
    limit: int,
    dec_min: float = -90.0,
    dec_max: float = 90.0,
    parallax_snr_min: float = config.GAIA_PARALLAX_SNR_MIN,
    gmag_min: float = config.GAIA_GMAG_MIN,
    gmag_max: float = config.GAIA_GMAG_MAX,
    ruwe_min: float = config.GAIA_RUWE_MIN,
    ruwe_max: float = config.GAIA_RUWE_MAX,
    excess_noise_sig_min: float = config.GAIA_EXCESS_NOISE_SIG_MIN,
    has_excess_noise_sig: bool = True,
    has_rv_gof: bool = True,
    avoid_galactic_plane: bool = True,
) -> str:
    dec_clause = ""
    if dec_min > -90.0 or dec_max < 90.0:
        dec_clause = f"\n      AND dec BETWEEN {float(dec_min):.6f} AND {float(dec_max):.6f}"
    gal_clause = "\n      AND ABS(b) > 20.0" if avoid_galactic_plane else ""
    rv_gof_select = "rv_renormalised_gof" if has_rv_gof else "0.0 AS rv_renormalised_gof"

    if has_excess_noise_sig:
        sig_select = "astrometric_excess_noise_sig"
        sig_where = f"astrometric_excess_noise_sig > {float(excess_noise_sig_min)}"
    else:
        # En Gaia DR4 `astrometric_excess_noise_sig` fue reemplazada; `astrometric_gof_al`
        # provee la significancia (en sigmas) del exceso astrométrico junto a `astrometric_excess_noise > 0`.
        sig_select = "astrometric_gof_al AS astrometric_excess_noise_sig"
        sig_where = (
            f"astrometric_excess_noise > 0 AND astrometric_gof_al > {float(excess_noise_sig_min)}"
        )

    return f"""
    SELECT TOP {int(limit)}
        source_id, ra, dec, parallax, parallax_over_error,
        phot_g_mean_mag, bp_rp, ruwe,
        astrometric_excess_noise, {sig_select},
        phot_g_mean_flux_over_error, phot_bp_mean_flux_over_error,
        phot_rp_mean_flux_over_error, radial_velocity_error,
        ipd_gof_harmonic_amplitude, ipd_frac_high_gof, {rv_gof_select}
    FROM {table_name}
    WHERE parallax_over_error > {float(parallax_snr_min)}
      AND phot_g_mean_mag BETWEEN {float(gmag_min)} AND {float(gmag_max)}
      AND ruwe BETWEEN {float(ruwe_min)} AND {float(ruwe_max)}
      AND {sig_where}
      AND ra BETWEEN {float(ra_min):.6f} AND {float(ra_max):.6f}{dec_clause}{gal_clause}
    """


def _prepare_gaia_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula M_G, flux_scatter_proxy e imputa medianas para el modelo IsolationForest."""
    work = df.copy()
    work.columns = [c.lower() for c in work.columns]

    numeric_cols = [
        "ra",
        "dec",
        "parallax",
        "parallax_over_error",
        "phot_g_mean_mag",
        "bp_rp",
        "ruwe",
        "astrometric_excess_noise",
        "astrometric_excess_noise_sig",
        "phot_g_mean_flux_over_error",
        "phot_bp_mean_flux_over_error",
        "phot_rp_mean_flux_over_error",
        "radial_velocity_error",
        "ipd_frac_high_gof",
        "ipd_gof_harmonic_amplitude",
        "rv_renormalised_gof",
    ]
    for col in numeric_cols:
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
        else:
            work[col] = np.nan

    # Filtrar paralajes válidos > 0 y coordenadas/magnitud finitas
    work = work[
        np.isfinite(work["parallax"])
        & (work["parallax"] > 0.0)
        & np.isfinite(work["phot_g_mean_mag"])
        & np.isfinite(work["ra"])
        & np.isfinite(work["dec"])
    ].copy()

    if work.empty:
        return work

    # Magnitud absoluta M_G = G + 5 * log10(parallax_mas) - 10
    work["abs_mag_g"] = work["phot_g_mean_mag"] + 5.0 * np.log10(work["parallax"]) - 10.0

    # Proxy de dispersión fotométrica
    g_snr = work["phot_g_mean_flux_over_error"].replace(0, np.nan)
    work["flux_scatter_proxy"] = 1.0 / g_snr

    # rv_error imputado con mediana del lote (o 0.0 si toda la columna es NULL)
    rv_med = work["radial_velocity_error"].median()
    if not pd.notna(rv_med):
        rv_med = 0.0
    work["rv_error"] = work["radial_velocity_error"].fillna(float(rv_med))

    # Imputación de seguridad para el resto de features numéricas del IsolationForest
    for col in config.GAIA_FEATURE_COLUMNS:
        med = work[col].median()
        work[col] = work[col].fillna(float(med) if pd.notna(med) else 0.0)

    return work.reset_index(drop=True)


def _sample_hr_background(work: pd.DataFrame) -> dict[str, list[float]]:
    """Extrae una muestra de hasta 400 estrellas del lote para el diagrama H-R."""
    valid = work[np.isfinite(work["bp_rp"]) & np.isfinite(work["abs_mag_g"])]
    if valid.empty:
        return {"bg_bp_rp": [], "bg_abs_mag_g": []}

    n_sample = min(config.GAIA_HR_BG_SAMPLE_SIZE, len(valid))
    sample = valid.sample(n=n_sample, random_state=config.GAIA_IF_RANDOM_STATE)
    return {
        "bg_bp_rp": [round(float(v), 4) for v in sample["bp_rp"].to_numpy()],
        "bg_abs_mag_g": [round(float(v), 4) for v in sample["abs_mag_g"].to_numpy()],
    }


def _record_scanned_batch(
    rows: list[tuple[str, str, float, float, str]],
    db_path: Path | str,
) -> None:
    if not rows:
        return
    now = db.utc_now_iso()
    with db.get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO scanned_targets
                (target_id, source, ra, dec, scanned_at, outcome)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [(tid, src, ra, dec, now, outcome) for (tid, src, ra, dec, outcome) in rows],
        )


def scan_gaia_strip(
    ra_min: float = config.GAIA_DEFAULT_RA_MIN,
    ra_max: float = config.GAIA_DEFAULT_RA_MAX,
    limit: int = 1000,
    db_path: Path | str = config.DB_PATH,
    dec_min: float = -90.0,
    dec_max: float = 90.0,
    parallax_snr_min: float = config.GAIA_PARALLAX_SNR_MIN,
    gmag_min: float = config.GAIA_GMAG_MIN,
    gmag_max: float = config.GAIA_GMAG_MAX,
    ruwe_min: float = config.GAIA_RUWE_MIN,
    ruwe_max: float = config.GAIA_RUWE_MAX,
    excess_noise_sig_min: float = config.GAIA_EXCESS_NOISE_SIG_MIN,
    contamination: float = config.GAIA_IF_CONTAMINATION,
    preferred_table: Optional[str] = None,
    run_standard_vet: bool = True,
    progress_callback: Any = None,
) -> dict[str, Any]:
    """
    Ejecuta el escaneo Plan B (Gaia DR4 / fallback DR3) en una franja de Ascension Recta.
    Acepta overrides de parametros para la busqueda manual desde la interfaz.
    Cuando run_standard_vet=True, ejecuta el vetting estandar completo (estilo TYC 1477)
    sobre los candidatos destacados y crea automaticamente su dossier en hallazgos/.
    """
    db.init_db(db_path)
    if progress_callback:
        progress_callback(0.05, "Verificando tabla Gaia TAP...")
    table_name = resolve_gaia_table(preferred_table=preferred_table)
    logger.info(
        "Ejecutando consulta ADQL en %s: RA=[%.2f, %.2f], Dec=[%.1f, %.1f], TOP %d",
        table_name,
        ra_min,
        ra_max,
        dec_min,
        dec_max,
        limit,
    )

    summary = {
        "source": "GAIA",
        "table_used": table_name,
        "fetched": 0,
        "processed": 0,
        "anomalies_detected": 0,
        "candidates": 0,
        "known_objects": 0,
        "vetted_out": 0,
        "clean_hallazgos": 0,
        "hallazgos_files": [],
        "no_signal": 0,
        "errors": 0,
    }

    if progress_callback:
        progress_callback(0.15, f"Consultando {table_name} vía ADQL...")
    has_sig_col = _table_has_column(table_name, "astrometric_excess_noise_sig")
    has_rv_gof_col = _table_has_column(table_name, "rv_renormalised_gof")
    query = _build_adql_query(
        table_name=table_name,
        ra_min=ra_min,
        ra_max=ra_max,
        limit=limit,
        dec_min=dec_min,
        dec_max=dec_max,
        parallax_snr_min=parallax_snr_min,
        gmag_min=gmag_min,
        gmag_max=gmag_max,
        ruwe_min=ruwe_min,
        ruwe_max=ruwe_max,
        excess_noise_sig_min=excess_noise_sig_min,
        has_excess_noise_sig=has_sig_col,
        has_rv_gof=has_rv_gof_col,
    )
    raw_df = _run_adql_sync(query)
    summary["fetched"] = int(len(raw_df))
    logger.info("Estrellas recibidas desde Gaia TAP: %d", summary["fetched"])

    if raw_df.empty:
        if progress_callback:
            progress_callback(1.0, "Consulta vacía: no se encontraron estrellas con esos filtros.")
        return summary

    work = _prepare_gaia_dataframe(raw_df)
    if len(work) < 10:
        logger.warning("Lote Gaia insuficiente tras limpieza (%d filas).", len(work))
        if progress_callback:
            progress_callback(1.0, f"Lote insuficiente ({len(work)} filas tras limpieza).")
        return summary

    if progress_callback:
        progress_callback(0.35, f"Ejecutando IsolationForest sobre {len(work)} estrellas...")

    # StandardScaler + IsolationForest sobre todo el lote para aislar las más anómalas
    X = work[config.GAIA_FEATURE_COLUMNS].to_numpy(dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso = IsolationForest(
        contamination=float(contamination),
        random_state=config.GAIA_IF_RANDOM_STATE,
    )
    preds = iso.fit_predict(X_scaled)
    # decision_function: valores más bajos/negativos = más anómalos -> invertir y normalizar a [0, 1]
    raw_anomaly = -iso.decision_function(X_scaled)
    a_min = float(np.min(raw_anomaly))
    a_max = float(np.max(raw_anomaly))
    denom = max(a_max - a_min, 1e-12)
    norm_scores = (raw_anomaly - a_min) / denom

    work["is_anomaly"] = preds == -1
    work["heuristic_score"] = np.clip(norm_scores, 0.0, 1.0)

    hr_bg = _sample_hr_background(work)
    scanned_ids = db.get_scanned_target_ids("GAIA", db_path=db_path)

    non_anomaly_batch: list[tuple[str, str, float, float, str]] = []
    anomaly_rows: list[pd.Series] = []

    for _, row in work.iterrows():
        target_id = f"GAIA {int(row['source_id'])}"
        if target_id in scanned_ids:
            continue
        scanned_ids.add(target_id)
        summary["processed"] += 1

        if bool(row["is_anomaly"]):
            anomaly_rows.append(row)
        else:
            non_anomaly_batch.append(
                (target_id, "GAIA", float(row["ra"]), float(row["dec"]), "no_signal")
            )
            summary["no_signal"] += 1

    # Registrar en bloque las no anómalas
    _record_scanned_batch(non_anomaly_batch, db_path=db_path)

    summary["anomalies_detected"] = len(anomaly_rows)
    logger.info(
        "Anomalías aisladas por IsolationForest (3%%): %d (procesando cross-match oficial)",
        len(anomaly_rows),
    )

    for idx, row in enumerate(anomaly_rows, start=1):
        target_id = f"GAIA {int(row['source_id'])}"
        ra_g = float(row["ra"])
        dec_g = float(row["dec"])
        if progress_callback:
            frac = 0.40 + 0.58 * (idx / max(1, len(anomaly_rows)))
            progress_callback(frac, f"Cross-match [{idx}/{len(anomaly_rows)}]: {target_id}")
        try:
            logger.info(
                "[%d/%d] Verificando anomalía %s (RUWE=%.2f, M_G=%.2f, score=%.3f)",
                idx,
                len(anomaly_rows),
                target_id,
                float(row["ruwe"]),
                float(row["abs_mag_g"]),
                float(row["heuristic_score"]),
            )
            cm = check_official_catalogs(ra_g, dec_g)
            if cm["is_known_object"]:
                logger.info(
                    "%s descartado por cross-match (known_object): %s",
                    target_id,
                    "; ".join(cm["reasons"]),
                )
                db.record_scanned_target(target_id, "GAIA", ra_g, dec_g, "known_object", db_path=db_path)
                summary["known_objects"] += 1
                continue

            features = {
                col: round(float(row[col]), 6) for col in config.GAIA_FEATURE_COLUMNS
            }
            heuristic_score = round(float(row["heuristic_score"]), 4)
            ml_score, final_score = _maybe_score_ml("GAIA", features, heuristic_score)

            # Vetting estandar completo (estilo TYC 1477-344-1) para candidatos destacados
            if run_standard_vet and (heuristic_score >= 0.70 or final_score >= 0.70):
                try:
                    from utils.deep_vet import run_standard_candidate_vetting

                    vet = run_standard_candidate_vetting(
                        target_id=target_id,
                        source="GAIA",
                        ra_deg=ra_g,
                        dec_deg=dec_g,
                        mag=round(float(row["phot_g_mean_mag"]), 4),
                        signal_type="astrometric_anomaly",
                        gaia_source_id=int(row["source_id"]),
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
                        logger.info(
                            "[VET-OUT] %s descartado por blend visual/PSF: %s",
                            target_id,
                            "; ".join(vet["discard_reasons"]),
                        )
                        db.record_scanned_target(target_id, "GAIA", ra_g, dec_g, "vetted_out", db_path=db_path)
                        summary["vetted_out"] += 1
                        continue
                    if vet["verdict"] == "KNOWN_OBJECT":
                        logger.info(
                            "[VET-KNOWN] %s descartado por auditoria profunda: %s",
                            target_id,
                            "; ".join(vet["discard_reasons"]),
                        )
                        db.record_scanned_target(target_id, "GAIA", ra_g, dec_g, "known_object", db_path=db_path)
                        summary["known_objects"] += 1
                        continue
                    if vet.get("hallazgo_md"):
                        summary["clean_hallazgos"] += 1
                        summary["hallazgos_files"].append(vet["hallazgo_md"])
                except Exception as vet_exc:
                    logger.warning("[WARN] Error en vetting estandar de %s: %s", target_id, vet_exc)

            plot_data = {
                "gaia_table": table_name,
                "cand_bp_rp": round(float(row["bp_rp"]), 4),
                "cand_abs_mag_g": round(float(row["abs_mag_g"]), 4),
                "bg_bp_rp": hr_bg["bg_bp_rp"],
                "bg_abs_mag_g": hr_bg["bg_abs_mag_g"],
                "astrometric_metrics": {
                    "ruwe": round(float(row["ruwe"]), 4),
                    "parallax_mas": round(float(row["parallax"]), 4),
                    "parallax_over_error": round(_clean_float(row["parallax_over_error"], 0.0), 2),
                    "astrometric_excess_noise": round(float(row["astrometric_excess_noise"]), 4),
                    "astrometric_excess_noise_sig": round(float(row["astrometric_excess_noise_sig"]), 2),
                    "phot_g_mean_mag": round(float(row["phot_g_mean_mag"]), 4),
                    "bp_rp": round(float(row["bp_rp"]), 4),
                    "abs_mag_g": round(float(row["abs_mag_g"]), 4),
                    "rv_error": round(float(row["rv_error"]), 4),
                    "flux_scatter_proxy": round(float(row["flux_scatter_proxy"]), 6),
                },
            }

            db.insert_candidate(
                {
                    "target_id": target_id,
                    "source": "GAIA",
                    "ra": ra_g,
                    "dec": dec_g,
                    "mag": round(float(row["phot_g_mean_mag"]), 4),
                    "signal_type": "astrometric_anomaly",
                    "period_days": None,
                    "t0_bjd": None,
                    "depth_or_amp": round(float(row["ruwe"]), 4),
                    "heuristic_score": heuristic_score,
                    "ml_score": ml_score,
                    "final_score": final_score,
                    "features_json": features,
                    "plot_data_json": plot_data,
                    "crossmatch_json": cm,
                },
                db_path=db_path,
            )
            db.record_scanned_target(target_id, "GAIA", ra_g, dec_g, "candidate", db_path=db_path)
            summary["candidates"] += 1
            logger.info(
                "NUEVO CANDIDATO GAIA: %s | RUWE=%.2f | score=%.3f",
                target_id,
                float(row["ruwe"]),
                final_score,
            )

        except Exception as exc:
            logger.exception("Error procesando anomalía Gaia %s: %s", target_id, exc)
            db.record_scanned_target(target_id, "GAIA", ra_g, dec_g, "error", db_path=db_path)
            summary["errors"] += 1

    thresholds_used = {
        "gmag_min": gmag_min,
        "gmag_max": gmag_max,
        "parallax_snr_min": parallax_snr_min,
        "ruwe_min": ruwe_min,
        "ruwe_max": ruwe_max,
        "excess_noise_sig_min": excess_noise_sig_min,
        "isolation_contamination": config.GAIA_ISOLATION_CONTAMINATION,
    }
    n_exam = int(summary.get("fetched", 0))
    exp_fp = compute_expected_random_fp(n_exam, "gaia-strip", thresholds_used)
    prov = collect_environment_provenance(
        seed=DEFAULT_RANDOM_SEED,
        adql_queries=[query],
        raw_response_hashes={"gaia_strip_raw": sha256_payload(raw_df.to_csv(index=False)) if not raw_df.empty else ""},
    )
    summary["n_stars_examined"] = n_exam
    summary["thresholds_used"] = thresholds_used
    summary["expected_random_fp"] = exp_fp
    summary["provenance"] = prov
    try:
        summary["scan_run_id"] = db.insert_scan_run(
            {
                "source": "GAIA",
                "mode": "gaia-strip",
                "region": f"RA [{ra_min:.2f}, {ra_max:.2f}], Dec [{dec_min:.2f}, {dec_max:.2f}]",
                "n_stars_examined": n_exam,
                "n_candidates": int(summary["candidates"]),
                "thresholds_used": thresholds_used,
                "expected_random_fp": exp_fp,
                "adql_query": query,
                "random_seed": DEFAULT_RANDOM_SEED,
                "pocho_version": POCHO_VERSION,
                "provenance": prov,
            },
            db_path=db_path,
        )
    except Exception:
        pass

    if progress_callback:
        progress_callback(1.0, f"Escaneo Gaia finalizado: {summary['candidates']} nuevos candidatos (N={n_exam}).")
    logger.info("Escaneo Gaia finalizado: %s", summary)
    return summary


def scan_gaia_deep_cone(
    ra: float = 15.0,
    dec: float = -30.0,
    radius_deg: float = 10.0,
    limit: int = 2500,
    db_path: Path | str = config.DB_PATH,
    gmag_min: float = 9.0,
    gmag_max: float = 13.5,
    parallax_snr_min: float = 20.0,
    ruwe_min: float = 2.0,
    ruwe_max: float = 15.0,
    max_ipd_hi: int = 5,
    max_ipd_amp: float = 0.6,
    min_rv_gof: float = 8.0,
    min_rv_err: float = 1.5,
    min_gof_al: float = 25.0,
    min_rv_transits: int = 8,
    max_vet_per_run: int = 12,
    run_standard_vet: bool = True,
    progress_callback: Any = None,
) -> dict[str, Any]:
    """
    Escaneo profundo en cono espacial HEALPix sobre Gaia DR4 usando exactamente el
    protocolo estandar validado con TYC 1477-344-1:
      1. Consulta indexada espacialmente CONTAINS(POINT, CIRCLE) (evita timeouts TAP).
      2. Pre-filtro fisico local: fuente puntual (IPD limpio) + wobble astrometrico + RV variable.
      3. Vetting estandar completo por sobreviviente: vecinas <10\", IPD, DR3->DR4 PMa,
         21 tablas NSS/Variabilidad DR3/DR4, LAMOST DR7, Tycho-2, SIMBAD TAP/bibcodes,
         VizieR (SB9/WDS/VSX) y ExoFOP-TESS.
      4. Creacion automatica de findings/aaaammdd_<objeto>.md (SIN_VERIFICAR) y
         output/aaaammdd_<objeto>/ para cada NO_PRIOR_HIT.
    """
    from utils.deep_vet import run_standard_candidate_vetting

    db.init_db(db_path)
    table_name = resolve_gaia_table()
    summary: dict[str, Any] = {
        "source": "GAIA",
        "mode": "deep-gaia",
        "table_used": table_name,
        "cone": f"RA={ra:.2f}, Dec={dec:+.2f}, r={radius_deg:.1f} deg",
        "fetched": 0,
        "shortlisted_physics": 0,
        "deep_vetted": 0,
        "candidates": 0,
        "clean_hallazgos": 0,
        "known_objects": 0,
        "vetted_out": 0,
        "no_signal": 0,
        "errors": 0,
        "hallazgos_files": [],
    }

    if progress_callback:
        progress_callback(0.08, f"[DEEP-GAIA] Consultando cono RA={ra:.1f}, Dec={dec:+.1f} (r={radius_deg:.1f} deg)...")

    query = f"""
    SELECT TOP {int(limit)}
        source_id, ra, dec, parallax, parallax_over_error,
        phot_g_mean_mag, bp_rp, ruwe,
        astrometric_excess_noise, astrometric_gof_al AS astrometric_excess_noise_sig,
        phot_g_mean_flux_over_error, phot_bp_mean_flux_over_error,
        phot_rp_mean_flux_over_error,
        ipd_gof_harmonic_amplitude, ipd_frac_high_gof,
        radial_velocity, radial_velocity_error, rv_renormalised_gof, rv_nb_transits
    FROM {table_name}
    WHERE CONTAINS(POINT(ra, dec), CIRCLE({float(ra):.6f}, {float(dec):.6f}, {float(radius_deg):.4f})) = 1
      AND phot_g_mean_mag BETWEEN {float(gmag_min):.2f} AND {float(gmag_max):.2f}
      AND parallax_over_error > {float(parallax_snr_min):.2f}
      AND ruwe BETWEEN {float(ruwe_min):.2f} AND {float(ruwe_max):.2f}
    """
    logger.info(
        "[DEEP-GAIA] Consultando %s en cono RA=%.2f, Dec=%+.2f, r=%.1f deg (TOP %d)",
        table_name,
        ra,
        dec,
        radius_deg,
        limit,
    )
    raw_df = _run_adql_sync(query)
    summary["fetched"] = int(len(raw_df))
    logger.info("[DEEP-GAIA] Estrellas recibidas en el cono: %d", summary["fetched"])
    if progress_callback:
        progress_callback(0.20, f"[DEEP-GAIA] {summary['fetched']} estrellas recibidas en Gaia DR4. Aplicando filtro fisico IPD+RUWE+RV...")

    if raw_df.empty:
        return summary

    work = _prepare_gaia_dataframe(raw_df)
    if work.empty:
        return summary

    for extra_col in (
        "ipd_gof_harmonic_amplitude",
        "ipd_frac_high_gof",
        "radial_velocity",
        "rv_renormalised_gof",
        "rv_nb_transits",
    ):
        if extra_col in raw_df.columns:
            work[extra_col] = pd.to_numeric(raw_df.loc[work.index, extra_col], errors="coerce")
        else:
            work[extra_col] = np.nan

    hr_bg = _sample_hr_background(work)
    scanned_ids = db.get_scanned_target_ids("GAIA", db_path=db_path)

    # Filtro fisico estilo TYC 1477-344-1: PSF puntual + aceleracion astrometrica + RV variable
    mask = (
        (work["ipd_frac_high_gof"].fillna(999) <= float(max_ipd_hi))
        & (work["ipd_gof_harmonic_amplitude"].fillna(999) < float(max_ipd_amp))
        & (work["astrometric_excess_noise_sig"].fillna(0) >= float(min_gof_al))
        & (work["rv_renormalised_gof"].fillna(0) >= float(min_rv_gof))
        & (work["radial_velocity_error"].fillna(0) >= float(min_rv_err))
        & (work["rv_nb_transits"].fillna(0) >= float(min_rv_transits))
    )

    survivors = work[mask].copy()
    non_survivors = work[~mask]

    # Registrar no-sobrevivientes en bloque
    ns_batch: list[tuple[str, str, float, float, str]] = []
    for _, r in non_survivors.iterrows():
        tid = f"GAIA {int(r['source_id'])}"
        if tid in scanned_ids:
            continue
        scanned_ids.add(tid)
        ns_batch.append((tid, "GAIA", float(r["ra"]), float(r["dec"]), "no_signal"))
        summary["no_signal"] += 1
    _record_scanned_batch(ns_batch, db_path=db_path)

    if survivors.empty:
        logger.info("[DEEP-GAIA] 0 sobrevivientes tras filtro fisico IPD+RUWE+RV en este cono.")
        if progress_callback:
            progress_callback(1.0, f"[DEEP-GAIA] {summary['fetched']} analizadas -> 0 sobrevivientes fisicos en esta region.")
        return summary

    # Priorizar por combinacion de rv_renormalised_gof y astrometric_gof_al
    survivors["rank_metric"] = (
        np.log1p(survivors["rv_renormalised_gof"].clip(lower=0))
        + 0.7 * np.log1p(survivors["astrometric_excess_noise_sig"].clip(lower=0))
        + 0.5 * survivors["ruwe"].clip(lower=0)
    )
    survivors = survivors.sort_values("rank_metric", ascending=False)
    summary["shortlisted_physics"] = int(len(survivors))

    # Excluir ya escaneados y limitar cantidad de auditorias profundas por corrida
    to_vet: list[pd.Series] = []
    for _, r in survivors.iterrows():
        tid = f"GAIA {int(r['source_id'])}"
        if tid in scanned_ids:
            continue
        scanned_ids.add(tid)
        to_vet.append(r)
        if len(to_vet) >= max_vet_per_run:
            break

    logger.info(
        "[DEEP-GAIA] %d sobrevivientes fisicos limpios (procesando top %d, standard_vet=%s)...",
        len(survivors),
        len(to_vet),
        run_standard_vet,
    )
    if progress_callback:
        mode_lbl = "vetting de 10 capas" if run_standard_vet else "envio directo a [2] AUDIT"
        progress_callback(0.28, f"[DEEP-GAIA] {len(survivors)} sobrevivientes fisicos -> procesando {len(to_vet)} ({mode_lbl})...")

    for idx, row in enumerate(to_vet, start=1):
        sid = int(row["source_id"])
        target_id = f"GAIA {sid}"
        ra_g = float(row["ra"])
        dec_g = float(row["dec"])
        gmag = round(float(row["phot_g_mean_mag"]), 4)

        if progress_callback:
            frac = 0.30 + 0.66 * (idx / max(1, len(to_vet)))
            act_txt = "Auditando (10 capas)" if run_standard_vet else "Agregando a [2] AUDIT"
            progress_callback(
                frac,
                f"[DEEP-GAIA {idx}/{len(to_vet)}] {act_txt}: {target_id} (G={gmag:.2f}, RUWE={float(row['ruwe']):.2f}, RV_GOF={float(row['rv_renormalised_gof']):.1f})",
            )

        try:
            vet: dict[str, Any] = {"verdict": "PENDING_AUDIT", "alias": None, "hallazgo_md": None, "output_dir": None, "gaia_deep": {}}
            if run_standard_vet:
                summary["deep_vetted"] += 1
                logger.info(
                    "[DEEP-GAIA %d/%d] Auditando %s | G=%.2f RUWE=%.2f IPD=%s%% GOF=%.1f RV_GOF=%.1f RV_err=%.2f",
                    idx,
                    len(to_vet),
                    target_id,
                    gmag,
                    float(row["ruwe"]),
                    str(row["ipd_frac_high_gof"]),
                    float(row["astrometric_excess_noise_sig"]),
                    float(row["rv_renormalised_gof"]),
                    float(row["radial_velocity_error"]),
                )
                vet = run_standard_candidate_vetting(
                    target_id=target_id,
                    source="GAIA",
                    ra_deg=ra_g,
                    dec_deg=dec_g,
                    mag=gmag,
                    signal_type="astrometric_anomaly",
                    gaia_source_id=sid,
                    auto_create_hallazgo=True,
                    db_path=db_path,
                )

                verdict = vet["verdict"]
                if verdict == "BLENDED_NEIGHBOR":
                    logger.info("[VET-OUT] %s descartado (blend): %s", target_id, "; ".join(vet["discard_reasons"]))
                    db.record_scanned_target(target_id, "GAIA", ra_g, dec_g, "vetted_out", db_path=db_path)
                    summary["vetted_out"] += 1
                    continue
                if verdict == "KNOWN_OBJECT":
                    logger.info("[VET-KNOWN] %s descartado (conocido): %s", target_id, "; ".join(vet["discard_reasons"]))
                    db.record_scanned_target(target_id, "GAIA", ra_g, dec_g, "known_object", db_path=db_path)
                    summary["known_objects"] += 1
                    continue
            else:
                verdict = "PENDING_AUDIT"

            # NO_PRIOR_HIT o PENDING_AUDIT: insertar en candidates
            features = {col: round(float(row[col]), 6) for col in config.GAIA_FEATURE_COLUMNS}
            rv_gof_val = float(row["rv_renormalised_gof"])
            heuristic_score = round(min(0.99, 0.72 + 0.015 * min(18.0, rv_gof_val / 2.0)), 4)
            ml_score, final_score = _maybe_score_ml("GAIA", features, heuristic_score)

            plot_data = {
                "gaia_table": table_name,
                "cand_bp_rp": round(float(row["bp_rp"]), 4),
                "cand_abs_mag_g": round(float(row["abs_mag_g"]), 4),
                "bg_bp_rp": hr_bg["bg_bp_rp"],
                "bg_abs_mag_g": hr_bg["bg_abs_mag_g"],
                "astrometric_metrics": {
                    "ruwe": round(float(row["ruwe"]), 4),
                    "parallax_mas": round(float(row["parallax"]), 4),
                    "parallax_over_error": round(_clean_float(row["parallax_over_error"], 0.0), 2),
                    "astrometric_excess_noise": round(float(row["astrometric_excess_noise"]), 4),
                    "astrometric_excess_noise_sig": round(float(row["astrometric_excess_noise_sig"]), 2),
                    "phot_g_mean_mag": gmag,
                    "bp_rp": round(float(row["bp_rp"]), 4),
                    "abs_mag_g": round(float(row["abs_mag_g"]), 4),
                    "rv_error": round(float(row["rv_error"]), 4),
                    "rv_renormalised_gof": round(rv_gof_val, 2),
                    "ipd_frac_high_gof": _clean_float(row["ipd_frac_high_gof"], 0.0),
                    "ipd_gof_harmonic_amplitude": round(_clean_float(row["ipd_gof_harmonic_amplitude"], 0.0), 4),
                    "flux_scatter_proxy": round(float(row["flux_scatter_proxy"]), 6),
                },
            }

            cm_summary = {
                "is_known_object": False,
                "reasons": [],
                "standard_vetting": {
                    "verdict": verdict,
                    "alias": vet.get("alias"),
                    "dr3_to_dr4_dpm_sigma": vet.get("gaia_deep", {}).get("dr3_to_dr4_dpm_sigma"),
                    "hallazgo_md": vet.get("hallazgo_md"),
                    "output_dir": vet.get("output_dir"),
                },
            }

            db.insert_candidate(
                {
                    "target_id": target_id,
                    "source": "GAIA",
                    "ra": ra_g,
                    "dec": dec_g,
                    "mag": gmag,
                    "signal_type": "astrometric_anomaly",
                    "period_days": None,
                    "t0_bjd": None,
                    "depth_or_amp": round(float(row["ruwe"]), 4),
                    "heuristic_score": heuristic_score,
                    "ml_score": ml_score,
                    "final_score": final_score,
                    "features_json": features,
                    "plot_data_json": plot_data,
                    "crossmatch_json": cm_summary,
                },
                db_path=db_path,
            )
            db.record_scanned_target(target_id, "GAIA", ra_g, dec_g, "candidate", db_path=db_path)
            summary["candidates"] += 1
            if vet.get("hallazgo_md"):
                summary["clean_hallazgos"] += 1
                summary["hallazgos_files"].append(vet["hallazgo_md"])

            logger.info(
                "[HALLAZGO CLEAN] %s (%s) | G=%.2f RUWE=%.2f RV_GOF=%.1f -> %s",
                target_id,
                vet.get("alias") or "sin alias Tycho-2",
                gmag,
                float(row["ruwe"]),
                rv_gof_val,
                vet.get("hallazgo_md"),
            )
        except Exception as exc:
            logger.exception("[ERROR] Fallo en vetting profundo de %s: %s", target_id, exc)
            db.record_scanned_target(target_id, "GAIA", ra_g, dec_g, "error", db_path=db_path)
            summary["errors"] += 1

    thresholds_used = {
        "gmag_min": gmag_min,
        "gmag_max": gmag_max,
        "parallax_snr_min": parallax_snr_min,
        "ruwe_min": ruwe_min,
        "ruwe_max": ruwe_max,
        "max_ipd_hi": max_ipd_hi,
        "max_ipd_amp": max_ipd_amp,
        "min_gof_al": min_gof_al,
        "min_rv_gof": min_rv_gof,
        "min_rv_err": min_rv_err,
        "min_rv_transits": min_rv_transits,
    }
    n_exam = int(summary.get("fetched", 0))
    exp_fp = compute_expected_random_fp(n_exam, "deep-gaia", thresholds_used)
    prov = collect_environment_provenance(
        seed=DEFAULT_RANDOM_SEED,
        adql_queries=[query],
        raw_response_hashes={"gaia_deep_cone_raw": sha256_payload(raw_df.to_csv(index=False)) if not raw_df.empty else ""},
    )
    summary["n_stars_examined"] = n_exam
    summary["thresholds_used"] = thresholds_used
    summary["expected_random_fp"] = exp_fp
    summary["provenance"] = prov
    try:
        summary["scan_run_id"] = db.insert_scan_run(
            {
                "source": "GAIA",
                "mode": "deep-gaia",
                "region": summary["cone"],
                "n_stars_examined": n_exam,
                "n_candidates": int(summary["candidates"]),
                "thresholds_used": thresholds_used,
                "expected_random_fp": exp_fp,
                "adql_query": query,
                "random_seed": DEFAULT_RANDOM_SEED,
                "pocho_version": POCHO_VERSION,
                "provenance": prov,
            },
            db_path=db_path,
        )
    except Exception:
        pass

    if progress_callback:
        progress_callback(1.0, f"[OK] Deep-Gaia finalizado: N={n_exam} examinadas, {summary['candidates']} candidatos (E[FP_heavy]<={exp_fp['expected_fp_heavy_tail_upper_bound']}).")
    logger.info("[DEEP-GAIA] Resumen final: %s", summary)
    return summary
