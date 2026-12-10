"""Motor Positive-Unlabeled (PU) Learning con Bagging LightGBM para Plan C (TESS_MULTIVIEW)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive
from astroquery.vizier import Vizier
from lightgbm import LGBMClassifier
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

import config
import db
from ml.learner import map_user_status_to_label
from pipelines.multiview_scanner import extract_single_curve_multiview_features
from pipelines.tess_scanner import (
    _download_lc_to_arrays,
    _search_tess_lightcurves,
    _select_search_rows,
)
from utils.net import get_logger, rate_limit_pause, with_network_retry

logger = get_logger("pocho.pu_ml")

_PU_MODEL_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}

# Estrellas variables brillantes bien conocidas en VSX con curvas TESS SPOC/QLP como respaldo
# si el servidor VizieR presenta indisponibilidad temporal durante --bootstrap-pu.
FALLBACK_VSX_TICS = [
    ("TIC 272086159", 11.2),
    ("TIC 141914082", 10.5),
    ("TIC 231663901", 11.8),
    ("TIC 307210830", 11.3),
    ("TIC 38846515", 10.8),
    ("TIC 25155310", 11.1),
    ("TIC 260004324", 11.6),
    ("TIC 279741379", 11.5),
    ("TIC 350618622", 11.4),
    ("TIC 55652896", 11.0),
    ("TIC 388104525", 11.7),
    ("TIC 149603524", 10.9),
    ("TIC 220479565", 11.5),
    ("TIC 349095149", 11.2),
    ("TIC 260647166", 11.4),
    ("TIC 176956893", 11.6),
    ("TIC 281541555", 11.9),
    ("TIC 391949880", 11.3),
    ("TIC 238196512", 11.1),
    ("TIC 300015238", 11.7),
    ("TIC 167415965", 11.5),
    ("TIC 234523599", 11.4),
    ("TIC 339672028", 11.2),
    ("TIC 425997655", 11.0),
    ("TIC 100100827", 10.9),
    ("TIC 144065872", 11.3),
    ("TIC 290131778", 11.6),
    ("TIC 150428135", 11.4),
    ("TIC 260708537", 11.8),
    ("TIC 382474101", 11.5),
]


def get_pu_model_path(models_dir: Path | str = config.MODELS_DIR) -> Path:
    return Path(models_dir) / "tess_multiview_pu_vetter.joblib"


def _extract_vec(features: dict[str, Any], feature_cols: list[str]) -> list[float]:
    vec: list[float] = []
    for col in feature_cols:
        val = features.get(col)
        try:
            f = float(val) if val is not None else float("nan")
            vec.append(f if math.isfinite(f) else float("nan"))
        except Exception:
            vec.append(float("nan"))
    return vec


@with_network_retry
def _fetch_confirmed_toi_targets(limit: int) -> list[tuple[str, float]]:
    NasaExoplanetArchive.TIMEOUT = config.NETWORK_TIMEOUT_SEC
    table = NasaExoplanetArchive.query_criteria(
        table="toi",
        select="tid,st_tmag,tfopwg_disp",
        where="tfopwg_disp IN ('CP','KP') AND st_tmag BETWEEN 9.0 AND 13.5",
    )
    if table is None or len(table) == 0:
        return []
    seen: set[str] = set()
    targets: list[tuple[str, float]] = []
    for row in table:
        tid = str(row["tid"]).strip()
        if not tid or tid in seen:
            continue
        seen.add(tid)
        try:
            tmag = float(row["st_tmag"])
        except Exception:
            tmag = 11.5
        targets.append((f"TIC {tid}", tmag))
        if len(targets) >= limit * 2:
            break
    return targets


@with_network_retry
def _fetch_vsx_seed_coords(limit: int) -> list[tuple[str, float, float, float]]:
    """Consulta variables periodicas brillantes en VSX via VizieR con failover."""
    for server in config.VIZIER_SERVERS:
        try:
            v = Vizier(columns=["Name", "RAJ2000", "DEJ2000", "max", "Type"], row_limit=limit * 3)
            v.VIZIER_SERVER = server
            v.TIMEOUT = config.NETWORK_TIMEOUT_SEC
            res = v.query_region(
                SkyCoord(ra=90.0 * u.deg, dec=-66.56 * u.deg, frame="icrs"),
                radius=5.0 * u.deg,
                catalog="B/vsx/vsx",
            )
            if res and len(res) > 0:
                tbl = res[0]
                out = []
                for row in tbl:
                    try:
                        ra = float(row["RAJ2000"])
                        dec = float(row["DEJ2000"])
                        mag = float(row["max"]) if str(row["max"]) not in ("--", "") else 12.0
                        if 9.0 <= mag <= 13.5:
                            out.append((str(row["Name"]).strip(), ra, dec, mag))
                    except Exception:
                        continue
                if out:
                    return out[: limit * 2]
        except Exception as exc:
            logger.warning("[WARN] VizieR %s no disponible para semillas VSX: %s", server, exc)
    return []


def bootstrap_pu_seeds(
    limit: int = 30,
    db_path: Path | str = config.DB_PATH,
    progress_callback: Any = None,
) -> dict[str, Any]:
    """
    Descarga una sola vez hasta `limit` planetas confirmados (TOI) y `limit` variables
    conocidas (VSX), extrae sus features Multi-Vista en memoria (sin persistir .fits)
    y las guarda en `pu_seeds`.
    """
    db.init_db(db_path)
    existing_seeds = {s["target_id"] for s in db.get_pu_seeds(db_path=db_path)}
    counts_before = db.count_pu_seeds(db_path=db_path)

    need_toi = max(0, int(limit) - counts_before["TOI_PLANET"])
    need_vsx = max(0, int(limit) - counts_before["VSX_VARIABLE"])

    summary = {
        "added_toi": 0,
        "added_vsx": 0,
        "skipped_existing": len(existing_seeds),
        "errors": 0,
    }

    # 1. Semillas TOI_PLANET
    if need_toi > 0:
        logger.info("[PU] Obteniendo hasta %d semillas TOI_PLANET desde NASA Exoplanet Archive...", need_toi)
        toi_candidates = _fetch_confirmed_toi_targets(limit=max(need_toi, 10))
        for idx, (tic_label, tmag) in enumerate(toi_candidates, start=1):
            if summary["added_toi"] >= need_toi:
                break
            if tic_label in existing_seeds:
                continue
            if progress_callback:
                progress_callback(
                    0.5 * (summary["added_toi"] / max(1, need_toi)),
                    f"[PU] TOI seed {summary['added_toi'] + 1}/{need_toi}: {tic_label}",
                )
            try:
                sr = _search_tess_lightcurves(tic_label)
                subset = _select_search_rows(sr)
                if subset is None or len(subset) == 0:
                    continue
                lc_data = _download_lc_to_arrays(subset)
                if lc_data is None:
                    continue
                time_arr, flux_arr, _ = lc_data
                extracted = extract_single_curve_multiview_features(
                    time_arr, flux_arr, tmag=tmag, contratio=0.05
                )
                db.upsert_pu_seed(tic_label, "TOI_PLANET", extracted["features"], db_path=db_path)
                existing_seeds.add(tic_label)
                summary["added_toi"] += 1
                logger.info("[OK] Semilla TOI (%d/%d): %s", summary["added_toi"], need_toi, tic_label)
            except Exception as exc:
                logger.warning("[WARN] Error extrayendo semilla TOI %s: %s", tic_label, exc)
                summary["errors"] += 1

    # 2. Semillas VSX_VARIABLE
    if need_vsx > 0:
        logger.info("[PU] Obteniendo hasta %d semillas VSX_VARIABLE...", need_vsx)
        vsx_coords = _fetch_vsx_seed_coords(limit=max(need_vsx, 10))
        if vsx_coords:
            for name, ra, dec, mag in vsx_coords:
                if summary["added_vsx"] >= need_vsx:
                    break
                seed_id = f"VSX {name}"
                if seed_id in existing_seeds:
                    continue
                try:
                    coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
                    sr = _search_tess_lightcurves(f"{coord.ra.deg:.6f} {coord.dec.deg:+.6f}")
                    subset = _select_search_rows(sr)
                    if subset is None or len(subset) == 0:
                        continue
                    lc_data = _download_lc_to_arrays(subset)
                    if lc_data is None:
                        continue
                    time_arr, flux_arr, _ = lc_data
                    extracted = extract_single_curve_multiview_features(
                        time_arr, flux_arr, tmag=mag, contratio=0.05
                    )
                    db.upsert_pu_seed(seed_id, "VSX_VARIABLE", extracted["features"], db_path=db_path)
                    existing_seeds.add(seed_id)
                    summary["added_vsx"] += 1
                    logger.info("[OK] Semilla VSX (%d/%d): %s", summary["added_vsx"], need_vsx, seed_id)
                except Exception as exc:
                    logger.warning("[WARN] Error extrayendo semilla VSX %s: %s", seed_id, exc)
                    summary["errors"] += 1
                rate_limit_pause(0.2)

        # Fallback a TICs variables conocidas si VizieR no alcanzo el limite
        if summary["added_vsx"] < need_vsx:
            for tic_label, tmag in FALLBACK_VSX_TICS:
                if summary["added_vsx"] >= need_vsx:
                    break
                seed_id = f"VSX_{tic_label}"
                if seed_id in existing_seeds or tic_label in existing_seeds:
                    continue
                try:
                    sr = _search_tess_lightcurves(tic_label)
                    subset = _select_search_rows(sr)
                    if subset is None or len(subset) == 0:
                        continue
                    lc_data = _download_lc_to_arrays(subset)
                    if lc_data is None:
                        continue
                    time_arr, flux_arr, _ = lc_data
                    extracted = extract_single_curve_multiview_features(
                        time_arr, flux_arr, tmag=tmag, contratio=0.05
                    )
                    db.upsert_pu_seed(seed_id, "VSX_VARIABLE", extracted["features"], db_path=db_path)
                    existing_seeds.add(seed_id)
                    summary["added_vsx"] += 1
                    logger.info("[OK] Semilla VSX fallback (%d/%d): %s", summary["added_vsx"], need_vsx, seed_id)
                except Exception as exc:
                    logger.warning("[WARN] Error semilla VSX fallback %s: %s", tic_label, exc)
                    summary["errors"] += 1

    counts_after = db.count_pu_seeds(db_path=db_path)
    summary["totals"] = counts_after
    if progress_callback:
        progress_callback(1.0, f"[OK] Semillas PU listas: {counts_after['total']} totales.")
    logger.info("[OK] Bootstrap PU completado: %s", summary)
    return summary


def load_pu_model_bundle(models_dir: Path | str = config.MODELS_DIR) -> Optional[dict[str, Any]]:
    path = get_pu_model_path(models_dir=models_dir)
    if not path.exists():
        return None
    key = str(path.resolve())
    mtime = path.stat().st_mtime
    cached = _PU_MODEL_CACHE.get(key)
    if cached and cached[0] == mtime:
        return cached[1]
    bundle = joblib.load(path)
    _PU_MODEL_CACHE[key] = (mtime, bundle)
    return bundle


def combine_pu_scores(normalized_rrf: float, ml_score: Optional[float]) -> float:
    r = float(min(1.0, max(0.0, normalized_rrf)))
    if ml_score is None or not math.isfinite(ml_score):
        return round(r, 4)
    m = float(min(1.0, max(0.0, ml_score)))
    val = config.SCORE_WEIGHT_RRF * r + config.SCORE_WEIGHT_PU_ML * m
    return round(float(min(1.0, max(0.0, val))), 4)


def _predict_bagging_proba(models: list[LGBMClassifier], X: np.ndarray) -> np.ndarray:
    probs = np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)
    return np.clip(probs, 0.0, 1.0)


def score_multiview_features(
    features: dict[str, Any],
    normalized_rrf: float,
    models_dir: Path | str = config.MODELS_DIR,
) -> tuple[Optional[float], float]:
    """Predice probabilidad PU promediando el ensamble de 10 LightGBM."""
    bundle = load_pu_model_bundle(models_dir=models_dir)
    if bundle is None:
        return None, round(float(normalized_rrf), 4)

    feature_cols = bundle["feature_names"]
    X = np.array([_extract_vec(features, feature_cols)], dtype=float)
    proba = float(_predict_bagging_proba(bundle["models"], X)[0])
    ml_score = round(min(1.0, max(0.0, proba)), 4)
    final_score = combine_pu_scores(normalized_rrf, ml_score)
    return ml_score, final_score


def get_pu_feature_importances(
    top_k: int = 8,
    models_dir: Path | str = config.MODELS_DIR,
) -> list[tuple[str, float]]:
    bundle = load_pu_model_bundle(models_dir=models_dir)
    if bundle is None:
        return []
    imp = bundle.get("feature_importances", {})
    return sorted(imp.items(), key=lambda kv: kv[1], reverse=True)[:top_k]


def get_pu_status(db_path: Path | str = config.DB_PATH, models_dir: Path | str = config.MODELS_DIR) -> dict[str, Any]:
    seeds = db.count_pu_seeds(db_path=db_path)
    labeled = db.get_labeled_candidates("TESS_MULTIVIEW", db_path=db_path)
    user_pos = sum(1 for r in labeled if map_user_status_to_label(r["user_status"]) == 1)
    user_neg = sum(1 for r in labeled if map_user_status_to_label(r["user_status"]) == 0)
    unlabeled = db.get_unlabeled_no_signal_features("TESS_MULTIVIEW", limit=500, db_path=db_path)
    total_pos = seeds["total"] + user_pos
    total_neg_u = user_neg + len(unlabeled)
    return {
        "source": "TESS_MULTIVIEW",
        "seeds_total": seeds["total"],
        "seeds_toi": seeds["TOI_PLANET"],
        "seeds_vsx": seeds["VSX_VARIABLE"],
        "user_positives": user_pos,
        "user_negatives": user_neg,
        "unlabeled_pool": len(unlabeled),
        "ready": total_pos >= 6 and total_neg_u >= 6,
        "new_labels_since_last_run": db.count_labeled_since_last_run("TESS_MULTIVIEW", db_path=db_path),
        "model_exists": get_pu_model_path(models_dir=models_dir).exists(),
    }


def recalculate_multiview_pending_scores(
    db_path: Path | str = config.DB_PATH,
    models_dir: Path | str = config.MODELS_DIR,
) -> int:
    pending = db.get_pending_candidates("TESS_MULTIVIEW", db_path=db_path)
    if not pending:
        return 0

    bundle = load_pu_model_bundle(models_dir=models_dir)
    updates: list[tuple[Optional[float], float, int]] = []
    if bundle is None:
        for row in pending:
            h = float(row["heuristic_score"])
            updates.append((None, round(h, 4), int(row["id"])))
    else:
        feature_cols = bundle["feature_names"]
        X = np.array(
            [_extract_vec(row.get("features", {}), feature_cols) for row in pending],
            dtype=float,
        )
        probs = _predict_bagging_proba(bundle["models"], X)
        for row, p in zip(pending, probs):
            ml_s = round(float(p), 4)
            final_s = combine_pu_scores(float(row["heuristic_score"]), ml_s)
            updates.append((ml_s, final_s, int(row["id"])))

    return db.update_candidate_scores(updates, db_path=db_path)


def train_pu_model(
    db_path: Path | str = config.DB_PATH,
    models_dir: Path | str = config.MODELS_DIR,
) -> dict[str, Any]:
    """
    Entrena el ensamble Bagging PU (10 LGBMClassifier) usando:
      P = pu_seeds + CONFIRMED_* (peso 1.0)
      N = FP_* explicitos (peso 2.0)
      U = muestra aleatoria de scanned_targets con outcome='no_signal' (peso 1.0)
    Funciona incluso con 0 etiquetas manuales del usuario tras ejecutar --bootstrap-pu.
    """
    feature_cols = list(config.PU_INTRINSIC_FEATURE_COLUMNS)
    seeds = db.get_pu_seeds(db_path=db_path)
    labeled = db.get_labeled_candidates("TESS_MULTIVIEW", db_path=db_path)
    unlabeled_rows = db.get_unlabeled_no_signal_features("TESS_MULTIVIEW", limit=500, db_path=db_path)

    P_vecs: list[list[float]] = [_extract_vec(s["features"], feature_cols) for s in seeds]
    N_vecs: list[list[float]] = []

    for row in labeled:
        y = map_user_status_to_label(row["user_status"])
        if y == 1:
            P_vecs.append(_extract_vec(row.get("features", {}), feature_cols))
        elif y == 0:
            N_vecs.append(_extract_vec(row.get("features", {}), feature_cols))

    U_vecs: list[list[float]] = [_extract_vec(u_row["features"], feature_cols) for u_row in unlabeled_rows]

    n_pos = len(P_vecs)
    n_neg_explicit = len(N_vecs)
    n_unlabeled = len(U_vecs)

    if n_pos < 6 or (n_neg_explicit + n_unlabeled) < 6:
        logger.info(
            "[WARN] PU Learning insuficiente: P=%d (seeds=%d), N=%d, U=%d. Ejecuta --bootstrap-pu y --mode multiview.",
            n_pos,
            len(seeds),
            n_neg_explicit,
            n_unlabeled,
        )
        return {
            "trained": False,
            "reason": "insufficient_pu_data",
            "source": "TESS_MULTIVIEW",
            "n_positives": n_pos,
            "n_negatives_explicit": n_neg_explicit,
            "n_unlabeled": n_unlabeled,
        }

    X_P = np.array(P_vecs, dtype=float)
    X_N = np.array(N_vecs, dtype=float) if n_neg_explicit > 0 else np.empty((0, len(feature_cols)), dtype=float)
    X_U = np.array(U_vecs, dtype=float) if n_unlabeled > 0 else np.empty((0, len(feature_cols)), dtype=float)

    # Conjunto combinado para evaluacion CV estratificada
    X_all = np.vstack([arr for arr in (X_P, X_N, X_U) if len(arr) > 0])
    y_all = np.concatenate(
        [
            np.ones(len(X_P), dtype=int),
            np.zeros(len(X_N), dtype=int),
            np.zeros(len(X_U), dtype=int),
        ]
    )
    w_all = np.concatenate(
        [
            np.ones(len(X_P), dtype=float),
            np.full(len(X_N), config.PU_NEGATIVE_WEIGHT, dtype=float),
            np.ones(len(X_U), dtype=float),
        ]
    )

    min_class = int(min(np.sum(y_all == 1), np.sum(y_all == 0)))
    n_splits = max(2, min(5, min_class))
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=3, random_state=42)
    oof_proba_sum = np.zeros(len(y_all), dtype=float)
    oof_counts = np.zeros(len(y_all), dtype=float)

    for tr_idx, va_idx in rskf.split(X_all, y_all):
        clf_cv = LGBMClassifier(
            n_estimators=config.PU_LGBM_N_ESTIMATORS,
            max_depth=config.PU_LGBM_MAX_DEPTH,
            num_leaves=7,
            learning_rate=config.PU_LGBM_LEARNING_RATE,
            min_child_samples=max(3, min(10, len(tr_idx) // 4)),
            reg_alpha=0.5,
            reg_lambda=2.0,
            colsample_bytree=0.75,
            subsample=0.8,
            subsample_freq=1,
            random_state=42,
            verbosity=-1,
        )
        clf_cv.fit(X_all[tr_idx], y_all[tr_idx], sample_weight=w_all[tr_idx])
        oof_proba_sum[va_idx] += clf_cv.predict_proba(X_all[va_idx])[:, 1]
        oof_counts[va_idx] += 1.0

    oof_proba = oof_proba_sum / np.maximum(oof_counts, 1.0)
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.20, 0.70, 21):
        pr_t = (oof_proba >= thr).astype(int)
        p_t = float(precision_score(y_all, pr_t, zero_division=0))
        r_t = float(recall_score(y_all, pr_t, zero_division=0))
        f1_t = (2.0 * p_t * r_t / (p_t + r_t)) if (p_t + r_t) > 0 else 0.0
        if f1_t > best_f1:
            best_f1 = f1_t
            best_thr = float(thr)
    oof_pred = (oof_proba >= best_thr).astype(int)
    cv_roc_auc = round(float(roc_auc_score(y_all, oof_proba)), 4)
    cv_precision = round(float(precision_score(y_all, oof_pred, zero_division=0)), 4)
    cv_recall = round(float(recall_score(y_all, oof_pred, zero_division=0)), 4)

    # Entrenar ensamble Bagging PU de 10 LightGBM
    rng = np.random.default_rng(42)
    models: list[LGBMClassifier] = []
    imp_accum = np.zeros(len(feature_cols), dtype=float)

    for b in range(config.PU_N_BAGGING_MODELS):
        if len(X_U) > 0:
            sample_u_size = min(len(X_U), max(n_pos, 10))
            u_idx = rng.choice(len(X_U), size=sample_u_size, replace=(len(X_U) < sample_u_size))
            X_U_bag = X_U[u_idx]
        else:
            X_U_bag = np.empty((0, len(feature_cols)), dtype=float)

        X_bag = np.vstack([arr for arr in (X_P, X_N, X_U_bag) if len(arr) > 0])
        y_bag = np.concatenate(
            [
                np.ones(len(X_P), dtype=int),
                np.zeros(len(X_N), dtype=int),
                np.zeros(len(X_U_bag), dtype=int),
            ]
        )
        w_bag = np.concatenate(
            [
                np.ones(len(X_P), dtype=float),
                np.full(len(X_N), config.PU_NEGATIVE_WEIGHT, dtype=float),
                np.ones(len(X_U_bag), dtype=float),
            ]
        )

        clf = LGBMClassifier(
            n_estimators=config.PU_LGBM_N_ESTIMATORS,
            max_depth=config.PU_LGBM_MAX_DEPTH,
            num_leaves=7,
            learning_rate=config.PU_LGBM_LEARNING_RATE,
            min_child_samples=max(3, min(10, len(X_bag) // 4)),
            reg_alpha=0.5,
            reg_lambda=2.0,
            colsample_bytree=0.75,
            subsample=0.8,
            subsample_freq=1,
            random_state=42 + b,
            verbosity=-1,
        )
        clf.fit(X_bag, y_bag, sample_weight=w_bag)
        models.append(clf)
        fi = np.asarray(clf.feature_importances_, dtype=float)
        fi_sum = float(np.sum(fi))
        if fi_sum > 0:
            imp_accum += fi / fi_sum

    imp_avg = imp_accum / max(1, len(models))
    importances = {col: round(float(val), 6) for col, val in zip(feature_cols, imp_avg)}

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    model_file = get_pu_model_path(models_dir=models_path)
    trained_at = db.utc_now_iso()

    bundle = {
        "source": "TESS_MULTIVIEW",
        "trained_at": trained_at,
        "feature_names": feature_cols,
        "feature_importances": importances,
        "models": models,
        "metrics": {
            "cv_roc_auc": cv_roc_auc,
            "cv_precision": cv_precision,
            "cv_recall": cv_recall,
        },
    }
    joblib.dump(bundle, model_file)
    _PU_MODEL_CACHE.pop(str(model_file.resolve()), None)

    n_total = len(y_all)
    n_neg_total = int(n_neg_explicit + n_unlabeled)
    run_id = db.insert_model_run(
        {
            "source": "TESS_MULTIVIEW",
            "trained_at": trained_at,
            "n_samples": n_total,
            "n_positives": n_pos,
            "n_negatives": n_neg_total,
            "cv_roc_auc": cv_roc_auc,
            "cv_precision": cv_precision,
            "cv_recall": cv_recall,
            "model_path": str(model_file),
        },
        db_path=db_path,
    )

    updated_pending = recalculate_multiview_pending_scores(db_path=db_path, models_dir=models_path)
    logger.info(
        "[OK] Modelo PU TESS_MULTIVIEW entrenado (run #%d): P=%d, N=%d, U=%d | AUC=%.3f, Prec=%.3f, Rec=%.3f | %d PENDING actualizados.",
        run_id,
        n_pos,
        n_neg_explicit,
        n_unlabeled,
        cv_roc_auc,
        cv_precision,
        cv_recall,
        updated_pending,
    )
    return {
        "trained": True,
        "run_id": run_id,
        "source": "TESS_MULTIVIEW",
        "n_samples": n_total,
        "n_positives": n_pos,
        "n_negatives": n_neg_total,
        "n_negatives_explicit": n_neg_explicit,
        "n_unlabeled": n_unlabeled,
        "cv_roc_auc": cv_roc_auc,
        "cv_precision": cv_precision,
        "cv_recall": cv_recall,
        "model_path": str(model_file),
        "updated_pending": updated_pending,
    }


def maybe_auto_retrain_pu(
    db_path: Path | str = config.DB_PATH,
    models_dir: Path | str = config.MODELS_DIR,
) -> Optional[dict[str, Any]]:
    status = get_pu_status(db_path=db_path, models_dir=models_dir)
    if not status["ready"]:
        return None
    latest = db.get_latest_model_run("TESS_MULTIVIEW", db_path=db_path)
    if latest is None or status["new_labels_since_last_run"] >= config.ML_AUTO_RETRAIN_EVERY:
        return train_pu_model(db_path=db_path, models_dir=models_dir)
    return None
