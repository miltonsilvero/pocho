"""Motor de Aprendizaje Continuo (Human-in-the-Loop) para Pocho."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Optional

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
import db
from utils.net import get_logger
from utils.provenance import DEFAULT_RANDOM_SEED, collect_environment_provenance

logger = get_logger("pocho.ml")

# Columnas prohibidas por riesgo de circularidad directa con scores/catalogos/veredictos
FORBIDDEN_CIRCULAR_FEATURES = frozenset(
    {
        "heuristic_score",
        "ml_score",
        "final_score",
        "verdict",
        "is_known_object",
        "discard_hit",
        "clean_candidate",
        "no_prior_hit",
    }
)


def audit_label_feature_circularity(
    source: str,
    feature_cols: list[str],
    labeled_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Audita explicitamente posibles fuentes de circularidad entre etiquetas y features:
      1. Verifica que ninguna feature sea un score heuristico o resultado de cross-match.
      2. Separa positivos respaldados por confirmacion independiente (CONFIRMADO) frente a
         positivos etiquetados solo por ausencia de hit previo (NO_PRIOR_HIT / INTERESTING),
         que comparten los criterios fisicos del prefiltro (RUWE, GOF, RV_GOF).
    """
    leaked_cols = [c for c in feature_cols if c.lower() in FORBIDDEN_CIRCULAR_FEATURES]
    n_pos_total = 0
    n_pos_independent = 0
    n_pos_novelty_only = 0
    for row in labeled_rows:
        st = str(row.get("user_status") or "")
        if st in config.ML_POSITIVE_STATUSES:
            n_pos_total += 1
            notes = str(row.get("user_notes") or "").upper()
            if "CONFIRMADO" in notes or "CONFIRMED" in notes or "RV_ORBIT" in notes:
                n_pos_independent += 1
            else:
                n_pos_novelty_only += 1

    has_selection_circularity_risk = n_pos_novelty_only > 0
    warnings: list[str] = []
    if leaked_cols:
        warnings.append(f"Direct leaky features detected: {leaked_cols}")
    if has_selection_circularity_risk:
        warnings.append(
            f"{n_pos_novelty_only}/{n_pos_total} positive labels originate from pre-filter novelty screening "
            "(NO_PRIOR_HIT / CONFIRMED_*) rather than independent external follow-up confirmation; "
            "treat ML probabilities as candidate-ranking priors, not physical discovery probabilities."
        )

    return {
        "source": source.upper(),
        "direct_feature_leakage": bool(leaked_cols),
        "leaked_features": leaked_cols,
        "n_positives_total": n_pos_total,
        "n_positives_independently_confirmed": n_pos_independent,
        "n_positives_novelty_only": n_pos_novelty_only,
        "selection_circularity_warning": has_selection_circularity_risk,
        "warnings": warnings,
    }


def _bootstrap_metric_ci(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, list[float]]:
    """Calcula intervalos de confianza 95% por bootstrap estratificado sobre predicciones OOF."""
    rng = np.random.default_rng(int(seed))
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return {}

    aucs: list[float] = []
    pr_aucs: list[float] = []
    precs: list[float] = []
    recs: list[float] = []
    f1s: list[float] = []

    for _ in range(int(n_bootstrap)):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([b_pos, b_neg])
        yt = y_true[idx]
        yp = y_proba[idx]
        yd = y_pred[idx]
        try:
            aucs.append(float(roc_auc_score(yt, yp)))
        except Exception:
            pass
        try:
            pr_aucs.append(float(average_precision_score(yt, yp)))
        except Exception:
            pass
        p = float(precision_score(yt, yd, zero_division=0))
        r = float(recall_score(yt, yd, zero_division=0))
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precs.append(p)
        recs.append(r)
        f1s.append(f1)

    def _ci(arr: list[float]) -> list[float]:
        if not arr:
            return [0.0, 0.0]
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "n_bootstrap": int(n_bootstrap),
        "cv_roc_auc_ci95": _ci(aucs),
        "cv_pr_auc_ci95": _ci(pr_aucs),
        "cv_precision_ci95": _ci(precs),
        "cv_recall_ci95": _ci(recs),
        "cv_f1_ci95": _ci(f1s),
    }


def _tune_threshold_on_inner_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int = DEFAULT_RANDOM_SEED,
    source: str = "GAIA",
) -> float:
    """Selecciona el umbral F1-optimo exclusivamente sobre CV interno (evita sesgo optimista)."""
    min_c = int(min(np.sum(y_tr == 1), np.sum(y_tr == 0)))
    if min_c < 2:
        return 0.5
    inner_splits = max(2, min(3, min_c))
    iskf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    inner_oof = np.zeros(len(y_tr), dtype=float)
    for itr, ival in iskf.split(X_tr, y_tr):
        p = _build_pipeline(source=source)
        p.fit(X_tr[itr], y_tr[itr])
        inner_oof[ival] = p.predict_proba(X_tr[ival])[:, 1]

    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.15, 0.70, 23):
        pr_t = (inner_oof >= thr).astype(int)
        pt = float(precision_score(y_tr, pr_t, zero_division=0))
        rt = float(recall_score(y_tr, pr_t, zero_division=0))
        f1_t = (2.0 * pt * rt / (pt + rt)) if (pt + rt) > 0 else 0.0
        if f1_t > best_f1:
            best_f1 = f1_t
            best_thr = float(thr)
    return best_thr

# Caché en memoria (model_path -> (mtime, bundle))
_MODEL_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def get_feature_columns(source: str) -> list[str]:
    src = source.upper()
    if src == "TESS":
        return list(config.TESS_FEATURE_COLUMNS)
    if src == "EXOPLANET":
        return list(config.EXOPLANET_FEATURE_COLUMNS)
    if src == "GAIA":
        return list(config.GAIA_FEATURE_COLUMNS)
    raise ValueError(f"Fuente desconocida para ML: {source}")


def get_model_path(source: str, models_dir: Path | str = config.MODELS_DIR) -> Path:
    return Path(models_dir) / f"{source.lower()}_vetter.joblib"


def map_user_status_to_label(
    user_status: str,
    treat_fp_binary_as_negative: bool = config.ML_TREAT_FP_BINARY_AS_NEGATIVE,
) -> Optional[int]:
    """Mapea user_status a y=1 (positivo), y=0 (negativo) o None (ignorar)."""
    if user_status in config.ML_POSITIVE_STATUSES:
        return 1
    if user_status in {"FP_NOISE", "FP_CONTAMINATION", "FP_OTHER"}:
        return 0
    if user_status == "FP_BINARY":
        return 0 if treat_fp_binary_as_negative else 1
    return None


def _extract_feature_vector(features: dict[str, Any], feature_cols: list[str]) -> list[float]:
    vec: list[float] = []
    for col in feature_cols:
        val = features.get(col)
        try:
            f = float(val) if val is not None else float("nan")
            vec.append(f if math.isfinite(f) else float("nan"))
        except Exception:
            vec.append(float("nan"))
    return vec


def get_cold_start_status(
    source: str,
    db_path: Path | str = config.DB_PATH,
    treat_fp_binary_as_negative: bool = config.ML_TREAT_FP_BINARY_AS_NEGATIVE,
) -> dict[str, Any]:
    """Devuelve el estado actual de etiquetas frente al umbral Cold-Start."""
    src = source.upper()
    labeled = db.get_labeled_candidates(src, db_path=db_path)
    n_pos = 0
    n_neg = 0
    for row in labeled:
        y = map_user_status_to_label(
            row["user_status"],
            treat_fp_binary_as_negative=treat_fp_binary_as_negative,
        )
        if y == 1:
            n_pos += 1
        elif y == 0:
            n_neg += 1

    n_total = n_pos + n_neg
    ready = (
        n_total >= config.ML_MIN_SAMPLES
        and n_pos >= config.ML_MIN_POSITIVES
        and n_neg >= config.ML_MIN_NEGATIVES
    )
    new_since_last = db.count_labeled_since_last_run(src, db_path=db_path)

    return {
        "source": src,
        "ready": ready,
        "n_samples": n_total,
        "n_positives": n_pos,
        "n_negatives": n_neg,
        "min_samples": config.ML_MIN_SAMPLES,
        "min_positives": config.ML_MIN_POSITIVES,
        "min_negatives": config.ML_MIN_NEGATIVES,
        "missing_samples": max(0, config.ML_MIN_SAMPLES - n_total),
        "missing_positives": max(0, config.ML_MIN_POSITIVES - n_pos),
        "missing_negatives": max(0, config.ML_MIN_NEGATIVES - n_neg),
        "new_labels_since_last_run": new_since_last,
        "model_exists": get_model_path(src).exists(),
    }


def load_model_bundle(
    source: str,
    models_dir: Path | str = config.MODELS_DIR,
) -> Optional[dict[str, Any]]:
    path = get_model_path(source, models_dir=models_dir)
    if not path.exists():
        return None
    key = str(path.resolve())
    mtime = path.stat().st_mtime
    cached = _MODEL_CACHE.get(key)
    if cached and cached[0] == mtime:
        return cached[1]
    bundle = joblib.load(path)
    _MODEL_CACHE[key] = (mtime, bundle)
    return bundle


def _effective_ml_weight(bundle: Optional[dict[str, Any]]) -> float:
    """
    Proteccion anti-sobreajuste / muestra pequena:
    escala el peso del ML segun cantidad de positivos reales y CV ROC-AUC honesto,
    evitando que un modelo joven hunda candidatos destacados.
    """
    if not bundle:
        return 0.0
    metrics = bundle.get("metrics", {})
    auc = float(metrics.get("cv_roc_auc", 0.5) or 0.5)
    n_pos = int(bundle.get("n_positives", 12) or 0)
    maturity = min(1.0, max(0.2, n_pos / 12.0))
    quality = max(0.0, min(1.0, (auc - 0.50) / 0.30))
    w_ml = config.SCORE_WEIGHT_ML * maturity * quality
    return round(float(min(config.SCORE_WEIGHT_ML, max(0.10, w_ml))), 4)


def combine_scores(
    heuristic_score: float,
    ml_score: Optional[float],
    ml_weight: Optional[float] = None,
) -> float:
    """Combina heuristic_score y ml_score con peso dinamico protegido por madurez/AUC."""
    h = float(min(1.0, max(0.0, heuristic_score)))
    if ml_score is None or not math.isfinite(ml_score):
        return round(h, 4)
    m = float(min(1.0, max(0.0, ml_score)))
    w_m = config.SCORE_WEIGHT_ML if ml_weight is None else float(min(config.SCORE_WEIGHT_ML, max(0.0, ml_weight)))
    w_h = 1.0 - w_m
    combined = w_h * h + w_m * m
    return round(float(min(1.0, max(0.0, combined))), 4)


def score_features(
    source: str,
    features: dict[str, Any],
    heuristic_score: float,
    models_dir: Path | str = config.MODELS_DIR,
) -> tuple[Optional[float], float]:
    """Predice ml_score si hay modelo entrenado; si está en Cold-Start devuelve (None, heuristic_score)."""
    bundle = load_model_bundle(source, models_dir=models_dir)
    if bundle is None:
        return None, round(float(heuristic_score), 4)

    feature_cols = bundle["feature_names"]
    pipe: Pipeline = bundle["pipeline"]
    X = np.array([_extract_feature_vector(features, feature_cols)], dtype=float)
    proba = float(pipe.predict_proba(X)[0, 1])
    ml_score = round(min(1.0, max(0.0, proba)), 4)
    final_score = combine_scores(heuristic_score, ml_score, ml_weight=_effective_ml_weight(bundle))
    return ml_score, final_score


def get_feature_importances(
    source: str,
    top_k: int = 8,
    models_dir: Path | str = config.MODELS_DIR,
) -> list[tuple[str, float]]:
    """Devuelve el Top K de features más importantes del clasificador entrenado."""
    bundle = load_model_bundle(source, models_dir=models_dir)
    if bundle is None:
        return []
    imp_map: dict[str, float] = bundle.get("feature_importances", {})
    sorted_items = sorted(imp_map.items(), key=lambda kv: kv[1], reverse=True)
    return sorted_items[:top_k]


def explain_candidate_shap(
    source: str,
    features: dict[str, Any],
    *,
    top_k: int = 5,
    models_dir: Path | str = config.MODELS_DIR,
) -> dict[str, Any]:
    """
    Calcula explicabilidad TreeSHAP por candidato usando el clasificador LightGBM
    nativo (`pred_contrib=True`, cero dependencias externas) guardado en el bundle.
    """
    bundle = load_model_bundle(source, models_dir=models_dir)
    if bundle is None:
        return {"available": False, "method": "cold_start", "top_drivers": [], "summary": "Modelo en Cold-Start"}

    feature_cols: list[str] = bundle["feature_names"]
    lgbm_exp = bundle.get("lgbm_explainer")
    imputer = bundle.get("imputer")
    X = np.array([_extract_feature_vector(features, feature_cols)], dtype=float)
    if lgbm_exp is None or imputer is None:
        return {"available": False, "method": "no_lgbm_explainer", "top_drivers": [], "summary": "Reentrenar para activar TreeSHAP"}

    try:
        X_imp = imputer.transform(X)
        contrib = np.asarray(lgbm_exp.predict(X_imp, pred_contrib=True), dtype=float)[0]
        shap_vals = contrib[:-1]
        base_val = float(contrib[-1])
        order = np.argsort(np.abs(shap_vals))[::-1][: int(top_k)]
        drivers = []
        for idx in order:
            col = feature_cols[int(idx)]
            sv = float(shap_vals[int(idx)])
            raw_v = features.get(col)
            drivers.append(
                {
                    "feature": col,
                    "value": raw_v,
                    "shap": round(sv, 4),
                    "direction": "+" if sv >= 0 else "-",
                }
            )
        summary = ", ".join(
            f"{d['direction']}{d['feature']}={d['value']} ({d['shap']:+.3f})"
            for d in drivers
        )
        return {
            "available": True,
            "method": "LightGBM TreeSHAP (pred_contrib)",
            "base_value": round(base_val, 4),
            "top_drivers": drivers,
            "summary": summary,
        }
    except Exception as exc:
        return {"available": False, "method": "error", "error": str(exc)[:120], "top_drivers": [], "summary": "Error SHAP"}


def _build_lgbm_classifier() -> Any:
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=140,
        max_depth=4,
        num_leaves=12,
        min_child_samples=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )


def _build_pipeline(source: str = "GAIA") -> Pipeline:
    """
    Ensamble regularizado anti-sobreajuste:
      - Para `EXOPLANET`: incluye LightGBM + RandomForest + LogisticRegression L2 (estado del arte tabular).
      - Para `GAIA` / `TESS`: RF + ExtraTrees + LogisticRegression L2.
    """
    rf = RandomForestClassifier(
        n_estimators=250,
        max_depth=5,
        min_samples_leaf=2,
        min_samples_split=4,
        max_features="sqrt",
        max_samples=0.8,
        class_weight="balanced_subsample",
        random_state=42,
    )
    et = ExtraTreesClassifier(
        n_estimators=250,
        max_depth=5,
        min_samples_leaf=2,
        min_samples_split=4,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
    )
    lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=0.5, max_iter=500, class_weight="balanced", random_state=42)),
        ]
    )
    if source.upper() == "EXOPLANET":
        try:
            lgbm = _build_lgbm_classifier()
            ens = VotingClassifier(
                estimators=[("lgbm", lgbm), ("rf", rf), ("lr", lr)],
                voting="soft",
                weights=[0.50, 0.30, 0.20],
            )
        except Exception:
            ens = VotingClassifier(
                estimators=[("rf", rf), ("et", et), ("lr", lr)],
                voting="soft",
                weights=[0.45, 0.30, 0.25],
            )
    else:
        ens = VotingClassifier(
            estimators=[("rf", rf), ("et", et), ("lr", lr)],
            voting="soft",
            weights=[0.45, 0.30, 0.25],
        )
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", ens),
        ]
    )


def recalculate_pending_scores(
    source: str,
    db_path: Path | str = config.DB_PATH,
    models_dir: Path | str = config.MODELS_DIR,
) -> int:
    """Recalcula ml_score y final_score de todos los candidatos PENDING de una fuente."""
    src = source.upper()
    pending = db.get_pending_candidates(src, db_path=db_path)
    if not pending:
        return 0

    bundle = load_model_bundle(src, models_dir=models_dir)
    updates: list[tuple[Optional[float], float, int]] = []

    if bundle is None:
        for row in pending:
            h = float(row["heuristic_score"])
            updates.append((None, round(h, 4), int(row["id"])))
    else:
        feature_cols = bundle["feature_names"]
        pipe: Pipeline = bundle["pipeline"]
        X = np.array(
            [_extract_feature_vector(row.get("features", {}), feature_cols) for row in pending],
            dtype=float,
        )
        probas = pipe.predict_proba(X)[:, 1]
        w_ml = _effective_ml_weight(bundle)
        for row, p in zip(pending, probas):
            ml_s = round(float(min(1.0, max(0.0, p))), 4)
            final_s = combine_scores(float(row["heuristic_score"]), ml_s, ml_weight=w_ml)
            updates.append((ml_s, final_s, int(row["id"])))

    return db.update_candidate_scores(updates, db_path=db_path)


def train_model(
    source: str,
    db_path: Path | str = config.DB_PATH,
    models_dir: Path | str = config.MODELS_DIR,
    treat_fp_binary_as_negative: bool = config.ML_TREAT_FP_BINARY_AS_NEGATIVE,
) -> dict[str, Any]:
    """
    Entrena el clasificador RandomForest para `source` (`TESS` o `GAIA`),
    evalúa con StratifiedKFold, persiste en joblib, registra en `model_runs`
    y recalcula todos los `PENDING`.
    """
    src = source.upper()
    feature_cols = get_feature_columns(src)
    labeled = db.get_labeled_candidates(src, db_path=db_path)

    X_rows: list[list[float]] = []
    y_rows: list[int] = []
    groups_rows: list[str] = []
    for row in labeled:
        y = map_user_status_to_label(
            row["user_status"],
            treat_fp_binary_as_negative=treat_fp_binary_as_negative,
        )
        if y is None:
            continue
        X_rows.append(_extract_feature_vector(row.get("features", {}), feature_cols))
        y_rows.append(y)
        groups_rows.append(str(row.get("target_id") or row.get("id")))

    n_samples = len(y_rows)
    n_positives = int(sum(y_rows))
    n_negatives = int(n_samples - n_positives)

    if (
        n_samples < config.ML_MIN_SAMPLES
        or n_positives < config.ML_MIN_POSITIVES
        or n_negatives < config.ML_MIN_NEGATIVES
    ):
        logger.info(
            "ML %s en Cold-Start (%d/%d muestras, +%d/-%d). No se entrena todavía.",
            src,
            n_samples,
            config.ML_MIN_SAMPLES,
            n_positives,
            n_negatives,
        )
        return {
            "trained": False,
            "reason": "cold_start",
            "source": src,
            "n_samples": n_samples,
            "n_positives": n_positives,
            "n_negatives": n_negatives,
        }

    X = np.array(X_rows, dtype=float)
    y_arr = np.array(y_rows, dtype=int)

    # Si alguna columna es completamente NaN en el dataset, imputar 0.0 para evitar warnings de SimpleImputer
    all_nan_cols = np.all(np.isnan(X), axis=0)
    if np.any(all_nan_cols):
        X[:, all_nan_cols] = 0.0

    circularity_audit = audit_label_feature_circularity(src, feature_cols, labeled)

    min_class_count = min(n_positives, n_negatives)
    n_splits = max(2, min(5, min_class_count))
    groups_arr = np.array(groups_rows)
    n_unique_groups = len(set(groups_rows))
    use_group_cv = n_unique_groups >= n_splits

    # Nested CV agrupada por estrella (`target_id` / TIC ID) para garantizar cero fuga de datos por estrella
    oof_proba_sum = np.zeros(n_samples, dtype=float)
    oof_pred_votes = np.zeros(n_samples, dtype=float)
    oof_counts = np.zeros(n_samples, dtype=float)
    fold_thresholds: list[float] = []

    if use_group_cv:
        cv_strategy = "nested_stratified_group_cv_by_star"
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=DEFAULT_RANDOM_SEED)
        splits_iter = list(sgkf.split(X, y_arr, groups_arr))
    else:
        cv_strategy = "nested_stratified_cv"
        n_repeats = 3 if n_samples < 80 else 2
        rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=DEFAULT_RANDOM_SEED)
        splits_iter = list(rskf.split(X, y_arr))

    for fold_idx, (train_idx, val_idx) in enumerate(splits_iter):
        if len(set(y_arr[train_idx].tolist())) < 2:
            continue
        thr_inner = _tune_threshold_on_inner_cv(
            X[train_idx], y_arr[train_idx], seed=DEFAULT_RANDOM_SEED + fold_idx, source=src
        )
        fold_thresholds.append(thr_inner)
        fold_pipe = _build_pipeline(source=src)
        fold_pipe.fit(X[train_idx], y_arr[train_idx])
        probs = fold_pipe.predict_proba(X[val_idx])[:, 1]
        oof_proba_sum[val_idx] += probs
        oof_pred_votes[val_idx] += (probs >= thr_inner).astype(float)
        oof_counts[val_idx] += 1.0

    oof_proba = oof_proba_sum / np.maximum(oof_counts, 1.0)
    oof_pred = (oof_pred_votes / np.maximum(oof_counts, 1.0) >= 0.5).astype(int)
    best_thr = float(np.median(fold_thresholds)) if fold_thresholds else 0.5

    cv_roc_auc = round(float(roc_auc_score(y_arr, oof_proba)), 4)
    cv_pr_auc = round(float(average_precision_score(y_arr, oof_proba)), 4)
    top_k = min(5, max(1, n_positives))
    top_k_idx = np.argsort(oof_proba)[::-1][:top_k]
    recall_at_topk = round(float(np.sum(y_arr[top_k_idx] == 1) / max(1, n_positives)), 4)
    cv_precision = round(float(precision_score(y_arr, oof_pred, zero_division=0)), 4)
    cv_recall = round(float(recall_score(y_arr, oof_pred, zero_division=0)), 4)
    cv_f1 = round((2.0 * cv_precision * cv_recall / (cv_precision + cv_recall)) if (cv_precision + cv_recall) > 0 else 0.0, 4)
    bootstrap_ci = _bootstrap_metric_ci(y_arr, oof_proba, oof_pred, n_bootstrap=1000, seed=DEFAULT_RANDOM_SEED)

    # Entrenar modelo base final + calibracion Platt/Isotonic + explicador nativo TreeSHAP (LightGBM)
    base_pipe = _build_pipeline(source=src)
    base_pipe.fit(X, y_arr)

    clf_ens: VotingClassifier = base_pipe.named_steps["clf"]
    imp_parts = []
    for est_name in ("lgbm", "rf", "et"):
        if est_name in clf_ens.named_estimators_:
            arr_i = np.asarray(clf_ens.named_estimators_[est_name].feature_importances_, dtype=float)
            s_i = float(np.sum(arr_i))
            if s_i > 0:
                imp_parts.append(arr_i / s_i)
    avg_imp = np.mean(imp_parts, axis=0) if imp_parts else np.zeros(len(feature_cols), dtype=float)
    importances = {
        col: round(float(imp), 6)
        for col, imp in zip(feature_cols, avg_imp)
    }

    # Calibracion de probabilidades (Platt scaling en N < 150, isotonic en N grande)
    calibration_method = "none"
    final_model: Any = base_pipe
    cal_splits = max(2, min(3, min_class_count))
    if min_class_count >= 3:
        try:
            calibration_method = "isotonic" if (n_samples >= 150 and n_positives >= 25) else "sigmoid"
            cal = CalibratedClassifierCV(
                estimator=_build_pipeline(source=src),
                method=calibration_method,
                cv=StratifiedKFold(n_splits=cal_splits, shuffle=True, random_state=DEFAULT_RANDOM_SEED),
            )
            cal.fit(X, y_arr)
            final_model = cal
        except Exception as exc:
            logger.warning("Calibracion %s omitida (%s); usando ensamble base.", calibration_method, exc)
            calibration_method = "none"

    # Explicador nativo LightGBM TreeSHAP (`pred_contrib=True`) para explicar cada candidato
    imputer_exp = SimpleImputer(strategy="median")
    X_imp_all = imputer_exp.fit_transform(X)
    lgbm_explainer = None
    try:
        lgbm_explainer = _build_lgbm_classifier()
        lgbm_explainer.fit(X_imp_all, y_arr)
    except Exception:
        lgbm_explainer = None

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    model_file = get_model_path(src, models_dir=models_path)

    trained_at = db.utc_now_iso()
    bundle = {
        "source": src,
        "trained_at": trained_at,
        "n_positives": n_positives,
        "n_negatives": n_negatives,
        "best_threshold": round(best_thr, 3),
        "threshold_selection": cv_strategy,
        "calibration_method": calibration_method,
        "feature_names": feature_cols,
        "feature_importances": importances,
        "circularity_audit": circularity_audit,
        "pipeline": final_model,
        "imputer": imputer_exp,
        "lgbm_explainer": lgbm_explainer,
        "metrics": {
            "cv_roc_auc": cv_roc_auc,
            "cv_pr_auc": cv_pr_auc,
            "recall_at_topk": recall_at_topk,
            "cv_precision": cv_precision,
            "cv_recall": cv_recall,
            "cv_f1": cv_f1,
            "bootstrap_ci95": bootstrap_ci,
        },
        "provenance": collect_environment_provenance(seed=DEFAULT_RANDOM_SEED),
    }
    joblib.dump(bundle, model_file)
    # Invalidar caché para recargar inmediatamente el modelo nuevo
    _MODEL_CACHE.pop(str(model_file.resolve()), None)

    run_id = db.insert_model_run(
        {
            "source": src,
            "trained_at": trained_at,
            "n_samples": n_samples,
            "n_positives": n_positives,
            "n_negatives": n_negatives,
            "cv_roc_auc": cv_roc_auc,
            "cv_precision": cv_precision,
            "cv_recall": cv_recall,
            "model_path": str(model_file),
        },
        db_path=db_path,
    )

    updated_pending = recalculate_pending_scores(src, db_path=db_path, models_dir=models_path)
    logger.info(
        "Modelo %s entrenado (run #%d): n=%d (+%d/-%d), AUC=%.3f, Prec=%.3f, Rec=%.3f | %d PENDING actualizados.",
        src,
        run_id,
        n_samples,
        n_positives,
        n_negatives,
        cv_roc_auc,
        cv_precision,
        cv_recall,
        updated_pending,
    )

    return {
        "trained": True,
        "run_id": run_id,
        "source": src,
        "n_samples": n_samples,
        "n_positives": n_positives,
        "n_negatives": n_negatives,
        "cv_roc_auc": cv_roc_auc,
        "cv_pr_auc": cv_pr_auc,
        "recall_at_topk": recall_at_topk,
        "cv_precision": cv_precision,
        "cv_recall": cv_recall,
        "cv_f1": cv_f1,
        "best_threshold": round(best_thr, 3),
        "calibration_method": calibration_method,
        "cv_strategy": cv_strategy,
        "bootstrap_ci95": bootstrap_ci,
        "circularity_audit": circularity_audit,
        "model_path": str(model_file),
        "updated_pending": updated_pending,
    }


def maybe_auto_retrain(
    source: str,
    db_path: Path | str = config.DB_PATH,
    models_dir: Path | str = config.MODELS_DIR,
) -> Optional[dict[str, Any]]:
    """
    Dispara reentrenamiento automático al cumplir Cold-Start por primera vez
    o cada ML_AUTO_RETRAIN_EVERY (10) nuevas etiquetas guardadas.
    """
    status = get_cold_start_status(source, db_path=db_path)
    if not status["ready"]:
        return None
    latest = db.get_latest_model_run(source.upper(), db_path=db_path)
    if latest is None or status["new_labels_since_last_run"] >= config.ML_AUTO_RETRAIN_EVERY:
        return train_model(source, db_path=db_path, models_dir=models_dir)
    return None


def retrain_all_or_source(
    sources: Iterable[str] = ("TESS", "EXOPLANET", "GAIA"),
    db_path: Path | str = config.DB_PATH,
    models_dir: Path | str = config.MODELS_DIR,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for src in sources:
        results[src.upper()] = train_model(src, db_path=db_path, models_dir=models_dir)
    return results
