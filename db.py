"""Capa de persistencia SQLite estándar (sin ORM) para Pocho."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from config import DATA_DIR, DB_PATH, MODELS_DIR, LOGS_DIR


def utc_now_iso() -> str:
    """Devuelve timestamp UTC en formato ISO-8601."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _ensure_dirs(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def get_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    """Abre conexión SQLite configurada con Row factory y modo WAL."""
    path = Path(db_path)
    _ensure_dirs(path)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(db_path: Path | str = DB_PATH) -> Path:
    """Inicializa automáticamente las tablas del esquema de Pocho."""
    path = Path(db_path)
    with get_connection(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS scanned_targets (
                target_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                ra REAL,
                dec REAL,
                scanned_at TEXT NOT NULL,
                outcome TEXT NOT NULL,
                features_json TEXT
            );

            CREATE TABLE IF NOT EXISTS pu_seeds (
                target_id TEXT PRIMARY KEY,
                seed_type TEXT NOT NULL,
                features_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS hallazgos (
                filename TEXT PRIMARY KEY,
                target_id TEXT,
                status TEXT NOT NULL DEFAULT 'SIN_VERIFICAR',
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS candidates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                target_id TEXT UNIQUE NOT NULL,
                source TEXT NOT NULL,
                ra REAL,
                dec REAL,
                mag REAL,
                signal_type TEXT NOT NULL,
                period_days REAL,
                t0_bjd REAL,
                depth_or_amp REAL,
                heuristic_score REAL NOT NULL,
                ml_score REAL,
                final_score REAL NOT NULL,
                features_json TEXT NOT NULL,
                plot_data_json TEXT NOT NULL,
                crossmatch_json TEXT NOT NULL,
                user_status TEXT NOT NULL DEFAULT 'PENDING',
                user_notes TEXT,
                created_at TEXT NOT NULL,
                reviewed_at TEXT
            );

            CREATE TABLE IF NOT EXISTS model_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                trained_at TEXT NOT NULL,
                n_samples INTEGER NOT NULL,
                n_positives INTEGER NOT NULL,
                n_negatives INTEGER NOT NULL,
                cv_roc_auc REAL,
                cv_precision REAL,
                cv_recall REAL,
                model_path TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS scan_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_at TEXT NOT NULL,
                source TEXT NOT NULL,
                mode TEXT NOT NULL,
                region TEXT,
                n_stars_examined INTEGER NOT NULL,
                n_candidates INTEGER NOT NULL,
                thresholds_json TEXT NOT NULL,
                expected_fp_json TEXT NOT NULL,
                adql_query TEXT,
                random_seed INTEGER NOT NULL DEFAULT 42,
                pocho_version TEXT,
                provenance_json TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_scanned_source
                ON scanned_targets(source, outcome);

            CREATE INDEX IF NOT EXISTS idx_candidates_filter
                ON candidates(source, user_status, signal_type);

            CREATE INDEX IF NOT EXISTS idx_candidates_score
                ON candidates(final_score DESC);

            CREATE INDEX IF NOT EXISTS idx_model_runs_source
                ON model_runs(source, trained_at DESC);

            CREATE INDEX IF NOT EXISTS idx_pu_seeds_type
                ON pu_seeds(seed_type);

            CREATE INDEX IF NOT EXISTS idx_scan_runs_time
                ON scan_runs(run_at DESC);
            """
        )
        # Migración segura para bases existentes
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(scanned_targets)").fetchall()
        }
        if "features_json" not in cols:
            conn.execute("ALTER TABLE scanned_targets ADD COLUMN features_json TEXT;")

        h_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(hallazgos)").fetchall()
        }
        if "category" not in h_cols:
            conn.execute("ALTER TABLE hallazgos ADD COLUMN category TEXT;")
        if "subcategory" not in h_cols:
            conn.execute("ALTER TABLE hallazgos ADD COLUMN subcategory TEXT;")
        if "traits_json" not in h_cols:
            conn.execute("ALTER TABLE hallazgos ADD COLUMN traits_json TEXT;")
    return path


def _to_json_str(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value if value is not None else {}, ensure_ascii=False)


def _deserialize_candidate(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for key in ("features_json", "plot_data_json", "crossmatch_json"):
        raw = d.get(key)
        parsed_key = key.replace("_json", "")
        if raw:
            try:
                d[parsed_key] = json.loads(raw)
            except json.JSONDecodeError:
                d[parsed_key] = {}
        else:
            d[parsed_key] = {}
    return d


# --- Operaciones en scanned_targets ---

def get_scanned_target_ids(
    source: Optional[str] = None,
    db_path: Path | str = DB_PATH,
) -> set[str]:
    """Devuelve el conjunto de target_id ya escaneados para filtrar en memoria."""
    with get_connection(db_path) as conn:
        if source:
            rows = conn.execute(
                "SELECT target_id FROM scanned_targets WHERE source = ?",
                (source,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT target_id FROM scanned_targets").fetchall()
    return {row["target_id"] for row in rows}


def is_target_scanned(target_id: str, db_path: Path | str = DB_PATH) -> bool:
    """Indica si un target_id ya figura en scanned_targets."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM scanned_targets WHERE target_id = ? LIMIT 1",
            (target_id,),
        ).fetchone()
    return row is not None


def record_scanned_target(
    target_id: str,
    source: str,
    ra: Optional[float],
    dec: Optional[float],
    outcome: str,
    db_path: Path | str = DB_PATH,
    features_json: Any = None,
) -> None:
    """Registra o actualiza el resultado de escaneo de un objetivo."""
    feat_str = _to_json_str(features_json) if features_json is not None else None
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO scanned_targets
                (target_id, source, ra, dec, scanned_at, outcome, features_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (target_id, source, ra, dec, utc_now_iso(), outcome, feat_str),
        )


def get_unlabeled_no_signal_features(
    source: str = "TESS_MULTIVIEW",
    limit: int = 500,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Obtiene vectores de features de estrellas `no_signal` como conjunto U para PU Learning."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT target_id, features_json
            FROM scanned_targets
            WHERE source = ? AND outcome = 'no_signal' AND features_json IS NOT NULL
            ORDER BY RANDOM()
            LIMIT ?
            """,
            (source, int(limit)),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        try:
            feats = json.loads(row["features_json"])
        except Exception:
            continue
        if isinstance(feats, dict) and feats:
            out.append({"target_id": row["target_id"], "features": feats})
    return out


# --- Operaciones en pu_seeds ---

def upsert_pu_seed(
    target_id: str,
    seed_type: str,
    features: Any,
    db_path: Path | str = DB_PATH,
) -> None:
    """Guarda o actualiza una semilla positiva inicial para PU Learning."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO pu_seeds (target_id, seed_type, features_json, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (target_id, seed_type, _to_json_str(features), utc_now_iso()),
        )


def get_pu_seeds(
    seed_type: Optional[str] = None,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Recupera semillas positivas de la tabla pu_seeds."""
    with get_connection(db_path) as conn:
        if seed_type:
            rows = conn.execute(
                "SELECT * FROM pu_seeds WHERE seed_type = ? ORDER BY created_at ASC",
                (seed_type,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM pu_seeds ORDER BY created_at ASC"
            ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        d = dict(row)
        try:
            d["features"] = json.loads(d["features_json"])
        except Exception:
            d["features"] = {}
        out.append(d)
    return out


def count_pu_seeds(db_path: Path | str = DB_PATH) -> dict[str, int]:
    """Resumen de cantidad de semillas PU por tipo."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT seed_type, COUNT(*) AS n FROM pu_seeds GROUP BY seed_type"
        ).fetchall()
    counts = {"TOI_PLANET": 0, "VSX_VARIABLE": 0}
    total = 0
    for row in rows:
        counts[row["seed_type"]] = int(row["n"])
        total += int(row["n"])
    counts["total"] = total
    return counts


# --- Operaciones en hallazgos (SIN_VERIFICAR / EN_REVISION / CONFIRMADO / DESESTIMADO) ---

HALLAZGO_VALID_STATUSES = ("SIN_VERIFICAR", "EN_REVISION", "CONFIRMADO", "DESESTIMADO")


def get_hallazgo_status(
    filename: str,
    db_path: Path | str = DB_PATH,
) -> str:
    """Devuelve el estado de revision de un archivo en hallazgos/ (default: SIN_VERIFICAR)."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT status FROM hallazgos WHERE filename = ?",
            (filename,),
        ).fetchone()
    return str(row["status"]) if row else "SIN_VERIFICAR"


def get_all_hallazgo_statuses(db_path: Path | str = DB_PATH) -> dict[str, str]:
    """Mapa {filename: status} de todos los hallazgos registrados."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT filename, status FROM hallazgos").fetchall()
    return {str(r["filename"]): str(r["status"]) for r in rows}


def _map_hallazgo_to_candidate_status(hallazgo_status: str, signal_type: str) -> str:
    if hallazgo_status in ("SIN_VERIFICAR", "EN_REVISION"):
        return "PENDING"
    if hallazgo_status == "DESESTIMADO":
        return "FP_OTHER"
    # CONFIRMADO -> etiqueta positiva acorde al tipo de senal
    if signal_type in ("exoplanet_candidate", "single_transit_candidate"):
        return "CONFIRMED_PLANET"
    if signal_type in ("variable_star", "eclipsing_binary"):
        return "CONFIRMED_VARIABLE"
    return "CONFIRMED_ANOMALY"


def set_hallazgo_status(
    filename: str,
    status: str,
    target_id: Optional[str] = None,
    sync_candidate: bool = True,
    db_path: Path | str = DB_PATH,
) -> Optional[str]:
    """
    Guarda el estado de un hallazgo (SIN_VERIFICAR | EN_REVISION | CONFIRMADO | DESESTIMADO)
    y sincroniza automaticamente `user_status` en `candidates` para que afecte
    las etiquetas y el reentrenamiento de ML.
    Retorna el `user_status` aplicado al candidato (si hubo candidato vinculado).
    """
    st = status.upper().strip()
    if st not in HALLAZGO_VALID_STATUSES:
        raise ValueError(f"Estado de hallazgo invalido: {status}")

    with get_connection(db_path) as conn:
        prev = conn.execute(
            "SELECT category, subcategory, traits_json FROM hallazgos WHERE filename = ?",
            (filename,),
        ).fetchone()
        cat = prev["category"] if prev else None
        sub = prev["subcategory"] if prev else None
        trj = prev["traits_json"] if prev else None
        conn.execute(
            """
            INSERT OR REPLACE INTO hallazgos (filename, target_id, status, updated_at, category, subcategory, traits_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (filename, target_id, st, utc_now_iso(), cat, sub, trj),
        )

    applied_user_status: Optional[str] = None
    if sync_candidate and target_id:
        cand = get_candidate_by_target_id(target_id, db_path=db_path)
        if cand is not None:
            applied_user_status = _map_hallazgo_to_candidate_status(st, cand["signal_type"])
            update_candidate_review(
                int(cand["id"]),
                applied_user_status,
                cand.get("user_notes"),
                db_path=db_path,
            )
    return applied_user_status


def set_hallazgo_taxonomy(
    filename: str,
    category: str,
    subcategory: str,
    traits: list[str],
    target_id: Optional[str] = None,
    db_path: Path | str = DB_PATH,
) -> None:
    """Guarda categoria, subcategoria y particularidades en la tabla `hallazgos`."""
    init_db(db_path)
    tr_json = json.dumps(list(traits), ensure_ascii=False)
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT status, target_id FROM hallazgos WHERE filename = ?", (filename,)).fetchone()
        if row:
            conn.execute(
                """
                UPDATE hallazgos
                SET category = ?, subcategory = ?, traits_json = ?, target_id = COALESCE(target_id, ?), updated_at = ?
                WHERE filename = ?
                """,
                (category, subcategory, tr_json, target_id, utc_now_iso(), filename),
            )
        else:
            conn.execute(
                """
                INSERT INTO hallazgos (filename, target_id, status, updated_at, category, subcategory, traits_json)
                VALUES (?, ?, 'SIN_VERIFICAR', ?, ?, ?, ?)
                """,
                (filename, target_id, utc_now_iso(), category, subcategory, tr_json),
            )


def get_all_hallazgo_taxonomy(db_path: Path | str = DB_PATH) -> dict[str, dict[str, Any]]:
    """Devuelve {filename: {category, subcategory, traits}} para todos los hallazgos registrados."""
    init_db(db_path)
    out: dict[str, dict[str, Any]] = {}
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT filename, category, subcategory, traits_json FROM hallazgos").fetchall()
        for r in rows:
            if r["category"]:
                try:
                    tr = json.loads(r["traits_json"]) if r["traits_json"] else []
                except Exception:
                    tr = []
                out[str(r["filename"])] = {
                    "category": str(r["category"]),
                    "subcategory": str(r["subcategory"] or ""),
                    "traits": tr,
                }
    return out


# --- Operaciones en candidates ---

def insert_candidate(
    candidate: dict[str, Any],
    db_path: Path | str = DB_PATH,
) -> Optional[int]:
    """Inserta un nuevo candidato en SQLite. Devuelve su id o None si ya existía."""
    now = candidate.get("created_at") or utc_now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO candidates (
                target_id, source, ra, dec, mag, signal_type,
                period_days, t0_bjd, depth_or_amp,
                heuristic_score, ml_score, final_score,
                features_json, plot_data_json, crossmatch_json,
                user_status, user_notes, created_at, reviewed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                candidate["target_id"],
                candidate["source"],
                candidate.get("ra"),
                candidate.get("dec"),
                candidate.get("mag"),
                candidate["signal_type"],
                candidate.get("period_days"),
                candidate.get("t0_bjd"),
                candidate.get("depth_or_amp"),
                float(candidate["heuristic_score"]),
                candidate.get("ml_score"),
                float(candidate["final_score"]),
                _to_json_str(candidate.get("features_json", candidate.get("features"))),
                _to_json_str(candidate.get("plot_data_json", candidate.get("plot_data"))),
                _to_json_str(candidate.get("crossmatch_json", candidate.get("crossmatch"))),
                candidate.get("user_status", "PENDING"),
                candidate.get("user_notes"),
                now,
                candidate.get("reviewed_at"),
            ),
        )
        if cur.rowcount == 0:
            return None
        return int(cur.lastrowid)


def get_candidates(
    source: Optional[str] = None,
    signal_type: Optional[str] = None,
    user_status: Optional[str] = None,
    order_by: str = "final_score",
    limit: Optional[int] = None,
    exclude_in_findings: bool = False,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Consulta candidatos con filtros y ordenamiento (incluye Active Learning y exclusion de findings)."""
    clauses: list[str] = []
    params: list[Any] = []

    if source and source != "ALL":
        clauses.append("source = ?")
        params.append(source)
    if signal_type and signal_type != "ALL":
        clauses.append("signal_type = ?")
        params.append(signal_type)
    if user_status and user_status != "ALL":
        if user_status == "CONFIRMED_ALL":
            clauses.append("user_status LIKE 'CONFIRMED_%'")
        else:
            clauses.append("user_status = ?")
            params.append(user_status)
    if exclude_in_findings:
        clauses.append("target_id NOT IN (SELECT target_id FROM hallazgos WHERE target_id IS NOT NULL)")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    if order_by == "uncertainty":
        # Prioriza candidatos con ml_score más cercano a 0.5; si ml_score es NULL van después
        order_sql = (
            "ORDER BY CASE WHEN ml_score IS NULL THEN 1 ELSE 0 END ASC, "
            "ABS(COALESCE(ml_score, 0.5) - 0.5) ASC, final_score DESC"
        )
    elif order_by == "recent":
        order_sql = "ORDER BY created_at DESC, id DESC"
    else:
        order_sql = "ORDER BY final_score DESC, id DESC"

    limit_sql = ""
    if limit is not None:
        limit_sql = "LIMIT ?"
        params.append(int(limit))

    query = f"SELECT * FROM candidates {where_sql} {order_sql} {limit_sql}"
    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_deserialize_candidate(row) for row in rows]


def get_candidate_by_id(
    candidate_id: int,
    db_path: Path | str = DB_PATH,
) -> Optional[dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM candidates WHERE id = ?",
            (int(candidate_id),),
        ).fetchone()
    return _deserialize_candidate(row) if row else None


def get_candidate_by_target_id(
    target_id: str,
    db_path: Path | str = DB_PATH,
) -> Optional[dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM candidates WHERE target_id = ?",
            (target_id,),
        ).fetchone()
    return _deserialize_candidate(row) if row else None


def update_candidate_review(
    candidate_id: int,
    user_status: str,
    user_notes: Optional[str] = None,
    db_path: Path | str = DB_PATH,
) -> bool:
    """Actualiza estado de revisión del usuario y timestamp reviewed_at."""
    reviewed_at = None if user_status == "PENDING" else utc_now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE candidates
            SET user_status = ?, user_notes = ?, reviewed_at = ?
            WHERE id = ?
            """,
            (user_status, user_notes, reviewed_at, int(candidate_id)),
        )
    return cur.rowcount > 0


def get_labeled_candidates(
    source: str,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Devuelve candidatos etiquetados (excluye PENDING) para entrenar ML."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM candidates
            WHERE source = ? AND user_status != 'PENDING'
            ORDER BY reviewed_at ASC, id ASC
            """,
            (source,),
        ).fetchall()
    return [_deserialize_candidate(row) for row in rows]


def get_pending_candidates(
    source: str,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Devuelve candidatos PENDING de una fuente para recalcular scores."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM candidates WHERE source = ? AND user_status = 'PENDING'",
            (source,),
        ).fetchall()
    return [_deserialize_candidate(row) for row in rows]


def update_candidate_scores(
    updates: Iterable[tuple[Optional[float], float, int]],
    db_path: Path | str = DB_PATH,
) -> int:
    """Actualiza en lote (ml_score, final_score, candidate_id)."""
    batch = list(updates)
    if not batch:
        return 0
    with get_connection(db_path) as conn:
        cur = conn.executemany(
            "UPDATE candidates SET ml_score = ?, final_score = ? WHERE id = ?",
            batch,
        )
    return cur.rowcount


# --- Operaciones en model_runs ---

def insert_model_run(
    run: dict[str, Any],
    db_path: Path | str = DB_PATH,
) -> int:
    """Registra una corrida de entrenamiento de ML."""
    trained_at = run.get("trained_at") or utc_now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO model_runs (
                source, trained_at, n_samples, n_positives, n_negatives,
                cv_roc_auc, cv_precision, cv_recall, model_path
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run["source"],
                trained_at,
                int(run["n_samples"]),
                int(run["n_positives"]),
                int(run["n_negatives"]),
                run.get("cv_roc_auc"),
                run.get("cv_precision"),
                run.get("cv_recall"),
                str(run["model_path"]),
            ),
        )
    return int(cur.lastrowid)


def get_model_runs(
    source: Optional[str] = None,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Lista historial de entrenamientos ordenados cronológicamente."""
    with get_connection(db_path) as conn:
        if source:
            rows = conn.execute(
                "SELECT * FROM model_runs WHERE source = ? ORDER BY trained_at ASC, id ASC",
                (source,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM model_runs ORDER BY trained_at ASC, id ASC"
            ).fetchall()
    return [dict(row) for row in rows]


def get_latest_model_run(
    source: str,
    db_path: Path | str = DB_PATH,
) -> Optional[dict[str, Any]]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM model_runs WHERE source = ? ORDER BY id DESC LIMIT 1",
            (source,),
        ).fetchone()
    return dict(row) if row else None


def count_labeled_since_last_run(
    source: str,
    db_path: Path | str = DB_PATH,
) -> int:
    """Cuenta cuántas etiquetas nuevas existen desde el último entrenamiento de esa fuente."""
    latest = get_latest_model_run(source, db_path=db_path)
    with get_connection(db_path) as conn:
        total_labeled = conn.execute(
            "SELECT COUNT(*) AS c FROM candidates WHERE source = ? AND user_status != 'PENDING'",
            (source,),
        ).fetchone()["c"]
    if not latest:
        return int(total_labeled)
    return max(0, int(total_labeled) - int(latest["n_samples"]))


def insert_scan_run(
    run: dict[str, Any],
    db_path: Path | str = DB_PATH,
) -> int:
    """Registra trazabilidad completa de un escaneo (trials, FP esperados por azar, ADQL, versiones y hash)."""
    now = run.get("run_at") or utc_now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO scan_runs (
                run_at, source, mode, region, n_stars_examined, n_candidates,
                thresholds_json, expected_fp_json, adql_query,
                random_seed, pocho_version, provenance_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                str(run.get("source", "UNKNOWN")),
                str(run.get("mode", "unknown")),
                run.get("region"),
                int(run.get("n_stars_examined", 0)),
                int(run.get("n_candidates", 0)),
                _to_json_str(run.get("thresholds_used", {})),
                _to_json_str(run.get("expected_random_fp", {})),
                run.get("adql_query"),
                int(run.get("random_seed", 42)),
                str(run.get("pocho_version", "2.4.0")),
                _to_json_str(run.get("provenance", {})),
            ),
        )
        return int(cur.lastrowid)


def get_recent_scan_runs(
    limit: int = 20,
    db_path: Path | str = DB_PATH,
) -> list[dict[str, Any]]:
    """Devuelve las corridas de escaneo mas recientes con trials y provenance deserializados."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM scan_runs ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        d = dict(row)
        for k in ("thresholds_json", "expected_fp_json", "provenance_json"):
            try:
                d[k.replace("_json", "")] = json.loads(d[k]) if d.get(k) else {}
            except Exception:
                d[k.replace("_json", "")] = {}
        out.append(d)
    return out


def get_db_stats(db_path: Path | str = DB_PATH) -> dict[str, Any]:
    """Resumen rápido de volumen en DB y uso de disco."""
    path = Path(db_path)
    size_mb = path.stat().st_size / (1024 * 1024) if path.exists() else 0.0
    with get_connection(path) as conn:
        scanned_by_outcome = conn.execute(
            "SELECT source, outcome, COUNT(*) AS n FROM scanned_targets GROUP BY source, outcome"
        ).fetchall()
        candidates_by_status = conn.execute(
            "SELECT source, user_status, COUNT(*) AS n FROM candidates GROUP BY source, user_status"
        ).fetchall()
    return {
        "db_size_mb": round(size_mb, 3),
        "scanned": [dict(r) for r in scanned_by_outcome],
        "candidates": [dict(r) for r in candidates_by_status],
    }
