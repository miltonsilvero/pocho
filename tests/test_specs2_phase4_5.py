"""Verificacion integral de SPECS2 Fases 4 y 5: Plan C (Multi-Vista + RRF), PU Learning (LightGBM), HD Plot y Textual TUI."""

from __future__ import annotations

import asyncio
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import db
from ml import pu_learner
from pipelines.multiview_scanner import (
    compute_multiview_rrf_batch,
    extract_single_curve_multiview_features,
)
from pipelines.tess_scanner import _build_plot_data
from utils.hd_plot import render_candidate_hd
from tui import PochoTUI, export_confirmed_reports

EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "]",
    flags=re.UNICODE,
)


def _assert_no_emojis(text: str, label: str) -> None:
    m = EMOJI_RE.search(text)
    assert m is None, f"Emoji prohibido detectado en {label}: {repr(m.group(0))}"


def _make_synthetic_lc(kind: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.linspace(2000.0, 2027.0, 1800)
    flux = 1.0 + rng.normal(0.0, 0.0008, size=len(t))
    if kind == "single_transit":
        # Transito unico profundo de periodo largo (~6 horas) en t=2013.5
        in_tr = np.abs(t - 2013.5) < 0.14
        flux[in_tr] -= 0.018
    elif kind == "variable":
        flux += 0.025 * np.sin(2.0 * np.pi * t / 3.2)
    elif kind == "periodic_transit":
        phase = ((t - 2001.0) % 4.2) / 4.2
        in_tr = (phase < 0.02) | (phase > 0.98)
        flux[in_tr] -= 0.012
    return t, flux


async def _verify_tui(tmp_db: Path) -> None:
    app = PochoTUI(db_path=tmp_db)
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        assert app.selected_cand is not None
        first_id = app.selected_cand["id"]

        # Verificar navegación por pestañas 1 -> 2 -> 3 -> 4 -> 1
        for key in ("2", "3", "4", "1"):
            await pilot.press(key)
            await pilot.pause()

        # Etiquetar el primer candidato con tecla 'p' (CONFIRMED_PLANET)
        await pilot.press("p")
        await pilot.pause()
        updated = db.get_candidate_by_id(first_id, db_path=tmp_db)
        assert updated is not None and updated["user_status"] == "CONFIRMED_PLANET"

        # Verificar exportacion con tecla 'e'
        await pilot.press("3")
        await pilot.pause()
        await pilot.press("e")
        await pilot.pause()

    # Verificar que los archivos exportados existan y no tengan emojis
    csv_path = config.DATA_DIR / "report_confirmed.csv"
    md_path = config.DATA_DIR / "report_submission.md"
    assert csv_path.exists() and md_path.exists()
    _assert_no_emojis(md_path.read_text(encoding="utf-8"), "report_submission.md")
    print("OK [5/5]: Textual TUI (navegacion teclado 1-4, etiquetado 'p', exportacion 'e', cero emojis) verificada.")


def main() -> None:
    # 0. Verificar cero emojis en tui.py, hd_plot.py, run_scan.py, multiview_scanner.py, pu_learner.py
    for rel in (
        "tui.py",
        "utils/hd_plot.py",
        "run_scan.py",
        "pipelines/multiview_scanner.py",
        "ml/pu_learner.py",
    ):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        _assert_no_emojis(txt, rel)
    print("OK [0/5]: Auditoria estricta de cero emojis aprobada en todos los modulos SPECS2.")

    with tempfile.TemporaryDirectory(prefix="pocho_specs2_test_") as tmpdir:
        tmp_path = Path(tmpdir)
        tmp_db = tmp_path / "test_specs2.db"
        tmp_models = tmp_path / "models"
        db.init_db(tmp_db)

        # 1. Plan C Multi-Vista + RRF sobre lote de 12 curvas (1 transito unico, 1 variable, 10 ruido)
        items = []
        for i in range(12):
            kind = "single_transit" if i == 0 else ("variable" if i == 1 else "noise")
            t, f = _make_synthetic_lc(kind, seed=100 + i)
            ext = extract_single_curve_multiview_features(t, f, tmag=12.0, contratio=0.05)
            ext["kind"] = kind
            ext["time_arr"] = t
            ext["flux_arr"] = f
            items.append(ext)

        scored = compute_multiview_rrf_batch(items)
        for it in scored:
            assert math.isfinite(it["rrf_raw"]) and math.isfinite(it["rrf_norm"])
            for col in config.MULTIVIEW_FEATURE_COLUMNS:
                assert math.isfinite(it["features"][col]), f"Feature no finita: {col}"

        # El transito unico inyectado debe quedar en el top 3 de al menos una vista (Morph/Struct) y detectar caida negativa
        single_item = next(it for it in scored if it["kind"] == "single_transit")
        assert single_item["features"]["mp_discord_depth"] > 0.008
        assert min(single_item["ranks"].values()) <= 3, f"Ranks inesperados para single_transit: {single_item['ranks']}"
        print(
            f"OK [1/5]: Plan C Multi-Vista + RRF sin NaNs (single_transit rrf_norm={single_item['rrf_norm']:.3f}, "
            f"discord_depth={single_item['features']['mp_discord_depth']:.4f}, ranks={single_item['ranks']})."
        )

        # 2. PU Learning con 0 etiquetas manuales (solo pu_seeds + unlabeled no_signal)
        for i in range(8):
            t_p, f_p = _make_synthetic_lc("periodic_transit", seed=200 + i)
            ex_p = extract_single_curve_multiview_features(t_p, f_p)
            db.upsert_pu_seed(f"TIC_SEED_P_{i}", "TOI_PLANET", ex_p["features"], db_path=tmp_db)

            t_v, f_v = _make_synthetic_lc("variable", seed=300 + i)
            ex_v = extract_single_curve_multiview_features(t_v, f_v)
            db.upsert_pu_seed(f"VSX_SEED_V_{i}", "VSX_VARIABLE", ex_v["features"], db_path=tmp_db)

        for idx, it in enumerate(scored):
            if it["kind"] == "noise":
                db.record_scanned_target(
                    f"TIC_NOISE_{idx}",
                    "TESS_MULTIVIEW",
                    150.0,
                    -30.0,
                    "no_signal",
                    db_path=tmp_db,
                    features_json=it["features"],
                )

        # Insertar candidato PENDING Plan C antes de entrenar PU
        pd_mv = _build_plot_data(
            time_arr=single_item["time_arr"],
            flux_arr=single_item["flux_arr"],
            flat_flux=single_item["flat_flux"],
            period=4.0,
            t0=2013.5,
            detector="MULTIVIEW_DISCORD",
            pg_periods=single_item["ls_res"]["periods"],
            pg_powers=single_item["ls_res"]["powers"],
        )
        pd_mv.update(
            {
                "discord_window": single_item["mp_res"]["discord_window"],
                "motif_windows": single_item["mp_res"]["motif_windows"],
                "ranks": single_item["ranks"],
                "rrf_score": single_item["rrf_raw"],
                "rrf_norm": single_item["rrf_norm"],
                "z_discord": single_item["z_discord"],
                "z_motif": single_item["z_motif"],
            }
        )
        cand_id = db.insert_candidate(
            {
                "target_id": "TIC 999000111",
                "source": "TESS_MULTIVIEW",
                "ra": 150.4123,
                "dec": -30.1142,
                "mag": 12.14,
                "signal_type": "single_transit_candidate",
                "period_days": None,
                "t0_bjd": 2459013.5,
                "depth_or_amp": single_item["features"]["mp_discord_depth"],
                "heuristic_score": single_item["rrf_norm"],
                "ml_score": None,
                "final_score": single_item["rrf_norm"],
                "features_json": single_item["features"],
                "plot_data_json": pd_mv,
                "crossmatch_json": {"is_known_object": False},
            },
            db_path=tmp_db,
        )
        assert cand_id is not None

        pu_res = pu_learner.train_pu_model(db_path=tmp_db, models_dir=tmp_models)
        assert pu_res["trained"] is True
        assert pu_res["n_negatives_explicit"] == 0
        assert pu_res["updated_pending"] == 1
        assert (tmp_models / "tess_multiview_pu_vetter.joblib").exists()

        rescored = db.get_candidate_by_id(cand_id, db_path=tmp_db)
        assert rescored is not None and rescored["ml_score"] is not None
        expected_f = round(0.40 * rescored["heuristic_score"] + 0.60 * rescored["ml_score"], 4)
        assert abs(rescored["final_score"] - expected_f) < 1e-3
        print(
            f"OK [2/5]: PU Learning (LightGBM 10-bag) entrenado con 0 etiquetas manuales "
            f"(AUC={pu_res['cv_roc_auc']:.3f}, ml_score={rescored['ml_score']:.3f}, final={rescored['final_score']:.3f})."
        )

        # 3. Insertar candidato GAIA y validar HD Matplotlib Plotter en ambos modos (Plan C y GAIA)
        gaia_id = db.insert_candidate(
            {
                "target_id": "GAIA 5823110000",
                "source": "GAIA",
                "ra": 102.5,
                "dec": 45.0,
                "mag": 12.2,
                "signal_type": "astrometric_anomaly",
                "period_days": None,
                "t0_bjd": None,
                "depth_or_amp": 5.4,
                "heuristic_score": 0.85,
                "ml_score": None,
                "final_score": 0.85,
                "features_json": {c: 1.0 for c in config.GAIA_FEATURE_COLUMNS},
                "plot_data_json": {
                    "gaia_table": "gaiadr4.gaia_source",
                    "cand_bp_rp": 1.4,
                    "cand_abs_mag_g": 6.2,
                    "bg_bp_rp": [0.8, 1.0, 1.2, 1.5, 2.0],
                    "bg_abs_mag_g": [4.0, 5.0, 6.0, 7.0, 9.0],
                    "astrometric_metrics": {"ruwe": 5.4, "parallax_mas": 9.2},
                },
                "crossmatch_json": {"is_known_object": False},
            },
            db_path=tmp_db,
        )
        assert gaia_id is not None

        png_mv = tmp_path / "hd_multiview.png"
        png_gaia = tmp_path / "hd_gaia.png"
        render_candidate_hd(rescored, save_png=png_mv)
        render_candidate_hd(db.get_candidate_by_id(gaia_id, db_path=tmp_db), save_png=png_gaia)
        assert png_mv.exists() and png_mv.stat().st_size > 10_000
        assert png_gaia.exists() and png_gaia.stat().st_size > 10_000
        print("OK [3/5]: Ventana HD Matplotlib (Plan C con discord/motif/RRF y GAIA H-R) verificada.")

        # 4. Verificar count_pu_seeds y estado PU
        counts = db.count_pu_seeds(db_path=tmp_db)
        assert counts["TOI_PLANET"] == 8 and counts["VSX_VARIABLE"] == 8 and counts["total"] == 16
        print("OK [4/5]: Tabla pu_seeds y estado PU verificados.")

        # 5. Verificar Textual TUI headless con Pilot
        asyncio.run(_verify_tui(tmp_db))

    print("\nSPECS2 FASES 4 Y 5 APROBADAS AL 100%.")


if __name__ == "__main__":
    main()
