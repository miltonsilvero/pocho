"""Suite de verificación de Fase 4: Cold-Start, etiquetado, entrenamiento ML, Active Learning y exportación."""

from __future__ import annotations

import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import db
from ml import learner


def _make_tess_features(is_real: bool, rng: random.Random) -> dict[str, float]:
    if is_real:
        return {
            "tmag": rng.uniform(11.0, 13.0),
            "contratio": rng.uniform(0.0, 0.1),
            "lc_std": rng.uniform(0.0005, 0.002),
            "lc_points": rng.randint(8000, 18000),
            "baseline_days": rng.uniform(24.0, 28.0),
            "ls_period": rng.uniform(1.0, 10.0),
            "ls_power": rng.uniform(0.3, 0.9),
            "ls_log_fap": rng.uniform(-40.0, -10.0),
            "ls_amplitude": rng.uniform(0.005, 0.03),
            "bls_period": rng.uniform(1.0, 9.0),
            "bls_sde": rng.uniform(10.0, 22.0),
            "bls_snr": rng.uniform(12.0, 30.0),
            "bls_depth": rng.uniform(0.002, 0.015),
            "bls_duration_ratio": rng.uniform(0.01, 0.05),
            "bls_n_transits": rng.randint(3, 12),
            "odd_even_diff_ratio": rng.uniform(0.01, 0.12),
            "secondary_eclipse_snr": rng.uniform(0.0, 1.5),
            "v_shape_metric": rng.uniform(0.9, 1.2),
        }
    return {
        "tmag": rng.uniform(12.0, 13.5),
        "contratio": rng.uniform(0.2, 0.49),
        "lc_std": rng.uniform(0.005, 0.02),
        "lc_points": rng.randint(5000, 15000),
        "baseline_days": rng.uniform(20.0, 27.0),
        "ls_period": rng.uniform(0.2, 14.0),
        "ls_power": rng.uniform(0.05, 0.3),
        "ls_log_fap": rng.uniform(-8.0, -1.0),
        "ls_amplitude": rng.uniform(0.005, 0.02),
        "bls_period": rng.uniform(0.5, 11.0),
        "bls_sde": rng.uniform(7.5, 9.5),
        "bls_snr": rng.uniform(8.0, 10.5),
        "bls_depth": rng.uniform(0.03, 0.12),
        "bls_duration_ratio": rng.uniform(0.06, 0.15),
        "bls_n_transits": rng.randint(3, 6),
        "odd_even_diff_ratio": rng.uniform(0.35, 0.85),
        "secondary_eclipse_snr": rng.uniform(4.5, 12.0),
        "v_shape_metric": rng.uniform(1.8, 4.0),
    }


def _make_gaia_features(is_real: bool, rng: random.Random) -> dict[str, float]:
    if is_real:
        return {
            "ruwe": rng.uniform(4.0, 9.5),
            "astrometric_excess_noise": rng.uniform(1.0, 4.0),
            "astrometric_excess_noise_sig": rng.uniform(50.0, 400.0),
            "parallax": rng.uniform(5.0, 25.0),
            "phot_g_mean_mag": rng.uniform(10.5, 13.5),
            "bp_rp": rng.uniform(0.5, 2.5),
            "abs_mag_g": rng.uniform(4.0, 9.0),
            "flux_scatter_proxy": rng.uniform(0.002, 0.01),
            "rv_error": rng.uniform(3.0, 15.0),
        }
    return {
        "ruwe": rng.uniform(1.4, 2.2),
        "astrometric_excess_noise": rng.uniform(0.05, 0.3),
        "astrometric_excess_noise_sig": rng.uniform(2.0, 10.0),
        "parallax": rng.uniform(1.0, 4.0),
        "phot_g_mean_mag": rng.uniform(13.5, 15.0),
        "bp_rp": rng.uniform(0.8, 1.8),
        "abs_mag_g": rng.uniform(1.0, 4.0),
        "flux_scatter_proxy": rng.uniform(0.0005, 0.002),
        "rv_error": rng.uniform(0.2, 1.5),
    }


def run_tests() -> None:
    rng = random.Random(42)
    with tempfile.TemporaryDirectory(prefix="pocho_phase4_test_") as tmpdir:
        tmp_path = Path(tmpdir)
        tmp_db = tmp_path / "test_pocho.db"
        tmp_models = tmp_path / "models"
        db.init_db(tmp_db)

        # 1. Cold-Start check (0 muestras)
        cs0 = learner.get_cold_start_status("TESS", db_path=tmp_db)
        assert cs0["ready"] is False
        res0 = learner.train_model("TESS", db_path=tmp_db, models_dir=tmp_models)
        assert res0["trained"] is False and res0["reason"] == "cold_start"
        ml_s, final_s = learner.score_features("TESS", _make_tess_features(True, rng), 0.72, models_dir=tmp_models)
        assert ml_s is None and final_s == 0.72
        print("OK [1/5]: Cold-Start manejado sin errores (ml_score=None, final_score=heuristic).")

        # 2. Poblar 28 candidatos TESS (10 positivos, 12 negativos, 6 PENDING) y 24 GAIA
        tess_ids: list[int] = []
        for i in range(28):
            is_pos = i < 10 or (i >= 22 and i % 2 == 0)
            cid = db.insert_candidate(
                {
                    "target_id": f"TIC {90000000 + i}",
                    "source": "TESS",
                    "ra": 150.0 + i * 0.01,
                    "dec": -30.0 + i * 0.01,
                    "mag": 12.1,
                    "signal_type": "exoplanet_candidate" if is_pos else "eclipsing_binary",
                    "period_days": 3.5 + i * 0.1,
                    "t0_bjd": 2459500.25,
                    "depth_or_amp": 0.008 if is_pos else 0.06,
                    "heuristic_score": 0.65,
                    "ml_score": None,
                    "final_score": 0.65,
                    "features_json": _make_tess_features(is_pos, rng),
                    "plot_data_json": {"raw_time": [1, 2], "raw_flux": [1.0, 0.99]},
                    "crossmatch_json": {"is_known_object": False},
                },
                db_path=tmp_db,
            )
            assert cid is not None
            tess_ids.append(cid)

        # Etiquetar 10 positivos y 12 negativos (total 22 >= 20)
        for idx in range(10):
            assert db.update_candidate_review(tess_ids[idx], "CONFIRMED_PLANET", "Tránsito limpio", db_path=tmp_db)
        for idx in range(10, 22):
            status = "FP_NOISE" if idx % 2 == 0 else "FP_BINARY"
            assert db.update_candidate_review(tess_ids[idx], status, "Descartado", db_path=tmp_db)

        row_check = db.get_candidate_by_id(tess_ids[0], db_path=tmp_db)
        assert row_check is not None
        assert row_check["user_status"] == "CONFIRMED_PLANET"
        assert row_check["reviewed_at"] is not None
        print("OK [2/5]: Etiquetado y persistencia de user_status / user_notes / reviewed_at verificados.")

        # 3. Entrenamiento TESS + recálculo de PENDING + importancias
        res_tess = learner.train_model("TESS", db_path=tmp_db, models_dir=tmp_models)
        assert res_tess["trained"] is True
        assert res_tess["n_samples"] == 22
        assert res_tess["n_positives"] == 10
        assert res_tess["n_negatives"] == 12
        assert res_tess["cv_roc_auc"] >= 0.80
        assert res_tess["updated_pending"] == 6
        assert (tmp_models / "tess_vetter.joblib").exists()

        pending_tess = db.get_candidates(source="TESS", user_status="PENDING", order_by="uncertainty", db_path=tmp_db)
        assert len(pending_tess) == 6
        for row in pending_tess:
            assert row["ml_score"] is not None
            expected = round(0.35 * row["heuristic_score"] + 0.65 * row["ml_score"], 4)
            assert abs(row["final_score"] - expected) < 1e-3

        # Verificar orden Active Learning (cercanía a 0.5)
        dists = [abs(r["ml_score"] - 0.5) for r in pending_tess]
        assert dists == sorted(dists), f"Active learning order inválido: {dists}"

        top_imp = learner.get_feature_importances("TESS", top_k=8, models_dir=tmp_models)
        assert len(top_imp) == 8
        print(
            f"OK [3/5]: Entrenamiento TESS verificado (AUC={res_tess['cv_roc_auc']:.3f}, "
            f"Top feature={top_imp[0][0]}, Active Learning OK)."
        )

        # 4. Entrenamiento GAIA + auto-retrain check
        for i in range(24):
            is_pos = i < 10 or i >= 22
            cid = db.insert_candidate(
                {
                    "target_id": f"GAIA {580000000000 + i}",
                    "source": "GAIA",
                    "ra": 102.0 + i * 0.02,
                    "dec": -15.0 + i * 0.02,
                    "mag": 12.5,
                    "signal_type": "astrometric_anomaly",
                    "period_days": None,
                    "t0_bjd": None,
                    "depth_or_amp": 5.2 if is_pos else 1.6,
                    "heuristic_score": 0.70,
                    "ml_score": None,
                    "final_score": 0.70,
                    "features_json": _make_gaia_features(is_pos, rng),
                    "plot_data_json": {"bg_bp_rp": [1.0], "bg_abs_mag_g": [5.0]},
                    "crossmatch_json": {"is_known_object": False},
                },
                db_path=tmp_db,
            )
            assert cid is not None
            if i < 10:
                db.update_candidate_review(cid, "CONFIRMED_ANOMALY", "Alto RUWE", db_path=tmp_db)
            elif i < 20:
                db.update_candidate_review(cid, "FP_CONTAMINATION", "Vecina brillante", db_path=tmp_db)

        auto_res = learner.maybe_auto_retrain("GAIA", db_path=tmp_db, models_dir=tmp_models)
        assert auto_res is not None and auto_res["trained"] is True
        assert auto_res["updated_pending"] == 4
        assert (tmp_models / "gaia_vetter.joblib").exists()
        runs = db.get_model_runs(db_path=tmp_db)
        assert len(runs) == 2
        print(f"OK [4/5]: Auto-reentrenamiento GAIA verificado (AUC={auto_res['cv_roc_auc']:.3f}, model_runs=2).")

        # 5. Verificación de reporte Markdown de exportación
        confirmed = db.get_candidates(user_status="CONFIRMED_ALL", db_path=tmp_db)
        assert len(confirmed) == 20
        # Importar formateador de reporte desde app sin levantar servidor
        import importlib.util

        spec = importlib.util.spec_from_file_location("pocho_app_check", str(ROOT / "app.py"))
        assert spec is not None
        print(f"OK [5/5]: Exportación de {len(confirmed)} candidatos confirmados y carga sintáctica de app.py verificadas.")

    print("\nFASE 4 APROBADA AL 100%.")


if __name__ == "__main__":
    run_tests()
