"""Suite de tests de regresion y rigor cientifico de Pocho v2.4 (TYC 1477-344-1 y CD-34 111)."""

from __future__ import annotations

import json
import math
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import db
from ml import learner
from utils import deep_vet, latex_macros, provenance, sim3d, validation


# --- Fixtures reales de regresion (observaciones verificadas de TYC 1477-344-1 y CD-34 111) ---

TYC1477_GAIA_DEEP = {
    "status": provenance.QUERY_STATUS_OK,
    "gaia_source_id": "1234430539252391168",
    "dr3_source_id": "1234430539252391168",
    "neighbors_10arcsec": [
        {"source_id": "1234430539252391168", "gmag": 10.371, "sep_arcsec": 0.0},
        {"source_id": "1234430539252390000", "gmag": 16.26, "sep_arcsec": 8.22, "co_moving": False},
    ],
    "co_moving_companions": [],
    "close_blend_detected": False,
    "ipd_amp": 0.122,
    "ipd_hi": 0,
    "dr3_to_dr4_dpm_mas_yr": 0.5062,
    "dr3_to_dr4_dpm_sigma": 14.73,
    "dr3_to_dr4_dpm_nominal_ratio": 14.73,
    "dr3_to_dr4_dpm_sigma_conservative": 8.34,
    "dr3_to_dr4_systematic_floor_mas_yr": 0.05,
    "dr3_to_dr4_caveat": "DR3 (34m) is a temporal subset of DR4 (66m).",
    "dr4_summary": {
        "gmag": 10.3705,
        "grvs_mag": "9.4404",
        "bp_rp": "1.1636",
        "parallax": "3.2210",
        "pmra": "-21.783",
        "pmra_error": "0.016",
        "pmdec": "-37.546",
        "pmdec_error": "0.013",
        "ruwe": "2.3686",
        "astrometric_excess_noise": "0.2728",
        "astrometric_gof_al": "38.6006",
        "astrometric_n_good_obs_al": "554",
        "astrometric_matched_transits": "63",
        "radial_velocity": "34.3599",
        "radial_velocity_error": "1.5909",
        "rv_renormalised_gof": "56.3945",
        "rv_nb_transits": "26",
    },
    "dr4_all_source_rvs": {
        "rv_time_duration": "1431.66",
        "rv_min_robust": "12.5778",
        "rv_max_robust": "39.0875",
        "rv_amplitude_robust": "26.5098",
        "rv_std_dev_robust": "6.4563",
        "rv_mean_of_errors_robust": "0.5927",
        "rv_uwe_robust": "14.5757",
        "rv_skewness": "-1.9430",
        "rv_abbe_value": "0.6316",
        "vbroad": "4.9183",
        "vbroad_error": "0.1786",
        "fraction_double_lined": "0.0",
    },
    "dr4_ap_rvs": {
        "teff_gspspec_calib": "4844.985",
        "logg_gspspec_calib": "3.3105",
        "mh_gspspec_calib": "-0.0936",
    },
    "dr4_ap_rvs_epoch_rows": 0,
    "dr4_ap_rvs_epoch_status": provenance.QUERY_STATUS_NO_DATA,
    "dr4_datalink_epoch_rv": {
        "status": provenance.QUERY_STATUS_FAILED,
        "attempts": 2,
        "error": "RemoteDisconnected",
    },
    "dr3_summary": {"ruwe": "1.744", "rv_amp_robust": "19.31"},
    "nss_matches": [],
    "nss_failed_tables": [],
    "discard_hit": False,
    "discard_reasons": [],
}

TYC1477_TYCHO2 = {"id": "TYC 1477-344-1", "pmRA": "-19.5", "pmDE": "-38.3", "e_pmRA": "1.4", "e_pmDE": "1.4"}

TYC1477_LAMOST_EPOCHS = [
    {"survey": "LAMOST_DR7_LRS", "obs_id": "303301238", "obs_date": "2015-01-23", "mjd": 57045.0, "rv": 38.22, "e_rv": 4.32, "snr": 606.45},
    {"survey": "LAMOST_DR7_LRS", "obs_id": "431312053", "obs_date": "2016-02-24", "mjd": 57442.0, "rv": 33.30, "e_rv": 3.50, "snr": 332.12},
    {"survey": "LAMOST_DR7_MRS", "obs_id": "665714114", "obs_date": "2018-05-27", "mjd": 58265.0, "rv": -19.62, "e_rv": 3.04, "snr": 2.25},
]


class TestPochoRegression(unittest.TestCase):
    # --- 1. NO_DATA vs QUERY_FAILED con backoff ---
    def test_retry_distinguishes_no_data_vs_query_failed(self) -> None:
        r_empty = provenance.retry_remote_query(lambda: [], max_attempts=2, delays=(0.0,), sleep_fn=lambda _: None)
        self.assertEqual(r_empty["status"], provenance.QUERY_STATUS_NO_DATA)
        self.assertEqual(r_empty["attempts"], 1)

        calls = {"n": 0}

        def _always_fail() -> list:
            calls["n"] += 1
            raise ConnectionError("Remote end closed connection without response")

        r_fail = provenance.retry_remote_query(_always_fail, max_attempts=3, delays=(0.0, 0.0, 0.0), sleep_fn=lambda _: None)
        self.assertEqual(r_fail["status"], provenance.QUERY_STATUS_FAILED)
        self.assertEqual(r_fail["attempts"], 3)
        self.assertEqual(calls["n"], 3)

    def test_network_failure_never_counts_as_no_prior_hit(self) -> None:
        """Si arXiv o SIMBAD devuelve QUERY_FAILED, el veredicto debe ser AUDIT_INCOMPLETE, nunca NO_PRIOR_HIT."""
        fake_gaia = dict(TYC1477_GAIA_DEEP)
        fake_lam = {
            "lamost_epochs": [],
            "multi_survey_rv_epochs": TYC1477_LAMOST_EPOCHS,
            "rv_variability_analysis": deep_vet.analyze_rv_epochs(TYC1477_LAMOST_EPOCHS),
            "tycho2": TYC1477_TYCHO2,
            "discard_hit": False,
            "discard_reasons": [],
        }
        fake_hgca = {"status": provenance.QUERY_STATUS_NO_DATA, "discard_hit": False, "discard_reasons": []}
        fake_blocking = {
            "discard_reasons": [],
            "simbad": {"status": provenance.QUERY_STATUS_NO_DATA, "by_coords": [], "error": None},
            "vizier": {"status": provenance.QUERY_STATUS_NO_DATA, "server_used": "vizier.cfa.harvard.edu", "failed_catalogs": []},
            "exofop": {"status": provenance.QUERY_STATUS_NO_DATA, "has_toi": False, "has_ctoi": False},
        }
        fake_arxiv_failed = {
            "status": provenance.QUERY_STATUS_FAILED,
            "entries": None,
            "error": "TimeoutError",
        }
        with patch.object(deep_vet, "query_gaia_deep_isolation_and_nss", return_value=fake_gaia), \
             patch.object(deep_vet, "query_lamost_and_aliases", return_value=fake_lam), \
             patch.object(deep_vet, "query_hgca_and_kervella_pma", return_value=fake_hgca), \
             patch.object(deep_vet, "run_full_blocking_audit", return_value=fake_blocking), \
             patch.object(deep_vet, "query_arxiv_mentions", return_value=fake_arxiv_failed):
            rep = deep_vet.run_standard_candidate_vetting(
                target_id="GAIA 1234430539252391168",
                source="GAIA",
                ra_deg=219.12307,
                dec_deg=15.95801,
                mag=10.37,
                tic_id="3993922",
                auto_create_hallazgo=False,
                run_tess_photometry=False,
            )
            self.assertEqual(rep["verdict"], "AUDIT_INCOMPLETE")

    # --- 2 & 6 & 7. Regresion TYC 1477-344-1 ---
    def test_tyc1477_regression_astrometry_and_rv_epochs(self) -> None:
        # 1) Comparacion astrometrica: DR4 interna + DR3->DR4 nominal y conservador (0.05) + Tycho-2->DR4
        ast = deep_vet.build_astrometric_comparison(TYC1477_GAIA_DEEP, TYC1477_TYCHO2)
        self.assertAlmostEqual(ast["dr4_internal"]["ruwe"], 2.3686, places=3)
        self.assertAlmostEqual(ast["dr3_to_dr4"]["systematic_floor_mas_yr"], 0.05, places=3)
        self.assertGreater(ast["dr3_to_dr4"]["nominal_ratio"], ast["dr3_to_dr4"]["conservative_sigma"])
        self.assertTrue(ast["tycho2_to_dr4"]["available"])
        self.assertGreater(ast["tycho2_to_dr4"]["dpm_mas_yr"], 2.0)

        # 2) analyze_rv_epochs sobre las 3 epocas reales de TYC 1477:
        #    - rechaza MRS S/N=2.25
        #    - deja 2 epocas LRS -> 0.88 sigma, reduced_chi2 DEBE ser None (< 3 epocas)
        rv_res = deep_vet.analyze_rv_epochs(TYC1477_LAMOST_EPOCHS, min_snr=10.0)
        self.assertEqual(rv_res["n_valid_epochs"], 2)
        self.assertEqual(rv_res["n_rejected_low_snr"], 1)
        self.assertAlmostEqual(rv_res["delta_rv_sigma"], 0.88, places=2)
        self.assertIsNone(rv_res["reduced_chi2"])
        self.assertFalse(rv_res["inter_survey_floor_applied"])

    def test_analyze_rv_epochs_inter_survey_floor_and_exploratory_ls(self) -> None:
        # Mezclar 2 surveys distintos aplica piso de 1.5 km/s y >=6 epocas marca Lomb-Scargle EXPLORATORY_ONLY
        epochs = [
            {"survey": "APOGEE_DR17" if i % 2 == 0 else "GALAH_DR3", "obs_id": f"e{i}", "mjd": 58000.0 + i * 9.5,
             "rv": 20.0 + 12.0 * math.sin(2 * math.pi * i * 9.5 / 30.0), "e_rv": 0.4, "snr": 90.0}
            for i in range(7)
        ]
        res = deep_vet.analyze_rv_epochs(epochs, min_snr=10.0)
        self.assertTrue(res["inter_survey_floor_applied"])
        self.assertAlmostEqual(res["inter_survey_floor_km_s"], 1.5, places=2)
        self.assertIsNotNone(res["reduced_chi2"])
        self.assertIsNotNone(res["lomb_scargle_rv"])
        self.assertEqual(res["lomb_scargle_rv"]["status"], "EXPLORATORY_ONLY")
        self.assertIn("aliasing", res["lomb_scargle_rv"]["warning"].lower())

    # --- Regresion CD-34 111 (pulsadora hibrida + co-movil 0.68" + 3D binary con candidata marcada) ---
    def test_cd34_111_regression_3d_binary_and_candidate_flag(self) -> None:
        cd34_md = ROOT / "findings" / "20261209_GAIA_2315305857256039296.md"
        self.assertTrue(cd34_md.exists(), "CD-34 111 finding dossier must exist")
        txt = cd34_md.read_text(encoding="utf-8")
        self.assertNotIn("CLEAN_CANDIDATE", txt)
        self.assertIn("NO_PRIOR_HIT", txt)

        cand = {
            "target_id": "GAIA 2315305857256039296",
            "signal_type": "astrometric_anomaly",
            "features": {"abs_mag_g": 2.1},
            "plot_data": {},
        }
        spec = sim3d.infer_system_spec(cand, hallazgo_text=txt)
        self.assertEqual(spec["model_type"], "binary")
        self.assertEqual(len(spec["bodies"]), 2)
        cands = [b for b in spec["bodies"] if b.get("is_candidate")]
        self.assertEqual(len(cands), 1)
        self.assertIn("CD-34 111", cands[0]["label"])

    # --- 3. Trials / FP esperados por azar + scan_runs en DB ---
    def test_expected_random_fp_and_scan_runs_table(self) -> None:
        fp = provenance.compute_expected_random_fp(
            2500, "deep-gaia", {"min_gof_al": 25.0, "min_rv_gof": 8.0}
        )
        self.assertEqual(fp["n_stars_examined"], 2500)
        self.assertLess(fp["expected_fp_gaussian"], 1e-10)
        self.assertGreater(fp["expected_fp_heavy_tail_upper_bound"], 0.0)

        with tempfile.TemporaryDirectory() as td:
            tmp_db = pathlib.Path(td) / "test.db"
            db.init_db(tmp_db)
            rid = db.insert_scan_run(
                {
                    "source": "GAIA",
                    "mode": "deep-gaia",
                    "region": "Test",
                    "n_stars_examined": 2500,
                    "n_candidates": 2,
                    "thresholds_used": {"min_gof_al": 25.0},
                    "expected_random_fp": fp,
                    "adql_query": "SELECT TOP 10 source_id FROM gaiadr4.gaia_source",
                    "random_seed": 42,
                    "provenance": provenance.collect_environment_provenance(),
                },
                db_path=tmp_db,
            )
            self.assertGreater(rid, 0)
            runs = db.get_recent_scan_runs(limit=5, db_path=tmp_db)
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["n_stars_examined"], 2500)

    # --- 4. Modo de validacion (binarias NSS/SB9 vs estrellas simples) ---
    def test_validation_mode_offline_metrics(self) -> None:
        rep = validation.run_validation(mode="offline")
        self.assertGreaterEqual(rep["metrics"]["recovery_rate_recall"], 0.70)
        self.assertEqual(rep["metrics"]["false_positive_rate"], 0.0)
        self.assertIn("BLEND_SINGLE_09", [x["id"] for x in validation.OFFLINE_VALIDATION_FIXTURES["single_stars"]])
        self.assertNotIn("BLEND_SINGLE_09", rep["false_positives"])

    # --- 5. ML Nested CV + Bootstrap 95% CI + Auditoria de circularidad ---
    def test_ml_circularity_nested_cv_and_bootstrap_ci(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_db = pathlib.Path(td) / "ml_test.db"
            tmp_models = pathlib.Path(td) / "models"
            db.init_db(tmp_db)
            # Insertar 24 candidatos sinteticos balanceados (12 INTERESTING, 12 FP_OTHER)
            for i in range(24):
                is_pos = i < 12
                feats = {
                    "ruwe": 3.5 + (i % 3) * 0.4 if is_pos else 1.2 + (i % 3) * 0.1,
                    "astrometric_excess_noise": 0.35 if is_pos else 0.04,
                    "astrometric_excess_noise_sig": 45.0 if is_pos else 4.0,
                    "bp_rp": 1.1,
                    "abs_mag_g": 2.9,
                    "flux_scatter_proxy": 0.001,
                    "rv_error": 2.2 if is_pos else 0.4,
                    "ipd_frac_high_gof": 0.0 if is_pos else 30.0,
                    "ipd_gof_harmonic_amplitude": 0.10 if is_pos else 0.65,
                    "rv_renormalised_gof": 35.0 if is_pos else 1.5,
                }
                cid = db.insert_candidate(
                    {
                        "target_id": f"GAIA {900000000000000000 + i}",
                        "source": "GAIA",
                        "ra": 200.0 + i * 0.1,
                        "dec": 15.0,
                        "mag": 10.5,
                        "signal_type": "astrometric_anomaly",
                        "heuristic_score": 0.8 if is_pos else 0.3,
                        "final_score": 0.8 if is_pos else 0.3,
                        "features_json": feats,
                        "plot_data_json": {},
                        "crossmatch_json": {},
                    },
                    db_path=tmp_db,
                )
                db.update_candidate_review(cid, "CONFIRMED_ANOMALY" if is_pos else "FP_OTHER", "NO_PRIOR_HIT", db_path=tmp_db)

            res = learner.train_model("GAIA", db_path=tmp_db, models_dir=tmp_models)
            self.assertTrue(res["trained"])
            self.assertIn("bootstrap_ci95", res)
            self.assertEqual(len(res["bootstrap_ci95"]["cv_roc_auc_ci95"]), 2)
            self.assertIn("circularity_audit", res)
            self.assertFalse(res["circularity_audit"]["direct_feature_leakage"])
            self.assertTrue(res["circularity_audit"]["selection_circularity_warning"])

    # --- 8 & 9. NO_PRIOR_HIT y generacion de macros LaTeX ---
    def test_latex_macros_generation_from_audit_json(self) -> None:
        sample_report = {
            "target_id": "GAIA 1234430539252391168",
            "alias": "TYC 1477-344-1",
            "tic_id": "3993922",
            "ra_deg": 219.12307,
            "dec_deg": 15.95801,
            "mag": 10.3705,
            "verdict": "NO_PRIOR_HIT",
            "gaia_deep": dict(
                TYC1477_GAIA_DEEP,
                astrometric_comparison=deep_vet.build_astrometric_comparison(TYC1477_GAIA_DEEP, TYC1477_TYCHO2),
            ),
            "field_control_percentiles": {
                "status": "OK",
                "n_control": 120,
                "percentiles": {
                    "ruwe": {"percentile": 98.33},
                    "rv_renormalised_gof": {"percentile": 99.17},
                    "rv_uwe": {"percentile": 99.17},
                },
            },
            "lamost_and_tycho": {"rv_variability_analysis": deep_vet.analyze_rv_epochs(TYC1477_LAMOST_EPOCHS)},
            "tess_photometry": {"classification": "QUIET_OR_LOW_AMP"},
            "provenance": provenance.collect_environment_provenance(),
        }
        with tempfile.TemporaryDirectory() as td:
            jpath = pathlib.Path(td) / "deep_vet_audit.json"
            jpath.write_text(json.dumps(sample_report), encoding="utf-8")
            tex_path = latex_macros.generate_latex_macros(jpath)
            self.assertTrue(tex_path.exists())
            tex = tex_path.read_text(encoding="utf-8")
            self.assertIn(r"\newcommand{\PochoDRFourRUWE}{2.369}", tex)
            self.assertIn(r"\newcommand{\PochoDRFourRVAmpRobust}{26.51}", tex)
            self.assertIn(r"\newcommand{\PochoVerdict}{NO\_PRIOR\_HIT}", tex)
            self.assertIn(r"\newcommand{\PochoPctRVGof}{99.17}", tex)

    # --- 11. Plan A+ Taxonomia unificada de cuerpos celestes ---
    def test_celestial_taxonomy_classification(self) -> None:
        from utils.taxonomy import classify_celestial_taxonomy

        t_exo = classify_celestial_taxonomy(
            audit_report={
                "source": "EXOPLANET",
                "signal_type": "exoplanet_candidate",
                "exoplanet_vet": {
                    "rp_rearth": 2.4,
                    "period_days": 8.5,
                    "teq_k": 310.0,
                    "n_transits": 5,
                    "n_sectors": 2,
                    "in_habitable_zone": True,
                    "shape_class": "U_SHAPE",
                    "beb_clear": True,
                },
            }
        )
        self.assertEqual(t_exo["category"], "EXOPLANETA_CANDIDATO")
        self.assertEqual(t_exo["subcategory"], "Sub-Neptuno")
        self.assertIn("Zona_Habitable", t_exo["traits"])

        t_cd34 = classify_celestial_taxonomy(
            hallazgo_text="Pulsadora hibrida DSCT+GDOR con companera co-movil a 0.678\"",
            spec_3d={"profile": "wide_comoving_pair", "comov_sep_arcsec": 0.678, "teff_k": 7363.0, "r_primary_rsun": 1.62},
        )
        self.assertEqual(t_cd34["category"], "ESTRELLA_VARIABLE")
        self.assertIn("DSCT+GDOR", t_cd34["subcategory"])

        t_tyc = classify_celestial_taxonomy(
            audit_report={"gaia_deep": TYC1477_GAIA_DEEP},
            hallazgo_text="Candidato a sistema triple jerarquico",
            spec_3d={"profile": "hierarchical_triple", "ruwe": 2.37, "rv_amp": 26.5, "teff_k": 4845.0, "r_primary_rsun": 3.62},
        )
        self.assertEqual(t_tyc["category"], "SISTEMA_ESTELAR")
        self.assertIn("Triple", t_tyc["subcategory"])

    # --- 12. Plan A+ Fisica de transito y morfologia U vs EB ---
    def test_exoplanet_transit_morphology_and_physics(self) -> None:
        import numpy as np
        from pipelines.exoplanet_scanner import analyze_transit_morphology, compute_planet_physical_params

        rng = np.random.default_rng(42)
        t = np.linspace(0.0, 27.0, 2700)
        period, t0, dur, depth = 3.2, 0.8, 0.14, 0.008  # 8000 ppm box transit
        phase = ((t - t0 + 0.5 * period) % period) / period - 0.5
        f = np.ones_like(t) + rng.normal(0.0, 0.0004, size=len(t))
        f[np.abs(phase) <= (0.5 * dur / period)] -= depth

        morph = analyze_transit_morphology(t, f, period, t0, dur, depth)
        self.assertGreaterEqual(morph["n_transits"], 7)
        self.assertEqual(morph["shape_class"], "U_SHAPE")
        self.assertLess(morph["odd_even_sigma"], 2.0)
        self.assertLess(morph["secondary_snr"], 2.5)
        self.assertGreater(morph["transit_snr"], 15.0)

        phys = compute_planet_physical_params(depth_frac=depth, period_days=period, r_star_rsun=1.0, teff_k=5778.0)
        self.assertAlmostEqual(phys["rp_rearth"], 9.76, delta=0.3)
        self.assertFalse(phys["in_habitable_zone"])

    # --- 13. Validacion Plan A+ (Exoplanetas vs Binarias Eclipsantes / BEB) ---
    def test_exoplanet_validation_mode(self) -> None:
        rep = validation.run_exoplanet_validation()
        self.assertGreaterEqual(rep["metrics"]["recovery_rate_recall"], 0.85)
        self.assertEqual(rep["metrics"]["false_positive_rate"], 0.0)
        self.assertNotIn("BEB_BLEND_06", rep["false_positives"])
        self.assertNotIn("EB_ODD_EVEN_01", rep["false_positives"])
        self.assertNotIn("GAIA_BIN_07", rep["false_positives"])

    # --- 14. Grafico 4-paneles de transito + HTML5 3D exoplaneta ---
    def test_exoplanet_figure_and_html3d(self) -> None:
        import numpy as np
        from utils.exoplanet_vet import render_exoplanet_transit_figure
        from utils.sim3d_html import generate_stellar_lab_html
        from utils.sim3d_renderer import classify_system_profile

        t = np.linspace(0.0, 20.0, 1200)
        f = np.ones_like(t)
        phase = ((t - 1.0 + 2.0) % 4.0) / 4.0 - 0.5
        f[np.abs(phase) <= 0.02] -= 0.005
        morph = {
            "odd_depth_ppm": 5000.0, "even_depth_ppm": 4950.0, "odd_even_sigma": 0.4,
            "shape_class": "U_SHAPE", "secondary_snr": 0.3, "secondary_depth_ppm": 80.0,
        }
        phys = {"rp_rearth": 7.7, "rp_rjup": 0.69, "teq_k": 820.0, "in_habitable_zone": False}
        beb = {"n_high_risk_21arcsec": 0, "neighbors": [{"dra_arcsec": 28.0, "ddec_arcsec": -15.0, "can_cause_dip": False}]}

        with tempfile.TemporaryDirectory() as td:
            png_p = pathlib.Path(td) / "exoplanet_transit_audit.png"
            render_exoplanet_transit_figure(
                target_label="TIC 999999", time_arr=t, flux_arr=f, period_days=4.0, t0_btjd=1.0,
                duration_days=0.16, morph=morph, phys=phys, beb_report=beb, out_png=png_p, dpi=120,
            )
            self.assertTrue(png_p.exists() and png_p.stat().st_size > 10000)

            spec = classify_system_profile(
                candidate={"target_id": "TIC 999999", "signal_type": "exoplanet_candidate", "ra": 45.0, "dec": -20.0, "mag": 11.2},
                profile_override="exoplanet_transit",
            )
            html_p = pathlib.Path(td) / "sim3d_interactive.html"
            generate_stellar_lab_html(spec, html_p, audit_report={"exoplanet_vet": {**phys, "period_days": 4.0, "depth_ppm": 5000.0, "transit_snr": 18.0, "shape_class": "U_SHAPE", "odd_even_sigma": 0.4, "beb_clear": True}})
            htxt = html_p.read_text(encoding="utf-8")
            self.assertIn('"scene": "exoplanet_transit"', htxt)
            self.assertIn("Transito TESS", htxt)

    def test_exoplanet_tess_centroid_shift_vetting(self) -> None:
        import numpy as np
        from pipelines.exoplanet_scanner import compute_tess_centroid_shift

        rng = np.random.default_rng(7)
        t = np.linspace(0.0, 27.0, 3800)
        period, t0, dur, depth = 4.5, 2.0, 0.14, 0.01
        ph = ((t - t0 + 0.5 * period) % period) - 0.5 * period
        in_tr = np.abs(ph) <= 0.5 * dur

        # Caso 1: transito ON-TARGET -> sin corrimiento de centroide
        c1_on = 500.0 + rng.normal(0.0, 0.001, len(t))
        c2_on = 600.0 + rng.normal(0.0, 0.001, len(t))
        r_on = compute_tess_centroid_shift(t, c1_on, c2_on, period, t0, dur, depth)
        self.assertEqual(r_on["status"], "OK")
        self.assertFalse(r_on["off_target"])

        # Caso 2: BEB a ~15" -> shift = depth * 15" / 21" = 0.0071 px
        c1_off = c1_on.copy()
        c2_off = c2_on.copy()
        c1_off[in_tr] += 0.0075
        r_off = compute_tess_centroid_shift(t, c1_off, c2_off, period, t0, dur, depth)
        self.assertEqual(r_off["status"], "OK")
        self.assertTrue(r_off["off_target"])
        self.assertGreater(r_off["shift_sigma"], 4.0)
        self.assertGreater(r_off["implied_offset_arcsec"], 10.0)

    def test_dataset_provenance_mast_ipac_dois(self) -> None:
        from utils.dataset_provenance import (
            build_dataset_provenance,
            format_provenance_markdown_section,
            save_dataset_provenance,
            upsert_provenance_in_markdown,
        )

        rep = {
            "target_id": "GAIA 1234430539252391168",
            "alias": "TYC 1477-344-1",
            "tic_id": "3993922",
            "dec_deg": 15.958,
            "gaia_deep": {"gaia_source_id": "1234430539252391168", "dr3_source_id": "1234430539252391168"},
            "tess_photometry": {"sector_used": "TESS Sector 50 (QLP)"},
            "cutout": {"survey": "PanSTARRS-1"},
            "blocking_catalogs": {"simbad": {"status": "OK"}, "vizier": {"status": "OK"}, "exofop": {"status": "NO_DATA"}},
            "nasa_exoplanet_archive": {"status": "NO_DATA"},
        }
        txt = "GALEX NUV=18.71, 2MASS J=8.86, AllWISE W1=8.21, LAMOST DR7 LRS, Tycho-2."
        with tempfile.TemporaryDirectory() as td:
            out_d = pathlib.Path(td)
            prov = save_dataset_provenance(rep, out_dir=out_d, hallazgo_text=txt)
            self.assertTrue((out_d / "dataset_provenance.json").exists())
            self.assertIn("10.17909/t9-r086-e880", prov["mast_dois"])
            self.assertIn("10.17909/55e7-5x63", prov["mast_dois"])
            self.assertIn("10.17909/T9H59D", prov["mast_dois"])
            self.assertIn("10.26134/ExoFOP5", prov["ipac_dois"])
            self.assertIn("10.26133/NEA13", prov["ipac_dois"])
            self.assertIn("10.26131/IRSA2", prov["ipac_dois"])
            self.assertIn("10.26131/IRSA1", prov["ipac_dois"])
            md = out_d / "test.md"
            md.write_text("# Test\n", encoding="utf-8")
            upsert_provenance_in_markdown(md, prov)
            upsert_provenance_in_markdown(md, prov)  # idempotente
            body = md.read_text(encoding="utf-8")
            self.assertEqual(body.count("## Datasets & DOIs"), 1)
            self.assertIn(r"\dataset[10.17909/t9-r086-e880]{https://doi.org/10.17909/t9-r086-e880}", body)

    def test_v26_exoplanet_biweight_tls_bayes_multiplanet_and_shap(self) -> None:
        import numpy as np
        from pipelines.exoplanet_scanner import (
            analyze_transit_morphology,
            compute_planet_physical_params,
            detrend_multi_window_biweight,
            search_iterative_multiplanet,
        )
        from utils.exoplanet_advanced_vet import (
            check_sector_depth_consistency,
            compute_bayesian_fpp_nfpp,
            run_tls_refinement,
        )

        # 1. Biweight multi-ventana sobre curva con modulacion estelar + 2 planetas
        rng = np.random.default_rng(123)
        t = np.linspace(0.0, 27.0, 3200)
        wave = 1.0 + 0.004 * np.sin(2.0 * np.pi * t / 4.2) + rng.normal(0.0, 0.0004, len(t))
        # Planeta 1: P=3.5d, depth=0.008 (U-shape); Planeta 2: P=5.8d, depth=0.003
        p1, t01, d1 = 3.5, 1.2, 0.14
        p2, t02, d2 = 5.8, 2.5, 0.12
        ph1 = np.abs(((t - t01 + 0.5 * p1) % p1) - 0.5 * p1)
        ph2 = np.abs(((t - t02 + 0.5 * p2) % p2) - 0.5 * p2)
        flux = wave.copy()
        flux[ph1 <= 0.5 * d1] -= 0.008
        flux[ph2 <= 0.5 * d2] -= 0.003

        flat, best_w = detrend_multi_window_biweight(t, flux, windows_days=(0.5, 1.0, 2.0))
        self.assertIn(best_w, (0.5, 1.0, 2.0))
        m1 = analyze_transit_morphology(t, flat, p1, t01, d1, 0.008)
        self.assertEqual(m1["shape_class"], "U_SHAPE")
        self.assertGreater(m1["t23_t14_ratio"], 0.4)
        self.assertLess(m1["eccentric_secondary_snr"], 3.5)

        # 2. Radio corregido por dilucion
        phys_clean = compute_planet_physical_params(depth_frac=0.008, period_days=p1, r_star_rsun=1.0, teff_k=5778.0, dilution_factor=1.0)
        phys_dil = compute_planet_physical_params(depth_frac=0.008, period_days=p1, r_star_rsun=1.0, teff_k=5778.0, dilution_factor=1.25)
        self.assertGreater(phys_dil["rp_rearth"], phys_clean["rp_rearth"])

        # 3. Busqueda iterativa multi-planeta recupera planeta 2
        extras = search_iterative_multiplanet(t, flat, p1, t01, d1, max_extra_planets=1)
        self.assertGreaterEqual(len(extras), 1)
        self.assertAlmostEqual(extras[0]["period_days"], p2, delta=0.15)

        # 4. TLS real con limb darkening
        tls_r = run_tls_refinement(t, flat, period_hint=p1, r_star_rsun=1.0, teff_k=5778.0)
        self.assertEqual(tls_r["status"], "OK")
        self.assertGreater(tls_r["tls_sde"], 5.0)

        # 5. Consistencia entre sectores
        sc = check_sector_depth_consistency([("S1", t[:1600], flat[:1600]), ("S2", t[1600:], flat[1600:])], p1, t01, d1)
        self.assertEqual(sc["n_sectors_with_transit"], 2)
        self.assertTrue(sc["consistent"])

        # 6. Validacion Bayesiana FPP / NFPP: TP limpio vs EB rasante off-target
        beb_ok = {"neighbors": [], "n_high_risk_21arcsec": 0, "beb_clear": True}
        fpp_tp = compute_bayesian_fpp_nfpp(
            morph=m1,
            phys=phys_clean,
            beb_report=beb_ok,
            centroid_shift={"status": "OK", "shift_sigma": 0.6, "shift_arcsec": 0.005, "off_target": False},
            tpf_vet={"status": "OK", "diff_off_target": False, "aperture_neb_flag": False, "aperture_depth_ratio": 1.02},
            gaia_ruwe=1.01,
            gaia_rv_uwe=0.9,
        )
        self.assertLess(fpp_tp["fpp"], 0.25)
        self.assertLess(fpp_tp["nfpp"], 0.01)

        fpp_fp = compute_bayesian_fpp_nfpp(
            morph={**m1, "odd_even_sigma": 5.2, "secondary_snr": 6.5, "t23_t14_ratio": 0.15, "impact_param_b": 0.96},
            phys={**phys_clean, "rp_rearth": 19.5},
            beb_report={"neighbors": [{"sep_arcsec": 12.0, "flux_ratio": 0.25}]},
            centroid_shift={"status": "OK", "shift_sigma": 8.0, "shift_arcsec": 0.15, "off_target": True},
            tpf_vet={"status": "OK", "diff_off_target": True, "aperture_neb_flag": True, "aperture_depth_ratio": 1.85},
            gaia_ruwe=2.6,
            gaia_rv_uwe=5.0,
        )
        self.assertGreater(fpp_fp["fpp"], 0.90)

        # 7. ML EXOPLANET: LightGBM + StratifiedGroupKFold + PR-AUC + Platt + TreeSHAP
        with tempfile.TemporaryDirectory() as td:
            tmp_db = pathlib.Path(td) / "exo_ml.db"
            tmp_mod = pathlib.Path(td) / "models"
            db.init_db(tmp_db)
            for i in range(12):
                db.insert_candidate(
                    {
                        "target_id": f"TIC {1000 + i}",
                        "source": "EXOPLANET",
                        "ra": 40.0 + i * 0.1,
                        "dec": -20.0,
                        "mag": 10.5,
                        "signal_type": "exoplanet_candidate",
                        "period_days": 4.0 + i * 0.2,
                        "t0_bjd": 2460000.0,
                        "depth_or_amp": 0.004,
                        "heuristic_score": 0.85,
                        "final_score": 0.85,
                        "features": {
                            "bls_sde": 12.0 + i * 0.3, "transit_snr": 18.0 + i, "depth_ppm": 4000.0,
                            "duration_days": 0.12, "period_days": 4.0 + i * 0.2, "n_transits": 5,
                            "odd_even_sigma": 0.5, "odd_even_diff": 0.05, "secondary_snr": 0.4,
                            "eccentric_secondary_snr": 0.8, "u_vs_v_ratio": 0.85, "t23_t14_ratio": 0.78,
                            "impact_param_b": 0.3, "ellipsoidal_ratio": 0.02, "oot_deep_dips": 0,
                            "centroid_shift_sigma": 0.7, "implied_offset_arcsec": 0.8, "dilution_factor": 1.01,
                            "rp_rearth": 6.5, "rp_rstar": 0.06, "r_star_rsun": 1.0, "teff_k": 5700.0,
                            "teq_k": 900.0, "tmag": 10.5, "contratio": 0.01, "gaia_ruwe": 1.02,
                            "gaia_ipd_hi": 0.0, "n_sectors": 2, "n_extra_planets": 0,
                        },
                        "user_status": "CONFIRMED_PLANET",
                    },
                    db_path=tmp_db,
                )
            for i in range(12):
                db.insert_candidate(
                    {
                        "target_id": f"TIC {2000 + i}",
                        "source": "EXOPLANET",
                        "ra": 50.0 + i * 0.1,
                        "dec": -20.0,
                        "mag": 11.5,
                        "signal_type": "exoplanet_candidate",
                        "period_days": 2.0 + i * 0.1,
                        "t0_bjd": 2460000.0,
                        "depth_or_amp": 0.02,
                        "heuristic_score": 0.35,
                        "final_score": 0.35,
                        "features": {
                            "bls_sde": 8.0, "transit_snr": 10.0, "depth_ppm": 20000.0,
                            "duration_days": 0.18, "period_days": 2.0 + i * 0.1, "n_transits": 8,
                            "odd_even_sigma": 4.2 + i * 0.1, "odd_even_diff": 0.35, "secondary_snr": 5.5,
                            "eccentric_secondary_snr": 5.8, "u_vs_v_ratio": 0.25, "t23_t14_ratio": 0.18,
                            "impact_param_b": 0.94, "ellipsoidal_ratio": 0.45, "oot_deep_dips": 2,
                            "centroid_shift_sigma": 6.0, "implied_offset_arcsec": 14.0, "dilution_factor": 1.35,
                            "rp_rearth": 19.0, "rp_rstar": 0.16, "r_star_rsun": 1.1, "teff_k": 5900.0,
                            "teq_k": 1400.0, "tmag": 11.5, "contratio": 0.2, "gaia_ruwe": 2.1,
                            "gaia_ipd_hi": 12.0, "n_sectors": 1, "n_extra_planets": 0,
                        },
                        "user_status": "FP_BINARY",
                    },
                    db_path=tmp_db,
                )
            tr = learner.train_model("EXOPLANET", db_path=tmp_db, models_dir=tmp_mod)
            self.assertTrue(tr["trained"])
            self.assertIn("cv_pr_auc", tr)
            self.assertIn("cv_pr_auc_ci95", tr["bootstrap_ci95"])
            self.assertEqual(tr["cv_strategy"], "nested_stratified_group_cv_by_star")
            self.assertIn(tr["calibration_method"], ("sigmoid", "isotonic"))
            sh = learner.explain_candidate_shap("EXOPLANET", {"u_vs_v_ratio": 0.88, "odd_even_sigma": 0.4, "gaia_ruwe": 1.01}, models_dir=tmp_mod)
            self.assertTrue(sh["available"])
            self.assertGreaterEqual(len(sh["top_drivers"]), 3)


if __name__ == "__main__":
    unittest.main()
