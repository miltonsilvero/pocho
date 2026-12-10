#!/usr/bin/env python3
"""Punto de entrada CLI para Pocho (Plan A TESS, Plan B Gaia, Plan C Multi-Vista, PU Bootstrap y ML)."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.table import Table

import config
import db
from utils.net import get_logger

logger = get_logger("pocho.cli")
console = Console(emoji=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_scan.py",
        description=f"{config.APP_NAME} -- {config.APP_SUBTITLE}",
    )
    parser.add_argument(
        "--mode",
        choices=("tess", "exoplanet-deep", "gaia", "deep-gaia", "multiview", "validate", "validate-exoplanets"),
        help="Pipeline: 'exoplanet-deep' (Plan A+), 'tess' (Plan A), 'gaia' (Plan B), 'deep-gaia' (Plan B+), 'multiview' (Plan C), 'validate' o 'validate-exoplanets'.",
    )
    parser.add_argument(
        "--validate-live",
        action="store_true",
        help="En --mode validate, consulta Gaia DR4 TAP en vivo en lugar de usar fixtures offline.",
    )
    parser.add_argument(
        "--bootstrap-pu",
        action="store_true",
        help="Descarga semillas positivas iniciales (TOI + VSX) en pu_seeds para PU Learning.",
    )
    # Opciones Plan A / Plan C (TESS)
    parser.add_argument("--ra", type=float, default=None, help="Ascension Recta central en grados (TESS / Multi-Vista).")
    parser.add_argument("--dec", type=float, default=None, help="Declinacion central en grados (TESS / Multi-Vista).")
    parser.add_argument(
        "--radius",
        type=float,
        default=config.TESS_DEFAULT_RADIUS_DEG,
        help=f"Radio de busqueda en grados (default: {config.TESS_DEFAULT_RADIUS_DEG}).",
    )
    # Opciones Plan B (Gaia)
    parser.add_argument(
        "--ra-min",
        type=float,
        default=config.GAIA_DEFAULT_RA_MIN,
        help=f"RA minima en grados para Gaia (default: {config.GAIA_DEFAULT_RA_MIN}).",
    )
    parser.add_argument(
        "--ra-max",
        type=float,
        default=config.GAIA_DEFAULT_RA_MAX,
        help=f"RA maxima en grados para Gaia (default: {config.GAIA_DEFAULT_RA_MAX}).",
    )
    # Comun
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cantidad maxima de objetivos (default: 30 TESS / 1000 Gaia / 40 Multi-Vista / 30 Bootstrap PU).",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Reentrena los modelos de ML (TESS, GAIA y/o TESS_MULTIVIEW PU) y recalcula PENDING.",
    )
    parser.add_argument(
        "--source",
        choices=("TESS", "EXOPLANET", "GAIA", "TESS_MULTIVIEW", "ALL"),
        default="ALL",
        help="Fuente a reentrenar con --retrain (default: ALL).",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=config.DB_PATH,
        help=f"Ruta a la base SQLite (default: {config.DB_PATH}).",
    )
    return parser


def _print_summary_table(title: str, data: dict) -> None:
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="white")
    table.add_column("Value", style="green")
    for k, v in data.items():
        table.add_row(str(k), str(v))
    console.print(table)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.mode and not args.retrain and not args.bootstrap_pu:
        parser.print_help()
        return 1

    db.init_db(args.db)

    if args.bootstrap_pu:
        from ml.pu_learner import bootstrap_pu_seeds, train_pu_model

        lim = args.limit if args.limit is not None else 30
        console.print(f"[INFO] Iniciando bootstrap PU Learning (limit={lim} por clase)...")
        bs_res = bootstrap_pu_seeds(limit=lim, db_path=args.db)
        _print_summary_table("POCHO -- PU SEEDS BOOTSTRAP", bs_res)
        # Intentar entrenar inmediatamente si ya hay conjunto U disponible
        pu_res = train_pu_model(db_path=args.db)
        _print_summary_table("POCHO -- PU MODEL STATUS", pu_res)

    if args.mode == "tess":
        from pipelines.tess_scanner import scan_tess_region

        limit = args.limit if args.limit is not None else 30
        summary = scan_tess_region(
            ra=args.ra,
            dec=args.dec,
            radius_deg=args.radius,
            limit=limit,
            db_path=args.db,
        )
        _print_summary_table("POCHO -- PLAN A (TESS)", summary)

    elif args.mode == "gaia":
        from pipelines.gaia_scanner import scan_gaia_strip

        limit = args.limit if args.limit is not None else 1000
        summary = scan_gaia_strip(
            ra_min=args.ra_min,
            ra_max=args.ra_max,
            limit=limit,
            db_path=args.db,
        )
        _print_summary_table("POCHO -- PLAN B (GAIA DR4)", summary)

    elif args.mode == "deep-gaia":
        from pipelines.gaia_scanner import scan_gaia_deep_cone

        limit = args.limit if args.limit is not None else 2500
        ra_c = args.ra if args.ra is not None else 15.0
        dec_c = args.dec if args.dec is not None else -30.0
        rad = args.radius if args.radius != config.TESS_DEFAULT_RADIUS_DEG else 10.0
        summary = scan_gaia_deep_cone(
            ra=ra_c,
            dec=dec_c,
            radius_deg=rad,
            limit=limit,
            db_path=args.db,
        )
        _print_summary_table("POCHO -- DEEP GAIA DR4 + STANDARD VETTING", summary)

    elif args.mode == "validate":
        from utils.validation import run_validation

        v_mode = "live" if args.validate_live else "offline"
        lim = args.limit if args.limit is not None else 50
        v_report = run_validation(
            mode=v_mode,
            n_per_class=lim,
            save_path=config.OUTPUT_DIR / "validation_report.json",
        )
        _print_summary_table(
            f"POCHO -- PIPELINE VALIDATION ({v_mode.upper()})",
            {
                "mode": v_report["mode"],
                "n_known_binaries": v_report["n_known_binaries"],
                "n_single_stars": v_report["n_single_stars"],
                "confusion_matrix": v_report["confusion_matrix"],
                "recovery_rate_recall": v_report["metrics"]["recovery_rate_recall"],
                "false_positive_rate": v_report["metrics"]["false_positive_rate"],
                "precision": v_report["metrics"]["precision"],
                "f1_score": v_report["metrics"]["f1_score"],
                "saved_to": v_report.get("saved_to"),
            },
        )

    elif args.mode == "exoplanet-deep":
        from pipelines.exoplanet_scanner import run_exoplanet_deep_scan

        limit = args.limit if args.limit is not None else config.EXO_MAX_TARGETS_PER_SCAN
        ra_c = args.ra if args.ra is not None else 45.0
        dec_c = args.dec if args.dec is not None else -35.0
        rad = args.radius if args.radius != config.TESS_DEFAULT_RADIUS_DEG else config.EXO_DEFAULT_RADIUS_DEG
        summary = run_exoplanet_deep_scan(
            ra=ra_c,
            dec=dec_c,
            radius_deg=rad,
            limit=limit,
            db_path=args.db,
        )
        _print_summary_table("POCHO -- PLAN A+ (EXOPLANET HUNTER)", summary)

    elif args.mode == "validate-exoplanets":
        from utils.validation import run_exoplanet_validation

        v_report = run_exoplanet_validation(save_path=config.OUTPUT_DIR / "validation_exoplanets_report.json")
        _print_summary_table(
            "POCHO -- PLAN A+ EXOPLANET VALIDATION",
            {
                "mode": v_report["mode"],
                "n_known_planets": v_report["n_known_planets"],
                "n_eclipsing_binaries": v_report["n_eclipsing_binaries"],
                "confusion_matrix": v_report["confusion_matrix"],
                "recovery_rate_recall": v_report["metrics"]["recovery_rate_recall"],
                "false_positive_rate": v_report["metrics"]["false_positive_rate"],
                "precision": v_report["metrics"]["precision"],
                "f1_score": v_report["metrics"]["f1_score"],
                "saved_to": v_report.get("saved_to"),
            },
        )

    elif args.mode == "multiview":
        from pipelines.multiview_scanner import scan_multiview_region

        limit = args.limit if args.limit is not None else 40
        summary = scan_multiview_region(
            ra=args.ra,
            dec=args.dec,
            radius_deg=args.radius,
            limit=limit,
            db_path=args.db,
        )
        _print_summary_table("POCHO -- PLAN C (TESS MULTIVIEW + RRF)", summary)

    if args.retrain:
        from ml.learner import retrain_all_or_source
        from ml.pu_learner import train_pu_model

        if args.source in ("TESS", "EXOPLANET", "GAIA", "ALL"):
            sup_sources = ("TESS", "EXOPLANET", "GAIA") if args.source == "ALL" else (args.source,)
            results = retrain_all_or_source(sources=sup_sources, db_path=args.db)
            for src, res in results.items():
                _print_summary_table(f"POCHO -- ML {src}", res)

        if args.source in ("TESS_MULTIVIEW", "ALL"):
            pu_res = train_pu_model(db_path=args.db)
            _print_summary_table("POCHO -- ML TESS_MULTIVIEW (PU)", pu_res)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
