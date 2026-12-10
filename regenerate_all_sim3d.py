#!/usr/bin/env python3
"""
Regenerador en lote (batch) de simulaciones 3D adaptativas (300 DPI) para TODOS los findings de Pocho.

Recorre:
  - findings/*.md (y hallasgos/*.md si existiera)
  - output/*/
  - candidatos vinculados en SQLite (data/pocho.db)

Para cada finding detecta su arquitectura fisica real (1, 2 o 3 cuerpos),
sobrescribe su `sim3d_preview.png` a 300 DPI, verifica/genera `optical_cutout.png`
si faltara (con --ensure-cutouts) e imprime un resumen en tabla Rich.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

from rich.console import Console
from rich.table import Table

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import db
from utils.sim3d_html import generate_stellar_lab_html
from utils.sim3d_renderer import classify_system_profile, render_adaptive_3d_preview

console = Console(emoji=False)


def _find_candidate_in_db(stem: str, text: str, db_path: Path) -> Optional[dict[str, Any]]:
    haystack = stem + "\n" + text[:1500]
    m_gaia = re.search(r"GAIA[_\s]+(?:DR[34][_\s]+)?(\d{10,})", haystack, flags=re.IGNORECASE)
    if m_gaia:
        cand = db.get_candidate_by_target_id(f"GAIA {m_gaia.group(1)}", db_path=db_path)
        if cand:
            return cand
    m_tic = re.search(r"TIC[_\s]+(\d{5,})", haystack, flags=re.IGNORECASE)
    if m_tic:
        cand = db.get_candidate_by_target_id(f"TIC {m_tic.group(1)}", db_path=db_path)
        if cand:
            return cand
    return None


def _load_audit(out_dir: Path) -> dict[str, Any]:
    for fname in ("deep_vet_audit.json", "tyc1477_audit.json"):
        p = out_dir / fname
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    return {}


def _has_optical_cutout(out_dir: Path) -> bool:
    for fname in ("optical_cutout.png", "tyc1477_cutout.png"):
        if (out_dir / fname).exists():
            return True
    return False


def regenerate_all_findings_3d(
    db_path: Path | str = config.DB_PATH,
    dpi: int = 300,
    ensure_cutouts: bool = False,
    html_only: bool = False,
) -> list[dict[str, Any]]:
    """Regenera `sim3d_preview.png` para todos los findings existentes y retorna la lista resumen."""
    db_p = Path(db_path)
    db.init_db(db_p)

    # Reunir todos los stems unicos desde findings/*.md, hallasgos/*.md (compatibilidad) y output/*/
    stems_map: dict[str, dict[str, Optional[Path]]] = {}
    for md_dir in (config.FINDINGS_DIR, ROOT / "hallasgos", ROOT / "hallazgos"):
        if md_dir.exists():
            for md in sorted(md_dir.glob("*.md")):
                stems_map.setdefault(md.stem, {"md": None, "out": None})["md"] = md

    if config.OUTPUT_DIR.exists():
        for sub in sorted(config.OUTPUT_DIR.iterdir()):
            if sub.is_dir() and re.match(r"^\d{8}_", sub.name):
                stems_map.setdefault(sub.name, {"md": None, "out": None})["out"] = sub

    results: list[dict[str, Any]] = []
    for stem, paths in sorted(stems_map.items()):
        md_path = paths["md"]
        out_dir = paths["out"] or (config.OUTPUT_DIR / stem)
        out_dir.mkdir(parents=True, exist_ok=True)

        h_text = md_path.read_text(encoding="utf-8", errors="ignore") if (md_path and md_path.exists()) else ""
        audit = _load_audit(out_dir)
        cand = _find_candidate_in_db(stem, h_text, db_p)

        spec = classify_system_profile(
            candidate=cand,
            audit_report=audit,
            hallazgo_text=h_text,
            output_dir=out_dir,
        )
        png_path = out_dir / "sim3d_preview.png"
        if not html_only:
            render_adaptive_3d_preview(spec, save_png=png_path, dpi=dpi)
        html_path = out_dir / "sim3d_interactive.html"
        generate_stellar_lab_html(spec, html_path, audit_report=audit, output_dir=out_dir)

        cutout_status = "OK" if _has_optical_cutout(out_dir) else "MISSING"
        if cutout_status == "MISSING" and ensure_cutouts and spec.get("ra_deg") is not None and spec.get("dec_deg") is not None:
            try:
                from utils.deep_vet import download_optical_cutout

                cres = download_optical_cutout(
                    ra_deg=float(spec["ra_deg"]),
                    dec_deg=float(spec["dec_deg"]),
                    out_png=out_dir / "optical_cutout.png",
                    title=f"{spec['short_name']} (2' x 2' Optical Cutout, r = 8\")",
                )
                cutout_status = "GENERATED" if cres.get("ok") else "FAILED"
            except Exception:
                cutout_status = "FAILED"

        results.append(
            {
                "finding": stem,
                "name": spec["short_name"],
                "profile": spec["profile"],
                "hud_label": spec["hud_label"],
                "n_bodies": spec["n_bodies"],
                "png_path": str(png_path),
                "png_kb": round(png_path.stat().st_size / 1024.0, 1) if png_path.exists() else 0.0,
                "html_path": str(html_path),
                "html_kb": round(html_path.stat().st_size / 1024.0, 1) if html_path.exists() else 0.0,
                "cutout": cutout_status,
            }
        )

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regenerate 300 DPI + HTML5 interactive 3D previews for all Pocho findings.")
    parser.add_argument("--db", type=Path, default=config.DB_PATH)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--ensure-cutouts", action="store_true", help="Descarga optical_cutout.png si faltara en algun finding.")
    parser.add_argument("--html-only", action="store_true", help="Regenera solo sim3d_interactive.html sin re-renderizar PNG.")
    args = parser.parse_args(argv)

    rows = regenerate_all_findings_3d(
        db_path=args.db,
        dpi=args.dpi,
        ensure_cutouts=args.ensure_cutouts,
        html_only=args.html_only,
    )
    tbl = Table(title="POCHO -- REGENERACION TOTAL 3D (HTML5 + PNG)", show_header=True, header_style="bold cyan")
    tbl.add_column("Finding", style="white")
    tbl.add_column("Perfil 3D", style="bold yellow")
    tbl.add_column("Cuerpos", justify="center", style="green")
    tbl.add_column("Cutout", justify="center", style="cyan")
    tbl.add_column("HTML5 Interactivo", style="dim white")

    for r in rows:
        tbl.add_row(
            r["name"],
            r["hud_label"],
            str(r["n_bodies"]),
            r["cutout"],
            f"{r['html_path']} ({r['html_kb']} KB)",
        )
    console.print(tbl)
    console.print(f"[OK] Total findings regenerados: {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
