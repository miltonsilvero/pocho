#!/usr/bin/env python3
"""Tarea 1 (SPECS3): Auditoria bloqueante dedicada para TYC 1477-344-1 (Gaia DR4 1234430539252391168)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from utils.deep_vet import run_full_blocking_audit


def main() -> int:
    out_dir = config.get_object_output_dir(
        "GAIA_1234430539252391168",
        alias="TYC_1477-344-1",
        date_str="20261209",
    )

    audit = run_full_blocking_audit(
        ra_deg=219.12307,
        dec_deg=15.95801,
        object_name="TYC 1477-344-1",
        tic_id="3993922",
        radius_arcsec=15.0,
    )

    json_path = out_dir / "tyc1477_audit.json"
    json_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== TAREA 1: AUDITORIA BLOQUEANTE TYC 1477-344-1 ===")
    print(f"VERDICT: {audit['verdict']}")
    print(f"DISCARD REASONS: {audit['discard_reasons']}")
    print(f"SIMBAD server={audit['simbad']['server_used']} err={audit['simbad']['error']}")
    print(f"  by_coords ({len(audit['simbad']['by_coords'])}): {audit['simbad']['by_coords']}")
    print(f"  by_name   ({len(audit['simbad']['by_name'])}): {audit['simbad']['by_name']}")
    print(f"  bibcodes  ({len(audit['simbad']['bibcodes'])}): {audit['simbad']['bibcodes'][:5]}")
    print(f"VIZIER server={audit['vizier']['server_used']}")
    for k, v in audit["vizier"]["catalogs"].items():
        print(f"  {k} ({v['catalog']}): matched={v['matched']} rows={len(v['rows'])} err={v['error']}")
    print(f"EXOFOP: {audit['exofop'].get('summary')} err={audit['exofop'].get('error')}")
    print(f"Evidencia guardada en: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
