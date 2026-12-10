"""Script de verificación de Fase 1: DB SQLite + Cross-Match real contra Pi Mensae (TIC 261136679)."""

from __future__ import annotations

import tempfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import db
from pipelines.crossmatch import check_official_catalogs
from utils.net import build_external_links, ra_dec_to_sexagesimal


def main() -> None:
    print("=== Fase 1: Verificación de DB SQLite ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_db = Path(tmpdir) / "test_pocho.db"
        db.init_db(tmp_db)
        assert not db.is_target_scanned("TIC 261136679", db_path=tmp_db)
        db.record_scanned_target("TIC 261136679", "TESS", 84.2912, -80.4691, "known_object", db_path=tmp_db)
        assert db.is_target_scanned("TIC 261136679", db_path=tmp_db)
        scanned_ids = db.get_scanned_target_ids("TESS", db_path=tmp_db)
        assert "TIC 261136679" in scanned_ids
        print("OK: Esquema SQLite y CRUD de scanned_targets verificados.")

    print("\n=== Fase 1: Verificación de utilidades de coordenadas y links ===")
    ra_s, dec_s = ra_dec_to_sexagesimal(84.2912, -80.4691)
    links = build_external_links("TIC 261136679", 84.2912, -80.4691, "TESS")
    print(f"Pi Mensae sexagesimal: RA={ra_s}, Dec={dec_s}")
    assert "id=261136679" in links["ExoFOP-TESS"]
    print("OK: Coordenadas y links externos verificados.")

    print("\n=== Fase 1: Verificación real de Cross-Match (Pi Mensae / TIC 261136679) ===")
    # Coordenadas TIC/Gaia de Pi Mensae (HD 39091 / TIC 261136679 / TOI-144)
    res = check_official_catalogs(84.29928, -80.464604)
    print(f"is_known_object: {res['is_known_object']}")
    print(f"reasons: {res['reasons']}")
    print(f"NASA pscomppars matches: {len(res['nasa_archive']['pscomppars'])}")
    print(f"NASA toi matches: {len(res['nasa_archive']['toi'])}")
    print(f"VSX matches: {len(res['vsx']['matches'])}")
    print(f"SIMBAD matches: {res['simbad']['matches']}")
    assert res["is_known_object"] is True, "Pi Mensae (TIC 261136679) debe detectarse como known_object"
    print("\nFASE 1 APROBADA: Pi Mensae detectado correctamente como known_object.")


if __name__ == "__main__":
    main()
