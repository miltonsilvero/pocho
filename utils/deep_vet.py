"""Auditoria profunda de catalogos bloqueantes (SIMBAD+bibcodes, SB9, WDS, VSX, ExoFOP-TESS) y recorte optico."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

import requests
from astropy import units as u
from astropy.coordinates import SkyCoord
from astroquery.simbad import Simbad, conf as simbad_conf
from astroquery.vizier import Vizier

import config
from utils.net import get_logger, rate_limit_pause
from utils.provenance import (
    DEFAULT_RANDOM_SEED,
    QUERY_STATUS_FAILED,
    QUERY_STATUS_NO_DATA,
    QUERY_STATUS_OK,
    collect_environment_provenance,
    retry_remote_query,
    sha256_payload,
)

logger = get_logger("pocho.deep_vet")

# Piso sistematico conservador inter-entrega Gaia DR3 -> DR4 (mas/yr por eje):
# Motivado por sistematicas zonales del marco de referencia, patrones de barrido y
# terminos dependientes de magnitud caracterizados en Gaia DR2/EDR3/DR3 (~0.02-0.05 mas/yr;
# Lindegren et al. 2021 A&A 649 A2; Brandt 2021 HGCA ApJS 254 42; Cantat-Gaudin & Brandt 2021).
# Se aplica como cota conservadora mientras no exista calibracion oficial de covarianza DR3-DR4.
DR3_DR4_SYSTEMATIC_FLOOR_MAS_YR = 0.05
DR3_DR4_SYSTEMATIC_FLOOR_RATIONALE = (
    "Conservative 0.05 mas/yr per-axis inter-release floor motivated by zonal reference-frame, "
    "scan-law, and magnitude-dependent proper-motion systematics (~0.02-0.05 mas/yr in Gaia "
    "DR2/EDR3/DR3; Lindegren et al. 2021 A&A 649 A2; Brandt 2021 ApJS 254 42), pending an "
    "official DR3-DR4 cross-release covariance calibration."
)

# Umbrales metodologicos para analyze_rv_epochs
MIN_EPOCHS_FOR_CHI2 = 3
INTER_SURVEY_RV_FLOOR_KM_S = 1.5
INTER_SURVEY_RV_FLOOR_RATIONALE = (
    "1.5 km/s zero-point systematic floor added in quadrature when combining RV epochs from "
    "different spectrographs/surveys (e.g., LAMOST LRS/MRS, APOGEE, GALAH, RAVE)."
)

SIMBAD_DISCARD_OTYPES = {"SB*", "**", "EB*", "EB*Algol", "EB*betaLyr", "EB*WUMa", "SpectroscopicBinary"}

# Mirrors adicionales de VizieR (incluyendo Japon/India/UK/Harvard/CDS) por resiliencia
EXTRA_VIZIER_SERVERS = (
    "vizier.cfa.harvard.edu",
    "vizier.cds.unistra.fr",
    "vizier.nao.ac.jp",
    "vizier.iucaa.in",
    "vizier.ast.cam.ac.uk",
)

EXTRA_SIMBAD_SERVERS = (
    "simbad.harvard.edu",
    "simbad.cds.unistra.fr",
)


def query_simbad_deep(
    ra_deg: float,
    dec_deg: float,
    object_name: Optional[str] = None,
    radius_arcsec: float = 15.0,
) -> dict[str, Any]:
    """Consulta SIMBAD por coordenadas y por identificador trayendo MAIN_ID, OTYPE, OTYPES y bibcodes."""
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    out: dict[str, Any] = {
        "status": QUERY_STATUS_FAILED,
        "server_used": None,
        "by_coords": [],
        "by_name": [],
        "bibcodes": [],
        "discard_hit": False,
        "discard_reasons": [],
        "error": None,
        "raw_hash": None,
        "adql_queries": [],
    }

    last_err: Optional[str] = None
    for server in EXTRA_SIMBAD_SERVERS:
        # 1) Intentar primero via TAP directo JSON con bounding-box indexado (rapido y confiable)
        try:
            import math

            tap_url = f"https://{server}/simbad/sim-tap/sync"
            rad_deg = radius_arcsec / 3600.0
            cos_dec = max(math.cos(math.radians(dec_deg)), 0.05)
            d_ra = min(180.0, rad_deg / cos_dec)
            q_coo = (
                "SELECT b.oid, b.main_id, b.otype, b.ra, b.dec, b.nbref, b.rvz_radvel "
                "FROM basic AS b "
                f"WHERE b.ra BETWEEN {ra_deg - d_ra:.6f} AND {ra_deg + d_ra:.6f} "
                f"AND b.dec BETWEEN {dec_deg - rad_deg:.6f} AND {dec_deg + rad_deg:.6f}"
            )
            r = requests.get(
                tap_url,
                params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q_coo},
                timeout=20,
            )
            if r.status_code == 200 and r.headers.get("content-type", "").lower().startswith("application/json"):
                payload = r.json()
                cols = [m["name"].lower() for m in payload.get("metadata", [])]
                rows = payload.get("data", [])
                out["server_used"] = f"{server} (TAP)"
                oids: list[int] = []
                for row in rows:
                    rec = dict(zip(cols, row))
                    out["by_coords"].append(rec)
                    if rec.get("oid") is not None:
                        oids.append(int(rec["oid"]))

                # Consulta adicional por nombre (TYC / TIC)
                if object_name:
                    safe_name = object_name.replace("'", "''")
                    q_id = (
                        "SELECT b.oid, b.main_id, b.otype, b.ra, b.dec, b.nbref, b.rvz_radvel "
                        "FROM ident AS i JOIN basic AS b ON i.oidref = b.oid "
                        f"WHERE i.id = '{safe_name}'"
                    )
                    r2 = requests.get(
                        tap_url,
                        params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q_id},
                        timeout=20,
                    )
                    if r2.status_code == 200:
                        p2 = r2.json()
                        c2 = [m["name"].lower() for m in p2.get("metadata", [])]
                        for row in p2.get("data", []):
                            rec = dict(zip(c2, row))
                            out["by_name"].append(rec)
                            if rec.get("oid") is not None and int(rec["oid"]) not in oids:
                                oids.append(int(rec["oid"]))

                # Traer lista completa de otypes y todos los bibcodes asociados
                if oids:
                    oid_str = ",".join(str(x) for x in oids)
                    ro = requests.get(
                        tap_url,
                        params={
                            "REQUEST": "doQuery",
                            "LANG": "ADQL",
                            "FORMAT": "json",
                            "QUERY": f"SELECT oidref, otype FROM otypes WHERE oidref IN ({oid_str})",
                        },
                        timeout=20,
                    )
                    if ro.status_code == 200:
                        po = ro.json()
                        otype_list = [row[1] for row in po.get("data", []) if len(row) >= 2]
                        for rec in out["by_coords"] + out["by_name"]:
                            rec["otypes"] = "|".join(otype_list)

                    q_bib = (
                        "SELECT r.bibcode, r.title, r.journal "
                        "FROM has_ref AS hr JOIN ref AS r ON hr.oidbibref = r.oidbib "
                        f"WHERE hr.oidref IN ({oid_str})"
                    )
                    rb = requests.get(
                        tap_url,
                        params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q_bib},
                        timeout=20,
                    )
                    if rb.status_code == 200:
                        pb = rb.json()
                        cb = [m["name"].lower() for m in pb.get("metadata", [])]
                        for row in pb.get("data", []):
                            out["bibcodes"].append(dict(zip(cb, row)))
                break
            else:
                last_err = f"{server} TAP HTTP {r.status_code}"
        except Exception as exc:
            last_err = f"{server} TAP err: {exc}"

        # 2) Fallback via astroquery.simbad
        try:
            simbad_conf.server = server
            s = Simbad()
            s.TIMEOUT = 20
            s.add_votable_fields("otype", "otypes")
            t_coo = s.query_region(coord, radius=radius_arcsec * u.arcsec)
            out["server_used"] = f"{server} (astroquery)"
            if t_coo is not None and len(t_coo) > 0:
                for row in t_coo:
                    out["by_coords"].append({c.lower(): str(row[c]) for c in t_coo.colnames})
            if object_name:
                t_nm = s.query_object(object_name)
                if t_nm is not None and len(t_nm) > 0:
                    for row in t_nm:
                        out["by_name"].append({c.lower(): str(row[c]) for c in t_nm.colnames})
            break
        except Exception as exc:
            last_err = f"{server} astroquery err: {exc}"

    if out["server_used"] is None:
        out["status"] = QUERY_STATUS_FAILED
        out["error"] = last_err or "Todos los mirrors SIMBAD fallaron"
    else:
        all_recs_chk = out["by_coords"] + out["by_name"]
        out["status"] = QUERY_STATUS_OK if all_recs_chk else QUERY_STATUS_NO_DATA
        out["raw_hash"] = sha256_payload({"by_coords": out["by_coords"], "by_name": out["by_name"], "bibcodes": out["bibcodes"]})

    # Evaluar criterio de descarte
    all_recs = out["by_coords"] + out["by_name"]
    for rec in all_recs:
        otypes_tokens = set()
        for k in ("otype", "otypes"):
            val = str(rec.get(k) or "")
            for tok in re.split(r"[|,\s]+", val):
                if tok:
                    otypes_tokens.add(tok.strip())
        hits = otypes_tokens & SIMBAD_DISCARD_OTYPES
        if hits:
            out["discard_hit"] = True
            out["discard_reasons"].append(f"SIMBAD {rec.get('main_id')}: otype {sorted(hits)}")

    # Revisar titulos de bibcodes por binariedad / orbitas RV previas
    for bib in out["bibcodes"]:
        title = str(bib.get("title") or "").lower()
        if any(kw in title for kw in ("spectroscopic binar", "binary orbit", "sb9", "eclipsing binar")):
            out["discard_reasons"].append(
                f"Bibcode relevante ({bib.get('bibcode')}): {bib.get('title')}"
            )

    return out


def query_vizier_catalogs_deep(
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = 15.0,
) -> dict[str, Any]:
    """Consulta B/sb9/main, B/wds/wds y B/vsx/vsx en VizieR probando multiples mirrors."""
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    catalogs = {
        "sb9": "B/sb9/main",
        "wds": "B/wds/wds",
        "vsx": "B/vsx/vsx",
    }
    results: dict[str, Any] = {
        "status": QUERY_STATUS_FAILED,
        "server_used": None,
        "catalogs": {},
        "failed_catalogs": [],
        "discard_hit": False,
        "discard_reasons": [],
        "raw_hash": None,
    }

    working_server: Optional[str] = None
    for key, cat_id in catalogs.items():
        servers_to_try = [working_server] + [s for s in EXTRA_VIZIER_SERVERS if s != working_server] if working_server else list(EXTRA_VIZIER_SERVERS)
        cat_res: dict[str, Any] = {
            "catalog": cat_id,
            "status": QUERY_STATUS_FAILED,
            "matched": False,
            "rows": [],
            "error": None,
            "attempts": 0,
        }
        for srv in servers_to_try:
            def _do_viz(s_name: str = srv, c_id: str = cat_id) -> Any:
                v = Vizier(row_limit=10)
                v.VIZIER_SERVER = s_name
                v.TIMEOUT = 20
                return v.query_region(coord, radius=radius_arcsec * u.arcsec, catalog=c_id)

            qres = retry_remote_query(
                _do_viz,
                is_empty=lambda r: not (r and len(r) > 0 and len(r[0]) > 0),
                max_attempts=2,
                delays=(1.0,),
            )
            cat_res["attempts"] += qres["attempts"]
            if qres["status"] != QUERY_STATUS_FAILED:
                working_server = srv
                results["server_used"] = srv
                cat_res["status"] = qres["status"]
                cat_res["error"] = None
                res = qres["data"]
                if qres["status"] == QUERY_STATUS_OK and res and len(res) > 0 and len(res[0]) > 0:
                    tbl = res[0]
                    cat_res["matched"] = True
                    for row in tbl:
                        cat_res["rows"].append({c: str(row[c]) for c in tbl.colnames[:12]})
                    results["discard_hit"] = True
                    results["discard_reasons"].append(f"VizieR {cat_id}: {len(tbl)} match(es)")
                break
            else:
                cat_res["error"] = f"{srv}: {str(qres['error'])[:140]}"
        if cat_res["status"] == QUERY_STATUS_FAILED:
            results["failed_catalogs"].append(cat_id)
        results["catalogs"][key] = cat_res
        rate_limit_pause(0.25)

    if results["failed_catalogs"]:
        results["status"] = QUERY_STATUS_FAILED
    elif any(c["status"] == QUERY_STATUS_OK for c in results["catalogs"].values()):
        results["status"] = QUERY_STATUS_OK
    else:
        results["status"] = QUERY_STATUS_NO_DATA
    results["raw_hash"] = sha256_payload(results["catalogs"])
    return results


def query_exofop_tess(tic_id: str | int) -> dict[str, Any]:
    """Consulta la pagina publica / resumen de ExoFOP-TESS con backoff distinguiendo OK/NO_DATA/QUERY_FAILED."""
    tic_num = re.sub(r"\D+", "", str(tic_id))
    url = f"https://exofop.ipac.caltech.edu/tess/target.php?id={tic_num}"
    out: dict[str, Any] = {
        "status": QUERY_STATUS_FAILED,
        "tic_id": tic_num,
        "url": url,
        "http_status": None,
        "has_toi": False,
        "has_ctoi": False,
        "has_spectra": False,
        "has_user_notes": False,
        "summary": "",
        "error": None,
        "attempts": 0,
        "raw_hash": None,
    }

    def _fetch() -> requests.Response:
        resp = requests.get(url, timeout=20, headers={"User-Agent": "PochoAstroPipeline/2.4"})
        if resp.status_code >= 500:
            raise RuntimeError(f"ExoFOP HTTP {resp.status_code}")
        return resp

    qres = retry_remote_query(_fetch, is_empty=lambda r: False, max_attempts=3, delays=(1.0, 2.0, 4.0))
    out["attempts"] = qres["attempts"]
    if qres["status"] == QUERY_STATUS_FAILED:
        out["error"] = qres["error"]
        return out

    r = qres["data"]
    out["http_status"] = r.status_code
    out["raw_hash"] = sha256_payload(r.text)
    if r.status_code == 200:
        html = r.text
        out["has_toi"] = bool(re.search(r"TOI\s+\d+\.\d+", html))
        out["has_ctoi"] = bool(re.search(r"CTOI\s+\d+|Community\s+TOI.*\d+\.\d+", html))
        spec_match = re.search(r"Spectroscopy\s*\((\d+)\)", html, flags=re.I)
        notes_match = re.search(r"Observing Notes\s*\((\d+)\)", html, flags=re.I)
        img_match = re.search(r"Imaging\s*\((\d+)\)", html, flags=re.I)
        n_spec = int(spec_match.group(1)) if spec_match else 0
        n_notes = int(notes_match.group(1)) if notes_match else 0
        n_img = int(img_match.group(1)) if img_match else 0
        out["has_spectra"] = n_spec > 0
        out["has_user_notes"] = n_notes > 0
        out["counts"] = {"spectra": n_spec, "notes": n_notes, "imaging": n_img}
        out["status"] = QUERY_STATUS_OK if (out["has_toi"] or out["has_ctoi"] or n_spec or n_notes or n_img) else QUERY_STATUS_NO_DATA
        out["summary"] = (
            f"HTTP 200 ({out['status']}) | TOI={out['has_toi']} | CTOI={out['has_ctoi']} | "
            f"Spectra={n_spec} | Notes={n_notes} | Imaging={n_img}"
        )
    else:
        out["status"] = QUERY_STATUS_FAILED
        out["error"] = f"HTTP {r.status_code}"
    return out


def download_optical_cutout(
    ra_deg: float,
    dec_deg: float,
    out_png: Path,
    fov_arcmin: float = 2.0,
    circle_arcsec: float = 8.0,
    title: str = "",
) -> dict[str, Any]:
    """
    Descarga un recorte optico de 2x2 arcmin via HiPS2FITS (CDS) o SkyView (DSS2 Red / PanSTARRS),
    dibuja cruz y circulo de 8 arcsec y guarda en `out_png`.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from PIL import Image
    import io
    import numpy as np

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fov_deg = fov_arcmin / 60.0
    width_px = 400
    height_px = 400

    img_arr: Optional[np.ndarray] = None
    survey_used: Optional[str] = None
    errors: list[str] = []

    # 1. Intentar HiPS2FITS (PanSTARRS DR1 solo cubre Dec > -29.5 deg; en el sur usar DSS2 Color/Red)
    hips_endpoints: list[tuple[str, str, str]] = []
    if dec_deg > -29.5:
        hips_endpoints.append(
            ("PanSTARRS DR1 (color)", "https://alasky.cds.unistra.fr/hips-image-services/hips2fits", "CDS/P/PanSTARRS/DR1/color-i-r-g")
        )
    hips_endpoints.extend(
        [
            ("DSS2 Color (HiPS2FITS)", "https://alasky.cds.unistra.fr/hips-image-services/hips2fits", "CDS/P/DSS2/color"),
            ("DSS2 Red (HiPS2FITS)", "https://alasky.cds.unistra.fr/hips-image-services/hips2fits", "CDS/P/DSS2/red"),
            ("DSS2 Color (Alasky mirror)", "https://alaskybis.cds.unistra.fr/hips-image-services/hips2fits", "CDS/P/DSS2/color"),
        ]
    )
    for label, base_url, hips_id in hips_endpoints:
        try:
            r = requests.get(
                base_url,
                params={
                    "hips": hips_id,
                    "ra": f"{ra_deg:.6f}",
                    "dec": f"{dec_deg:.6f}",
                    "fov": f"{fov_deg:.6f}",
                    "width": width_px,
                    "height": height_px,
                    "format": "png",
                },
                timeout=20,
            )
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                im = Image.open(io.BytesIO(r.content)).convert("RGB")
                cand_arr = np.asarray(im)
                # Rechazar imagenes vacias/negras (fuera de huella del survey)
                if float(np.std(cand_arr)) > 3.0 and float(np.max(cand_arr)) > 15.0:
                    img_arr = cand_arr
                    survey_used = label
                    break
                errors.append(f"{label}: blank/out-of-footprint image")
            else:
                errors.append(f"{label}: HTTP {r.status_code}")
        except Exception as exc:
            errors.append(f"{label}: {str(exc)[:80]}")

    # 2. Fallback: STScI DSS2 Red / PanSTARRS PS1 cutout service (independiente de CDS!)
    if img_arr is None:
        try:
            # PS1 cutout list API (STScI)
            ps1_list = requests.get(
                "https://ps1images.stsci.edu/cgi-bin/ps1filenames.py",
                params={"ra": ra_deg, "dec": dec_deg, "filters": "r"},
                timeout=20,
            )
            if ps1_list.status_code == 200:
                lines = [ln.strip() for ln in ps1_list.text.splitlines() if ln.strip()]
                if len(lines) >= 2:
                    fname = lines[1].split()[7]
                    size_pix = int(round(fov_arcmin * 60.0 / 0.25))  # PS1 = 0.25"/pix
                    r_ps1 = requests.get(
                        "https://ps1images.stsci.edu/cgi-bin/fitscut.cgi",
                        params={
                            "ra": ra_deg,
                            "dec": dec_deg,
                            "size": size_pix,
                            "format": "png",
                            "red": fname,
                            "autoscale": "99.5",
                            "asinh": "1",
                        },
                        timeout=25,
                    )
                    if r_ps1.status_code == 200 and r_ps1.headers.get("content-type", "").startswith("image"):
                        im = Image.open(io.BytesIO(r_ps1.content)).convert("RGB")
                        img_arr = np.asarray(im)
                        survey_used = "PanSTARRS-1 r-band (STScI)"
        except Exception as exc:
            errors.append(f"PS1 STScI: {str(exc)[:80]}")

    # 3. Fallback adicional: STScI DSS2 Red directo (archive.stsci.edu)
    if img_arr is None:
        try:
            r_dss = requests.get(
                "https://archive.stsci.edu/cgi-bin/dss_search",
                params={
                    "v": "poss2ukstu_red",
                    "r": f"{ra_deg:.6f}",
                    "d": f"{dec_deg:+.6f}",
                    "e": "J2000",
                    "h": f"{fov_arcmin:.2f}",
                    "w": f"{fov_arcmin:.2f}",
                    "f": "gif",
                    "c": "none",
                },
                timeout=25,
            )
            if r_dss.status_code == 200 and r_dss.headers.get("content-type", "").startswith("image"):
                im = Image.open(io.BytesIO(r_dss.content)).convert("RGB")
                img_arr = np.asarray(im)
                survey_used = "DSS2 Red (STScI)"
        except Exception as exc:
            errors.append(f"DSS2 STScI: {str(exc)[:80]}")

    if img_arr is None:
        return {"ok": False, "survey": None, "path": None, "errors": errors}

    # Guardar cutout anotado con cruz + circulo de 8 arcsec
    h, w = img_arr.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    px_per_arcsec = w / (fov_arcmin * 60.0)
    r_px = circle_arcsec * px_per_arcsec

    fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=200)
    ax.imshow(img_arr, origin="upper")
    # Circulo de 8 arcsec y reticulo central abierto
    circ = Circle((cx, cy), r_px, edgecolor="#ff3333", facecolor="none", linewidth=1.6, linestyle="--", label=f"r = {circle_arcsec:.0f} arcsec")
    ax.add_patch(circ)
    gap = max(6.0, r_px * 0.35)
    arm = max(14.0, r_px * 0.9)
    ax.plot([cx - arm, cx - gap], [cy, cy], color="#00e5ff", linewidth=1.3)
    ax.plot([cx + gap, cx + arm], [cy, cy], color="#00e5ff", linewidth=1.3)
    ax.plot([cx, cx], [cy - arm, cy - gap], color="#00e5ff", linewidth=1.3)
    ax.plot([cx, cx], [cy + gap, cy + arm], color="#00e5ff", linewidth=1.3)

    ax.set_title(title or f"Optical Cutout ({fov_arcmin:.0f}' x {fov_arcmin:.0f}') -- {survey_used}", fontsize=10)
    ax.set_xlabel(f"RA = {ra_deg:.5f} deg, Dec = {dec_deg:+.5f} deg | N up, E left", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(str(out_png), dpi=200)
    plt.close(fig)

    # Tambien guardar raw PNG sin ejes para inset en figura RNAAS
    raw_png = out_png.with_name(out_png.stem + "_raw.png")
    Image.fromarray(img_arr).save(str(raw_png))

    return {
        "ok": True,
        "survey": survey_used,
        "path": str(out_png),
        "raw_path": str(raw_png),
        "fov_arcmin": fov_arcmin,
        "circle_arcsec": circle_arcsec,
        "errors": errors,
    }


def run_full_blocking_audit(
    ra_deg: float,
    dec_deg: float,
    object_name: Optional[str] = None,
    tic_id: Optional[str | int] = None,
    radius_arcsec: float = 15.0,
) -> dict[str, Any]:
    """Ejecuta la auditoria completa de Tarea 1 (SIMBAD + SB9/WDS/VSX + ExoFOP-TESS)."""
    simbad_res = query_simbad_deep(ra_deg, dec_deg, object_name=object_name, radius_arcsec=radius_arcsec)
    vizier_res = query_vizier_catalogs_deep(ra_deg, dec_deg, radius_arcsec=radius_arcsec)
    exofop_res = query_exofop_tess(tic_id) if tic_id else {"skipped": True}

    discard_reasons = list(simbad_res.get("discard_reasons", [])) + list(vizier_res.get("discard_reasons", []))
    exofop_hit = False
    if exofop_res.get("has_toi"):
        exofop_hit = True
        discard_reasons.append(f"ExoFOP-TESS: TIC {tic_id} already listed as TOI")
    if exofop_res.get("has_ctoi"):
        exofop_hit = True
        discard_reasons.append(f"ExoFOP-TESS: TIC {tic_id} already listed as CTOI")
    is_known_binary_or_var = bool(simbad_res.get("discard_hit") or vizier_res.get("discard_hit") or exofop_hit)

    return {
        "object_name": object_name,
        "tic_id": str(tic_id) if tic_id else None,
        "ra_deg": ra_deg,
        "dec_deg": dec_deg,
        "radius_arcsec": radius_arcsec,
        "verdict": "KNOWN_OBJECT" if is_known_binary_or_var else "NO_PRIOR_HIT",
        "discard_reasons": discard_reasons,
        "simbad": simbad_res,
        "vizier": vizier_res,
        "exofop": exofop_res,
    }


GAIA_NSS_AND_VARI_TABLES = (
    "gaiadr4.nss_two_body_orbit",
    "gaiadr4.nss_two_body_orbit_supp",
    "gaiadr4.nss_acceleration_astro",
    "gaiadr4.nss_acceleration_astro_supp",
    "gaiadr4.nss_non_linear_spectro",
    "gaiadr4.nss_resolved_pair",
    "gaiadr4.nss_multiple_orbits",
    "gaiadr4.nss_multiple_orbits_supp",
    "gaiadr4.nss_multiplicity",
    "gaiadr4.rvs_two_body_orbit",
    "gaiadr4.rv_combined_orbital_solutions",
    "gaiadr4.rv_constrained_multiple_systems",
    "gaiadr4.vari_classifier_result",
    "gaiadr4.vari_eclipsing_binary",
    "gaiadr4.vari_compact_companion",
    "gaiadr4.bh_two_body_orbit",
    "gaiadr4.gaia_exoplanet_candidates",
    "gaiadr3.nss_two_body_orbit",
    "gaiadr3.nss_acceleration_astro",
    "gaiadr3.nss_non_linear_spectro",
    "gaiadr3.vari_summary",
)


def query_gaia_deep_isolation_and_nss(
    ra_deg: float,
    dec_deg: float,
    gaia_source_id: Optional[int | str] = None,
) -> dict[str, Any]:
    """
    Ejecuta el vetting estandar de Gaia DR4/DR3 aplicado en TYC 1477-344-1:
      - Vecinas < 10 arcsec en gaiadr4.gaia_source (detecta blends visuales < 1.5\")
      - Flags IPD de fuente puntual (ipd_frac_high_gof, ipd_gof_harmonic_amplitude)
      - Aceleracion de movimiento propio DR3 -> DR4 (dPM en mas/yr y sigma)
      - Cruce contra tablas NSS / RV / Variabilidad / BH / Exoplanetas de DR3 y DR4
    """
    import math
    from astroquery.gaia import Gaia

    out: dict[str, Any] = {
        "status": QUERY_STATUS_FAILED,
        "gaia_source_id": str(gaia_source_id) if gaia_source_id else None,
        "dr3_source_id": None,
        "neighbors_10arcsec": [],
        "co_moving_companions": [],
        "close_blend_detected": False,
        "blend_reason": None,
        "ipd_amp": None,
        "ipd_hi": None,
        "dr3_to_dr4_dpm_mas_yr": None,
        "dr3_to_dr4_dpm_sigma": None,
        "dr3_to_dr4_dpm_nominal_ratio": None,
        "dr3_to_dr4_dpm_sigma_conservative": None,
        "dr3_to_dr4_systematic_floor_mas_yr": DR3_DR4_SYSTEMATIC_FLOOR_MAS_YR,
        "dr3_to_dr4_systematic_floor_rationale": DR3_DR4_SYSTEMATIC_FLOOR_RATIONALE,
        "dr3_to_dr4_caveat": "DR3 (34m) is a temporal subset of DR4 (66m); treat dPM as secondary context, not independent epochs.",
        "dr3_non_single_star": 0,
        "dr3_astrophysical": {},
        "dr4_all_source_rvs": {},
        "dr4_all_source_rvs_status": QUERY_STATUS_FAILED,
        "dr4_ap_rvs": {},
        "dr4_ap_rvs_status": QUERY_STATUS_FAILED,
        "dr4_ap_rvs_epoch_rows": None,
        "dr4_ap_rvs_epoch_status": QUERY_STATUS_FAILED,
        "dr4_datalink_epoch_rv": {
            "status": QUERY_STATUS_FAILED,
            "attempts": 0,
            "error": None,
        },
        "nss_matches": [],
        "nss_failed_tables": [],
        "discard_hit": False,
        "discard_reasons": [],
        "adql_queries": [],
        "raw_hashes": {},
    }

    try:
        qn = (
            "SELECT source_id, ra, dec, phot_g_mean_mag, parallax, pmra, pmra_error, pmdec, pmdec_error, "
            "ruwe, astrometric_excess_noise, astrometric_gof_al, "
            "astrometric_n_good_obs_al, astrometric_matched_transits, astrometric_params, astrometric_sigma5d_max, "
            "ipd_gof_harmonic_amplitude, ipd_frac_high_gof, "
            "radial_velocity, radial_velocity_error, rv_renormalised_gof, rv_nb_transits, "
            "rv_assumed_sb2, rvs_spec_sig_to_noise, grvs_mag, bp_rp, "
            f"DISTANCE(POINT(ra, dec), POINT({ra_deg:.6f}, {dec_deg:.6f}))*3600.0 AS sep "
            "FROM gaiadr4.gaia_source "
            f"WHERE CONTAINS(POINT(ra, dec), CIRCLE({ra_deg:.6f}, {dec_deg:.6f}, 0.0028)) = 1 "
            "ORDER BY sep ASC"
        )
        out["adql_queries"].append(qn)
        qn_res = retry_remote_query(
            lambda: Gaia.launch_job(qn).get_results(),
            is_empty=lambda t: t is None or len(t) == 0,
            max_attempts=3,
            delays=(1.0, 2.0, 4.0),
        )
        if qn_res["status"] == QUERY_STATUS_FAILED:
            out["status"] = QUERY_STATUS_FAILED
            out["error"] = f"Gaia DR4 gaia_source query failed: {qn_res['error']}"
            return out
        if qn_res["status"] == QUERY_STATUS_NO_DATA:
            out["status"] = QUERY_STATUS_NO_DATA
            return out
        rn = qn_res["data"]
        out["status"] = QUERY_STATUS_OK
        out["raw_hashes"]["gaiadr4_gaia_source"] = qn_res["raw_hash"]

        primary = rn[0]
        sid = int(gaia_source_id) if gaia_source_id else int(primary["source_id"])
        out["gaia_source_id"] = str(sid)
        primary_g = float(primary["phot_g_mean_mag"])

        for row in rn:
            sep = round(float(row["sep"]), 3)
            gmag = round(float(row["phot_g_mean_mag"]), 3)
            rec: dict[str, Any] = {"source_id": str(row["source_id"]), "gmag": gmag, "sep_arcsec": sep}

            is_neighbor = str(row["source_id"]) != str(sid)
            if is_neighbor:
                # Evaluar si es companera co-movil fisica comparando movimiento propio
                pm_sig = None
                try:
                    d_ra = float(row["pmra"]) - float(primary["pmra"])
                    d_dec = float(row["pmdec"]) - float(primary["pmdec"])
                    e_ra = math.hypot(float(row["pmra_error"]), float(primary["pmra_error"]))
                    e_dec = math.hypot(float(row["pmdec_error"]), float(primary["pmdec_error"]))
                    pm_sig = round(math.hypot(d_ra / max(e_ra, 1e-4), d_dec / max(e_dec, 1e-4)), 2)
                    rec["pm_diff_sigma"] = pm_sig
                    rec["co_moving"] = bool(pm_sig < 3.0)
                except Exception:
                    rec["co_moving"] = False

                if rec.get("co_moving") and sep <= 5.0:
                    out["co_moving_companions"].append(rec)
                elif sep < 1.5 and (gmag - primary_g) < 4.0:
                    # Vecina brillante < 1.5" NO co-movil -> blend visual fortuito
                    out["close_blend_detected"] = True
                    out["blend_reason"] = f"Close Gaia DR4 background blend {row['source_id']} (G={gmag:.2f}) at {sep:.2f}\""
                    out["discard_hit"] = True
                    out["discard_reasons"].append(out["blend_reason"])

            out["neighbors_10arcsec"].append(rec)

        try:
            out["ipd_amp"] = round(float(primary["ipd_gof_harmonic_amplitude"]), 4)
        except Exception:
            pass
        try:
            out["ipd_hi"] = int(float(primary["ipd_frac_high_gof"]))
        except Exception:
            pass

        if out["ipd_hi"] is not None and out["ipd_hi"] >= 25:
            out["discard_hit"] = True
            out["discard_reasons"].append(f"Partially resolved PSF (ipd_frac_high_gof={out['ipd_hi']}%)")

        # Comparacion DR3 -> DR4 (con fallback por coordenadas < 3" si DR4 cambio el source_id)
        sid3 = sid
        try:
            r3 = Gaia.launch_job(
                "SELECT source_id, pmra, pmra_error, pmdec, pmdec_error, ruwe, radial_velocity, "
                "rv_amplitude_robust, non_single_star "
                f"FROM gaiadr3.gaia_source WHERE source_id = {sid}"
            ).get_results()
            if len(r3) == 0:
                r3 = Gaia.launch_job(
                    "SELECT source_id, pmra, pmra_error, pmdec, pmdec_error, ruwe, radial_velocity, "
                    "rv_amplitude_robust, non_single_star, "
                    f"DISTANCE(POINT(ra, dec), POINT({ra_deg:.6f}, {dec_deg:.6f}))*3600.0 AS sep "
                    "FROM gaiadr3.gaia_source "
                    f"WHERE CONTAINS(POINT(ra, dec), CIRCLE({ra_deg:.6f}, {dec_deg:.6f}, 0.0009)) = 1 "
                    "ORDER BY sep ASC"
                ).get_results()
            if len(r3) > 0:
                d3 = r3[0]
                sid3 = int(d3["source_id"])
                out["dr3_source_id"] = str(sid3)
                nss3 = int(d3["non_single_star"]) if str(d3["non_single_star"]) not in ("--", "") else 0
                out["dr3_non_single_star"] = nss3
                if nss3 > 0:
                    out["nss_matches"].append(f"gaiadr3.gaia_source(non_single_star={nss3})")
                    out["discard_hit"] = True
                    out["discard_reasons"].append(f"Gaia DR3 non_single_star={nss3}")
                try:
                    d_ra = float(primary["pmra"]) - float(d3["pmra"])
                    d_dec = float(primary["pmdec"]) - float(d3["pmdec"])
                    e_ra = math.hypot(float(primary["pmra_error"]), float(d3["pmra_error"]))
                    e_dec = math.hypot(float(primary["pmdec_error"]), float(d3["pmdec_error"]))
                    # Piso sistematico conservador inter-entrega (DR3_DR4_SYSTEMATIC_FLOOR_MAS_YR por eje)
                    e_ra_cons = math.hypot(e_ra, DR3_DR4_SYSTEMATIC_FLOOR_MAS_YR)
                    e_dec_cons = math.hypot(e_dec, DR3_DR4_SYSTEMATIC_FLOOR_MAS_YR)
                    dpm = math.hypot(d_ra, d_dec)
                    sig_nom = math.hypot(d_ra / max(e_ra, 1e-4), d_dec / max(e_dec, 1e-4))
                    sig_cons = math.hypot(d_ra / max(e_ra_cons, 1e-4), d_dec / max(e_dec_cons, 1e-4))
                    out["dr3_to_dr4_dpm_mas_yr"] = round(dpm, 4)
                    out["dr3_to_dr4_dpm_sigma"] = round(sig_nom, 2)
                    out["dr3_to_dr4_dpm_nominal_ratio"] = round(sig_nom, 2)
                    out["dr3_to_dr4_dpm_sigma_conservative"] = round(sig_cons, 2)
                except Exception:
                    pass
                out["dr3_summary"] = {
                    "source_id": str(sid3),
                    "ruwe": str(d3["ruwe"]),
                    "rv": str(d3["radial_velocity"]),
                    "rv_amp_robust": str(d3["rv_amplitude_robust"]),
                }
                # Parametros astrofisicos Gaia DR3 (Teff, logg, [M/H], R, distancia)
                try:
                    rap = Gaia.launch_job(
                        "SELECT teff_gspphot, logg_gspphot, mh_gspphot, distance_gspphot, radius_gspphot "
                        f"FROM gaiadr3.astrophysical_parameters WHERE source_id = {sid3}"
                    ).get_results()
                    if len(rap) > 0:
                        out["dr3_astrophysical"] = {c: str(rap[0][c]) for c in rap.colnames}
                except Exception:
                    pass
        except Exception as exc:
            logger.warning("[WARN] Error comparando DR3->DR4 para %s: %s", sid, exc)

        # Cruce contra tablas NSS y variabilidad de Gaia DR4 y DR3 con reintento + backoff
        # Un fallo de red (QUERY_FAILED) se registra en nss_failed_tables y NUNCA cuenta como evidencia negativa.
        for tbl in GAIA_NSS_AND_VARI_TABLES:
            if out["discard_hit"]:
                break
            q_sid = sid3 if tbl.startswith("gaiadr3.") else sid
            q_nss = f"SELECT source_id FROM {tbl} WHERE source_id = {q_sid}"
            res_nss = retry_remote_query(
                lambda q=q_nss: Gaia.launch_job(q).get_results(),
                is_empty=lambda t: t is None or len(t) == 0,
                max_attempts=2,
                delays=(1.0,),
            )
            if res_nss["status"] == QUERY_STATUS_FAILED:
                out["nss_failed_tables"].append({"table": tbl, "error": res_nss["error"]})
                continue
            if res_nss["status"] == QUERY_STATUS_OK:
                out["nss_matches"].append(tbl)
                out["discard_hit"] = True
                out["discard_reasons"].append(f"Catalogued in {tbl}")
                break

        # Perfil espectroscopico completo Gaia DR4 SOLO si el candidato sigue vivo (evita perder 30-40s en descartes)
        if not out["discard_hit"]:
            q_rvs = (
                "SELECT rv_nb_stat_transits_robust, rv_visibility_periods_used, rv_time_duration, "
                "rv_min_robust, rv_max_robust, rv_amplitude_robust, rv_mean_robust, rv_median_robust, "
                "rv_std_dev_robust, rv_mean_of_errors_robust, rv_uwe_robust, rv_skewness, "
                "rv_abbe_value, rv_chisq_pvalue, fraction_double_lined, fraction_emission_lines, "
                "vbroad, vbroad_error, grvs_mag_std_dev "
                f"FROM gaiadr4.all_source_rvs WHERE source_id = {sid}"
            )
            out["adql_queries"].append(q_rvs)
            r_rvs_q = retry_remote_query(
                lambda: Gaia.launch_job(q_rvs).get_results(),
                is_empty=lambda t: t is None or len(t) == 0,
                max_attempts=2,
                delays=(1.0,),
            )
            out["dr4_all_source_rvs_status"] = r_rvs_q["status"]
            if r_rvs_q["status"] == QUERY_STATUS_OK:
                r_rvs = r_rvs_q["data"]
                out["dr4_all_source_rvs"] = {c: str(r_rvs[0][c]) for c in r_rvs.colnames}
                out["raw_hashes"]["gaiadr4_all_source_rvs"] = r_rvs_q["raw_hash"]

            q_ap = (
                "SELECT teff_gspspec_calib, logg_gspspec_calib, mh_gspspec_calib, alphafe_gspspec_calib "
                f"FROM gaiadr4.ap_rvs WHERE source_id = {sid}"
            )
            out["adql_queries"].append(q_ap)
            r_ap_q = retry_remote_query(
                lambda: Gaia.launch_job(q_ap).get_results(),
                is_empty=lambda t: t is None or len(t) == 0,
                max_attempts=2,
                delays=(1.0,),
            )
            out["dr4_ap_rvs_status"] = r_ap_q["status"]
            if r_ap_q["status"] == QUERY_STATUS_OK:
                r_ap = r_ap_q["data"]
                out["dr4_ap_rvs"] = {c: str(r_ap[0][c]) for c in r_ap.colnames}
                out["raw_hashes"]["gaiadr4_ap_rvs"] = r_ap_q["raw_hash"]

            q_ep = f"SELECT COUNT(*) AS n_ep FROM gaiadr4.ap_rvs_epoch WHERE source_id = {sid}"
            out["adql_queries"].append(q_ep)
            r_ep_q = retry_remote_query(
                lambda: Gaia.launch_job(q_ep).get_results(),
                is_empty=lambda t: t is None or len(t) == 0 or int(t[0][0]) == 0,
                max_attempts=2,
                delays=(1.0,),
            )
            out["dr4_ap_rvs_epoch_status"] = r_ep_q["status"]
            if r_ep_q["status"] in (QUERY_STATUS_OK, QUERY_STATUS_NO_DATA):
                out["dr4_ap_rvs_epoch_rows"] = int(r_ep_q["data"][0][0]) if (r_ep_q["data"] is not None and len(r_ep_q["data"]) > 0) else 0
                out["raw_hashes"]["gaiadr4_ap_rvs_epoch"] = r_ep_q["raw_hash"]
            else:
                out["dr4_ap_rvs_epoch_rows"] = None
        else:
            out["dr4_all_source_rvs_status"] = "SKIPPED_EARLY_DISCARD"
            out["dr4_ap_rvs_status"] = "SKIPPED_EARLY_DISCARD"
            out["dr4_ap_rvs_epoch_status"] = "SKIPPED_EARLY_DISCARD"
            out["dr4_datalink_epoch_rv"] = {"status": "SKIPPED_EARLY_DISCARD", "attempts": 0, "error": None}

        out["dr4_summary"] = {
            "gmag": round(primary_g, 4),
            "grvs_mag": str(primary["grvs_mag"]) if "grvs_mag" in rn.colnames else None,
            "bp_rp": str(primary["bp_rp"]),
            "parallax": str(primary["parallax"]),
            "pmra": str(primary["pmra"]),
            "pmra_error": str(primary["pmra_error"]),
            "pmdec": str(primary["pmdec"]),
            "pmdec_error": str(primary["pmdec_error"]),
            "ruwe": str(primary["ruwe"]),
            "astrometric_excess_noise": str(primary["astrometric_excess_noise"]),
            "astrometric_gof_al": str(primary["astrometric_gof_al"]),
            "astrometric_n_good_obs_al": str(primary["astrometric_n_good_obs_al"]),
            "astrometric_matched_transits": str(primary["astrometric_matched_transits"]),
            "astrometric_params": str(primary["astrometric_params"]),
            "astrometric_sigma5d_max": str(primary["astrometric_sigma5d_max"]),
            "radial_velocity": str(primary["radial_velocity"]),
            "radial_velocity_error": str(primary["radial_velocity_error"]),
            "rv_renormalised_gof": str(primary["rv_renormalised_gof"]),
            "rv_nb_transits": str(primary["rv_nb_transits"]),
            "rv_assumed_sb2": str(primary["rv_assumed_sb2"]),
            "rvs_spec_sig_to_noise": str(primary["rvs_spec_sig_to_noise"]),
        }
    except Exception as exc:
        out["status"] = QUERY_STATUS_FAILED
        out["error"] = str(exc)

    return out


def query_gaia_dr4_datalink_epoch_rv(gaia_source_id: int | str) -> dict[str, Any]:
    """
    Consulta Gaia DR4 DataLink para EPOCH_PARAMETERS_RVS_SINGLE con reintentos y backoff,
    distinguiendo estrictamente OK / NO_DATA (HTTP 404/vacio) / QUERY_FAILED (timeout/RemoteDisconnected/5xx).
    """
    sid_str = f"Gaia DR4 {int(gaia_source_id)}"

    def _fetch() -> tuple[int, bytes]:
        resp = requests.get(
            "https://gea.esac.esa.int/data-server/data",
            params={
                "ID": sid_str,
                "RETRIEVAL_TYPE": "EPOCH_PARAMETERS_RVS_SINGLE",
                "DATA_RELEASE": "Gaia DR4",
                "DATA_STRUCTURE": "DATAMODEL_STANDARD",
                "FORMAT": "FITS",
            },
            timeout=8,
            headers={"User-Agent": "PochoAstroPipeline/2.4"},
        )
        if resp.status_code >= 500:
            raise RuntimeError(f"DataLink HTTP {resp.status_code}")
        return resp.status_code, resp.content

    qres = retry_remote_query(
        _fetch,
        is_empty=lambda r: r[0] == 404 or len(r[1]) < 120,
        max_attempts=2,
        delays=(1.0,),
    )
    if qres["status"] == QUERY_STATUS_FAILED:
        return {
            "status": QUERY_STATUS_FAILED,
            "http_status": None,
            "n_bytes": 0,
            "attempts": qres["attempts"],
            "error": qres["error"],
            "raw_hash": None,
            "note": "Network/server error on Gaia DR4 DataLink; NOT counted as negative evidence.",
        }
    code, body = qres["data"]
    return {
        "status": qres["status"],
        "http_status": code,
        "n_bytes": len(body),
        "attempts": qres["attempts"],
        "error": None,
        "raw_hash": sha256_payload(body),
        "note": "No DataLink epoch RV product available." if qres["status"] == QUERY_STATUS_NO_DATA else "Epoch RV product retrieved.",
    }


def compute_field_variability_percentiles(
    ra_deg: float,
    dec_deg: float,
    *,
    grvs_mag: Optional[float] = None,
    gmag: Optional[float] = None,
    teff: Optional[float] = None,
    logg: Optional[float] = None,
    bp_rp: Optional[float] = None,
    abs_mag_g: Optional[float] = None,
    target_ruwe: Optional[float] = None,
    target_rv_gof: Optional[float] = None,
    target_rv_uwe: Optional[float] = None,
    source_id_exclude: Optional[int | str] = None,
) -> dict[str, Any]:
    """
    Calcula el percentil empirico de (ruwe, rv_renormalised_gof, rv_uwe) del candidato
    respecto de estrellas de control en el mismo campo con G_RVS, Teff y log g similares
    (con fallback documentado a BP-RP y M_G si el campo tiene < 20 controles GSP-Spec).
    """
    import numpy as np
    from astroquery.gaia import Gaia

    out: dict[str, Any] = {
        "status": QUERY_STATUS_FAILED,
        "matching_strategy": None,
        "radius_deg": None,
        "n_control": 0,
        "percentiles": {},
        "adql_queries": [],
        "raw_hash": None,
        "error": None,
    }

    mag_ref = grvs_mag if grvs_mag is not None else gmag
    mag_col = "g.grvs_mag" if grvs_mag is not None else "g.phot_g_mean_mag"
    if mag_ref is None:
        out["status"] = QUERY_STATUS_NO_DATA
        out["error"] = "No reference magnitude (G_RVS or G) available for control sample."
        return out

    excl_clause = f" AND g.source_id != {int(source_id_exclude)}" if source_id_exclude else ""

    # Estrategia 1: mismo campo con G_RVS (+/-1.0), Teff (+/-400 K) y log g (+/-0.5 dex)
    rows_tbl = None
    for rad_deg in (2.0, 4.0):
        if teff is not None and logg is not None:
            q1 = (
                "SELECT TOP 600 g.ruwe, g.rv_renormalised_gof, r.rv_uwe_robust "
                "FROM gaiadr4.gaia_source AS g "
                "JOIN gaiadr4.all_source_rvs AS r ON g.source_id = r.source_id "
                "JOIN gaiadr4.ap_rvs AS ap ON g.source_id = ap.source_id "
                f"WHERE CONTAINS(POINT(g.ra, g.dec), CIRCLE({ra_deg:.5f}, {dec_deg:.5f}, {rad_deg:.2f})) = 1 "
                f"AND {mag_col} BETWEEN {mag_ref - 1.0:.3f} AND {mag_ref + 1.0:.3f} "
                f"AND ap.teff_gspspec_calib BETWEEN {teff - 400.0:.1f} AND {teff + 400.0:.1f} "
                f"AND ap.logg_gspspec_calib BETWEEN {logg - 0.5:.3f} AND {logg + 0.5:.3f} "
                f"AND g.rv_nb_transits >= 5{excl_clause}"
            )
            out["adql_queries"].append(q1)
            qres = retry_remote_query(
                lambda q=q1: Gaia.launch_job(q).get_results(),
                is_empty=lambda t: t is None or len(t) == 0,
                max_attempts=2,
                delays=(1.5,),
            )
            if qres["status"] == QUERY_STATUS_FAILED:
                out["error"] = qres["error"]
                return out
            if qres["status"] == QUERY_STATUS_OK and len(qres["data"]) >= 20:
                rows_tbl = qres["data"]
                out["matching_strategy"] = f"G_RVS+/-1.0 & GSP-Spec Teff+/-400K & logg+/-0.5 (r={rad_deg} deg)"
                out["radius_deg"] = rad_deg
                out["raw_hash"] = qres["raw_hash"]
                break

        # Estrategia 2 (fallback): mismo campo con G_RVS (+/-1.0) y BP-RP (+/-0.20)
        if rows_tbl is None and bp_rp is not None:
            q2 = (
                "SELECT TOP 600 g.ruwe, g.rv_renormalised_gof, r.rv_uwe_robust "
                "FROM gaiadr4.gaia_source AS g "
                "JOIN gaiadr4.all_source_rvs AS r ON g.source_id = r.source_id "
                f"WHERE CONTAINS(POINT(g.ra, g.dec), CIRCLE({ra_deg:.5f}, {dec_deg:.5f}, {rad_deg:.2f})) = 1 "
                f"AND {mag_col} BETWEEN {mag_ref - 1.0:.3f} AND {mag_ref + 1.0:.3f} "
                f"AND g.bp_rp BETWEEN {bp_rp - 0.20:.3f} AND {bp_rp + 0.20:.3f} "
                f"AND g.rv_nb_transits >= 5{excl_clause}"
            )
            out["adql_queries"].append(q2)
            qres2 = retry_remote_query(
                lambda q=q2: Gaia.launch_job(q).get_results(),
                is_empty=lambda t: t is None or len(t) == 0,
                max_attempts=2,
                delays=(1.5,),
            )
            if qres2["status"] == QUERY_STATUS_FAILED:
                out["error"] = qres2["error"]
                return out
            if qres2["status"] == QUERY_STATUS_OK and len(qres2["data"]) >= 15:
                rows_tbl = qres2["data"]
                out["matching_strategy"] = f"G_RVS+/-1.0 & BP-RP+/-0.20 fallback (r={rad_deg} deg)"
                out["radius_deg"] = rad_deg
                out["raw_hash"] = qres2["raw_hash"]
                break

    if rows_tbl is None or len(rows_tbl) == 0:
        out["status"] = QUERY_STATUS_NO_DATA
        return out

    out["status"] = QUERY_STATUS_OK
    out["n_control"] = int(len(rows_tbl))

    for col_name, key_name, target_val in (
        ("ruwe", "ruwe", target_ruwe),
        ("rv_renormalised_gof", "rv_renormalised_gof", target_rv_gof),
        ("rv_uwe_robust", "rv_uwe", target_rv_uwe),
    ):
        vals = np.array([v for v in (_safe_float(x) for x in rows_tbl[col_name]) if v is not None], dtype=float)
        if len(vals) == 0 or target_val is None:
            out["percentiles"][key_name] = {"value": target_val, "percentile": None, "n_valid": int(len(vals))}
            continue
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        p95 = float(np.percentile(vals, 95.0))
        p99 = float(np.percentile(vals, 99.0))
        pct = float(100.0 * np.mean(vals <= float(target_val)))
        n_exceed = int(np.sum(vals >= float(target_val)))
        out["percentiles"][key_name] = {
            "value": round(float(target_val), 4),
            "percentile": round(pct, 2),
            "n_control_valid": int(len(vals)),
            "n_control_ge_target": n_exceed,
            "control_median": round(med, 4),
            "control_mad": round(mad, 4),
            "control_p95": round(p95, 4),
            "control_p99": round(p99, 4),
        }

    return out


def build_astrometric_comparison(
    gaia_vet: dict[str, Any],
    tycho2: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Construye el bloque estructurado de comparacion astrometrica para deep_vet_audit.json:
      - dr4_internal (evidencia primaria autoconsistente)
      - dr3_to_dr4 (nominal + conservador con piso 0.05 mas/yr documentado)
      - tycho2_to_dr4 (linea de base ~26.5 anos Tycho-2 1991 -> Gaia DR4 2017.5)
    """
    import math

    dr4 = gaia_vet.get("dr4_summary", {}) or {}
    pmra4 = _safe_float(dr4.get("pmra"))
    pmdec4 = _safe_float(dr4.get("pmdec"))
    epmra4 = _safe_float(dr4.get("pmra_error")) or 0.05
    epmdec4 = _safe_float(dr4.get("pmdec_error")) or 0.05

    tyc_block: dict[str, Any] = {"available": False}
    if tycho2 and pmra4 is not None and pmdec4 is not None:
        pmra_t = _safe_float(tycho2.get("pmRA"))
        pmdec_t = _safe_float(tycho2.get("pmDE"))
        epmra_t = _safe_float(tycho2.get("e_pmRA")) or 1.5
        epmdec_t = _safe_float(tycho2.get("e_pmDE")) or 1.5
        if pmra_t is not None and pmdec_t is not None:
            d_ra = pmra4 - pmra_t
            d_dec = pmdec4 - pmdec_t
            e_ra = math.hypot(epmra4, epmra_t)
            e_dec = math.hypot(epmdec4, epmdec_t)
            dpm = math.hypot(d_ra, d_dec)
            sig = math.hypot(d_ra / max(e_ra, 1e-4), d_dec / max(e_dec, 1e-4))
            tyc_block = {
                "available": True,
                "tycho2_id": tycho2.get("id"),
                "baseline_years_approx": 26.5,
                "pmra_tyc2": pmra_t,
                "pmdec_tyc2": pmdec_t,
                "e_pmra_tyc2": epmra_t,
                "e_pmdec_tyc2": epmdec_t,
                "dpm_mas_yr": round(dpm, 3),
                "dpm_ra_mas_yr": round(d_ra, 3),
                "dpm_dec_mas_yr": round(d_dec, 3),
                "dpm_sigma": round(sig, 2),
            }

    return {
        "dr4_internal": {
            "ruwe": _safe_float(dr4.get("ruwe")),
            "astrometric_excess_noise_mas": _safe_float(dr4.get("astrometric_excess_noise")),
            "astrometric_gof_al": _safe_float(dr4.get("astrometric_gof_al")),
            "astrometric_n_good_obs_al": _safe_float(dr4.get("astrometric_n_good_obs_al")),
            "astrometric_matched_transits": _safe_float(dr4.get("astrometric_matched_transits")),
            "ipd_gof_harmonic_amplitude": gaia_vet.get("ipd_amp"),
            "ipd_frac_high_gof": gaia_vet.get("ipd_hi"),
        },
        "dr3_to_dr4": {
            "dpm_mas_yr": gaia_vet.get("dr3_to_dr4_dpm_mas_yr"),
            "nominal_ratio": gaia_vet.get("dr3_to_dr4_dpm_nominal_ratio", gaia_vet.get("dr3_to_dr4_dpm_sigma")),
            "conservative_sigma": gaia_vet.get("dr3_to_dr4_dpm_sigma_conservative"),
            "systematic_floor_mas_yr": DR3_DR4_SYSTEMATIC_FLOOR_MAS_YR,
            "systematic_floor_rationale": DR3_DR4_SYSTEMATIC_FLOOR_RATIONALE,
            "caveat": gaia_vet.get("dr3_to_dr4_caveat"),
        },
        "tycho2_to_dr4": tyc_block,
    }


def _safe_float(val: Any) -> Optional[float]:
    try:
        s = str(val).strip()
        if not s or s in ("--", "nan", "NaN", "None", "masked"):
            return None
        f = float(s)
        return f if f == f else None
    except Exception:
        return None


def analyze_rv_epochs(
    epochs: list[dict[str, Any]],
    min_snr: float = 10.0,
    min_epochs_for_chi2: int = MIN_EPOCHS_FOR_CHI2,
    inter_survey_floor_km_s: float = INTER_SURVEY_RV_FLOOR_KM_S,
) -> dict[str, Any]:
    """
    Evalua rigorosamente las epocas espectroscopicas individuales cosechadas de surveys publicos:
      - Descarta epocas de baja S/N (< min_snr) para evitar falsos saltos RV.
      - Si se combinan epocas de >1 survey distinto, agrega un piso sistematico de cero-punto
        inter-survey (1.5 km/s por defecto) en cuadratura.
      - Exige un minimo de epocas (>= 3, dof >= 2) para reportar reduced_chi2.
      - Si existen >= 6 epocas limpias con MJD y baseline > 1 dia, ejecuta un periodograma
        Lomb-Scargle RV marcado explicitamente como EXPLORATORY_ONLY.
    """
    import math
    import numpy as np

    valid: list[dict[str, Any]] = []
    rejected_low_snr = 0
    for ep in epochs:
        rv = _safe_float(ep.get("rv"))
        if rv is None:
            continue
        snr = _safe_float(ep.get("snr"))
        if snr is not None and snr < min_snr:
            rejected_low_snr += 1
            continue
        valid.append(
            {
                "survey": ep.get("survey", "UNKNOWN"),
                "obs_id": ep.get("obs_id", ""),
                "obs_date": ep.get("obs_date", ""),
                "mjd": _safe_float(ep.get("mjd")),
                "rv": rv,
                "e_rv": _safe_float(ep.get("e_rv")),
                "snr": snr,
                "teff": _safe_float(ep.get("teff")),
                "logg": _safe_float(ep.get("logg")),
            }
        )

    distinct_surveys = sorted({str(e["survey"]) for e in valid})
    multi_survey = len(distinct_surveys) > 1

    out: dict[str, Any] = {
        "n_valid_epochs": len(valid),
        "n_rejected_low_snr": rejected_low_snr,
        "min_snr_cut": min_snr,
        "surveys_used": distinct_surveys,
        "inter_survey_floor_applied": multi_survey,
        "inter_survey_floor_km_s": inter_survey_floor_km_s if multi_survey else 0.0,
        "inter_survey_floor_rationale": INTER_SURVEY_RV_FLOOR_RATIONALE if multi_survey else None,
        "min_epochs_for_chi2": int(min_epochs_for_chi2),
        "valid_epochs": valid,
        "delta_rv_max_km_s": None,
        "delta_rv_sigma": None,
        "baseline_days": None,
        "weighted_mean_rv": None,
        "reduced_chi2": None,
        "chi2_note": None,
        "lomb_scargle_rv": None,
        "summary": "0 valid public RV epochs (S/N >= 10).",
    }

    if not valid:
        return out

    rvs = np.array([e["rv"] for e in valid], dtype=float)
    raw_errs = np.array([e["e_rv"] if (e["e_rv"] is not None and e["e_rv"] > 0) else 3.0 for e in valid], dtype=float)
    # Piso sistematico inter-survey en cuadratura cuando se mezclan instrumentos distintos
    if multi_survey and inter_survey_floor_km_s > 0.0:
        errs = np.hypot(raw_errs, float(inter_survey_floor_km_s))
    else:
        errs = raw_errs

    mjds = [e["mjd"] for e in valid if e["mjd"] is not None]
    w = 1.0 / (errs ** 2)
    wmean = float(np.sum(w * rvs) / np.sum(w))
    out["weighted_mean_rv"] = round(wmean, 3)

    if len(mjds) >= 2:
        out["baseline_days"] = round(float(max(mjds) - min(mjds)), 2)

    if len(valid) >= 2:
        i_min = int(np.argmin(rvs))
        i_max = int(np.argmax(rvs))
        drv = float(rvs[i_max] - rvs[i_min])
        sig_pair = math.hypot(float(errs[i_max]), float(errs[i_min]))
        drv_sig = drv / max(sig_pair, 1e-4)
        out["delta_rv_max_km_s"] = round(drv, 3)
        out["delta_rv_sigma"] = round(drv_sig, 2)

        if len(valid) >= int(min_epochs_for_chi2):
            chi2_red = float(np.sum(((rvs - wmean) / errs) ** 2) / max(1, len(valid) - 1))
            out["reduced_chi2"] = round(chi2_red, 2)
            chi2_txt = f"chi2_red={chi2_red:.2f}"
        else:
            out["reduced_chi2"] = None
            out["chi2_note"] = f"Requires >= {min_epochs_for_chi2} valid epochs (dof >= {min_epochs_for_chi2 - 1}) for reliable chi2_red."
            chi2_txt = f"chi2_red=N/A (<{min_epochs_for_chi2} epochs)"

        # Periodograma Lomb-Scargle RV estrictamente EXPLORATORIO si hay >= 6 epocas limpias con MJD
        with_mjd = [e for e in valid if e["mjd"] is not None]
        if len(with_mjd) >= 6 and (out["baseline_days"] or 0.0) > 1.0:
            try:
                from astropy.timeseries import LombScargle

                t_arr = np.array([e["mjd"] for e in with_mjd], dtype=float)
                y_arr = np.array([e["rv"] for e in with_mjd], dtype=float)
                dy_raw = np.array([e["e_rv"] if (e["e_rv"] and e["e_rv"] > 0) else 3.0 for e in with_mjd], dtype=float)
                dy_arr = np.hypot(dy_raw, float(inter_survey_floor_km_s)) if multi_survey else dy_raw
                max_p = min(2000.0, max(10.0, 2.0 * (float(np.max(t_arr) - np.min(t_arr)))))
                ls = LombScargle(t_arr, y_arr, dy_arr)
                freqs, power = ls.autopower(minimum_frequency=1.0 / max_p, maximum_frequency=2.0)
                top_idx = np.argsort(power)[::-1][:3]
                peaks = [
                    {
                        "period_d": round(float(1.0 / freqs[idx]), 4),
                        "power": round(float(power[idx]), 4),
                        "fap": float(ls.false_alarm_probability(float(power[idx]))),
                    }
                    for idx in top_idx
                ]
                out["lomb_scargle_rv"] = {
                    "status": "EXPLORATORY_ONLY",
                    "warning": (
                        "Preliminary Lomb-Scargle periodogram on sparse archival RV epochs; "
                        "heavily subject to window aliasing and does NOT constitute a Keplerian orbit solution."
                    ),
                    "n_epochs": len(with_mjd),
                    "top3_periods": peaks,
                }
            except Exception:
                pass

        sig_label = "SIGNIFICANT (>=3 sigma)" if drv_sig >= 3.0 else "NOT significant (<3 sigma within e_RV)"
        floor_txt = f" [inter-survey floor +{inter_survey_floor_km_s:.1f} km/s]" if multi_survey else ""
        out["summary"] = (
            f"{len(valid)} valid epochs (rejected {rejected_low_snr} low-S/N){floor_txt} | "
            f"dRV_max={drv:.2f} km/s ({drv_sig:.2f} sigma, {sig_label}) | "
            f"{chi2_txt} | baseline={out['baseline_days']} d"
        )
    else:
        out["chi2_note"] = f"Requires >= {min_epochs_for_chi2} valid epochs."
        out["summary"] = (
            f"1 valid epoch (rejected {rejected_low_snr} low-S/N) | "
            f"RV={rvs[0]:.2f} +/- {errs[0]:.2f} km/s (insufficient for epoch variability)"
        )

    return out


def query_lamost_and_aliases(ra_deg: float, dec_deg: float, radius_arcsec: float = 15.0) -> dict[str, Any]:
    """
    Cosecha epocas espectroscopicas publicas multi-survey (LAMOST DR7 LRS/MRS, APOGEE DR17,
    GALAH DR3, RAVE DR6) preservando MJD, e_RV y S/N, verifica LAMOST SB1/SB2 (bloqueante)
    y recupera alias Tycho-2.
    """
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    out: dict[str, Any] = {
        "lamost_epochs": [],
        "multi_survey_rv_epochs": [],
        "rv_variability_analysis": {},
        "lamost_sb_matches": 0,
        "tycho2": None,
        "classic_aliases": [],
        "discard_hit": False,
        "discard_reasons": [],
    }
    harvested: list[dict[str, Any]] = []

    for srv in EXTRA_VIZIER_SERVERS[:2]:
        try:
            v = Vizier(columns=["**"], row_limit=20)
            v.VIZIER_SERVER = srv
            v.TIMEOUT = 18

            # 1. LAMOST DR7 LRS (baja resolucion) con fecha, MJD, e_RV y S/N
            try:
                r_lam = v.query_region(coord, radius=radius_arcsec * u.arcsec, catalog="V/156/dr7slrs")
                if r_lam and len(r_lam) and len(r_lam[0]):
                    t = r_lam[0]
                    for row in t:
                        snrs = [_safe_float(row[c]) for c in ("snrg", "snrr", "snri") if c in t.colnames]
                        snrs_ok = [s for s in snrs if s is not None]
                        best_snr = max(snrs_ok) if snrs_ok else None
                        ep_rec = {
                            "survey": "LAMOST_DR7_LRS",
                            "obs_id": str(row["ObsID"]) if "ObsID" in t.colnames else "",
                            "obs_date": str(row["Obs.Date"]) if "Obs.Date" in t.colnames else "",
                            "mjd": _safe_float(row["MJD"]) if "MJD" in t.colnames else None,
                            "rv": _safe_float(row["RV"]) if "RV" in t.colnames else None,
                            "e_rv": _safe_float(row["e_RV"]) if "e_RV" in t.colnames else None,
                            "snr": round(best_snr, 2) if best_snr is not None else None,
                            "teff": _safe_float(row["Teff"]) if "Teff" in t.colnames else None,
                            "logg": _safe_float(row["logg"]) if "logg" in t.colnames else None,
                        }
                        harvested.append(ep_rec)
                        out["lamost_epochs"].append(
                            {
                                "ObsID": ep_rec["obs_id"],
                                "ObsDate": ep_rec["obs_date"],
                                "MJD": str(ep_rec["mjd"]),
                                "Teff": str(ep_rec["teff"]),
                                "logg": str(ep_rec["logg"]),
                                "RV": str(ep_rec["rv"]),
                                "e_RV": str(ep_rec["e_rv"]),
                                "snr": str(ep_rec["snr"]),
                            }
                        )
            except Exception:
                pass

            # 2. LAMOST DR7 MRS (media resolucion, solo coadd == 1)
            try:
                r_mrs = v.query_region(coord, radius=radius_arcsec * u.arcsec, catalog="V/156/dr7mrs")
                if r_mrs and len(r_mrs) and len(r_mrs[0]):
                    t = r_mrs[0]
                    seen_obs: set[str] = set()
                    for row in t:
                        coadd_val = str(row["coadd"]).strip() if "coadd" in t.colnames else "1"
                        if coadd_val != "1":
                            continue
                        oid = str(row["ObsID"]) if "ObsID" in t.colnames else ""
                        if oid in seen_obs:
                            continue
                        rv_v = _safe_float(row["RVbr0"]) if "RVbr0" in t.colnames else None
                        erv_v = _safe_float(row["e_RVbr0"]) if "e_RVbr0" in t.colnames else None
                        if rv_v is None and "RVb0" in t.colnames:
                            rv_v = _safe_float(row["RVb0"])
                            erv_v = _safe_float(row["e_RVb0"]) if "e_RVb0" in t.colnames else None
                        if rv_v is None:
                            continue
                        seen_obs.add(oid)
                        harvested.append(
                            {
                                "survey": "LAMOST_DR7_MRS",
                                "obs_id": oid,
                                "obs_date": str(row["Obs.Date"]) if "Obs.Date" in t.colnames else "",
                                "mjd": _safe_float(row["MJD"]) if "MJD" in t.colnames else None,
                                "rv": rv_v,
                                "e_rv": erv_v,
                                "snr": _safe_float(row["snr"]) if "snr" in t.colnames else None,
                                "teff": None,
                                "logg": None,
                            }
                        )
            except Exception:
                pass

            # 3. Otros surveys RV publicos: APOGEE DR17, GALAH DR3, RAVE DR6
            extra_surveys = (
                ("APOGEE_DR17", "III/284", ("Vhelio", "HRV", "RV"), ("e_Vhelio", "e_HRV", "e_RV"), ("SNR", "S/N"), ("MJD", "JD")),
                ("GALAH_DR3", "J/MNRAS/506/150", ("RV", "rv_galah"), ("e_RV", "e_rv_galah"), ("snr_c2_iraf", "SNR"), ("MJD", "s_mjd")),
                ("RAVE_DR6", "III/283", ("HRV", "RV"), ("e_HRV", "e_RV"), ("SNR", "SNRK"), ("MJD", "ObsDate")),
            )
            for sname, cat_id, rv_cols, erv_cols, snr_cols, mjd_cols in extra_surveys:
                try:
                    rs = v.query_region(coord, radius=radius_arcsec * u.arcsec, catalog=cat_id)
                    if rs and len(rs) and len(rs[0]):
                        t = rs[0]
                        for row in t[:10]:
                            rv_v = next((_safe_float(row[c]) for c in rv_cols if c in t.colnames and _safe_float(row[c]) is not None), None)
                            if rv_v is None:
                                continue
                            erv_v = next((_safe_float(row[c]) for c in erv_cols if c in t.colnames and _safe_float(row[c]) is not None), None)
                            snr_v = next((_safe_float(row[c]) for c in snr_cols if c in t.colnames and _safe_float(row[c]) is not None), None)
                            mjd_v = next((_safe_float(row[c]) for c in mjd_cols if c in t.colnames and _safe_float(row[c]) is not None), None)
                            harvested.append(
                                {
                                    "survey": sname,
                                    "obs_id": str(row[t.colnames[0]]),
                                    "obs_date": "",
                                    "mjd": mjd_v,
                                    "rv": rv_v,
                                    "e_rv": erv_v,
                                    "snr": snr_v,
                                    "teff": None,
                                    "logg": None,
                                }
                            )
                except Exception:
                    continue

            # 4. Bloqueante LAMOST SB1/SB2
            r_sb = v.query_region(coord, radius=radius_arcsec * u.arcsec, catalog="J/ApJS/258/26")
            if r_sb and len(r_sb) and len(r_sb[0]):
                out["lamost_sb_matches"] = len(r_sb[0])
                out["discard_hit"] = True
                out["discard_reasons"].append("Catalogued in LAMOST SB1/SB2 (J/ApJS/258/26)")

            # 5. Alias Tycho-2 (con errores de movimiento propio para comparacion Tycho-2 -> DR4)
            r_tyc = v.query_region(coord, radius=radius_arcsec * u.arcsec, catalog="I/259/tyc2")
            if r_tyc and len(r_tyc) and len(r_tyc[0]):
                t_tyc = r_tyc[0]
                row = t_tyc[0]
                out["tycho2"] = {
                    "id": f"TYC {row['TYC1']}-{row['TYC2']}-{row['TYC3']}",
                    "pmRA": str(row["pmRA"]),
                    "pmDE": str(row["pmDE"]),
                    "e_pmRA": str(row["e_pmRA"]) if "e_pmRA" in t_tyc.colnames else "1.5",
                    "e_pmDE": str(row["e_pmDE"]) if "e_pmDE" in t_tyc.colnames else "1.5",
                }
            break
        except Exception:
            continue

    out["multi_survey_rv_epochs"] = harvested
    out["rv_variability_analysis"] = analyze_rv_epochs(harvested, min_snr=10.0)
    return out


def query_hgca_and_kervella_pma(ra_deg: float, dec_deg: float, radius_arcsec: float = 15.0) -> dict[str, Any]:
    """
    Capa 10 de vetting estandar: consulta los catalogos de aceleracion Hipparcos-Gaia
    (Kervella+ 2019 J/A+A/623/A72, Kervella+ 2022 J/A+A/657/A7 y Brandt 2021 HGCA J/ApJS/254/42)
    distinguiendo estrictamente OK / NO_DATA / QUERY_FAILED con backoff.
    """
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    out: dict[str, Any] = {
        "status": QUERY_STATUS_FAILED,
        "server_used": None,
        "hip_id": None,
        "kervella2019": None,
        "kervella2022": None,
        "brandt2021_hgca": None,
        "discard_hit": False,
        "discard_reasons": [],
        "error": None,
        "raw_hash": None,
    }
    last_err: Optional[str] = None
    for srv in EXTRA_VIZIER_SERVERS[:2]:
        try:
            v = Vizier(columns=["*"], row_limit=3)
            v.VIZIER_SERVER = srv
            v.TIMEOUT = 18

            # 1. Kervella+ 2019 (DR2)
            r19 = v.query_region(coord, radius=radius_arcsec * u.arcsec, catalog="J/A+A/623/A72")
            if r19 and len(r19) and len(r19[0]):
                row = r19[0][0]
                hip = str(row["HIP"]) if "HIP" in r19[0].colnames else None
                out["hip_id"] = out["hip_id"] or hip
                bin_g2 = str(row["BinG2"]).strip() if "BinG2" in r19[0].colnames else "0"
                pma_g2 = str(row["PMaG2"]).strip() if "PMaG2" in r19[0].colnames else "--"
                out["kervella2019"] = {"HIP": hip, "BinG2": bin_g2, "PMaG2": pma_g2}
                if bin_g2 == "1":
                    out["discard_hit"] = True
                    out["discard_reasons"].append(f"Kervella+2019 (J/A+A/623/A72): HIP {hip} BinG2=1 (PMa={pma_g2} sigma)")

            # 2. Kervella+ 2022 (EDR3)
            r22 = v.query_region(coord, radius=radius_arcsec * u.arcsec, catalog="J/A+A/657/A7")
            if r22 and len(r22) and len(r22[0]):
                row = r22[0][0]
                hip = str(row["HIP"]) if "HIP" in r22[0].colnames else None
                out["hip_id"] = out["hip_id"] or hip
                bin_eg3 = str(row["BinH2EG3b"]).strip() if "BinH2EG3b" in r22[0].colnames else (str(row["BinG3"]).strip() if "BinG3" in r22[0].colnames else "0")
                snr_eg3 = str(row["snrPMaH2EG3b"]).strip() if "snrPMaH2EG3b" in r22[0].colnames else (str(row["snrPMaG3"]).strip() if "snrPMaG3" in r22[0].colnames else "--")
                out["kervella2022"] = {"HIP": hip, "BinEDR3": bin_eg3, "snrPMa": snr_eg3}
                if bin_eg3 == "1":
                    out["discard_hit"] = True
                    out["discard_reasons"].append(f"Kervella+2022 (J/A+A/657/A7): HIP {hip} BinEDR3=1 (SNR={snr_eg3} sigma)")

            # 3. Brandt 2021 HGCA (EDR3)
            r_hgca = v.query_region(coord, radius=radius_arcsec * u.arcsec, catalog="J/ApJS/254/42")
            if r_hgca and len(r_hgca) and len(r_hgca[0]):
                row = r_hgca[0][0]
                hip = str(row["HIP"]) if "HIP" in r_hgca[0].colnames else None
                out["hip_id"] = out["hip_id"] or hip
                chi2_val = None
                try:
                    chi2_val = float(row["chi2"])
                except Exception:
                    pass
                out["brandt2021_hgca"] = {"HIP": hip, "chi2": chi2_val}
                if chi2_val is not None and chi2_val >= 11.8:
                    out["discard_hit"] = True
                    out["discard_reasons"].append(f"Brandt+2021 HGCA (J/ApJS/254/42): HIP {hip} chi2={chi2_val:.1f} (>3 sigma)")

            out["server_used"] = srv
            has_any = any(out[k] is not None for k in ("kervella2019", "kervella2022", "brandt2021_hgca"))
            out["status"] = QUERY_STATUS_OK if has_any else QUERY_STATUS_NO_DATA
            out["raw_hash"] = sha256_payload(
                {"k19": out["kervella2019"], "k22": out["kervella2022"], "hgca": out["brandt2021_hgca"]}
            )
            break
        except Exception as exc:
            last_err = f"{srv}: {exc}"
            continue
    if out["server_used"] is None:
        out["status"] = QUERY_STATUS_FAILED
        out["error"] = last_err or "HGCA/Kervella VizieR query failed"
    return out


def query_arxiv_mentions(names: list[str]) -> dict[str, Any]:
    """Busca menciones previas en arXiv API con backoff, distinguiendo OK / NO_DATA / QUERY_FAILED."""
    clean_names = [n.strip() for n in names if n and len(n.strip()) >= 4]
    if not clean_names:
        return {"status": QUERY_STATUS_NO_DATA, "queried": [], "entries": 0, "error": None, "attempts": 0, "raw_hash": None}
    q = " OR ".join(f'all:"{n}"' if " " in n else f"all:{n}" for n in clean_names[:3])

    def _fetch() -> requests.Response:
        resp = requests.get(
            "https://export.arxiv.org/api/query",
            params={"search_query": q, "max_results": 5},
            timeout=15,
            headers={"User-Agent": "PochoAstroPipeline/2.4"},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"arXiv HTTP {resp.status_code}")
        return resp

    qres = retry_remote_query(_fetch, is_empty=lambda r: r.text.count("<entry>") == 0, max_attempts=3, delays=(1.0, 2.0, 4.0))
    if qres["status"] == QUERY_STATUS_FAILED:
        return {
            "status": QUERY_STATUS_FAILED,
            "queried": clean_names[:3],
            "entries": None,
            "error": qres["error"],
            "attempts": qres["attempts"],
            "raw_hash": None,
        }
    resp = qres["data"]
    n_entries = resp.text.count("<entry>")
    return {
        "status": QUERY_STATUS_OK if n_entries > 0 else QUERY_STATUS_NO_DATA,
        "queried": clean_names[:3],
        "entries": n_entries,
        "error": None,
        "attempts": qres["attempts"],
        "raw_hash": sha256_payload(resp.text),
    }


def query_tess_photometric_vet(
    ra_deg: float,
    dec_deg: float,
    tic_id: Optional[str | int] = None,
    save_fig_path: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Auditor fotometrico TESS estandar (cero .fits permanentes):
      - Resuelve TIC ID automaticamente por coordenadas si no fue provisto.
      - Descarga en tempdir el mejor sector SPOC/QLP disponible.
      - Ejecuta pre-whitening Lomb-Scargle de 5 frecuencias (0.08 - 24 c/d),
        asimetria par/impar, skewness y conteo de frecuencias independientes vs armonicos.
      - Clasifica: NO_TESS_DATA, QUIET_OR_LOW_AMP, PULSATING_HYBRID_GDOR_DSCT,
        PULSATING_MULTI_FREQ, ECLIPSING_BINARY_LIKE, ELLIPSOIDAL_OR_BINARY_LIKE o PERIODIC_VARIABLE.
    """
    import tempfile
    import numpy as np
    from astropy.timeseries import LombScargle

    out: dict[str, Any] = {
        "tic_id": str(tic_id) if tic_id else None,
        "tic_meta": {},
        "lc_products": 0,
        "classification": "NO_TESS_DATA",
        "sector_used": None,
        "top5_peaks": [],
        "skewness": None,
        "odd_even_ratio": None,
        "indep_sig_freqs": 0,
        "harmonic_sig_freqs": 0,
        "figure_path": None,
        "error": None,
    }

    # 1. Resolver TIC ID si no vino provisto
    if not out["tic_id"]:
        try:
            from astroquery.mast import Catalogs

            coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
            tic_tbl = Catalogs.query_region(coord, radius=10 * u.arcsec, catalog="TIC")
            if tic_tbl is not None and len(tic_tbl) > 0:
                row = tic_tbl[0]
                out["tic_id"] = str(row["ID"]).strip()
                out["tic_meta"] = {
                    k: str(row[k])
                    for k in ("ID", "Tmag", "Teff", "logg", "rad", "mass", "contratio")
                    if k in tic_tbl.colnames
                }
        except Exception as exc:
            out["error"] = f"TIC lookup error: {exc}"
            return out

    if not out["tic_id"]:
        return out

    # 2. Analizar curva de luz efimera (SPOC preferido, fallback QLP) con timeout acotado
    try:
        from astroquery.mast import conf as mast_conf
        import lightkurve as lk

        mast_conf.timeout = 20
        sr = lk.search_lightcurve(f"TIC {out['tic_id']}", mission="TESS")
        out["lc_products"] = int(len(sr))
        if len(sr) == 0:
            return out

        spoc_idx = [i for i in range(len(sr)) if "SPOC" in str(sr.author[i]).upper()]
        chosen = sr[spoc_idx[-1]] if spoc_idx else sr[0]
        with tempfile.TemporaryDirectory() as td:
            lc = chosen.download(download_dir=td)
            lc = lc.remove_nans().normalize().remove_outliers(sigma=5.0)
            t = np.asarray(lc.time.value, dtype=float)
            f = np.asarray(lc.flux.value, dtype=float)
            ok = np.isfinite(t) & np.isfinite(f)
            t, f = t[ok], f[ok]
            if len(t) < 200:
                return out

        out["sector_used"] = f"{chosen.mission[0]} ({chosen.author[0]})"
        resid = f - np.median(f)
        ls0 = LombScargle(t, resid)
        freqs_grid, pow0 = ls0.autopower(minimum_frequency=1.0 / 12.0, maximum_frequency=24.0)
        peaks: list[dict[str, Any]] = []
        cur = resid.copy()
        for _ in range(5):
            ls_k = LombScargle(t, cur)
            pw = ls_k.power(freqs_grid)
            bi = int(np.argmax(pw))
            f_pk = float(freqs_grid[bi])
            p_pk = float(pw[bi])
            fap_pk = float(ls_k.false_alarm_probability(p_pk))
            model_k = ls_k.model(t, f_pk)
            amp_k = float(0.5 * (np.max(model_k) - np.min(model_k)))
            peaks.append(
                {
                    "freq_cd": round(f_pk, 5),
                    "period_d": round(1.0 / f_pk, 5),
                    "power": round(p_pk, 4),
                    "amp_ppt": round(amp_k * 1000.0, 3),
                    "fap": fap_pk,
                }
            )
            cur = cur - model_k

        f1 = peaks[0]["freq_cd"]
        p1 = 1.0 / max(f1, 1e-6)
        t0 = t[int(np.argmin(f))]
        ph2 = ((t - t0) / (2.0 * p1)) % 1.0
        m0 = (ph2 < 0.08) | (ph2 > 0.92)
        m5 = (ph2 > 0.42) & (ph2 < 0.58)
        d_even = float(1.0 - np.median(f[m0])) if np.any(m0) else 0.0
        d_odd = float(1.0 - np.median(f[m5])) if np.any(m5) else 0.0
        odd_even_diff = abs(d_even - d_odd) / max(abs(d_even), abs(d_odd), 1e-6)
        skew = float(np.mean(((f - np.mean(f)) / max(np.std(f), 1e-6)) ** 3))

        indep_sig = 0
        harm_sig = 0
        sig_freqs: list[float] = []
        if peaks[0]["fap"] < 1e-5 and peaks[0]["amp_ppt"] >= 0.3:
            sig_freqs.append(f1)
        for pk in peaks[1:]:
            if pk["fap"] < 1e-5 and pk["amp_ppt"] >= 0.3:
                ratio = pk["freq_cd"] / max(f1, 1e-6)
                if any(abs(ratio - h) < 0.04 for h in (0.5, 2.0, 3.0, 1.5)):
                    harm_sig += 1
                else:
                    indep_sig += 1
                    sig_freqs.append(pk["freq_cd"])

        has_gmode = any(0.3 <= fr <= 5.0 for fr in sig_freqs)
        has_pmode = any(fr > 5.0 for fr in sig_freqs)

        if not sig_freqs:
            t_class = "QUIET_OR_LOW_AMP"
        elif skew < -1.0 and harm_sig >= 1:
            t_class = "ECLIPSING_BINARY_LIKE"
        elif has_gmode and has_pmode and indep_sig >= 2:
            t_class = "PULSATING_HYBRID_GDOR_DSCT"
        elif indep_sig >= 2:
            t_class = "PULSATING_MULTI_FREQ"
        elif odd_even_diff > 0.15 and harm_sig >= 1:
            t_class = "ELLIPSOIDAL_OR_BINARY_LIKE"
        else:
            t_class = "PERIODIC_VARIABLE"

        out.update(
            {
                "classification": t_class,
                "top5_peaks": peaks,
                "skewness": round(skew, 3),
                "odd_even_ratio": round(odd_even_diff, 3),
                "indep_sig_freqs": indep_sig,
                "harmonic_sig_freqs": harm_sig,
            }
        )

        # Guardar figura diagnostica 3-paneles si hay variabilidad significativa
        if save_fig_path is not None and sig_freqs:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plt.style.use("dark_background")
            fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.5), dpi=140)
            fig.patch.set_facecolor("#0d1117")
            for ax in axes:
                ax.set_facecolor("#161b22")
            fig.suptitle(
                f"TIC {out['tic_id']} -- TESS Photometric Audit | {t_class}",
                fontsize=10.5,
                fontweight="bold",
                color="#58a6ff",
            )
            axes[0].plot(t - t[0], (f - 1.0) * 1000.0, ".", ms=1.4, color="#79c0ff", alpha=0.6)
            axes[0].set_title(f"Normalized Light Curve: {out['sector_used']}", fontsize=9)
            axes[0].set_ylabel("Delta Flux [ppt]", fontsize=8)
            axes[0].grid(True, alpha=0.25)

            bins = np.linspace(0, 1, 61)
            bx, by = [], []
            for j in range(len(bins) - 1):
                m = (ph2 >= bins[j]) & (ph2 < bins[j + 1])
                if np.sum(m) >= 3:
                    bx.append(0.5 * (bins[j] + bins[j + 1]))
                    by.append(np.median((f[m] - 1.0) * 1000.0))
            axes[1].plot(ph2, (f - 1.0) * 1000.0, ".", ms=1.1, color="#6e7681", alpha=0.3)
            axes[1].plot(bx, by, "-o", ms=2.8, lw=1.4, color="#ffd966")
            axes[1].set_title(f"Folded 2*P1 = {2*p1:.5f} d (skew={out['skewness']}, odd/even={out['odd_even_ratio']})", fontsize=9)
            axes[1].set_ylabel("Delta Flux [ppt]", fontsize=8)
            axes[1].grid(True, alpha=0.25)

            axes[2].plot(freqs_grid, pow0, lw=1.0, color="#3fb950")
            for k, pk in enumerate(peaks[:4]):
                axes[2].axvline(pk["freq_cd"], color="#f85149" if k == 0 else "#d29922", ls="--", lw=0.8, alpha=0.7)
            axes[2].set_title("Lomb-Scargle Spectrum (0.08 - 24 c/d)", fontsize=9)
            axes[2].set_xlabel("Frequency [cycles/day]", fontsize=8)
            axes[2].set_ylabel("LS Power", fontsize=8)
            axes[2].grid(True, alpha=0.25)

            plt.tight_layout(rect=[0, 0, 1, 0.96])
            save_fig_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(save_fig_path), dpi=140)
            plt.close(fig)
            out["figure_path"] = str(save_fig_path)
    except Exception as exc:
        out["error"] = str(exc)

    return out


def run_standard_candidate_vetting(
    target_id: str,
    source: str,
    ra_deg: float,
    dec_deg: float,
    mag: Optional[float] = None,
    signal_type: str = "astrometric_anomaly",
    gaia_source_id: Optional[int | str] = None,
    tic_id: Optional[str | int] = None,
    auto_create_hallazgo: bool = True,
    run_tess_photometry: bool = True,
    db_path: Path | str = config.DB_PATH,
    progress_callback: Any = None,
) -> dict[str, Any]:
    """
    Pipeline estandar completo de verificacion (protocolo unificado TYC 1477 + CD-34 111)
    aplicable a cualquier candidato destacado de Plan A, Plan B, Deep-Gaia o Plan C:
      1. Gaia DR4 vecinas <10\" + chequeo de companeras co-moviles vs blends + IPD
      2. Gaia DR3 (por ID o fallback espacial <3\") -> dPM(DR3->DR4) + Teff/logg/R + 21 tablas NSS/Vari
      3. LAMOST DR7 + LAMOST SB1/SB2 + Tycho-2
      4. SIMBAD TAP indexado + bibcodes + VizieR (SB9, WDS, VSX) + ExoFOP-TESS
      5. Fotometria TESS multi-frecuencia (pre-whitening 0.08-24 c/d, dSct/gDor vs EB) + arXiv
    Si resulta NO_PRIOR_HIT y auto_create_hallazgo=True, promueve automaticamente a:
      - findings/aaaammdd_<objeto>.md (estado inicial: SIN_VERIFICAR)
      - output/aaaammdd_<objeto>/ (deep_vet_audit.json, optical_cutout.png, sim3d_preview.png, tess_photometric_audit.png)
    """
    from datetime import datetime

    def _emit(msg: str) -> None:
        if progress_callback is not None:
            try:
                progress_callback(msg)
            except Exception:
                pass

    # 1. Gaia DR4 isolation + co-moving + IPD + DR3->DR4 PMa + Teff/R + 21 NSS/Vari tables
    _emit(f"[AUDIT 1/6] {target_id}: Gaia DR4/DR3 + 21 tablas NSS/Variabilidad...")
    gaia_vet = query_gaia_deep_isolation_and_nss(ra_deg, dec_deg, gaia_source_id=gaia_source_id)

    # Corte temprano si Gaia ya confirmo blend visual o entrada en NSS/DR3 (acelera x10 los descartes)
    early_gaia_discard = bool(gaia_vet.get("close_blend_detected") or gaia_vet.get("discard_hit"))

    tess_vet: dict[str, Any] = {"classification": "SKIPPED", "tic_id": str(tic_id) if tic_id else None}
    resolved_tic = str(tic_id) if tic_id else None
    lamost_vet: dict[str, Any] = {"lamost_epochs": [], "rv_variability_analysis": {}, "tycho2": None, "discard_hit": False, "discard_reasons": []}
    hgca_vet: dict[str, Any] = {"status": "SKIPPED_EARLY_DISCARD", "discard_hit": False, "discard_reasons": []}
    blocking: dict[str, Any] = {
        "discard_reasons": [],
        "simbad": {"status": "SKIPPED_EARLY_DISCARD", "by_coords": []},
        "vizier": {"status": "SKIPPED_EARLY_DISCARD", "server_used": "skipped"},
        "exofop": {"status": "SKIPPED_EARLY_DISCARD"},
    }
    alias = None
    best_alias = None

    if not early_gaia_discard:
        # 2. LAMOST DR7 / MRS / APOGEE / GALAH / RAVE + Tycho-2 alias
        _emit(f"[AUDIT 2/6] {target_id}: Surveys RV (LAMOST/APOGEE/GALAH/RAVE) + Tycho-2...")
        lamost_vet = query_lamost_and_aliases(ra_deg, dec_deg)
        alias = lamost_vet["tycho2"]["id"] if lamost_vet.get("tycho2") else None

        # 3. Capa 10: Kervella+2019/2022 y Brandt 2021 HGCA (aceleradores Hipparcos-Gaia ya publicados)
        _emit(f"[AUDIT 3/6] {target_id}: Kervella+19/22 + Brandt HGCA...")
        hgca_vet = query_hgca_and_kervella_pma(ra_deg, dec_deg)

        # 4. SIMBAD (TAP indexado + bibcodes) + VizieR (SB9/WDS/VSX) + ExoFOP-TESS
        _emit(f"[AUDIT 4/6] {target_id}: SIMBAD + VizieR (SB9/WDS/VSX) + ExoFOP-TESS...")
        if not resolved_tic:
            try:
                from astroquery.mast import Catalogs

                coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
                tic_tbl = Catalogs.query_region(coord, radius=10 * u.arcsec, catalog="TIC")
                if tic_tbl is not None and len(tic_tbl) > 0:
                    resolved_tic = str(tic_tbl[0]["ID"]).strip()
            except Exception:
                pass

        blocking = run_full_blocking_audit(
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            object_name=alias or target_id,
            tic_id=resolved_tic,
        )
        simbad_main = (
            blocking.get("simbad", {}).get("by_coords", [{}])[0].get("main_id")
            if blocking.get("simbad", {}).get("by_coords")
            else None
        )
        best_alias = alias or (simbad_main if simbad_main and not str(simbad_main).startswith("Gaia") else None)

    all_reasons = (
        list(gaia_vet.get("discard_reasons", []))
        + list(lamost_vet.get("discard_reasons", []))
        + list(hgca_vet.get("discard_reasons", []))
        + list(blocking.get("discard_reasons", []))
    )

    # Guardia de integridad estricta: un fallo de red (QUERY_FAILED) NUNCA cuenta como evidencia negativa.
    incomplete_reasons: list[str] = []
    if not early_gaia_discard:
        if gaia_vet.get("status") == QUERY_STATUS_FAILED or gaia_vet.get("error"):
            incomplete_reasons.append(f"Gaia TAP QUERY_FAILED: {gaia_vet.get('error')}")
        if gaia_vet.get("nss_failed_tables"):
            incomplete_reasons.append(f"Gaia NSS QUERY_FAILED ({len(gaia_vet['nss_failed_tables'])} tables unreachable)")
        if blocking.get("simbad", {}).get("status") == QUERY_STATUS_FAILED or blocking.get("simbad", {}).get("error"):
            incomplete_reasons.append(f"SIMBAD QUERY_FAILED: {blocking.get('simbad', {}).get('error')}")
        if blocking.get("vizier", {}).get("status") == QUERY_STATUS_FAILED or not blocking.get("vizier", {}).get("server_used"):
            incomplete_reasons.append(f"VizieR QUERY_FAILED: {blocking.get('vizier', {}).get('failed_catalogs')}")
        if hgca_vet.get("status") == QUERY_STATUS_FAILED:
            incomplete_reasons.append(f"HGCA/Kervella QUERY_FAILED: {hgca_vet.get('error')}")
        if resolved_tic and blocking.get("exofop", {}).get("status") == QUERY_STATUS_FAILED:
            incomplete_reasons.append(f"ExoFOP-TESS QUERY_FAILED: {blocking.get('exofop', {}).get('error')}")

    arxiv_res: dict[str, Any] = {"status": QUERY_STATUS_NO_DATA, "entries": None, "skipped": True}
    if gaia_vet.get("close_blend_detected"):
        verdict = "BLENDED_NEIGHBOR"
    elif all_reasons:
        verdict = "KNOWN_OBJECT"
    elif incomplete_reasons:
        verdict = "AUDIT_INCOMPLETE"
        all_reasons.extend(incomplete_reasons)
    else:
        # Ultima capa bloqueante antes de aprobar: arXiv preprints
        _emit(f"[AUDIT 5/6] {target_id}: Buscando menciones previas en arXiv...")
        arxiv_res = query_arxiv_mentions(
            [best_alias or "", str(gaia_vet.get("gaia_source_id") or ""), f"TIC {resolved_tic}" if resolved_tic else ""]
        )
        if arxiv_res.get("status") == QUERY_STATUS_FAILED:
            incomplete_reasons.append(f"arXiv QUERY_FAILED: {arxiv_res.get('error')}")
            all_reasons.extend(incomplete_reasons)
            verdict = "AUDIT_INCOMPLETE"
        elif arxiv_res.get("entries") and int(arxiv_res["entries"]) > 0:
            all_reasons.append(f"arXiv: {arxiv_res['entries']} preprint mention(s) for {arxiv_res.get('queried')}")
            verdict = "KNOWN_OBJECT"
        else:
            verdict = "NO_PRIOR_HIT"

    # Comparacion astrometrica estructurada (DR4 interna + DR3->DR4 nominal/conservador + Tycho-2->DR4)
    gaia_vet["astrometric_comparison"] = build_astrometric_comparison(gaia_vet, lamost_vet.get("tycho2"))

    # Percentiles de campo + chequeo DataLink SOLO si aprobo todas las capas bloqueantes (NO_PRIOR_HIT)
    field_pct: dict[str, Any] = {"status": "SKIPPED", "n_control": 0, "percentiles": {}}
    if verdict == "NO_PRIOR_HIT":
        _emit(f"[AUDIT 6/6] {target_id}: NO_PRIOR_HIT! Generando percentiles, TESS, cutout y 3D 300 DPI...")
        if gaia_vet.get("gaia_source_id"):
            gaia_vet["dr4_datalink_epoch_rv"] = query_gaia_dr4_datalink_epoch_rv(gaia_vet["gaia_source_id"])
        dr4_s = gaia_vet.get("dr4_summary", {})
        dr4_r = gaia_vet.get("dr4_all_source_rvs", {})
        dr4_a = gaia_vet.get("dr4_ap_rvs", {})
        dr3_a = gaia_vet.get("dr3_astrophysical", {})
        field_pct = compute_field_variability_percentiles(
            ra_deg,
            dec_deg,
            grvs_mag=_safe_float(dr4_s.get("grvs_mag")),
            gmag=_safe_float(dr4_s.get("gmag")),
            teff=_safe_float(dr4_a.get("teff_gspspec_calib")) or _safe_float(dr3_a.get("teff_gspphot")),
            logg=_safe_float(dr4_a.get("logg_gspspec_calib")) or _safe_float(dr3_a.get("logg_gspphot")),
            bp_rp=_safe_float(dr4_s.get("bp_rp")),
            target_ruwe=_safe_float(dr4_s.get("ruwe")),
            target_rv_gof=_safe_float(dr4_s.get("rv_renormalised_gof")),
            target_rv_uwe=_safe_float(dr4_r.get("rv_uwe_robust")),
            source_id_exclude=gaia_vet.get("gaia_source_id"),
        )
    gaia_vet["field_control_percentiles"] = field_pct

    # Solo crear carpeta output/ y correr fotometria TESS si aprobo TODAS las capas bloqueantes (NO_PRIOR_HIT)
    day = datetime.now().strftime("%Y%m%d")
    out_dir: Optional[Path] = None
    if verdict == "NO_PRIOR_HIT":
        if auto_create_hallazgo:
            out_dir = config.get_object_output_dir(target_id, alias=best_alias, date_str=day)
        if run_tess_photometry:
            tess_fig = (out_dir / "tess_photometric_audit.png") if out_dir else None
            tess_vet = query_tess_photometric_vet(ra_deg, dec_deg, tic_id=resolved_tic, save_fig_path=tess_fig)

    # Provenance completo por corrida (fecha UTC, versiones, ADQL, semilla, hashes SHA-256)
    all_adql = list(gaia_vet.get("adql_queries", [])) + list(field_pct.get("adql_queries", []))
    raw_hashes = dict(gaia_vet.get("raw_hashes", {}))
    if field_pct.get("raw_hash"):
        raw_hashes["field_control_percentiles"] = field_pct["raw_hash"]
    if blocking.get("simbad", {}).get("raw_hash"):
        raw_hashes["simbad"] = blocking["simbad"]["raw_hash"]
    if blocking.get("vizier", {}).get("raw_hash"):
        raw_hashes["vizier"] = blocking["vizier"]["raw_hash"]
    if blocking.get("exofop", {}).get("raw_hash"):
        raw_hashes["exofop"] = blocking["exofop"]["raw_hash"]
    if hgca_vet.get("raw_hash"):
        raw_hashes["hgca_kervella"] = hgca_vet["raw_hash"]
    if arxiv_res.get("raw_hash"):
        raw_hashes["arxiv"] = arxiv_res["raw_hash"]

    provenance = collect_environment_provenance(
        seed=DEFAULT_RANDOM_SEED,
        adql_queries=all_adql,
        raw_response_hashes=raw_hashes,
    )

    full_report = {
        "target_id": target_id,
        "alias": best_alias,
        "tic_id": resolved_tic,
        "source": source,
        "signal_type": signal_type,
        "ra_deg": ra_deg,
        "dec_deg": dec_deg,
        "mag": mag,
        "verdict": verdict,
        "discard_reasons": all_reasons,
        "gaia_deep": gaia_vet,
        "field_control_percentiles": field_pct,
        "lamost_and_tycho": lamost_vet,
        "hgca_and_kervella": hgca_vet,
        "blocking_catalogs": blocking,
        "tess_photometry": tess_vet,
        "arxiv": arxiv_res,
        "provenance": provenance,
        "hallazgo_md": None,
        "latex_macros_tex": None,
        "output_dir": str(out_dir) if out_dir else None,
    }

    if verdict == "NO_PRIOR_HIT" and auto_create_hallazgo and out_dir is not None:
        audit_json = out_dir / "deep_vet_audit.json"
        audit_json.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

        try:
            from utils.latex_macros import generate_latex_macros

            tex_path = generate_latex_macros(full_report, out_tex_path=out_dir / "metrics_macros.tex")
            full_report["latex_macros_tex"] = str(tex_path)
        except Exception as exc:
            logger.warning("[WARN] No se pudo generar metrics_macros.tex para %s: %s", target_id, exc)

        cut_res = download_optical_cutout(
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            out_png=out_dir / "optical_cutout.png",
            title=f"{best_alias or target_id} (2' x 2' Optical Cutout, r = 8\")",
        )
        full_report["cutout"] = cut_res

        md_path = write_hallazgo_dossier(full_report, out_dir=out_dir, date_str=day, db_path=db_path)
        full_report["hallazgo_md"] = str(md_path)

        try:
            from utils import sim3d_renderer
            import db as _db

            cand_row = _db.get_candidate_by_target_id(target_id, db_path=db_path)
            h_txt = md_path.read_text(encoding="utf-8", errors="ignore")
            spec_3d = sim3d_renderer.classify_system_profile(
                candidate=cand_row,
                audit_report=full_report,
                hallazgo_text=h_txt,
                output_dir=out_dir,
            )
            sim3d_renderer.render_adaptive_3d_preview(spec_3d, save_png=out_dir / "sim3d_preview.png", dpi=300)
            from utils.sim3d_html import generate_stellar_lab_html

            html_3d = generate_stellar_lab_html(
                spec_3d,
                out_dir / "sim3d_interactive.html",
                audit_report=full_report,
                output_dir=out_dir,
            )
            full_report["sim3d_interactive_html"] = str(html_3d)
        except Exception as exc:
            logger.warning("[WARN] No se pudo generar sim3d_preview/html para %s: %s", target_id, exc)

        # Exportacion local del paquete Skydex (solo disco local, NUNCA abre PR automatico)
        if getattr(config, "SKYDEX_AUTO_EXPORT", True):
            try:
                from utils.skydex_exporter import export_skydex_package
                import db as _db

                cand_row = _db.get_candidate_by_target_id(target_id, db_path=db_path)
                h_txt = md_path.read_text(encoding="utf-8", errors="ignore")
                sky_res = export_skydex_package(
                    full_report,
                    out_dir=out_dir,
                    hallazgo_text=h_txt,
                    candidate=cand_row,
                    discoverer=getattr(config, "SKYDEX_DISCOVERER", None),
                )
                full_report["skydex_package"] = sky_res
            except Exception as exc:
                logger.warning("[WARN] No se pudo generar skydex_package para %s: %s", target_id, exc)

        # Registro estandar automatico de Datasets & DOIs (MAST / IPAC / Archival)
        try:
            from utils.dataset_provenance import save_dataset_provenance, upsert_provenance_in_markdown

            h_txt_prov = md_path.read_text(encoding="utf-8", errors="ignore")
            ds_prov = save_dataset_provenance(full_report, out_dir=out_dir, hallazgo_text=h_txt_prov)
            upsert_provenance_in_markdown(md_path, ds_prov)
            full_report["dataset_provenance"] = {
                "json_path": ds_prov.get("json_path"),
                "n_datasets": ds_prov.get("n_datasets"),
                "mast_dois": ds_prov.get("mast_dois"),
                "ipac_dois": ds_prov.get("ipac_dois"),
            }
        except Exception as exc:
            logger.warning("[WARN] No se pudo generar dataset_provenance.json para %s: %s", target_id, exc)

        # Actualizar catalogo DOCX maestro (<= 1 carilla por finding, creado una vez y actualizado siempre)
        try:
            from utils.docx_catalog import update_findings_docx

            docx_res = update_findings_docx(db_path=db_path)
            full_report["findings_docx"] = docx_res.get("path")
        except Exception as exc:
            logger.warning("[WARN] No se pudo actualizar pocho_findings_catalog.docx: %s", exc)

        # Persistir deep_vet_audit.json completo con todas las rutas y resultados finales
        audit_json.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")

    return full_report


def write_hallazgo_dossier(
    report: dict[str, Any],
    out_dir: Path,
    date_str: str,
    db_path: Path | str = config.DB_PATH,
) -> Path:
    """Genera automaticamente el dossier Markdown en findings/ y lo registra como SIN_VERIFICAR."""
    import db as _db
    from utils.net import build_external_links, ra_dec_to_sexagesimal

    config.FINDINGS_DIR.mkdir(parents=True, exist_ok=True)
    md_filename = f"{out_dir.name}.md"
    md_path = config.FINDINGS_DIR / md_filename

    tid = report["target_id"]
    alias = report.get("alias")
    tic_id = report.get("tic_id")
    ra = float(report["ra_deg"])
    dec = float(report["dec_deg"])
    ra_sex, dec_sex = ra_dec_to_sexagesimal(ra, dec)
    links = build_external_links(tid, ra, dec, report["source"])

    g_deep = report.get("gaia_deep", {})
    dr4 = g_deep.get("dr4_summary", {})
    dr4_rvs = g_deep.get("dr4_all_source_rvs", {})
    dr4_ap = g_deep.get("dr4_ap_rvs", {})
    dr3 = g_deep.get("dr3_summary", {})
    dr3_ap = g_deep.get("dr3_astrophysical", {})
    comov = g_deep.get("co_moving_companions", [])
    lam = report.get("lamost_and_tycho", {})
    rv_ana = lam.get("rv_variability_analysis", {})
    blk = report.get("blocking_catalogs", {})
    sim = blk.get("simbad", {})
    viz = blk.get("vizier", {})
    tess_p = report.get("tess_photometry", {})
    ax_res = report.get("arxiv", {})

    fcp = report.get("field_control_percentiles", g_deep.get("field_control_percentiles", {})) or {}
    pcts = fcp.get("percentiles", {}) or {}
    astrom_cmp = g_deep.get("astrometric_comparison", {}) or {}
    tyc_cmp = astrom_cmp.get("tycho2_to_dr4", {}) or {}
    dl_rv = g_deep.get("dr4_datalink_epoch_rv", {}) or {}
    from utils.taxonomy import classify_celestial_taxonomy

    tax = classify_celestial_taxonomy(audit_report=report)
    tags_md = " ".join(f"`[{t}]`" for t in tax["traits"])
    title_name = f"{alias} / {tid}" if alias else tid
    lines = [
        f"# Dossier de Finding -- {title_name}",
        "",
        f"**Fecha de deteccion:** {date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}",
        f"**Software:** Pocho v{POCHO_VERSION} (Vetting Estandar Multi-Mision de 10 Capas)",
        f"**Identificador principal:** `{tid}`" + (f" (`{alias}`)" if alias else "") + (f" / `TIC {tic_id}`" if tic_id else ""),
        f"**Fuente / Tipo de senal:** `{report['source']}` / `{report['signal_type']}`",
        f"**Categoria / Subcategoria:** `{tax['category_label']}` > `{tax['subcategory']}`",
        f"**Particularidades:** {tags_md or '`[N/A]`'}",
        "**Estado del hallazgo:** `[SIN_VERIFICAR]`",
        "",
        "---",
        "",
        "## 1. Coordenadas y Propiedades Basicas",
        "",
        "| Campo | Valor |",
        "|---|---|",
        f"| **Target ID** | `{tid}` |",
        f"| **Alias / TIC** | `{alias or 'N/A'}` / `TIC {tic_id or 'N/A'}` |",
        f"| **RA / Dec (grados)** | `{ra:.5f} deg` / `{dec:+.5f} deg` |",
        f"| **RA / Dec (sexagesimal)** | `{ra_sex}` / `{dec_sex}` |",
        f"| **Magnitud** | `{report.get('mag')}` |",
        f"| **Parametros DR4 GSP-Spec (Teff / logg / [M/H])** | `{dr4_ap.get('teff_gspspec_calib', 'N/A')} K` / `{dr4_ap.get('logg_gspspec_calib', 'N/A')}` / `{dr4_ap.get('mh_gspspec_calib', 'N/A')}` |",
        f"| **Parametros DR3 GSP-Phot (Teff / logg / R)** | `{dr3_ap.get('teff_gspphot', 'N/A')} K` / `{dr3_ap.get('logg_gspphot', 'N/A')}` / `{dr3_ap.get('radius_gspphot', 'N/A')} R_sun` |",
        f"| **PSF (IPD amp / high GOF)** | `{g_deep.get('ipd_amp')}` / `{g_deep.get('ipd_hi')}%` |",
        f"| **Vecinas Gaia DR4 (< 10\") / Co-moviles** | `{max(0, len(g_deep.get('neighbors_10arcsec', [])) - 1)}` vecinas | `{len(comov)}` companera(s) co-movil(es) |",
        "",
        "## 2. Evidencia Gaia DR4 (Primaria), Percentiles de Campo, Espectroscopia y Fotometria TESS",
        "",
        f"- **Astrometria interna Gaia DR4 (evidencia primaria, 66m autoconsistente):** `G = {dr4.get('gmag')}`, `BP-RP = {dr4.get('bp_rp')}`, `parallax = {dr4.get('parallax')} mas`, `RUWE = {dr4.get('ruwe')}`, `excess_noise = {dr4.get('astrometric_excess_noise')} mas`, `gof_al = {dr4.get('astrometric_gof_al')} sigma` (`n_good_obs_al = {dr4.get('astrometric_n_good_obs_al')}`, `matched_transits = {dr4.get('astrometric_matched_transits')}`, PSF `ipd_amp = {g_deep.get('ipd_amp')}`, `ipd_hi = {g_deep.get('ipd_hi')}%`).",
        f"- **Percentiles en muestra de control del mismo campo (`status={fcp.get('status')}`, `N={fcp.get('n_control')}`, `{fcp.get('matching_strategy')}`):** `RUWE` p=`{pcts.get('ruwe', {}).get('percentile')}%`, `rv_renormalised_gof` p=`{pcts.get('rv_renormalised_gof', {}).get('percentile')}%`, `rv_uwe` p=`{pcts.get('rv_uwe', {}).get('percentile')}%`.",
        f"- **Gaia DR4 RVS (`all_source_rvs`, estadisticos agregados):** `RV = {dr4.get('radial_velocity')} +/- {dr4.get('radial_velocity_error')} km/s` (`n = {dr4.get('rv_nb_transits')}`, `duration = {dr4_rvs.get('rv_time_duration', 'N/A')} d`, `rv_min..rv_max = {dr4_rvs.get('rv_min_robust', 'N/A')}..{dr4_rvs.get('rv_max_robust', 'N/A')} km/s`, `amp_robust = {dr4_rvs.get('rv_amplitude_robust', dr3.get('rv_amp_robust'))} km/s`, `mean_err = {dr4_rvs.get('rv_mean_of_errors_robust', 'N/A')} km/s`, `rv_uwe = {dr4_rvs.get('rv_uwe_robust', 'N/A')}`, `rv_renormalised_gof = {dr4.get('rv_renormalised_gof')} sigma`, `skew = {dr4_rvs.get('rv_skewness', 'N/A')}`, `abbe = {dr4_rvs.get('rv_abbe_value', 'N/A')}`, `vbroad = {dr4_rvs.get('vbroad', 'N/A')} km/s`, `frac_sb2 = {dr4_rvs.get('fraction_double_lined', 'N/A')}`, `ap_rvs_epoch = {g_deep.get('dr4_ap_rvs_epoch_rows')} ({g_deep.get('dr4_ap_rvs_epoch_status')})`, `DataLink_epoch_rv = {dl_rv.get('status')}`).",
        f"- **Contexto secundario DR3 -> DR4 (ventanas solapadas 34m en 66m):** `dPM = {g_deep.get('dr3_to_dr4_dpm_mas_yr')} mas/yr` (`ratio nominal = {g_deep.get('dr3_to_dr4_dpm_nominal_ratio', g_deep.get('dr3_to_dr4_dpm_sigma'))}`, `sigma conservador con piso {DR3_DR4_SYSTEMATIC_FLOOR_MAS_YR} mas/yr = {g_deep.get('dr3_to_dr4_dpm_sigma_conservative')}`) | DR3 `RUWE = {dr3.get('ruwe')}` | Tycho-2 -> DR4 (~26.5 yr): `dPM = {tyc_cmp.get('dpm_mas_yr', 'N/A')} mas/yr` (`{tyc_cmp.get('dpm_sigma', 'N/A')} sigma`).",
        f"- **Companeras co-moviles (< 5\"):** `{comov}`.",
        f"- **Cosecha RV Multi-Survey (LAMOST LRS/MRS, APOGEE, GALAH, RAVE; corte S/N >= 10):** {rv_ana.get('summary', 'N/A')} | Lomb-Scargle RV (exploratorio)=`{rv_ana.get('lomb_scargle_rv')}`.",
        f"- **Fotometria TESS ({tess_p.get('sector_used') or 'N/A'}):** clasificacion=`{tess_p.get('classification')}`, `indep_freqs={tess_p.get('indep_sig_freqs')}`, `harmonics={tess_p.get('harmonic_sig_freqs')}`, `skew={tess_p.get('skewness')}`, `top_peak={(tess_p.get('top5_peaks') or [None])[0]}`.",
        "",
        "## 3. Auditoria Estandar de Catalogos (Veredicto: NO_PRIOR_HIT)",
        "",
        f"- **Gaia DR3/DR4 NSS y Variabilidad (21 tablas):** `0` coincidencias.",
        f"- **SIMBAD ({sim.get('server_used')}):** `by_coords={len(sim.get('by_coords', []))}`, `bibcodes={len(sim.get('bibcodes', []))}`, `discard_hit={sim.get('discard_hit')}`.",
        f"- **VizieR ({viz.get('server_used')}):** SB9=`{viz.get('catalogs', {}).get('sb9', {}).get('matched')}`, WDS=`{viz.get('catalogs', {}).get('wds', {}).get('matched')}`, VSX=`{viz.get('catalogs', {}).get('vsx', {}).get('matched')}`.",
        f"- **Kervella+19/22 y Brandt 2021 HGCA:** `discard_hit={report.get('hgca_and_kervella', {}).get('discard_hit')}` (`HIP={report.get('hgca_and_kervella', {}).get('hip_id')}`).",
        f"- **ExoFOP-TESS:** `{blk.get('exofop', {}).get('summary', 'N/A')}`.",
        f"- **arXiv:** `{ax_res.get('entries')}` menciones previas.",
        "",
        "## 4. Entregables y Links de Verificacion",
        "",
        f"- Carpeta de artefactos: `output/{out_dir.name}/` (`deep_vet_audit.json`, `metrics_macros.tex`, `optical_cutout.png`, `sim3d_preview.png`).",
        f"- Aladin Lite: {links['Aladin Lite']}",
        f"- ExoFOP-TESS: {links['ExoFOP-TESS']}",
        f"- VSX (AAVSO): {links['VSX (AAVSO)']}",
        f"- SIMBAD: {links['SIMBAD']}",
        "",
    ]

    md_path.write_text("\n".join(lines), encoding="utf-8")
    _db.set_hallazgo_status(md_filename, "SIN_VERIFICAR", target_id=tid, sync_candidate=False, db_path=db_path)
    return md_path

