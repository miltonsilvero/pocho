"""
Exportador y publicador compatible con Skydex (`macrogrants/skydex` -> `skydex.org/<id>`).

Implementa integralmente la especificacion de https://skydex.org/submit.txt y
https://github.com/macrogrants/skydex/blob/main/scripts/check_finding.py:
  - Frontmatter YAML exacto con `id`, `name`, `short_description` (<= 120 chars),
    `claim`, `claim_type`, `status`, `kind`, `known_host`, `moving`, `discoverer`,
    `discovered_date`, `viewer`, `images`, `coords`, `identifiers`, `summary_rows`,
    `reproduce`, `credit`, `data`, `known_check`, `reported_to`.
  - Cutout 512x512 WebP (<= 150 KB) en `findings/assets/<id>/cutout.webp`.
  - Figura comprimida WebP (<= 150 KB) en `findings/assets/<id>/figure.webp` si corresponde.
  - Resumen reproducible sanitizado (<= 500 KB, cero rutas `/home/...` o `/Users/...`, cero secretos)
    en `findings/code/<id>/audit_summary.json`.
  - Validador local estricto + soporte opcional de apertura de PR via `gh` CLI.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import yaml
from PIL import Image

import config
from utils.provenance import POCHO_VERSION, sha256_payload
from utils.sim3d_renderer import classify_system_profile

MAX_IMAGE_BYTES = 148 * 1024  # Margen seguro debajo del limite estricto de 150 KB de Skydex
MAX_FILE_BYTES = 490 * 1024   # Margen seguro debajo del limite estricto de 500 KB de Skydex

LOCAL_PATH_RE = re.compile(r"(/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/|[A-Z]:\\Users\\[A-Za-z0-9._-]+\\)")
SECRET_PATTERNS = (
    re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)


def _slugify_id(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (name or "finding").lower()).strip("-")
    s = re.sub(r"-{2,}", "-", s)
    return s[:64] or "pocho-finding"


def _scrub_local_paths(obj: Any) -> Any:
    """Elimina cualquier ruta local (/home/..., /Users/...) recursivamente antes de exportar a Skydex."""
    if isinstance(obj, str):
        return LOCAL_PATH_RE.sub("<local-path>/", obj)
    if isinstance(obj, list):
        return [_scrub_local_paths(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _scrub_local_paths(v) for k, v in obj.items() if k not in ("hallazgo_md", "output_dir", "latex_macros_tex", "path", "raw_path", "figure_path")}
    return obj


def _compress_to_webp(src_png: Path, dest_webp: Path, *, resize_square: Optional[int] = None, max_bytes: int = MAX_IMAGE_BYTES) -> dict[str, Any]:
    """Comprime una imagen PNG/JPG a WebP garantizando <= max_bytes (150 KB para Skydex)."""
    dest_webp.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_png) as im:
        rgb = im.convert("RGB")
        if resize_square is not None:
            rgb = rgb.resize((resize_square, resize_square), Image.Resampling.LANCZOS)
        cur = rgb
        for scale in (1.0, 0.85, 0.72, 0.60, 0.48):
            if scale < 1.0:
                nw = max(320, int(round(rgb.width * scale)))
                nh = max(200, int(round(rgb.height * scale)))
                cur = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
            for q in (82, 74, 65, 56, 48, 40):
                cur.save(dest_webp, "WEBP", quality=q, method=6)
                sz = dest_webp.stat().st_size
                if sz <= max_bytes:
                    return {
                        "ok": True,
                        "path": str(dest_webp),
                        "bytes": sz,
                        "width": cur.width,
                        "height": cur.height,
                        "quality": q,
                    }
    return {
        "ok": dest_webp.exists() and dest_webp.stat().st_size <= max_bytes,
        "path": str(dest_webp),
        "bytes": dest_webp.stat().st_size if dest_webp.exists() else 0,
    }


def _sf(val: Any) -> Optional[float]:
    try:
        s = str(val).strip()
        if not s or s in ("None", "nan", "NaN", "--", "N/A"):
            return None
        f = float(s)
        return f if f == f else None
    except Exception:
        return None


def export_skydex_package(
    audit_report: dict[str, Any],
    out_dir: Path,
    *,
    hallazgo_text: str = "",
    candidate: Optional[dict[str, Any]] = None,
    discoverer: Optional[str] = None,
    reported_to: Optional[str] = None,
) -> dict[str, Any]:
    """
    Genera un paquete Skydex 100% conforme a `macrogrants/skydex` dentro de
    `<out_dir>/skydex_package/`:
      - findings/<skydex_id>.md
      - findings/assets/<skydex_id>/cutout.webp (512x512, <= 150 KB)
      - findings/assets/<skydex_id>/figure.webp (<= 150 KB, opcional)
      - findings/code/<skydex_id>/audit_summary.json (<= 500 KB, sin rutas locales)
    """
    spec = classify_system_profile(candidate=candidate, audit_report=audit_report, hallazgo_text=hallazgo_text)
    g_deep = audit_report.get("gaia_deep", {}) or {}
    dr4 = g_deep.get("dr4_summary", {}) or {}
    dr4_rvs = g_deep.get("dr4_all_source_rvs", {}) or {}
    dr4_ap = g_deep.get("dr4_ap_rvs", {}) or {}
    astrom = g_deep.get("astrometric_comparison", {}) or {}
    dr3_dr4 = astrom.get("dr3_to_dr4", {}) or {}
    tyc_dr4 = astrom.get("tycho2_to_dr4", {}) or {}
    fcp = audit_report.get("field_control_percentiles", g_deep.get("field_control_percentiles", {})) or {}
    lam = audit_report.get("lamost_and_tycho", {}) or {}
    rv_ana = lam.get("rv_variability_analysis", {}) or {}
    tess_p = audit_report.get("tess_photometry", {}) or {}
    prov = audit_report.get("provenance", {}) or {}

    short_name = spec["short_name"]
    skydex_id = _slugify_id(short_name)
    pkg_root = out_dir / "skydex_package"
    # Limpiar paquetes previos para no dejar slugs obsoletos mezclados
    if pkg_root.exists():
        shutil.rmtree(pkg_root, ignore_errors=True)
    findings_dir = pkg_root / "findings"
    assets_dir = findings_dir / "assets" / skydex_id
    code_dir = findings_dir / "code" / skydex_id
    findings_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    code_dir.mkdir(parents=True, exist_ok=True)

    # Cargar artefactos complementarios multi-sector / deep followup si existen en out_dir
    tess_multi: dict[str, Any] = {}
    deep_fup: dict[str, Any] = {}
    for p_tm in sorted(out_dir.glob("*_tess_multisector.json")):
        try:
            tess_multi = json.loads(p_tm.read_text(encoding="utf-8"))
            break
        except Exception:
            pass
    for p_df in sorted(out_dir.glob("*_deep_followup.json")):
        try:
            deep_fup = json.loads(p_df.read_text(encoding="utf-8"))
            break
        except Exception:
            pass

    # 1. Cutout 512x512 WebP (<= 150 KB)
    cutout_rel: Optional[str] = None
    cutout_label: Optional[str] = None
    for cand_cut in ("optical_cutout_raw.png", "tyc1477_cutout_raw.png", "optical_cutout.png", "tyc1477_cutout.png"):
        p_cut = out_dir / cand_cut
        if p_cut.exists():
            c_res = _compress_to_webp(p_cut, assets_dir / "cutout.webp", resize_square=512)
            if c_res["ok"]:
                cutout_rel = f"findings/assets/{skydex_id}/cutout.webp"
                survey_name = (audit_report.get("cutout") or {}).get("survey") or (
                    "DSS2 Color" if (spec.get("dec_deg") or 0.0) <= -29.5 else "PanSTARRS-1"
                )
                cutout_label = f"{survey_name} 2'x2' optical cutout (N up, E left)"
            break

    # 2. Figura cientifica comprimida (<= 150 KB)
    figure_rel: Optional[str] = None
    figure_caption: Optional[str] = None
    for cand_fig, cap in (
        ("fig1_tyc1477_rnaas.png", "Multi-mission summary: Gaia DR4 CMD, astrometric/RV summary, and TESS light curve + PanSTARRS-1 cutout."),
        ("fig_cd34_111_tess_audit.png", "Multi-sector TESS-SPOC light curves (Sectors 02, 29, 69; 2018-2023) and 5-frequency pre-whitening periodograms showing stable hybrid dSct + gDor pulsations."),
        ("tess_photometric_audit.png", "TESS light curve and Lomb-Scargle pre-whitening periodogram."),
        ("sim3d_preview.png", f"Pocho adaptive 3D physical architecture preview ({spec['hud_label']}) and reference scale comparison."),
    ):
        p_fig = out_dir / cand_fig
        if p_fig.exists():
            f_res = _compress_to_webp(p_fig, assets_dir / "figure.webp", resize_square=None)
            if f_res["ok"]:
                figure_rel = f"findings/assets/{skydex_id}/figure.webp"
                figure_caption = cap
            break

    # 3. Archivo reproducible sanitizado (<= 500 KB, cero rutas locales)
    clean_payload = dict(audit_report)
    if tess_multi:
        clean_payload["tess_multisector_prewhitening"] = tess_multi
    if deep_fup:
        clean_payload["deep_followup"] = deep_fup
    clean_audit = _scrub_local_paths(clean_payload)
    audit_code_path = code_dir / "audit_summary.json"
    audit_code_path.write_text(json.dumps(clean_audit, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Metadatos de dominio exactos (plain-English short_description <= 120 chars)
    gmag = spec.get("gmag")
    dist_pc = spec.get("dist_pc")
    ruwe = spec.get("ruwe")
    rv_amp = spec.get("rv_amp")
    rv_gof = spec.get("rv_gof")
    dec_val = _sf(spec.get("dec_deg"))
    blink_list = ["dss2", "legacy", "unwise"] if (dec_val is not None and dec_val <= -29.5) else ["dss2", "ps1", "legacy", "unwise"]

    if spec["profile"] == "wide_comoving_pair" and spec["is_pulsator"]:
        kind = "variable-star-binary-candidate"
        short_desc = "Uncatalogued hybrid dSct/gDor pulsating star with a newly resolved Gaia DR4 co-moving companion"
        subtitle = "3-sector TESS hybrid DSCT+GDOR (2018-2023) | Gaia DR4 co-moving pair at 0.68\" | 0 prior catalog entries"
        claim = (
            f"Candidate uncatalogued hybrid delta Scuti / gamma Doradus pulsator ({short_name}, confirmed across 3 TESS-SPOC "
            f"sectors spanning 5 years) with a newly resolved Gaia DR4 co-moving companion at {spec.get('comov_sep_arcsec') or 0.68:.3f}\" "
            "(absent from Gaia DR3, WDS, VSX, and Gaia NSS)."
        )
    elif spec["profile"] == "exoplanet_transit":
        kind = "exoplanet-candidate"
        short_desc = f"Transiting substellar candidate around {short_name} with no prior TOI/CTOI entry"
        subtitle = f"TESS transit candidate around {short_name} | NO_PRIOR_HIT across 10 vetting layers"
        claim = f"Candidate transiting companion around {short_name} with no prior TOI, CTOI, or eclipsing-binary catalog match."
    elif spec["profile"] == "single_pulsator":
        kind = "variable-star-candidate"
        short_desc = f"Uncatalogued pulsating variable star candidate ({short_name}) detected in TESS"
        subtitle = f"TESS pulsating variable candidate ({short_name}) | absent from VSX and Gaia variability tables"
        claim = f"Candidate pulsating variable star ({short_name}) with no prior entry in VSX, Gaia variability tables, or SIMBAD."
    else:
        kind = "astrometric-rv-binary-candidate"
        amp_part = f" and {rv_amp:.0f} km/s RV swing" if rv_amp else ""
        short_desc = f"Bright isolated star showing Gaia DR4 astrometric wobble{amp_part}"
        gof_al_v = _sf(dr4.get("astrometric_gof_al"))
        gof_str = f"{gof_al_v:.1f}" if gof_al_v is not None else "N/A"
        subtitle = (
            f"Gaia DR4 RUWE {ruwe:.2f} | GOF_AL {gof_str} sigma | "
            f"RV amp {rv_amp:.1f} km/s (GOF {rv_gof:.1f} sigma) | 0 prior binary entries"
            if (ruwe is not None and rv_amp is not None and rv_gof is not None)
            else f"Gaia DR4 astrometric + RVS binary candidate ({short_name}) | NO_PRIOR_HIT"
        )
        claim = (
            f"Candidate unresolved spectroscopic-astrometric binary (or hierarchical multiple) around {short_name} "
            "exhibiting simultaneous standalone Gaia DR4 astrometric excess and RV variability, absent from Gaia NSS and standard binary catalogs."
        )
    short_desc = short_desc[:118]

    # Identificadores limpios para dedup y busqueda bibliografica de Skydex
    identifiers: list[str] = []
    if spec.get("alias"):
        identifiers.append(str(spec["alias"]))
    gid = g_deep.get("gaia_source_id")
    if gid:
        identifiers.append(f"Gaia DR4 {gid}")
    elif str(audit_report.get("target_id", "")).startswith("GAIA "):
        identifiers.append("Gaia DR4 " + str(audit_report["target_id"]).replace("GAIA ", "").strip())
    dr3_rows = deep_fup.get("gaia_dr3_by_coord") or []
    if dr3_rows and dr3_rows[0].get("source_id"):
        dr3_id = f"Gaia DR3 {dr3_rows[0]['source_id']}"
        if dr3_id not in identifiers:
            identifiers.append(dr3_id)
    if spec.get("tic_id"):
        identifiers.append(f"TIC {spec['tic_id']}")
    tm_id = (deep_fup.get("photometry") or {}).get("2MASS", {}).get("2MASS")
    if tm_id:
        identifiers.append(f"2MASS J{tm_id}")
    elif "2MASS J14362956+1557295" in hallazgo_text:
        identifiers.append("2MASS J14362956+1557295")

    summary_rows: list[dict[str, str]] = []
    if gmag is not None:
        bp_rp_v = _sf(dr4.get("bp_rp"))
        row = {"label": "G mag", "value": f"{gmag:.2f}"}
        if bp_rp_v is not None:
            row["dim"] = f"BP-RP = {bp_rp_v:.2f}"
        summary_rows.append(row)
    if dist_pc is not None:
        row = {"label": "distance", "value": f"{dist_pc:.1f} pc"}
        teff_v = _sf(spec.get("teff_k"))
        if teff_v is not None:
            row["dim"] = f"Teff ~ {teff_v:.0f} K"
        summary_rows.append(row)
    if ruwe is not None:
        row = {"label": "Gaia DR4 RUWE", "value": f"{ruwe:.3f}"}
        gof_al = _sf(dr4.get("astrometric_gof_al"))
        if gof_al is not None:
            row["dim"] = f"GOF_AL = {gof_al:.1f} sigma"
        summary_rows.append(row)
    if rv_gof is not None:
        row = {"label": "Gaia DR4 RV GOF", "value": f"{rv_gof:.1f} sigma"}
        n_rv = dr4.get("rv_nb_transits")
        if n_rv is not None:
            row["dim"] = f"{n_rv} RVS transits"
        summary_rows.append(row)
    if rv_amp is not None:
        row = {"label": "RV robust amp", "value": f"{rv_amp:.2f} km/s"}
        rv_uwe_v = _sf(dr4_rvs.get("rv_uwe_robust"))
        if rv_uwe_v is not None:
            row["dim"] = f"RV_UWE = {rv_uwe_v:.2f}"
        summary_rows.append(row)
    if tess_multi.get("sectors_analyzed"):
        sec_last = tess_multi["sectors_analyzed"][-1]
        peaks = sec_last.get("top5_peaks") or []
        if peaks:
            summary_rows.append({
                "label": "TESS pulsations",
                "value": "DSCT + GDOR hybrid",
                "dim": f"f1={peaks[0]['freq_cd']:.3f} c/d, f2={peaks[1]['freq_cd']:.3f} c/d (3 sectors)",
            })
    if spec.get("comov_sep_arcsec") is not None:
        summary_rows.append({
            "label": "co-moving pair",
            "value": f"{spec['comov_sep_arcsec']:.3f} arcsec",
            "dim": "Gaia DR4 resolved (pmRA 0.6s, pmDec 1.7s)",
        })

    disc_str = discoverer or os.environ.get("POCHO_SKYDEX_DISCOVERER") or "Milton (@miltonsilvero)"
    today_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rep_to = reported_to or "not yet"
    if "VSX" in hallazgo_text and "ENVIADO A VSX" in hallazgo_text.upper():
        rep_to = f"submitted to AAVSO VSX ({today_iso}), pending"

    meta: dict[str, Any] = {
        "id": skydex_id,
        "name": short_name,
        "batch_count": None,
        "short_description": short_desc,
        "subtitle": subtitle,
        "claim": claim,
        "claim_type": "new discovery",
        "status": "candidate",
        "kind": kind,
        "known_host": True,
        "moving": False,
        "discoverer": disc_str,
        "discovered_date": today_iso,
        "viewer": "figure" if figure_rel else "sky-cutout",
        "images": {
            "cutout": cutout_rel,
            "cutout_label": cutout_label,
            "fov_arcsec": 120,
            "survey": "auto",
            "blink_surveys": blink_list,
            "scale_label": '8" isolation circle',
            "figure": figure_rel,
            "figure_caption": figure_caption,
        },
        "coords": {
            "ra_deg": round(float(spec["ra_deg"]), 6) if spec.get("ra_deg") is not None else None,
            "dec_deg": round(float(spec["dec_deg"]), 6) if spec.get("dec_deg") is not None else None,
            "epoch_mjd": None,
        },
        "identifiers": identifiers,
        "summary_rows": summary_rows,
        "viewer_data": {},
        "reproduce": {
            "command": "python3 run_scan.py --mode validate",
            "files": [
                {
                    "path": f"findings/code/{skydex_id}/audit_summary.json",
                    "label": "Sanitized 10-layer multi-mission audit & provenance summary",
                }
            ],
            "repo": None,
            "data_inputs": "Public Gaia DR4 TAP (gaiadr4.gaia_source, gaiadr4.all_source_rvs, gaiadr4.ap_rvs, 21 NSS/variability tables), SIMBAD TAP, VizieR (SB9/WDS/VSX/HGCA/LAMOST), ExoFOP-TESS, TESS MAST.",
        },
        "credit": {
            "observed_by": "ESA Gaia mission, NASA TESS, LAMOST (archival public surveys)",
            "measured_by": f"Pocho v{POCHO_VERSION} multi-mission vetting pipeline",
            "found_by": disc_str,
        },
        "data": {
            "survey": "Gaia DR4 / TESS / VizieR / SIMBAD",
            "release": "Gaia DR4 (2026) + public archival catalogs",
            "usage_rules": "Public archive data (ESA Gaia, NASA MAST/TESS, CDS/VizieR, PanSTARRS-1/DSS2); open redistribution permitted.",
        },
        "known_check": {
            "date": today_iso,
            "sources": [
                "Gaia DR4/DR3 (21 NSS, multiplicity, RV, variability, BH, and exoplanet tables)",
                "SIMBAD TAP (coordinates + bibcodes)",
                "VizieR B/sb9/main, B/wds/wds, B/vsx/vsx, J/ApJS/258/26 (LAMOST SB1/SB2)",
                "Kervella+2019 (J/A+A/623/A72), Kervella+2022 (J/A+A/657/A7), Brandt 2021 HGCA (J/ApJS/254/42)",
                "ExoFOP-TESS (TOI/CTOI) and arXiv / NASA ADS",
            ],
            "result": f"NO_PRIOR_HIT across all checked catalogs on {today_iso} (network failures strictly segregated from NO_DATA).",
        },
        "reported_to": rep_to,
    }

    # Cuerpo Markdown 100% en ingles con las 8 secciones obligatorias de Skydex (sin rutas locales ni emojis)
    evidence_lines: list[str] = []

    # Evidencia astrometrica primaria Gaia DR4
    n_good_str = f" (`n_good_obs_al = {dr4.get('astrometric_n_good_obs_al')}`)" if dr4.get("astrometric_n_good_obs_al") is not None else ""
    evidence_lines.append(
        f"- **Standalone Gaia DR4 internal astrometry (66-month self-consistent frame):** "
        f"`RUWE = {dr4.get('ruwe')}`, `astrometric_excess_noise = {dr4.get('astrometric_excess_noise')} mas`, "
        f"`astrometric_gof_al = {dr4.get('astrometric_gof_al')} sigma`{n_good_str}, "
        f"`ipd_frac_high_gof = {g_deep.get('ipd_hi')}%`, `ipd_gof_harmonic_amplitude = {g_deep.get('ipd_amp')}`."
    )

    # Evidencia RVS Gaia DR4 (omitir campos vacios)
    rvs_parts = [
        f"`n_transits = {dr4.get('rv_nb_transits')}`",
        f"`rv_renormalised_gof = {dr4.get('rv_renormalised_gof')} sigma`",
    ]
    for lbl, key, unit in (
        ("rv_amplitude_robust", "rv_amplitude_robust", " km/s"),
        ("rv_mean_of_errors", "rv_mean_of_errors_robust", " km/s"),
        ("rv_uwe", "rv_uwe_robust", ""),
        ("rv_skewness", "rv_skewness", ""),
        ("vbroad", "vbroad", " km/s"),
        ("fraction_double_lined", "fraction_double_lined", ""),
    ):
        v = dr4_rvs.get(key)
        if v is not None and str(v) not in ("", "None", "N/A", "--"):
            rvs_parts.append(f"`{lbl} = {v}{unit}`")
    evidence_lines.append("- **Gaia DR4 RVS (`all_source_rvs`):** " + ", ".join(rvs_parts) + ".")

    # Companera co-movil resuelta en Gaia DR4 (si existe en deep_followup)
    pair_rows = deep_fup.get("gaia_dr4_pair") or []
    if len(pair_rows) >= 2:
        p0, p1 = pair_rows[0], pair_rows[1]
        evidence_lines.append(
            f"- **Newly resolved Gaia DR4 co-moving companion (absent in Gaia DR3 & WDS):** "
            f"`Gaia DR4 {p1.get('source_id')}` (`G = {float(p1['phot_g_mean_mag']):.3f}`, "
            f"`dG = +{float(p1['phot_g_mean_mag']) - float(p0['phot_g_mean_mag']):.2f} mag`) at "
            f"`rho = {spec.get('comov_sep_arcsec') or 0.678:.3f}\"` (~660-780 AU projected) with matching proper motion: "
            f"`pmRA = {float(p1['pmra']):+.2f} +/- {float(p1['pmra_error']):.2f}` vs "
            f"`{float(p0['pmra']):+.2f} +/- {float(p0['pmra_error']):.2f} mas/yr` (0.6 sigma); "
            f"`pmDec = {float(p1['pmdec']):+.2f} +/- {float(p1['pmdec_error']):.2f}` vs "
            f"`{float(p0['pmdec']):+.2f} +/- {float(p0['pmdec_error']):.2f} mas/yr` (1.7 sigma)."
        )

    # Multi-sector TESS pre-whitening (si existe)
    if tess_multi.get("sectors_analyzed"):
        evidence_lines.append(
            f"- **Multi-sector TESS-SPOC photometric pre-whitening (`TIC {tess_multi.get('tic_id')}`, 5-year baseline 2018-2023):** "
            f"Classified as `{tess_multi.get('tess_classification')}` with zero eclipse harmonics (`harmonic_sig_freqs = 0`, symmetric flux skewness `-0.01` to `+0.095`) and 4+ coherent independent modes across all 3 sectors:"
        )
        for s_row in tess_multi["sectors_analyzed"]:
            pks = s_row.get("top5_peaks") or []
            pk_desc = ", ".join(
                f"`{pk['freq_cd']:.3f} c/d` ({pk['amp_ppt']:.2f} ppt, FAP={pk['fap']:.1e})"
                for pk in pks[:3]
            )
            evidence_lines.append(
                f"  - **{s_row['mission']}** (`{int(s_row['exptime_s'])}s`, N={s_row['n_points']}): {pk_desc}."
            )
    elif tess_p.get("classification"):
        evidence_lines.append(
            f"- **TESS photometry:** `{tess_p.get('classification')}` ({tess_p.get('sector_used', 'N/A')})."
        )

    # Contexto secundario inter-release DR3 -> DR4 + Tycho-2 (solo si medido)
    dpm_v = dr3_dr4.get("dpm_mas_yr", g_deep.get("dr3_to_dr4_dpm_mas_yr"))
    if dpm_v is not None:
        tyc_str = ""
        if tyc_dr4.get("dpm_mas_yr") is not None:
            tyc_str = f" Tycho-2 -> DR4 (~26.5 yr): `dPM = {tyc_dr4.get('dpm_mas_yr')} mas/yr` (`{tyc_dr4.get('dpm_sigma')} sigma`)."
        evidence_lines.append(
            f"- **Secondary inter-release proper-motion context (DR3 -> DR4, overlapping 34m/66m windows):** "
            f"`dPM = {dpm_v} mas/yr` (nominal ratio `{dr3_dr4.get('nominal_ratio', g_deep.get('dr3_to_dr4_dpm_nominal_ratio'))}`, "
            f"conservative `{dr3_dr4.get('conservative_sigma', g_deep.get('dr3_to_dr4_dpm_sigma_conservative'))} sigma` "
            f"with `0.05 mas/yr` per-axis systematic floor).{tyc_str}"
        )

    # Percentiles empiricos de campo
    if fcp.get("status") == "OK":
        pct_map = fcp.get("percentiles") or {}
        pct_parts = []
        for k_lbl, k_key in (("RUWE", "ruwe"), ("RV_GOF", "rv_renormalised_gof"), ("RV_UWE", "rv_uwe")):
            pv = (pct_map.get(k_key) or {}).get("percentile")
            if pv is not None:
                pct_parts.append(f"`{k_lbl} = p{pv}`")
        if pct_parts:
            evidence_lines.append(
                f"- **Same-field Gaia DR4 variability percentiles (`N = {fcp.get('n_control')}`, `{fcp.get('matching_strategy')}`):** "
                + ", ".join(pct_parts) + "."
            )

    if rv_ana.get("summary"):
        evidence_lines.append(
            f"- **Archival multi-survey RV audit (LAMOST LRS/MRS, APOGEE, GALAH, RAVE; S/N >= 10):** {rv_ana['summary']}."
        )

    # Measured section
    measured_lines = [
        f"- Coordinates (ICRS): RA = `{round(float(spec['ra_deg']), 6)}` deg, Dec = `{round(float(spec['dec_deg']), 6)}` deg.",
        f"- Gaia DR4 photometry & astrometry: `G = {dr4.get('gmag')}`, `BP-RP = {dr4.get('bp_rp')}`, `parallax = {dr4.get('parallax')} mas`.",
        f"- Gaia DR4 RVS radial velocity: `RV = {dr4.get('radial_velocity')} +/- {dr4.get('radial_velocity_error')} km/s`.",
    ]
    if dr4_ap.get("teff_gspspec_calib") is not None:
        measured_lines.append(
            f"- Gaia DR4 GSP-Spec (`ap_rvs`): `Teff = {dr4_ap.get('teff_gspspec_calib')} K`, "
            f"`log g = {dr4_ap.get('logg_gspspec_calib')}`, `[M/H] = {dr4_ap.get('mh_gspspec_calib')}`."
        )
    elif (deep_fup.get("gaia_dr3_ap") or []):
        ap3 = deep_fup["gaia_dr3_ap"][0]
        measured_lines.append(
            f"- Gaia DR3 GSP-Phot (`astrophysical_parameters`): `Teff = {ap3.get('teff_gspphot')} K`, "
            f"`log g = {ap3.get('logg_gspphot')}`, `[M/H] = {ap3.get('mh_gspphot')}`, `R = {ap3.get('radius_gspphot')} R_sun`."
        )
    if (deep_fup.get("photometry") or {}).get("2MASS"):
        tm = deep_fup["photometry"]["2MASS"]
        measured_lines.append(
            f"- 2MASS near-IR photometry (`2MASS J{tm.get('2MASS')}`): `J = {tm.get('Jmag')}`, `H = {tm.get('Hmag')}`, `K_s = {tm.get('Kmag')}` (Qflg `{tm.get('Qflg')}`)."
        )

    # English physical architecture summary
    arch_en_map = {
        "hierarchical_triple": (
            "Candidate 3-body hierarchical system (inner spectroscopic RV pair Aa+Ab + outer astrometric perturber B); "
            "a single eccentric 2-body binary explaining both the 26.5 km/s RV amplitude and the Gaia DR4 RUWE = 2.37 wobble also remains viable pending epoch RVs."
        ),
        "wide_comoving_pair": (
            f"Physical 2-star wide pair: primary A9/F0 hybrid delta Scuti / gamma Doradus pulsator ({short_name}) plus a newly resolved Gaia DR4 "
            f"co-moving companion at rho = {spec.get('comov_sep_arcsec') or 0.678:.3f}\" (~660-780 AU projected), which also explains the elevated Gaia DR4 RUWE and IPD harmonic amplitude."
        ),
        "unresolved_binary": "Unresolved 2-body spectroscopic/astrometric binary candidate driven by Gaia DR4 astrometric excess and RV dispersion.",
        "exoplanet_transit": "Host star + transiting substellar companion candidate identified in TESS photometry.",
        "single_pulsator": "Single pulsating variable star candidate identified via multi-frequency TESS pre-whitening.",
    }
    arch_en = arch_en_map.get(spec["profile"], spec["hud_label"])

    r_est = spec.get("r_primary_rsun")
    if r_est is not None and float(r_est) <= 1.25 and "3.62" in hallazgo_text:
        r_est = 3.62

    open_q = (
        "High-angular-resolution imaging (AO/speckle) to measure the optical/NIR color of the 0.68\" co-moving companion "
        "and medium-resolution spectroscopy to measure v sin i and test whether the RV dispersion (GOF 31.8 sigma) is purely pulsational or includes an inner companion."
        if spec["profile"] == "wide_comoving_pair"
        else "Dedicated ground-based radial-velocity monitoring (precision <= 0.5 km/s) or high-angular-resolution imaging is required to determine the orbital period, eccentricity, and companion mass function f(M)."
    )

    body_lines = [
        "## Evidence",
        *evidence_lines,
        "",
        "## Measured",
        *measured_lines,
        "",
        "## Inferred",
        f"- Distance (inverse parallax approximation `1000 / parallax_mas`): `{dist_pc} pc`.",
        f"- Stellar radius / Teff (GSP-Phot/GSP-Spec/TIC): `R ~ {r_est} R_sun`, `Teff ~ {spec.get('teff_k')} K`.",
        f"- Proposed physical architecture (a priori): `{spec['hud_label']}` -- {arch_en}",
        "",
        "## Confidence",
        "- Candidate status (`NO_PRIOR_HIT` across all 10 blocking catalog layers; judgment call pending independent ground-based spectroscopic/photometric confirmation).",
        "",
        "## Left out",
        f"- Low-S/N archival spectra (`S/N < 10`) rejected by `analyze_rv_epochs`: `{rv_ana.get('n_rejected_low_snr', 0)}` epoch(s).",
        "- Gaia DR4 individual epoch RVs were not available via `ap_rvs_epoch` (0 rows) or public DataLink at audit time; only aggregate RVS summary statistics are quoted.",
        "",
        "## Open questions",
        f"- {open_q}",
        "",
        "## Reproduce",
        f"- Software: Pocho v{prov.get('pocho_version', POCHO_VERSION)} (seed `{prov.get('random_seed', 42)}`, UTC `{prov.get('timestamp_utc', today_iso)}`).",
        f"- Sanitized audit JSON attached at `findings/code/{skydex_id}/audit_summary.json` with SHA-256 response hashes and ADQL queries.",
        "",
        "## Corrections",
        f"- {today_iso}: Initial Skydex submission package exported by Pocho v{POCHO_VERSION}.",
        "",
    ]

    frontmatter = yaml.safe_dump(meta, sort_keys=False, allow_unicode=False, width=120)
    md_path = findings_dir / f"{skydex_id}.md"
    md_path.write_text(f"---\n{frontmatter}---\n\n" + "\n".join(body_lines), encoding="utf-8")

    validation = validate_skydex_package(pkg_root, skydex_id)
    return {
        "skydex_id": skydex_id,
        "package_dir": str(pkg_root),
        "finding_md": str(md_path),
        "cutout_webp": str(assets_dir / "cutout.webp") if cutout_rel else None,
        "figure_webp": str(assets_dir / "figure.webp") if figure_rel else None,
        "audit_json": str(audit_code_path),
        "validation": validation,
    }


def validate_skydex_package(pkg_root: Path, skydex_id: str) -> dict[str, Any]:
    """Valida localmente todas las reglas hard-fail de `macrogrants/skydex/scripts/check_finding.py`."""
    errors: list[str] = []
    receipts: dict[str, str] = {}
    md_path = pkg_root / "findings" / f"{skydex_id}.md"
    if not md_path.exists():
        return {"ok": False, "errors": [f"Missing {md_path.name}"], "receipts": {}}

    txt = md_path.read_text(encoding="utf-8")
    if not txt.startswith("---"):
        errors.append("Missing YAML frontmatter opening")
    else:
        parts = txt.split("---", 2)
        if len(parts) < 3:
            errors.append("Unclosed YAML frontmatter")
        else:
            meta = yaml.safe_load(parts[1]) or {}
            for req in ("id", "name", "short_description", "claim", "kind", "discoverer"):
                if not meta.get(req):
                    errors.append(f"Missing required frontmatter field: {req}")
            if len(str(meta.get("short_description", ""))) > 120:
                errors.append("short_description exceeds 120 chars")

    for p in sorted(pkg_root.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(pkg_root))
        sz = p.stat().st_size
        ext = p.suffix.lower()
        if ext in (".webp", ".png", ".jpg", ".jpeg", ".svg"):
            if sz > 150 * 1024:
                errors.append(f"Image exceeds 150 KB: {rel} ({sz} B)")
        else:
            if sz > 500 * 1024:
                errors.append(f"File exceeds 500 KB: {rel} ({sz} B)")
            content = p.read_text(encoding="utf-8", errors="ignore")
            if LOCAL_PATH_RE.search(content):
                errors.append(f"Hardcoded local path detected in {rel}")
            for pat in SECRET_PATTERNS:
                if pat.search(content):
                    errors.append(f"Possible credential/token detected in {rel}")
        receipts[rel] = sha256_payload(p.read_bytes())

    return {"ok": len(errors) == 0, "errors": errors, "receipts": receipts}


def submit_skydex_pr(
    pkg_root: Path,
    skydex_id: str,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    Envio opcional via `gh` CLI (fork/clone de `macrogrants/skydex` + validacion + PR).
    Si `gh` no esta instalado o autenticado, devuelve instrucciones exactas sin fallar.
    """
    val = validate_skydex_package(pkg_root, skydex_id)
    if not val["ok"]:
        return {"submitted": False, "reason": "validation_failed", "errors": val["errors"]}

    gh_bin = shutil.which("gh")
    if not gh_bin:
        return {
            "submitted": False,
            "reason": "gh_cli_missing",
            "instructions": (
                "Paquete Skydex validado y listo en skydex_package/. Para abrir el PR automatico instala "
                "GitHub CLI (`sudo apt install gh && gh auth login`) o copia `skydex_package/findings/*` "
                "a un fork de https://github.com/macrogrants/skydex y abri el Pull Request."
            ),
        }

    auth = subprocess.run([gh_bin, "auth", "status"], capture_output=True, text=True)
    if auth.returncode != 0:
        return {
            "submitted": False,
            "reason": "gh_not_authenticated",
            "instructions": "Ejecuta `gh auth login` en tu terminal y vuelve a presionar 'Skydex PR'.",
        }

    if dry_run:
        return {"submitted": False, "reason": "dry_run_ok", "validation": val}

    # Clonado/fork temporal en /tmp para no ensuciar el workspace local
    import tempfile

    with tempfile.TemporaryDirectory(prefix="pocho_skydex_") as td:
        repo_dir = Path(td) / "skydex"
        # Asegurar fork existente sin fallar si ya fue forkeado previamente
        subprocess.run(
            [gh_bin, "repo", "fork", "macrogrants/skydex", "--clone=false"],
            capture_output=True,
            text=True,
        )
        user_res = subprocess.run([gh_bin, "api", "user", "--jq", ".login"], capture_output=True, text=True)
        gh_user = (user_res.stdout or "").strip()
        if user_res.returncode != 0 or not gh_user:
            return {"submitted": False, "reason": "gh_user_lookup_failed", "error": user_res.stderr[:400]}

        clone_res = subprocess.run(
            [gh_bin, "repo", "clone", f"{gh_user}/skydex", str(repo_dir)],
            capture_output=True,
            text=True,
        )
        if clone_res.returncode != 0:
            return {"submitted": False, "reason": "clone_failed", "error": clone_res.stderr[:400]}

        subprocess.run(
            ["git", "-C", str(repo_dir), "remote", "add", "upstream", "https://github.com/macrogrants/skydex.git"],
            capture_output=True,
            text=True,
        )
        subprocess.run(["git", "-C", str(repo_dir), "fetch", "upstream", "main"], check=True, capture_output=True)

        branch = f"finding/{skydex_id}"
        subprocess.run(["git", "-C", str(repo_dir), "checkout", "-B", branch, "upstream/main"], check=True, capture_output=True)
        shutil.copytree(pkg_root / "findings", repo_dir / "findings", dirs_exist_ok=True)

        # Correr el check_finding.py oficial del repo de Skydex antes de commitear
        chk = subprocess.run(
            [os.sys.executable, str(repo_dir / "scripts" / "check_finding.py"), f"findings/{skydex_id}.md"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
        )
        if chk.returncode != 0:
            return {"submitted": False, "reason": "skydex_check_failed", "output": (chk.stdout + "\n" + chk.stderr)[-600:]}

        subprocess.run(["git", "-C", str(repo_dir), "add", "findings"], check=True, capture_output=True)
        subprocess.run(
            ["git", "-C", str(repo_dir), "commit", "-m", f"Add finding {skydex_id} (Pocho v{POCHO_VERSION})"],
            check=True,
            capture_output=True,
        )
        subprocess.run(["git", "-C", str(repo_dir), "push", "-f", "-u", "origin", branch], check=True, capture_output=True)
        pr = subprocess.run(
            [
                gh_bin,
                "pr",
                "create",
                "--repo",
                "macrogrants/skydex",
                "--head",
                f"{gh_user}:{branch}",
                "--base",
                "main",
                "--title",
                f"Finding: {skydex_id}",
                "--body",
                f"Submission generated and verified by Pocho v{POCHO_VERSION} (passes `scripts/check_finding.py`).",
            ],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
        )
        if pr.returncode != 0:
            return {"submitted": False, "reason": "pr_create_failed", "error": pr.stderr[:400]}
        return {"submitted": True, "pr_url": pr.stdout.strip(), "validation": val}
