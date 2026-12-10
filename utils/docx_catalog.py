"""
Generador y actualizador automatico del catalogo DOCX de findings de Pocho.

Crea y mantiene actualizado un unico documento consolidado:
  `findings/pocho_findings_catalog.docx`

Garantias de diseno:
  - Estrictamente <= 1 carilla (1 pagina A4) por finding.
  - Incluye por cada finding: nombre/identificadores, dia y hora exacta de hallazgo,
    estado ([SIN_VERIFICAR] / [EN_REVISION] / [CONFIRMADO] / [DESESTIMADO]),
    veredicto de auditoria, principales datos fisicos/astrometricos/RV/TESS,
    imagen optica real del cielo y grafico cientifico principal (o preview 3D).
  - Se crea una vez y se actualiza automaticamente cada vez que se aprueba un
    nuevo finding o cambia su estado en Pocho.
  - Cero emojis en todo el documento.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Optional

from PIL import Image
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

import config
import db
from utils.provenance import POCHO_VERSION
from utils.sim3d_renderer import classify_system_profile
from utils.taxonomy import classify_celestial_taxonomy

DEFAULT_DOCX_PATH = config.FINDINGS_DIR / "pocho_findings_catalog.docx"

STATUS_STYLES: dict[str, tuple[str, str, int]] = {
    # status -> (fill_hex, text_hex, sort_priority)
    "CONFIRMADO": ("1B5E20", "FFFFFF", 0),
    "EN_REVISION": ("0D47A1", "FFFFFF", 1),
    "SIN_VERIFICAR": ("B26A00", "FFFFFF", 2),
    "DESESTIMADO": ("616161", "FFFFFF", 3),
}

LOCAL_TZ = timezone(timedelta(hours=-3))


def _set_cell_shading(cell: Any, color_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell: Any, top: int = 45, bottom: int = 45, left: int = 90, right: int = 90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table: Any, color: str = "D0D7DE", sz: str = "4", none: bool = False) -> None:
    tblPr = table._tbl.tblPr
    val = "none" if none else "single"
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _prevent_row_split(row: Any) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def _deg_to_sexagesimal(ra_deg: Optional[float], dec_deg: Optional[float]) -> str:
    if ra_deg is None or dec_deg is None:
        return "N/A"
    ra_h = (float(ra_deg) % 360.0) / 15.0
    rh = int(ra_h)
    rm = int((ra_h - rh) * 60.0)
    rs = ((ra_h - rh) * 60.0 - rm) * 60.0
    sign = "+" if float(dec_deg) >= 0 else "-"
    ad = abs(float(dec_deg))
    dd = int(ad)
    dm = int((ad - dd) * 60.0)
    ds = ((ad - dd) * 60.0 - dm) * 60.0
    return f"{rh:02d}h{rm:02d}m{rs:04.1f}s {sign}{dd:02d}d{dm:02d}m{ds:04.1f}s"


def _parse_status_from_md(md_text: str) -> str:
    m = re.search(r"Estado del hallazgo:\*\*\s*`?\[?(SIN_VERIFICAR|EN_REVISION|CONFIRMADO|DESESTIMADO)\]?`?", md_text, flags=re.I)
    if m:
        return m.group(1).upper()
    return "SIN_VERIFICAR"


def _parse_verdict_from_md(md_text: str, audit: dict[str, Any]) -> str:
    m = re.search(r"Estado de auditoria:\*\*\s*(.+)", md_text)
    if m:
        raw = m.group(1).strip().replace("`", "").replace("**", "")
        return raw[:105]
    v = audit.get("verdict") or "NO_PRIOR_HIT"
    return str(v)[:105]


def _parse_channel_from_md(md_text: str) -> str:
    m = re.search(r"Canal sugerido:\*\*\s*(.+)", md_text)
    if m:
        return m.group(1).strip().replace("`", "").replace("*", "")[:110]
    return "Seguimiento observacional / revision cientifica"


def _parse_datetime_label(md_path: Path, audit: dict[str, Any], cand: Optional[dict[str, Any]]) -> str:
    candidates_ts = [
        (audit.get("provenance") or {}).get("timestamp_utc"),
        audit.get("audit_timestamp_utc"),
        (cand or {}).get("created_at"),
    ]
    for raw in candidates_ts:
        if not raw:
            continue
        s = str(raw).strip()
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            dt_loc = dt.astimezone(LOCAL_TZ)
            return dt_loc.strftime("%Y-%m-%d %H:%M (UTC-3)")
        except Exception:
            continue
    mt = datetime.fromtimestamp(md_path.stat().st_mtime, tz=LOCAL_TZ)
    return mt.strftime("%Y-%m-%d %H:%M (UTC-3)")


def _find_candidate_for_md(stem: str, md_text: str, db_path: Path) -> Optional[dict[str, Any]]:
    hay = stem + "\n" + md_text[:1500]
    mg = re.search(r"GAIA[_\s]+(?:DR[34][_\s]+)?(\d{10,})", hay, flags=re.I)
    if mg:
        c = db.get_candidate_by_target_id(f"GAIA {mg.group(1)}", db_path=db_path)
        if c:
            return c
    mt = re.search(r"TIC[_\s]+(\d{5,})", hay, flags=re.I)
    if mt:
        c = db.get_candidate_by_target_id(f"TIC {mt.group(1)}", db_path=db_path)
        if c:
            return c
    return None


def _select_images(out_dir: Optional[Path]) -> tuple[Optional[Path], str, Optional[Path], str]:
    """Selecciona (foto_optica, cap_foto, grafico_o_3d, cap_grafico) para la fila inferior."""
    if not out_dir or not out_dir.exists():
        return None, "", None, ""

    photo_path: Optional[Path] = None
    photo_cap = ""
    for fname in ("optical_cutout.png", "tyc1477_cutout.png", "optical_cutout_raw.png", "tyc1477_cutout_raw.png"):
        p = out_dir / fname
        if p.exists():
            photo_path = p
            photo_cap = f"Imagen optica real ({fname})"
            break

    graph_path: Optional[Path] = None
    graph_cap = ""
    for fname, cap in (
        ("exoplanet_transit_audit.png", "Auditoria multi-panel de transito TESS + mapa BEB 42\""),
        ("fig1_tyc1477_rnaas.png", "Grafico multi-mision (CMD Gaia DR4, RVS, TESS)"),
        ("fig_cd34_111_tess_audit.png", "Auditoria fotometrica multi-sector TESS (DSCT+GDOR)"),
        ("tess_photometric_audit.png", "Curva de luz TESS y periodograma Lomb-Scargle"),
        ("sim3d_preview.png", "Arquitectura fisica 3D adaptativa + escala"),
    ):
        p = out_dir / fname
        if p.exists():
            graph_path = p
            graph_cap = cap
            break

    return photo_path, photo_cap, graph_path, graph_cap


def _fit_image_stream(img_path: Path, max_w_cm: float, max_h_cm: float) -> tuple[BytesIO, float, float]:
    """Reescala la imagen preservando relacion de aspecto para no exceder nunca 1 carilla."""
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        aspect = w / max(1, h)
        draw_w = max_w_cm
        draw_h = draw_w / aspect
        if draw_h > max_h_cm:
            draw_h = max_h_cm
            draw_w = draw_h * aspect
        if max(w, h) > 1000:
            rgb.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=88, optimize=True)
        buf.seek(0)
        return buf, draw_w, draw_h


def _resolve_sky_environment(
    ra_deg: Optional[float],
    dec_deg: Optional[float],
    out_dir: Optional[Path] = None,
) -> str:
    """
    Devuelve 'Constelacion (IAU) | Region galactica (l, b) | Cumulo/asociacion o campo'.
    Cachea el chequeo de cumulos abiertos (Hunt & Reffert 2023/24, Cantat-Gaudin 2020)
    en `output/<finding>/sky_environment.json` para que futuras actualizaciones sean instantaneas.
    """
    if ra_deg is None or dec_deg is None:
        return "N/A"

    cache_path = (out_dir / "sky_environment.json") if (out_dir and out_dir.exists()) else None
    if cache_path and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("label"):
                return str(cached["label"])
        except Exception:
            pass

    const_str = "Desconocida"
    gal_region = ""
    cluster_str = "Estrella de campo (sin cumulo)"
    l_deg: Optional[float] = None
    b_deg: Optional[float] = None

    try:
        from astropy.coordinates import SkyCoord, get_constellation
        import astropy.units as u

        sc = SkyCoord(ra=float(ra_deg) * u.deg, dec=float(dec_deg) * u.deg, frame="icrs")
        c_full = get_constellation(sc, short_name=False).replace("ö", "o")
        c_short = get_constellation(sc, short_name=True)
        const_str = f"{c_full} ({c_short})"
        gal = sc.galactic
        l_deg = round(float(gal.l.deg), 1)
        b_deg = round(float(gal.b.deg), 1)
        ab = abs(b_deg)
        if b_deg <= -75.0:
            reg_name = "Polo Galactico Sur"
        elif b_deg >= 75.0:
            reg_name = "Polo Galactico Norte"
        elif ab >= 30.0:
            reg_name = "Alta latitud galactica"
        elif ab >= 15.0:
            reg_name = "Latitud galactica media"
        else:
            reg_name = "Plano galactico"
        gal_region = f"{reg_name} (l={l_deg:.1f} deg, b={b_deg:+.1f} deg)"

        # Chequeo de pertenencia a cumulo abierto / asociacion estelar (VizieR CfA mirror)
        try:
            from astroquery.vizier import Vizier

            viz = Vizier(columns=["*"], row_limit=3)
            viz.VIZIER_SERVER = "vizier.cfa.harvard.edu"
            viz.TIMEOUT = 8
            res = viz.query_region(
                sc,
                radius=10 * u.arcsec,
                catalog=[
                    "J/A+A/673/A114/members",
                    "J/A+A/686/A42/members",
                    "J/A+A/640/A1/nodup",
                ],
            )
            if res and len(res) > 0:
                for k in res.keys():
                    tbl = res[k]
                    if len(tbl) > 0:
                        row = tbl[0]
                        cname = str(
                            row["Name"]
                            if "Name" in tbl.colnames
                            else (row["Cluster"] if "Cluster" in tbl.colnames else row[tbl.colnames[0]])
                        ).strip()
                        prob = str(
                            row["Prob"]
                            if "Prob" in tbl.colnames
                            else (row["proba"] if "proba" in tbl.colnames else "")
                        ).strip()
                        if cname and cname not in ("--", "None"):
                            cluster_str = f"Cumulo {cname} (p={prob})" if prob and prob not in ("--", "None") else f"Cumulo {cname}"
                            break
        except Exception:
            cluster_str = "Estrella de campo (chequeo cumulo no disponible)"
    except Exception:
        pass

    parts = [p for p in (const_str, gal_region, cluster_str) if p]
    label = " | ".join(parts)

    if cache_path:
        try:
            cache_path.write_text(
                json.dumps(
                    {
                        "constellation": const_str,
                        "l_deg": l_deg,
                        "b_deg": b_deg,
                        "gal_region": gal_region,
                        "cluster": cluster_str,
                        "label": label,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass
    return label


def _collect_finding_records(
    findings_dir: Path = config.FINDINGS_DIR,
    output_dir: Path = config.OUTPUT_DIR,
    db_path: Path = config.DB_PATH,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not findings_dir.exists():
        return records

    for md_path in sorted(findings_dir.glob("*.md")):
        md_text = md_path.read_text(encoding="utf-8", errors="ignore")
        stem = md_path.stem
        out_dir = output_dir / stem
        audit: dict[str, Any] = {}
        if out_dir.exists():
            for af in ("deep_vet_audit.json", "tyc1477_audit.json"):
                if (out_dir / af).exists():
                    try:
                        audit = json.loads((out_dir / af).read_text(encoding="utf-8"))
                        break
                    except Exception:
                        pass

        cand = _find_candidate_for_md(stem, md_text, db_path)
        spec = classify_system_profile(
            candidate=cand,
            audit_report=audit,
            hallazgo_text=md_text,
            output_dir=out_dir if out_dir.exists() else None,
        )
        status = _parse_status_from_md(md_text)
        dt_label = _parse_datetime_label(md_path, audit, cand)
        verdict = _parse_verdict_from_md(md_text, audit)
        channel = _parse_channel_from_md(md_text)
        photo_p, photo_cap, graph_p, graph_cap = _select_images(out_dir if out_dir.exists() else None)
        sky_env = _resolve_sky_environment(
            spec.get("ra_deg"),
            spec.get("dec_deg"),
            out_dir=out_dir if out_dir.exists() else None,
        )
        taxonomy = classify_celestial_taxonomy(
            candidate=cand,
            audit_report=audit,
            hallazgo_text=md_text,
            spec_3d=spec,
        )
        exo = audit.get("exoplanet_vet", {}) or {}

        g_deep = audit.get("gaia_deep", {}) or {}
        dr4 = g_deep.get("dr4_summary", {}) or {}
        dr4_rvs = g_deep.get("dr4_all_source_rvs", {}) or {}
        dr4_ap = g_deep.get("dr4_ap_rvs", {}) or {}
        fcp = audit.get("field_control_percentiles", g_deep.get("field_control_percentiles", {})) or {}
        tess_p = audit.get("tess_photometry", {}) or {}

        # Recopilar TESS multisector si existe
        tess_multi_summary = ""
        if out_dir.exists():
            for p_tm in sorted(out_dir.glob("*_tess_multisector.json")):
                try:
                    tm = json.loads(p_tm.read_text(encoding="utf-8"))
                    secs = tm.get("sectors_analyzed") or []
                    if secs:
                        pks = secs[-1].get("top5_peaks") or []
                        f1 = f"{pks[0]['freq_cd']:.3f} c/d" if len(pks) > 0 else ""
                        f2 = f"{pks[1]['freq_cd']:.3f} c/d" if len(pks) > 1 else ""
                        tess_multi_summary = f"{tm.get('tess_classification', 'PULSATING')} ({len(secs)} sectores; f1={f1}, f2={f2})"
                except Exception:
                    pass
                break

        records.append({
            "stem": stem,
            "md_path": md_path,
            "status": status,
            "priority": STATUS_STYLES.get(status, ("444444", "FFFFFF", 9))[2],
            "dt_label": dt_label,
            "verdict": verdict,
            "channel": channel,
            "spec": spec,
            "dr4": dr4,
            "dr4_rvs": dr4_rvs,
            "dr4_ap": dr4_ap,
            "fcp": fcp,
            "tess_p": tess_p,
            "tess_multi_summary": tess_multi_summary,
            "photo_path": photo_p,
            "photo_cap": photo_cap,
            "graph_path": graph_p,
            "graph_cap": graph_cap,
            "sky_env": sky_env,
            "taxonomy": taxonomy,
            "exo": exo,
        })

    records.sort(key=lambda r: (r["priority"], r["dt_label"]), reverse=False)
    return records


def _add_finding_page(doc: Document, rec: dict[str, Any], index: int, total: int) -> None:
    spec = rec["spec"]
    dr4 = rec["dr4"]
    dr4_rvs = rec["dr4_rvs"]
    dr4_ap = rec["dr4_ap"]
    fcp = rec["fcp"]
    tess_p = rec["tess_p"]

    fill_hex, txt_hex, _ = STATUS_STYLES.get(rec["status"], ("37474F", "FFFFFF", 9))

    # 1. Banner superior compacto (Titulo + Badge de estado)
    hdr_tbl = doc.add_table(rows=1, cols=2)
    hdr_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr_tbl.autofit = False
    _set_table_borders(hdr_tbl, none=True)
    _prevent_row_split(hdr_tbl.rows[0])

    c_left, c_right = hdr_tbl.rows[0].cells
    c_left.width = Cm(13.8)
    c_right.width = Cm(4.8)
    _set_cell_shading(c_left, "0F172A")
    _set_cell_shading(c_right, fill_hex)
    _set_cell_margins(c_left, top=70, bottom=70, left=110, right=90)
    _set_cell_margins(c_right, top=70, bottom=70, left=70, right=70)
    c_left.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c_right.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p_title = c_left.paragraphs[0]
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(1)
    r1 = p_title.add_run(f"FINDING #{index}/{total}  |  {spec['short_name']}")
    r1.bold = True
    r1.font.name = "Calibri"
    r1.font.size = Pt(13)
    r1.font.color.rgb = RGBColor(0xF8, 0xFA, 0xFC)

    p_sub = c_left.add_paragraph()
    p_sub.paragraph_format.space_before = Pt(0)
    p_sub.paragraph_format.space_after = Pt(0)
    sub_id = spec["display_name"] + (f"  |  TIC {spec['tic_id']}" if spec.get("tic_id") else "")
    r_sub = p_sub.add_run(sub_id[:92])
    r_sub.font.name = "Calibri"
    r_sub.font.size = Pt(8.5)
    r_sub.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)

    p_st = c_right.paragraphs[0]
    p_st.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_st.paragraph_format.space_before = Pt(0)
    p_st.paragraph_format.space_after = Pt(1)
    r_st = p_st.add_run(f"[{rec['status']}]")
    r_st.bold = True
    r_st.font.name = "Calibri"
    r_st.font.size = Pt(10.5)
    r_st.font.color.rgb = RGBColor.from_string(txt_hex)

    p_dt = c_right.add_paragraph()
    p_dt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_dt.paragraph_format.space_before = Pt(0)
    p_dt.paragraph_format.space_after = Pt(0)
    r_dt = p_dt.add_run(rec["dt_label"])
    r_dt.font.name = "Calibri"
    r_dt.font.size = Pt(7.8)
    r_dt.font.color.rgb = RGBColor(0xF1, 0xF5, 0xF9)

    # Pequeno espacio
    sp0 = doc.add_paragraph()
    sp0.paragraph_format.space_before = Pt(2)
    sp0.paragraph_format.space_after = Pt(2)

    # 2. Tabla de datos principales (compacta, 9 filas max)
    ra_v = spec.get("ra_deg")
    dec_v = spec.get("dec_deg")
    coord_txt = (
        f"RA {ra_v:.5f} deg, Dec {dec_v:+.5f} deg  ({_deg_to_sexagesimal(ra_v, dec_v)})"
        if (ra_v is not None and dec_v is not None)
        else "N/A"
    )
    gmag_s = f"{spec['gmag']:.2f}" if spec.get("gmag") is not None else "N/A"
    bprp_s = f"{float(dr4['bp_rp']):.2f}" if dr4.get("bp_rp") not in (None, "", "None") else "N/A"
    plx_s = f"{float(dr4['parallax']):.3f} mas" if dr4.get("parallax") not in (None, "", "None") else "N/A"
    dist_s = f"{spec['dist_pc']:.1f} pc" if spec.get("dist_pc") is not None else "N/A"
    phot_txt = f"G = {gmag_s} | BP-RP = {bprp_s} | Plx = {plx_s} | d ~ {dist_s}"

    teff_s = f"{int(round(spec['teff_k']))} K" if spec.get("teff_k") else "N/A"
    r_s = f"{spec['r_primary_rsun']:.2f} R_sun" if spec.get("r_primary_rsun") else "N/A"
    logg_s = f"{float(dr4_ap['logg_gspspec_calib']):.2f}" if dr4_ap.get("logg_gspspec_calib") not in (None, "", "None") else "N/A"
    mh_s = f"{float(dr4_ap['mh_gspspec_calib']):+.2f}" if dr4_ap.get("mh_gspspec_calib") not in (None, "", "None") else "N/A"
    star_txt = f"Teff ~ {teff_s} | R ~ {r_s} | log g = {logg_s} | [M/H] = {mh_s}"

    ruwe_s = f"{spec['ruwe']:.3f}" if spec.get("ruwe") is not None else "N/A"
    gof_s = f"{spec['gof_al']:.1f} sigma" if spec.get("gof_al") is not None else "N/A"
    ex_s = f"{float(dr4['astrometric_excess_noise']):.3f} mas" if dr4.get("astrometric_excess_noise") not in (None, "", "None") else "N/A"
    astrom_txt = f"RUWE = {ruwe_s} | GOF_AL = {gof_s} | Excess Noise = {ex_s}"

    rv_val = dr4.get("radial_velocity")
    rv_err = dr4.get("radial_velocity_error")
    rv_parts = []
    if rv_val not in (None, "", "None"):
        rv_parts.append(f"RV = {float(rv_val):.2f} +/- {float(rv_err or 0):.2f} km/s")
    if spec.get("rv_gof") is not None:
        rv_parts.append(f"RV_GOF = {spec['rv_gof']:.1f} sigma")
    if spec.get("rv_amp") is not None:
        rv_parts.append(f"Amp = {spec['rv_amp']:.2f} km/s")
    if dr4_rvs.get("rv_uwe_robust") not in (None, "", "None"):
        rv_parts.append(f"RV_UWE = {float(dr4_rvs['rv_uwe_robust']):.2f}")
    if dr4.get("rv_nb_transits") not in (None, "", "None"):
        rv_parts.append(f"N_tr = {dr4['rv_nb_transits']}")
    rv_txt = " | ".join(rv_parts) if rv_parts else "Sin medicion RVS disponible"

    extra_parts = []
    if fcp.get("status") == "OK":
        pmap = fcp.get("percentiles") or {}
        rp = (pmap.get("ruwe") or {}).get("percentile")
        gp = (pmap.get("rv_renormalised_gof") or {}).get("percentile")
        extra_parts.append(f"Percentil campo (N={fcp.get('n_control')}): RUWE p{rp}, RV_GOF p{gp}")
    if rec["tess_multi_summary"]:
        extra_parts.append(f"TESS: {rec['tess_multi_summary']}")
    elif tess_p.get("classification"):
        extra_parts.append(f"TESS: {tess_p['classification']} ({tess_p.get('sector_used', 'N/A')})")
    if spec.get("comov_sep_arcsec") is not None:
        au_s = f" (~{spec['comov_sep_au']:.0f} UA)" if spec.get("comov_sep_au") else ""
        extra_parts.append(f"Comp. co-movil DR4: {spec['comov_sep_arcsec']:.3f}\"{au_s}")
    extra_txt = " | ".join(extra_parts) if extra_parts else "Sin anomalias fotometricas adicionales registradas"

    tax = rec.get("taxonomy") or {}
    exo = rec.get("exo") or {}
    tax_line = tax.get("summary_line") or f"{spec['hud_label']} -- {spec['es_arch_label']}"

    if exo and tax.get("category") == "ESTRELLA_VARIABLE":
        tpf_v = exo.get("tpf_pixel_vet") or {}
        bfpp = exo.get("bayesian_fpp") or {}
        ecc_phi = exo.get("eccentric_secondary_phase")
        e_min_s = f"e >= {abs(float(ecc_phi) - 0.5) * 3.14159265 / 2.0:.2f}" if ecc_phi is not None else "excentrica"
        rows_data = [
            ("Categoria / Subtipo", tax_line[:135]),
            ("Auditoria / Veredicto", rec["verdict"]),
            ("Coordenadas (ICRS)", coord_txt),
            ("Constelacion / Cumulo", rec.get("sky_env", "N/A")[:135]),
            ("Estrella primaria", f"Tmag = {gmag_s} | R* = {exo.get('r_star_rsun')} R_sun | Teff = {exo.get('teff_k')} K | d ~ {dist_s}"),
            ("Efemerides (EA)", f"P = {exo.get('period_days')} d | T0 = {exo.get('t0_btjd')} BTJD | dur = {(exo.get('duration_days') or 0)*24:.2f} h | {exo.get('n_sectors')} sec"),
            ("Eclipse primario / sec.", f"Prim: {exo.get('depth_ppm')} ppm (SNR={exo.get('transit_snr')}) | Sec: phi={ecc_phi} (SNR={exo.get('eccentric_secondary_snr')}, {e_min_s})"),
            ("TPF Capa B / On-Target", f"Diff-Img: {tpf_v.get('diff_offset_arcsec')}\" (SNR={tpf_v.get('diff_snr')}) | Ap 5x5/3x3={tpf_v.get('aperture_depth_ratio')} | BEB<21\": {exo.get('n_high_risk_21arcsec', 0)}"),
            ("Validacion Bayes / DR4", f"FPP(planeta)={bfpp.get('fpp')} | NFPP={bfpp.get('nfpp')} | P(EB)={((bfpp.get('posteriors') or {}).get('EB'))} | RUWE={dr4.get('ruwe', '0.99')}"),
            ("Canal / Seguimiento", rec["channel"][:115]),
        ]
    elif exo:
        rows_data = [
            ("Categoria / Subtipo", tax_line[:135]),
            ("Auditoria / Veredicto", rec["verdict"]),
            ("Coordenadas (ICRS)", coord_txt),
            ("Constelacion / Cumulo", rec.get("sky_env", "N/A")[:135]),
            ("Estrella anfitriona", f"Tmag = {gmag_s} | R* = {exo.get('r_star_rsun')} R_sun | Teff = {exo.get('teff_k')} K | d ~ {dist_s}"),
            ("Efemerides del transito", f"P = {exo.get('period_days')} d | T0 = {exo.get('t0_btjd')} BTJD | dur = {(exo.get('duration_days') or 0)*24:.2f} h | N = {exo.get('n_transits')} ({exo.get('n_sectors')} sec)"),
            ("Planeta inferido", f"Rp = {exo.get('rp_rearth')} Re ({exo.get('rp_rjup')} Rj) | depth = {exo.get('depth_ppm')} ppm | SNR = {exo.get('transit_snr')}"),
            ("Orbita / Habitabilidad", f"a = {exo.get('a_au')} UA | Teq = {exo.get('teq_k')} K | S = {exo.get('insol_earth')} Se | HZ = {exo.get('in_habitable_zone')}"),
            ("Morfologia / BEB 42\"", f"{exo.get('shape_class')} (u/v={exo.get('u_vs_v_ratio')}) | Odd/Even = {exo.get('odd_even_sigma')}s | Sec = {exo.get('secondary_snr')}s | BEB<21\": {exo.get('n_high_risk_21arcsec', 0)}"),
            ("Canal / Seguimiento", rec["channel"][:115]),
        ]
    else:
        rows_data = [
            ("Categoria / Subtipo", tax_line[:135]),
            ("Auditoria / Veredicto", rec["verdict"]),
            ("Coordenadas (ICRS)", coord_txt),
            ("Constelacion / Cumulo", rec.get("sky_env", "N/A")[:135]),
            ("Fotometria y distancia", phot_txt),
            ("Parametros estelares", star_txt),
            ("Astrometria Gaia DR4", astrom_txt),
            ("Velocidad radial (RVS)", rv_txt),
            ("Control / TESS / Par", extra_txt[:135]),
            ("Canal / Seguimiento", rec["channel"][:115]),
        ]

    tbl = doc.add_table(rows=len(rows_data), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl, color="CBD5E1", sz="4")

    for i, (k, v) in enumerate(rows_data):
        row = tbl.rows[i]
        _prevent_row_split(row)
        ck, cv = row.cells
        ck.width = Cm(4.4)
        cv.width = Cm(14.2)
        bg = "F1F5F9" if i % 2 == 0 else "FFFFFF"
        _set_cell_shading(ck, "E2E8F0")
        _set_cell_shading(cv, bg)
        _set_cell_margins(ck, top=32, bottom=32, left=75, right=65)
        _set_cell_margins(cv, top=32, bottom=32, left=75, right=65)

        pk = ck.paragraphs[0]
        pk.paragraph_format.space_before = Pt(0)
        pk.paragraph_format.space_after = Pt(0)
        rk = pk.add_run(k)
        rk.bold = True
        rk.font.name = "Calibri"
        rk.font.size = Pt(8.5)
        rk.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

        pv = cv.paragraphs[0]
        pv.paragraph_format.space_before = Pt(0)
        pv.paragraph_format.space_after = Pt(0)
        rv = pv.add_run(str(v))
        rv.font.name = "Calibri"
        rv.font.size = Pt(8.5)
        rv.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    # 3. Resumen tecnico conciso (max 240 chars para garantizar 1 carilla)
    p_just = doc.add_paragraph()
    p_just.paragraph_format.space_before = Pt(4)
    p_just.paragraph_format.space_after = Pt(4)
    rj_lbl = p_just.add_run("Resumen fisico: ")
    rj_lbl.bold = True
    rj_lbl.font.name = "Calibri"
    rj_lbl.font.size = Pt(8.5)
    rj_lbl.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    rj_txt = p_just.add_run(str(spec["justification_es"])[:240])
    rj_txt.font.name = "Calibri"
    rj_txt.font.size = Pt(8.5)
    rj_txt.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    # 4. Panel visual de 2 columnas (Foto optica real a la izquierda + Grafico/3D a la derecha)
    img_tbl = doc.add_table(rows=2, cols=2)
    img_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    img_tbl.autofit = False
    _set_table_borders(img_tbl, color="CBD5E1", sz="4")
    _prevent_row_split(img_tbl.rows[0])
    _prevent_row_split(img_tbl.rows[1])

    img_items = [
        (rec["photo_path"], rec["photo_cap"] or "Sin recorte optico disponible"),
        (rec["graph_path"], rec["graph_cap"] or "Sin grafico disponible"),
    ]
    for col_idx, (ipath, cap) in enumerate(img_items):
        c_img = img_tbl.rows[0].cells[col_idx]
        c_cap = img_tbl.rows[1].cells[col_idx]
        c_img.width = Cm(9.3)
        c_cap.width = Cm(9.3)
        _set_cell_shading(c_img, "0B1020")
        _set_cell_shading(c_cap, "F8FAFC")
        _set_cell_margins(c_img, top=40, bottom=40, left=40, right=40)
        _set_cell_margins(c_cap, top=25, bottom=25, left=60, right=60)
        c_img.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

        p_im = c_img.paragraphs[0]
        p_im.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_im.paragraph_format.space_before = Pt(0)
        p_im.paragraph_format.space_after = Pt(0)
        if ipath and ipath.exists():
            stream, dw, dh = _fit_image_stream(ipath, max_w_cm=8.7, max_h_cm=6.7)
            p_im.add_run().add_picture(stream, width=Cm(dw), height=Cm(dh))
        else:
            r_na = p_im.add_run("Imagen no disponible")
            r_na.font.name = "Calibri"
            r_na.font.size = Pt(8.5)
            r_na.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)

        p_cp = c_cap.paragraphs[0]
        p_cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cp.paragraph_format.space_before = Pt(0)
        p_cp.paragraph_format.space_after = Pt(0)
        r_cp = p_cp.add_run(cap[:85])
        r_cp.italic = True
        r_cp.font.name = "Calibri"
        r_cp.font.size = Pt(7.8)
        r_cp.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    # 5. Pie compacto de trazabilidad en la misma carilla
    p_ft = doc.add_paragraph()
    p_ft.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_ft.paragraph_format.space_before = Pt(4)
    p_ft.paragraph_format.space_after = Pt(0)
    now_str = datetime.now(LOCAL_TZ).strftime("%Y-%m-%d %H:%M")
    r_ft = p_ft.add_run(
        f"Pocho v{POCHO_VERSION} | Archivo fuente: {rec['stem']}.md | Catalogo actualizado: {now_str}"
    )
    r_ft.font.name = "Calibri"
    r_ft.font.size = Pt(7.5)
    r_ft.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)


def update_findings_docx(
    docx_path: Path | str = DEFAULT_DOCX_PATH,
    *,
    findings_dir: Path = config.FINDINGS_DIR,
    output_dir: Path = config.OUTPUT_DIR,
    db_path: Path = config.DB_PATH,
) -> dict[str, Any]:
    """
    Crea (si no existe) o actualiza completamente el catalogo DOCX maestro de findings
    (exactamente 1 carilla A4 por finding).
    """
    dest = Path(docx_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    records = _collect_finding_records(findings_dir=findings_dir, output_dir=output_dir, db_path=db_path)

    doc = Document()
    # Configurar pagina A4 con margenes compactos (1.2 cm) para asegurar <= 1 carilla por finding
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(1.2)
        sec.bottom_margin = Cm(1.1)
        sec.left_margin = Cm(1.2)
        sec.right_margin = Cm(1.2)

    if not records:
        p = doc.add_paragraph("Pocho -- Catalogo de Findings (sin hallazgos registrados aun).")
        p.runs[0].font.name = "Calibri"
        p.runs[0].font.size = Pt(11)
    else:
        total = len(records)
        for idx, rec in enumerate(records, start=1):
            _add_finding_page(doc, rec, idx, total)
            if idx < total:
                doc.add_page_break()

    doc.save(str(dest))
    return {
        "ok": True,
        "path": str(dest),
        "n_findings": len(records),
        "bytes": dest.stat().st_size,
        "findings": [r["spec"]["short_name"] for r in records],
    }


if __name__ == "__main__":
    res = update_findings_docx()
    print(json.dumps(res, indent=2, ensure_ascii=False))
