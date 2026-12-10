"""
Simulador 3D adaptativo de 5 perfiles fisicos para Pocho v2.4:
  1. single_pulsator     -> 1 estrella pulsante/rotante (modos p/g, eje, vector PM)
  2. wide_comoving_pair  -> 2 estrellas (primaria + companera visual co-movil a rho/UA + vectores PM)
  3. unresolved_binary   -> 2 estrellas orbitando el baricentro comun (eclipsante / SB / astrometrica)
  4. exoplanet_transit   -> 1 estrella anfitriona + 1 planeta compacto en transito (i ~ 89 deg)
  5. hierarchical_triple -> 3 cuerpos (SOLO con evidencia/hipotesis explicita de 3 cuerpos, ej. TYC 1477)

Salidas:
  - Animacion ASCII 3D en vivo en consola (`render_adaptive_ascii_3d`) usando los 5 perfiles nuevos.
  - Ventana emergente 3D animada + imagen optica real al lado (`render_adaptive_3d_preview(..., save_png=None)`).
  - Exportacion `sim3d_preview.png` a 300 DPI con el mismo layout de 2 paneles (3D izquierda + imagen real derecha).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
from rich.text import Text

PROFILE_LABELS: dict[str, tuple[str, str, int]] = {
    "single_pulsator": ("1-Body Pulsator", "Estrella unica pulsante / rotante (1 cuerpo)", 1),
    "wide_comoving_pair": ("2-Body Wide Pair", "Primaria + companera visual co-movil resuelta (2 cuerpos)", 2),
    "unresolved_binary": ("2-Body Binary", "Sistema binario no resuelto (2 cuerpos)", 2),
    "exoplanet_transit": ("Star + Planet", "Candidato a exoplaneta en transito (estrella + planeta)", 2),
    "hierarchical_triple": ("3-Body Hierarchical", "Sistema triple jerarquico hipotetico (3 cuerpos)", 3),
}


def _sf(val: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        s = str(val).strip()
        if not s or s in ("None", "nan", "NaN", "--", "N/A", "masked"):
            return default
        f = float(s)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _teff_to_rgb(teff_k: float) -> tuple[float, float, float]:
    if teff_k >= 9000:
        return (0.72, 0.84, 1.00)
    if teff_k >= 7200:
        return (0.84, 0.90, 1.00)
    if teff_k >= 6000:
        return (0.98, 0.97, 0.90)
    if teff_k >= 5200:
        return (1.00, 0.88, 0.50)
    if teff_k >= 4400:
        return (1.00, 0.66, 0.30)
    if teff_k >= 3600:
        return (0.98, 0.45, 0.26)
    return (0.92, 0.30, 0.24)


def _teff_to_ansi(teff_k: float) -> str:
    if teff_k >= 7200:
        return "bright_cyan"
    if teff_k >= 6000:
        return "bright_white"
    if teff_k >= 5200:
        return "bright_yellow"
    if teff_k >= 4200:
        return "yellow"
    return "red"


def _rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    return "#{:02x}{:02x}{:02x}".format(
        int(max(0, min(255, round(rgb[0] * 255)))),
        int(max(0, min(255, round(rgb[1] * 255)))),
        int(max(0, min(255, round(rgb[2] * 255)))),
    )


def _load_audit_json_for_finding(output_dir: Optional[Path]) -> dict[str, Any]:
    if not output_dir or not output_dir.exists():
        return {}
    for name in ("deep_vet_audit.json", "tyc1477_audit.json"):
        p = output_dir / name
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    return {}


def resolve_real_optical_image(output_dir: Optional[Path]) -> Optional[Path]:
    """Localiza la imagen optica real del cielo (PanSTARRS-1 / DSS2) en output/<finding>/."""
    if not output_dir or not output_dir.exists():
        return None
    for fname in ("optical_cutout.png", "tyc1477_cutout.png", "optical_cutout_raw.png", "tyc1477_cutout_raw.png"):
        p = output_dir / fname
        if p.exists():
            return p
    return None


def classify_system_profile(
    candidate: Optional[dict[str, Any]] = None,
    audit_report: Optional[dict[str, Any]] = None,
    hallazgo_text: str = "",
    profile_override: Optional[str] = None,
    output_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Inspecciona metadatos de SQLite, deep_vet_audit.json y dossier Markdown para elegir
    uno de los 5 perfiles fisicos exactos y recopilar todos sus parametros reales.
    """
    audit = audit_report or {}
    g_deep = audit.get("gaia_deep", {}) or {}
    dr4 = g_deep.get("dr4_summary", {}) or {}
    dr4_rvs = g_deep.get("dr4_all_source_rvs", {}) or {}
    dr4_ap = g_deep.get("dr4_ap_rvs", {}) or {}
    dr3_ap = g_deep.get("dr3_astrophysical", {}) or {}
    tess_p = audit.get("tess_photometry", {}) or {}
    comov = g_deep.get("co_moving_companions", []) or []

    cand = candidate or {}
    pd_data = cand.get("plot_data", {}) if isinstance(cand.get("plot_data"), dict) else {}
    astrom = pd_data.get("astrometric_metrics", {}) if isinstance(pd_data.get("astrometric_metrics"), dict) else {}
    feats = cand.get("features", {}) if isinstance(cand.get("features"), dict) else {}

    target_id = audit.get("target_id") or cand.get("target_id") or "UNKNOWN TARGET"
    signal_type = str(audit.get("signal_type") or cand.get("signal_type") or "astrometric_anomaly")
    ht_low = (hallazgo_text or "").lower()

    alias = audit.get("alias") or astrom.get("tyc_id")
    if not alias and hallazgo_text:
        for pat in (
            r"TYC\s+\d+-\d+-\d+",
            r"CD[+-]\d+\s+\d+",
            r"BD[+-]\d+\s+\d+",
            r"HD\s+\d+",
            r"HIP\s+\d+",
        ):
            m = re.search(pat, hallazgo_text)
            if m:
                alias = m.group(0)
                break
    short_name = alias or target_id
    display_name = f"{alias} ({target_id})" if (alias and alias != target_id) else target_id
    tic_id = audit.get("tic_id")
    if not tic_id and hallazgo_text:
        mt = re.search(r"TIC\s+(\d{5,})", hallazgo_text)
        if mt:
            tic_id = mt.group(1)

    ra_deg = _sf(audit.get("ra_deg")) or _sf(cand.get("ra"))
    dec_deg = _sf(audit.get("dec_deg")) or _sf(cand.get("dec"))
    gmag = _sf(dr4.get("gmag")) or _sf(audit.get("mag")) or _sf(cand.get("mag"))
    plx = _sf(dr4.get("parallax")) or _sf(astrom.get("parallax_mas"))
    dist_pc = (1000.0 / plx) if (plx and plx > 0) else None
    if dist_pc is None and hallazgo_text:
        md = re.search(r"d\s*(?:=|~|\\approx)\s*([0-9]+(?:\.[0-9]+)?)\s*(?:\\pm|\+/-)?[^p]*pc", hallazgo_text)
        if md:
            dist_pc = _sf(md.group(1))

    ruwe = _sf(dr4.get("ruwe")) or _sf(astrom.get("ruwe")) or _sf(feats.get("ruwe"))
    rv_gof = _sf(dr4.get("rv_renormalised_gof")) or _sf(astrom.get("rv_renormalised_gof")) or _sf(feats.get("rv_renormalised_gof"))
    rv_amp = _sf(dr4_rvs.get("rv_amplitude_robust")) or _sf((g_deep.get("dr3_summary") or {}).get("rv_amp_robust"))
    gof_al = _sf(dr4.get("astrometric_gof_al")) or _sf(astrom.get("astrometric_excess_noise_sig"))
    pmra = _sf(dr4.get("pmra"))
    pmdec = _sf(dr4.get("pmdec"))

    teff = (
        _sf(dr4_ap.get("teff_gspspec_calib"))
        or _sf(dr3_ap.get("teff_gspphot"))
        or _sf(astrom.get("teff_tic_k"))
    )
    if teff is None and hallazgo_text:
        for pat in (r"Teff\s*(?:=|~)\s*([0-9]{4,5})", r"`([0-9]{4,5}(?:\.[0-9]+)?)\s*K`"):
            m = re.search(pat, hallazgo_text)
            if m:
                teff = _sf(m.group(1))
                break
    if teff is None:
        bp_rp = _sf(dr4.get("bp_rp")) or _sf(feats.get("bp_rp"))
        teff = max(3200.0, min(10000.0, 8800.0 - 3200.0 * bp_rp)) if bp_rp is not None else 5778.0

    r_primary = _sf(dr3_ap.get("radius_gspphot")) or _sf(astrom.get("radius_tic_rsun"))
    if r_primary is None and hallazgo_text:
        for pat in (
            r"R\s*(?:~|=|\\approx)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:\\,)?R_\\?sun",
            r"`([0-9]+(?:\.[0-9]+)?)\s*R_sun`",
            r"([0-9]+(?:\.[0-9]+)?)\s*R_sun",
        ):
            m = re.search(pat, hallazgo_text)
            if m:
                r_primary = _sf(m.group(1))
                break
    if r_primary is None:
        mg = _sf(feats.get("abs_mag_g")) or _sf(astrom.get("abs_mag_g"))
        r_primary = max(0.25, min(15.0, 10.0 ** (0.2 * (4.83 - mg)))) if mg is not None else 1.2

    comov_sep_arcsec: Optional[float] = None
    comov_dg: Optional[float] = None
    comov_pa_deg: float = 42.0
    if comov:
        c0 = comov[0]
        comov_sep_arcsec = _sf(c0.get("sep_arcsec"))
        c0_g = _sf(c0.get("gmag"))
        if c0_g is not None and gmag is not None:
            comov_dg = round(c0_g - gmag, 2)
    elif "co-moving companion" in ht_low or "companera co-movil" in ht_low or re.search(r"`[1-9]`\s*companera\(s\)\s*co-movil", ht_low):
        m_sep = re.search(r"([0-9]+\.[0-9]+)\s*(?:\"|arcsec)", hallazgo_text)
        comov_sep_arcsec = _sf(m_sep.group(1)) if m_sep else 0.68
        m_dg = re.search(r"(?:Delta_?G|dG)\s*(?:=|~)\s*([0-9]+\.[0-9]+)", hallazgo_text, flags=re.I)
        comov_dg = _sf(m_dg.group(1)) if m_dg else 2.6

    has_comoving = bool(comov) or (comov_sep_arcsec is not None)
    tess_cls = str(tess_p.get("classification") or "")
    is_pulsator = any(
        kw in (tess_cls.lower() + " " + signal_type.lower() + " " + ht_low)
        for kw in ("pulsating", "dsct", "gdor", "rrab", "cep", "pulsadora", "rot", "by ")
    )
    is_eclipsing = (
        str(audit.get("reclassified_category") or "").upper() == "ESTRELLA_VARIABLE"
        or "binaria eclipsante" in ht_low
        or any(
            kw in (tess_cls.lower() + " " + signal_type.lower())
            for kw in ("eclipsing", "ea", "eb", "ew")
        )
    )
    is_planet = (
        not is_eclipsing
        and (
            signal_type.lower() in ("exoplanet_candidate", "single_transit_candidate", "exoplanet")
            or ("exoplanet" in signal_type.lower() and not is_pulsator)
        )
    )
    explicit_triple = (
        ("sistema triple" in ht_low or "triple jerarquico" in ht_low or "hierarchical triple" in ht_low)
        and not has_comoving
    )

    override_map = {
        "single": "single_pulsator",
        "single_pulsator": "single_pulsator",
        "wide_pair": "wide_comoving_pair",
        "wide_comoving_pair": "wide_comoving_pair",
        "binary": "unresolved_binary",
        "unresolved_binary": "unresolved_binary",
        "planet": "exoplanet_transit",
        "exoplanet_transit": "exoplanet_transit",
        "triple": "hierarchical_triple",
        "hierarchical_triple": "hierarchical_triple",
    }
    if profile_override and profile_override.lower() in override_map:
        profile = override_map[profile_override.lower()]
    elif is_planet:
        profile = "exoplanet_transit"
    elif has_comoving:
        profile = "wide_comoving_pair"
    elif explicit_triple:
        profile = "hierarchical_triple"
    elif is_pulsator and (ruwe is None or ruwe < 1.4) and (rv_gof is None or rv_gof < 5.0):
        profile = "single_pulsator"
    elif is_eclipsing or signal_type == "astrometric_anomaly" or (ruwe and ruwe >= 1.4) or (rv_gof and rv_gof >= 5.0):
        profile = "unresolved_binary"
    else:
        profile = "single_pulsator"

    hud_label, es_arch_label, n_bodies = PROFILE_LABELS[profile]
    primary_rgb = _teff_to_rgb(teff)
    primary_hex = _rgb_to_hex(primary_rgb)
    primary_ansi = _teff_to_ansi(teff)

    comov_sep_au = (round(comov_sep_arcsec * dist_pc, 1) if (comov_sep_arcsec and dist_pc) else None)
    comp_teff = max(3100.0, teff - (comov_dg or 2.5) * 700.0)
    comp_r_rsun = max(0.28, min(r_primary * 0.75, r_primary * (10.0 ** (-0.12 * (comov_dg or 2.5)))))
    comp_rgb = _teff_to_rgb(comp_teff)
    comp_hex = _rgb_to_hex(comp_rgb)
    comp_ansi = _teff_to_ansi(comp_teff)

    binary_subtype = "eclipsing" if is_eclipsing else ("astrometric_sb" if (ruwe and ruwe >= 1.4) else "spectroscopic")
    if profile == "single_pulsator":
        justification_es = (
            "Variabilidad fotometrica/pulsacional sin companera co-movil ni evidencia de binariedad orbital "
            f"(clasificacion TESS: {tess_cls or signal_type})."
        )
    elif profile == "wide_comoving_pair":
        sep_txt = f"{comov_sep_arcsec:.2f}\"" + (f" (~{comov_sep_au:.0f} UA)" if comov_sep_au else "")
        dg_txt = f", dG={comov_dg:.2f}" if comov_dg is not None else ""
        puls_txt = " + pulsadora hibrida DSCT+GDOR" if is_pulsator else ""
        justification_es = (
            f"Par fisico de 2 estrellas: candidata {short_name} A{puls_txt} y companera co-movil "
            f"resuelta por Gaia DR4 a rho = {sep_txt}{dg_txt}."
        )
    elif profile == "unresolved_binary":
        exo_d = audit.get("exoplanet_vet") or {}
        if is_eclipsing and exo_d:
            per_v = _sf(exo_d.get("period_days"))
            ecc_phi = _sf(exo_d.get("eccentric_secondary_phase"))
            ecc_snr_v = _sf(exo_d.get("eccentric_secondary_snr"))
            e_min = abs(ecc_phi - 0.5) * math.pi / 2.0 if (ecc_phi is not None and abs(ecc_phi - 0.5) > 0.02) else None
            tpf_ok = (exo_d.get("tpf_pixel_vet") or {}).get("status") == "OK" and not (exo_d.get("tpf_pixel_vet") or {}).get("diff_off_target")
            e_txt = f", eclipse secundario en phi={ecc_phi:.3f} (SNR={ecc_snr_v:.1f}, e>={e_min:.2f})" if (e_min and ecc_snr_v) else ""
            tpf_txt = ", 100% on-target (TPF Diff-Img + Aperture)" if tpf_ok else ""
            justification_es = (
                f"Binaria eclipsante excentrica (EA) de 2 estrellas no catalogada con P={per_v:.3f} d"
                f"{e_txt}{tpf_txt}."
                if per_v
                else "Binaria eclipsante (EA) no catalogada de 2 estrellas."
            )
        else:
            parts = []
            if ruwe is not None:
                parts.append(f"RUWE={ruwe:.2f}")
            if gof_al is not None:
                parts.append(f"GOF_AL={gof_al:.1f} sigma")
            if rv_gof is not None:
                parts.append(f"RV_GOF={rv_gof:.1f} sigma")
            if rv_amp is not None:
                parts.append(f"amp_RV={rv_amp:.1f} km/s")
            justification_es = (
                f"Sistema binario no resuelto de 2 cuerpos ({binary_subtype}) sobre PSF puntual limpia "
                f"({', '.join(parts) if parts else signal_type})."
            )
    elif profile == "exoplanet_transit":
        justification_es = "Transito fotometrico plano compatible con cuerpo subestelar (R_p << R_*) en orbita de canto (i ~ 89 deg)."
    else:
        justification_es = (
            "Hipotesis de 3 cuerpos (par RV interno Aa+Ab + perturbador astrometrico externo B; "
            "una binaria excentrica de 2 cuerpos tambien es viable)."
        )

    real_img = resolve_real_optical_image(output_dir)
    if real_img is None and audit.get("cutout", {}).get("path"):
        cp = Path(audit["cutout"]["path"])
        if cp.exists():
            real_img = cp

    return {
        "profile": profile,
        "hud_label": hud_label,
        "es_arch_label": es_arch_label,
        "n_bodies": n_bodies,
        "binary_subtype": binary_subtype,
        "is_pulsator": is_pulsator,
        "is_eclipsing": is_eclipsing,
        "target_id": target_id,
        "alias": alias,
        "short_name": short_name,
        "display_name": display_name,
        "tic_id": tic_id,
        "ra_deg": ra_deg,
        "dec_deg": dec_deg,
        "gmag": gmag,
        "dist_pc": round(dist_pc, 1) if dist_pc else None,
        "teff_k": round(teff, 0),
        "r_primary_rsun": round(r_primary, 2),
        "primary_rgb": primary_rgb,
        "primary_hex": primary_hex,
        "primary_ansi": primary_ansi,
        "comp_teff_k": round(comp_teff, 0),
        "comp_r_rsun": round(comp_r_rsun, 2),
        "comp_rgb": comp_rgb,
        "comp_hex": comp_hex,
        "comp_ansi": comp_ansi,
        "comov_sep_arcsec": comov_sep_arcsec,
        "comov_sep_au": comov_sep_au,
        "comov_dg": comov_dg,
        "comov_pa_deg": comov_pa_deg,
        "ruwe": ruwe,
        "gof_al": gof_al,
        "rv_gof": rv_gof,
        "rv_amp": rv_amp,
        "pmra": pmra,
        "pmdec": pmdec,
        "tess_class": tess_cls or "N/A",
        "depth_or_amp": _sf(cand.get("depth_or_amp"), 0.01),
        "justification_es": justification_es,
        "real_image_path": str(real_img) if real_img else None,
    }


def compute_scene_state(spec: dict[str, Any], phase: float) -> tuple[list[dict[str, Any]], list[tuple[np.ndarray, str, str]]]:
    """
    Calcula posiciones instantaneas 3D, radios proporcionales, etiquetas y trazas orbitales
    para cualquiera de los 5 perfiles fisicos en funcion de `phase` (radianes).
    """
    profile = spec["profile"]
    th = np.linspace(0.0, 2.0 * np.pi, 120)

    if profile == "single_pulsator":
        # 1 sola estrella central con leve pulsacion radial en funcion de phase
        r_base = 0.56 * (1.0 + 0.06 * math.sin(phase * 3.0))
        bodies = [
            {
                "id": "A",
                "short": "A*CAND",
                "label": f"CANDIDATE ({spec['short_name']}, {spec['r_primary_rsun']:.2f} R_sun)",
                "legend": f"[CANDIDATE] {spec['short_name']} ({spec['r_primary_rsun']:.2f} R_sun, {spec['teff_k']:.0f} K)",
                "pos": np.array([0.0, 0.0, 0.0]),
                "r_vis": r_base,
                "rgb": spec["primary_rgb"],
                "hex": spec["primary_hex"],
                "ansi": spec["primary_ansi"],
                "is_candidate": True,
                "is_planet": False,
                "pulsating": True,
            }
        ]
        # Anillos de pulsacion p/g expandiendose suavemente
        pulse_f = 1.0 + 0.05 * math.sin(phase * 3.0)
        trails = [
            (np.stack([0.82 * pulse_f * np.cos(th), 0.82 * pulse_f * np.sin(th), np.zeros_like(th)], axis=-1), "#58c4ff", "-"),
            (np.stack([1.15 * np.cos(th), 1.15 * np.sin(th), np.zeros_like(th)], axis=-1), "#388bfd", ":"),
        ]
        return bodies, trails

    if profile == "wide_comoving_pair":
        # 2 estrellas en orbita amplia co-movil (movimiento orbital muy lento + pulsacion en primaria)
        w = phase * 0.22 + math.radians(spec["comov_pa_deg"])
        inc = math.radians(18.0)
        c_i, s_i = math.cos(inc), math.sin(inc)
        a1, a2 = 0.42, 1.25
        p1 = np.array([-a1 * math.cos(w), -a1 * math.sin(w) * c_i, -a1 * math.sin(w) * s_i])
        p2 = np.array([a2 * math.cos(w), a2 * math.sin(w) * c_i, a2 * math.sin(w) * s_i])
        r1 = 0.34 * (1.0 + (0.04 * math.sin(phase * 3.5) if spec["is_pulsator"] else 0.0))
        r2 = max(0.14, min(0.26, r1 * (spec["comp_r_rsun"] / max(spec["r_primary_rsun"], 0.2))))
        sep_s = f"{spec['comov_sep_arcsec']:.2f}\"" if spec["comov_sep_arcsec"] else "resolved"
        au_s = f" (~{spec['comov_sep_au']:.0f} AU)" if spec["comov_sep_au"] else ""
        dg_s = f", dG={spec['comov_dg']:.2f}" if spec["comov_dg"] is not None else ""
        bodies = [
            {
                "id": "A",
                "short": "A*CAND",
                "label": f"CANDIDATE ({spec['short_name']} A, {spec['r_primary_rsun']:.2f} R_sun)",
                "legend": f"[CANDIDATE] {spec['short_name']} A ({spec['r_primary_rsun']:.2f} R_sun" + (" [DSCT+GDOR]" if spec["is_pulsator"] else "") + ")",
                "pos": p1,
                "r_vis": r1,
                "rgb": spec["primary_rgb"],
                "hex": spec["primary_hex"],
                "ansi": spec["primary_ansi"],
                "is_candidate": True,
                "is_planet": False,
                "pulsating": spec["is_pulsator"],
            },
            {
                "id": "B",
                "short": "B",
                "label": f"Co-moving B (~{spec['comp_r_rsun']:.2f} R_sun)",
                "legend": f"Companion B (Gaia DR4 resolved, rho={sep_s}{au_s}{dg_s})",
                "pos": p2,
                "r_vis": r2,
                "rgb": spec["comp_rgb"],
                "hex": spec["comp_hex"],
                "ansi": spec["comp_ansi"],
                "is_candidate": False,
                "is_planet": False,
                "pulsating": False,
            },
        ]
        tr1 = np.stack([-a1 * np.cos(th), -a1 * np.sin(th) * c_i, -a1 * np.sin(th) * s_i], axis=-1)
        tr2 = np.stack([a2 * np.cos(th), a2 * np.sin(th) * c_i, a2 * np.sin(th) * s_i], axis=-1)
        return bodies, [(tr1, "#ffd966", "--"), (tr2, "#3fb950", ":")]

    if profile == "unresolved_binary":
        sub = spec["binary_subtype"]
        inc = math.radians(86.0 if sub == "eclipsing" else 24.0)
        ecc = 0.05 if sub == "eclipsing" else 0.26
        a1, a2 = 0.56, 1.24
        c_i, s_i = math.cos(inc), math.sin(inc)
        w = phase * 1.25

        x1 = a1 * (math.cos(w) - ecc)
        y1 = a1 * math.sqrt(1.0 - ecc**2) * math.sin(w)
        p1 = np.array([x1, y1 * c_i, y1 * s_i])

        x2 = -a2 * (math.cos(w) - ecc)
        y2 = -a2 * math.sqrt(1.0 - ecc**2) * math.sin(w)
        p2 = np.array([x2, y2 * c_i, y2 * s_i])

        r_comp = max(0.30, round(spec["r_primary_rsun"] * 0.32, 2))
        bodies = [
            {
                "id": "A",
                "short": "A*CAND",
                "label": f"CANDIDATE ({spec['short_name']} A, {spec['r_primary_rsun']:.2f} R_sun)",
                "legend": f"[CANDIDATE] {spec['short_name']} A (Primary, {spec['r_primary_rsun']:.2f} R_sun)",
                "pos": p1,
                "r_vis": 0.30,
                "rgb": spec["primary_rgb"],
                "hex": spec["primary_hex"],
                "ansi": spec["primary_ansi"],
                "is_candidate": True,
                "is_planet": False,
                "pulsating": False,
            },
            {
                "id": "B",
                "short": "B",
                "label": f"Companion B (~{r_comp:.2f} R_sun)",
                "legend": f"Companion B (Unresolved orbital partner, ~{r_comp:.2f} R_sun)",
                "pos": p2,
                "r_vis": 0.16,
                "rgb": (0.35, 0.65, 1.0),
                "hex": "#58a6ff",
                "ansi": "bright_cyan",
                "is_candidate": False,
                "is_planet": False,
                "pulsating": False,
            },
        ]
        tx1 = a1 * (np.cos(th) - ecc)
        ty1 = a1 * math.sqrt(1.0 - ecc**2) * np.sin(th)
        tr1 = np.stack([tx1, ty1 * c_i, ty1 * s_i], axis=-1)
        tx2 = -a2 * (np.cos(th) - ecc)
        ty2 = -a2 * math.sqrt(1.0 - ecc**2) * np.sin(th)
        tr2 = np.stack([tx2, ty2 * c_i, ty2 * s_i], axis=-1)
        return bodies, [(tr1, "#ffd966", "--"), (tr2, "#58a6ff", "-")]

    if profile == "exoplanet_transit":
        depth = float(spec.get("depth_or_amp") or 0.01)
        r_pl_re = max(1.0, min(22.0, math.sqrt(max(depth, 1e-5)) * spec["r_primary_rsun"] * 109.1))
        inc = math.radians(88.0)
        a_p = 1.48
        w = phase * 1.4
        c_i, s_i = math.cos(inc), math.sin(inc)
        p_pl = np.array([a_p * math.cos(w), a_p * math.sin(w) * c_i, a_p * math.sin(w) * s_i])
        bodies = [
            {
                "id": "Star",
                "short": "STAR",
                "label": f"Host {spec['short_name']} ({spec['r_primary_rsun']:.2f} R_sun)",
                "legend": f"Host Star {spec['short_name']} ({spec['r_primary_rsun']:.2f} R_sun)",
                "pos": np.array([0.0, 0.0, 0.0]),
                "r_vis": 0.46,
                "rgb": spec["primary_rgb"],
                "hex": spec["primary_hex"],
                "ansi": spec["primary_ansi"],
                "is_candidate": False,
                "is_planet": False,
                "pulsating": False,
            },
            {
                "id": "b",
                "short": "PL*CAND",
                "label": f"CANDIDATE Planet b (~{r_pl_re:.1f} R_E)",
                "legend": f"[CANDIDATE] Planet b (~{r_pl_re:.1f} R_earth, i ~ 89 deg)",
                "pos": p_pl,
                "r_vis": 0.11,
                "rgb": (0.24, 0.72, 0.42),
                "hex": "#3fb950",
                "ansi": "bright_green",
                "is_candidate": True,
                "is_planet": True,
                "pulsating": False,
            },
        ]
        tr_p = np.stack([a_p * np.cos(th), a_p * np.sin(th) * c_i, a_p * np.sin(th) * s_i], axis=-1)
        return bodies, [(tr_p, "#3fb950", "-")]

    # PERFIL 5: 3-Body Hierarchical (hipotesis explicita de 3 cuerpos)
    inc_out, inc_in = math.radians(26.0), math.radians(12.0)

    def _rx(x: np.ndarray, y: np.ndarray, z: np.ndarray, a: float) -> np.ndarray:
        c, s = math.cos(a), math.sin(a)
        return np.stack([x, y * c - z * s, y * s + z * c], axis=-1)

    w_out = phase * 0.28 + 0.85
    w_in = phase * 2.1 + 1.5
    a_in, a_B, r_Aa, r_Ab = 0.56, 1.62, 0.24, 0.48
    ecc = 0.20

    bary_in = _rx(np.array(a_in * math.cos(w_out)), np.array(a_in * math.sin(w_out)), np.array(0.0), inc_out)
    p_B = _rx(np.array(-a_B * math.cos(w_out)), np.array(-a_B * math.sin(w_out)), np.array(0.0), inc_out)
    off_Aa = _rx(np.array(r_Aa * (math.cos(w_in) - ecc)), np.array(r_Aa * math.sqrt(1.0 - ecc**2) * math.sin(w_in)), np.array(0.0), inc_in)
    off_Ab = _rx(np.array(-r_Ab * (math.cos(w_in) - ecc)), np.array(-r_Ab * math.sqrt(1.0 - ecc**2) * math.sin(w_in)), np.array(0.0), inc_in)
    p_Aa, p_Ab = bary_in + off_Aa, bary_in + off_Ab

    bodies = [
        {
            "id": "Aa",
            "short": "Aa*CAND",
            "label": f"CANDIDATE ({spec['short_name']} Aa, {spec['r_primary_rsun']:.2f} R_sun)",
            "legend": f"[CANDIDATE] {spec['short_name']} Aa (Primary, {spec['r_primary_rsun']:.2f} R_sun)",
            "pos": p_Aa,
            "r_vis": 0.26,
            "rgb": spec["primary_rgb"],
            "hex": spec["primary_hex"],
            "ansi": spec["primary_ansi"],
            "is_candidate": True,
            "is_planet": False,
            "pulsating": False,
        },
        {
            "id": "Ab",
            "short": "Ab",
            "label": "Ab (inner RV)",
            "legend": "Companion Ab (Unseen inner RV pair)",
            "pos": p_Ab,
            "r_vis": 0.13,
            "rgb": (0.35, 0.65, 1.0),
            "hex": "#58a6ff",
            "ansi": "bright_cyan",
            "is_candidate": False,
            "is_planet": False,
            "pulsating": False,
        },
        {
            "id": "B",
            "short": "B",
            "label": "B (outer)",
            "legend": "Perturber B (Outer astrometric hypothesis)",
            "pos": p_B,
            "r_vis": 0.15,
            "rgb": (0.97, 0.32, 0.29),
            "hex": "#f85149",
            "ansi": "bright_red",
            "is_candidate": False,
            "is_planet": False,
            "pulsating": False,
        },
    ]
    tr_B = _rx(-a_B * np.cos(th), -a_B * np.sin(th), np.zeros_like(th), inc_out)
    tr_bary = _rx(a_in * np.cos(th), a_in * np.sin(th), np.zeros_like(th), inc_out)
    rx_g = np.cos(th) - ecc
    ry_g = math.sqrt(1.0 - ecc**2) * np.sin(th)
    tr_Ab = bary_in + _rx(-r_Ab * rx_g, -r_Ab * ry_g, np.zeros_like(th), inc_in)
    return bodies, [(tr_B, "#f85149", "-"), (tr_bary, "#ffd966", "--"), (tr_Ab, "#58a6ff", "-")]


def _project_3d(pts: np.ndarray, azim: float, elev: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ca, sa = math.cos(azim), math.sin(azim)
    ce, se = math.cos(elev), math.sin(elev)
    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
    x1 = x * ca - y * sa
    y1 = x * sa + y * ca
    y2 = y1 * ce - z * se
    z2 = y1 * se + z * ce
    cam_d = 6.0
    persp = cam_d / np.maximum(cam_d - y2, 1.5)
    return x1 * persp, z2 * persp, y2


def render_adaptive_ascii_3d(
    spec: dict[str, Any],
    phase: float,
    width: int = 80,
    height: int = 12,
) -> Text:
    """
    Animacion 3D ASCII en vivo para la pestana [3] FINDINGS de la consola,
    usando EXCLUSIVAMENTE los 5 perfiles fisicos nuevos (1, 2 o 3 cuerpos reales),
    con sombreado Lambertiano ASCII y etiqueta [CAND] en la estrella candidata.
    """
    w = max(46, int(width))
    h = max(9, int(height))
    canvas_w = w - 2
    canvas_h = max(6, h - 3)

    chars = [[" " for _ in range(canvas_w)] for _ in range(canvas_h)]
    cols = [["" for _ in range(canvas_w)] for _ in range(canvas_h)]
    zbuf = [[-1e9 for _ in range(canvas_w)] for _ in range(canvas_h)]

    azim = phase * 0.22 + 0.55
    elev = math.radians(24.0)
    bodies, trails = compute_scene_state(spec, phase)

    scale_x = (canvas_w * 0.42) / 2.0
    scale_y = (canvas_h * 0.44) / 2.0
    cx = canvas_w / 2.0
    cy = canvas_h / 2.0

    # Baricentro '+'
    if spec["n_bodies"] >= 2:
        ix0, iy0 = int(round(cx)), int(round(cy))
        if 0 <= ix0 < canvas_w and 0 <= iy0 < canvas_h:
            chars[iy0][ix0] = "+"
            cols[iy0][ix0] = "dim white"
            zbuf[iy0][ix0] = -10.0

    trail_ansi = ("dim yellow", "dim cyan", "dim red")
    for idx, (tr, _hex, _ls) in enumerate(trails):
        sx, sy, depth = _project_3d(tr, azim, elev)
        st = trail_ansi[idx % len(trail_ansi)]
        for px, py, pz in zip(sx, sy, depth):
            gx = int(round(cx + px * scale_x))
            gy = int(round(cy - py * scale_y))
            if 0 <= gx < canvas_w and 0 <= gy < canvas_h and pz > zbuf[gy][gx]:
                zbuf[gy][gx] = float(pz)
                chars[gy][gx] = "."
                cols[gy][gx] = st

    shade_ramp = ".:-=+*#%@"
    for b in bodies:
        sx, sy, depth = _project_3d(b["pos"], azim, elev)
        gx0 = cx + float(sx) * scale_x
        gy0 = cy - float(sy) * scale_y
        rad_y = max(1.0, b["r_vis"] * canvas_h * 0.42)
        rad_x = rad_y * 2.0
        color = b["ansi"]

        y_min = max(0, int(math.floor(gy0 - rad_y)))
        y_max = min(canvas_h - 1, int(math.ceil(gy0 + rad_y)))
        x_min = max(0, int(math.floor(gx0 - rad_x)))
        x_max = min(canvas_w - 1, int(math.ceil(gx0 + rad_x)))
        for yy in range(y_min, y_max + 1):
            ny = (gy0 - yy) / rad_y
            for xx in range(x_min, x_max + 1):
                nx = (xx - gx0) / rad_x
                r2 = nx * nx + ny * ny
                if r2 <= 1.0:
                    nz = math.sqrt(max(0.0, 1.0 - r2))
                    z_s = float(depth) + nz * 0.5
                    if z_s > zbuf[yy][xx]:
                        zbuf[yy][xx] = z_s
                        lum = max(0.15, min(1.0, -0.45 * nx + 0.45 * ny + 0.77 * nz))
                        ch = shade_ramp[min(len(shade_ramp) - 1, int(lum * (len(shade_ramp) - 1)))]
                        chars[yy][xx] = ch
                        cols[yy][xx] = f"bold {color}" if lum > 0.65 else color

        lbl = f"[{b['short']}]" if b["is_candidate"] else b["short"]
        lx = int(round(gx0 + rad_x + 1))
        if lx + len(lbl) >= canvas_w:
            lx = max(0, int(round(gx0 - rad_x - len(lbl))))
        ly = int(round(gy0))
        if 0 <= ly < canvas_h:
            st_lbl = "bold bright_yellow" if b["is_candidate"] else f"bold {color}"
            for k, ch in enumerate(lbl):
                if 0 <= lx + k < canvas_w:
                    chars[ly][lx + k] = ch
                    cols[ly][lx + k] = st_lbl

    out = Text(no_wrap=True)
    hdr = f" 3D LIVE ({spec['hud_label']} | {spec['n_bodies']} body) " if spec["n_bodies"] == 1 else f" 3D LIVE ({spec['hud_label']} | {spec['n_bodies']} bodies) "
    out.append("+" + hdr[:canvas_w].ljust(canvas_w, "-") + "+\n", style="bold cyan")
    for r_i in range(canvas_h):
        out.append("|", style="dim white")
        for x_i in range(canvas_w):
            st = cols[r_i][x_i]
            out.append(chars[r_i][x_i], style=st if st else None)
        out.append("|\n", style="dim white")
    out.append("+" + ("-" * canvas_w) + "+\n", style="dim white")
    foot = f"[M: Abrir Ventana 3D Animada + Imagen Real]  {spec['short_name']} ({spec['r_primary_rsun']:.2f} R_sun, {spec['teff_k']:.0f} K)"
    out.append(foot[:w], style="bold green")
    return out


def _sphere_mesh(cx: float, cy: float, cz: float, radius: float, res: int = 16, pulsating: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.linspace(0.0, 2.0 * np.pi, res)
    v = np.linspace(0.0, np.pi, res // 2 + 1)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    r_m = radius * (1.0 + 0.05 * np.sin(3.0 * vv) * np.cos(2.0 * uu)) if pulsating else radius
    x = cx + r_m * np.cos(uu) * np.sin(vv)
    y = cy + r_m * np.sin(uu) * np.sin(vv)
    z = cz + r_m * np.cos(vv)
    return x, y, z


def render_adaptive_3d_preview(
    spec: dict[str, Any],
    save_png: Optional[Path | str] = None,
    dpi: int = 300,
) -> Optional[Path]:
    """
    Layout unificado de 2 paneles:
      - Izquierda: sistema orbitando en 3D con sus proporciones reales y etiquetas (animado en vivo
                   si `save_png is None`, o snapshot HD 300 DPI si `save_png` es provisto).
      - Derecha:   imagen optica real del cielo (`optical_cutout.png` / `tyc1477_cutout.png`).
    """
    import matplotlib

    is_static = save_png is not None
    if is_static:
        matplotlib.use("Agg")
        out_path: Optional[Path] = Path(save_png)
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_path = None
        for _bk in ("QtAgg", "TkAgg", "GTK3Agg"):
            try:
                matplotlib.use(_bk, force=True)
                break
            except Exception:
                continue

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.lines import Line2D
    from PIL import Image

    plt.style.use("dark_background")
    plt.rcParams.update(
        {
            "figure.facecolor": "#050811",
            "axes.facecolor": "#050811",
            "axes.edgecolor": "#162238",
            "text.color": "#d6e2f5",
            "font.family": "monospace",
        }
    )

    fig = plt.figure(figsize=(14.0, 6.6), dpi=(dpi if is_static else 120))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    aximg = fig.add_subplot(1, 2, 2)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.10, wspace=0.06)

    fig.suptitle(
        f"POCHO 3D + REAL SKY | {spec['display_name']}  |  {spec['hud_label'].upper()}",
        fontsize=11.0,
        fontweight="bold",
        color="#6ec1ff",
    )

    # --- Panel Izquierdo: Escena 3D ---
    ax3d.set_facecolor("#050811")
    for pane in (ax3d.xaxis.pane, ax3d.yaxis.pane, ax3d.zaxis.pane):
        pane.set_facecolor((0.02, 0.035, 0.075, 0.92))
        pane.set_edgecolor("#162238")
    ax3d.xaxis._axinfo["grid"]["color"] = "#162238"
    ax3d.yaxis._axinfo["grid"]["color"] = "#162238"
    ax3d.zaxis._axinfo["grid"]["color"] = "#162238"
    ax3d.set_xlim(-2.1, 2.1)
    ax3d.set_ylim(-2.1, 2.1)
    ax3d.set_zlim(-1.45, 1.45)
    ax3d.set_box_aspect((1.0, 1.0, 0.68))
    ax3d.set_xlabel("X [rel]", fontsize=7.5, color="#7f95b8")
    ax3d.set_ylabel("Y [rel]", fontsize=7.5, color="#7f95b8")
    ax3d.set_zlabel("Z [rel]", fontsize=7.5, color="#7f95b8")
    ax3d.tick_params(colors="#6c82a3", labelsize=7)
    ax3d.set_title(
        f"3D Orbital System -- {spec['hud_label']}"
        + (" (HYPOTHETICAL)" if spec["profile"] == "hierarchical_triple" else ""),
        fontsize=9.5,
        pad=8,
        color="#ffbe76" if spec["profile"] == "hierarchical_triple" else "#b8d4ff",
    )

    if spec["n_bodies"] >= 2:
        ax3d.scatter([0.0], [0.0], [0.0], color="#ffffff", marker="+", s=60, alpha=0.8)

    # Leyenda fija con las proporciones y cual es la CANDIDATA
    init_bodies, _ = compute_scene_state(spec, 0.0)
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=b["hex"],
            markeredgecolor="#ffd966" if b["is_candidate"] else b["hex"],
            markeredgewidth=2.0 if b["is_candidate"] else 0.8,
            markersize=8.5 if b["is_candidate"] else 6.8,
            label=b["legend"],
        )
        for b in init_bodies
    ]
    ax3d.legend(
        handles=legend_handles,
        loc="upper left",
        fontsize=7.2,
        frameon=True,
        facecolor="#0a1020",
        edgecolor="#1e3154",
        labelcolor="#d6e2f5",
    )

    # HUD compacto abajo a la izquierda
    hud_lines = [
        f"ARCH    : {spec['hud_label']} ({spec['n_bodies']})",
        f"Teff/R* : {spec['teff_k']:.0f} K | {spec['r_primary_rsun']:.2f} R_sun",
        f"G / d   : {spec['gmag']:.2f} mag | {spec['dist_pc']} pc" if (spec["gmag"] and spec["dist_pc"]) else f"G mag   : {spec['gmag']}",
    ]
    if spec["ruwe"] is not None:
        hud_lines.append(f"DR4 Ast : RUWE={spec['ruwe']:.2f} | GOF={spec['gof_al']:.1f}s" if spec["gof_al"] else f"DR4 Ast : RUWE={spec['ruwe']:.2f}")
    if spec["rv_gof"] is not None:
        rv_a = f" | Amp={spec['rv_amp']:.1f} km/s" if spec["rv_amp"] else ""
        hud_lines.append(f"DR4 RVS : GOF={spec['rv_gof']:.1f}s{rv_a}")
    ax3d.text2D(
        0.02,
        0.02,
        "\n".join(hud_lines),
        transform=ax3d.transAxes,
        fontsize=6.9,
        color="#a9c6eb",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#080e1c", edgecolor="#1e3154", alpha=0.92),
    )

    # --- Panel Derecho: Imagen Optica Real del Cielo ---
    aximg.set_facecolor("#050811")
    aximg.set_xticks([])
    aximg.set_yticks([])
    real_img_path = Path(spec["real_image_path"]) if spec.get("real_image_path") else None
    if real_img_path and real_img_path.exists():
        try:
            with Image.open(real_img_path) as im:
                arr = np.asarray(im.convert("RGB"))
            aximg.imshow(arr)
            aximg.set_title(f"Real Optical Sky Image ({real_img_path.name})", fontsize=9.5, pad=8, color="#b8d4ff")
        except Exception as exc:
            aximg.text(0.5, 0.5, f"[ERROR cargando imagen real]\n{exc}", ha="center", va="center", color="#f85149", fontsize=9)
    else:
        aximg.text(
            0.5,
            0.5,
            f"Sin imagen optica real en output/\nRA={spec.get('ra_deg')} Dec={spec.get('dec_deg')}",
            ha="center",
            va="center",
            color="#8fa8cc",
            fontsize=9.5,
        )
        aximg.set_title("Real Optical Sky Image (Not available)", fontsize=9.5, pad=8, color="#8fa8cc")

    # Pie con justificacion fisica
    just_txt = spec["justification_es"]
    if len(just_txt) > 125:
        just_txt = just_txt[:122].rsplit(" ", 1)[0] + "..."
    fig.text(0.50, 0.045, just_txt, ha="center", fontsize=8.1, color="#8fa8cc")

    # Dibujo de frame (usado tanto para snapshot 300 DPI como para animacion interactiva en vivo)
    dynamic_artists: list[Any] = []
    sphere_res = 22 if is_static else 12
    ring_th = np.linspace(0.0, 2.0 * np.pi, 36)
    anim_state = {"paused": False, "closed": False, "phase": 0.4}
    anim_holder: list[Any] = []

    def _draw_frame(_frame_idx: int) -> None:
        nonlocal dynamic_artists
        if anim_state["closed"]:
            return
        if anim_state["paused"] and dynamic_artists:
            return
        for art in dynamic_artists:
            try:
                art.remove()
            except Exception:
                pass
        dynamic_artists = []

        if not is_static:
            anim_state["phase"] += 0.14
        phase = anim_state["phase"]
        bodies, trails = compute_scene_state(spec, phase)

        for tr, col_h, ls in trails:
            ln = ax3d.plot(tr[:, 0], tr[:, 1], tr[:, 2], color=col_h, linestyle=ls, linewidth=1.35, alpha=0.68)[0]
            dynamic_artists.append(ln)

        # Vectores PM en 1-Body Pulsator o 2-Body Wide Pair
        if spec["profile"] in ("single_pulsator", "wide_comoving_pair"):
            pm_x = float(spec["pmra"] or 10.0)
            pm_y = float(spec["pmdec"] or -7.0)
            pm_n = max(math.hypot(pm_x, pm_y), 1e-3)
            vx, vy = 0.60 * pm_x / pm_n, 0.60 * pm_y / pm_n
            for b in bodies:
                bx, by, bz = float(b["pos"][0]), float(b["pos"][1]), float(b["pos"][2])
                q = ax3d.quiver(bx, by, bz - 0.42, vx, vy, 0.0, color="#3fb950", lw=1.6, arrow_length_ratio=0.25)
                dynamic_artists.append(q)

        for b in bodies:
            px, py, pz = float(b["pos"][0]), float(b["pos"][1]), float(b["pos"][2])
            sx, sy, sz = _sphere_mesh(px, py, pz, b["r_vis"], res=sphere_res, pulsating=b["pulsating"])
            surf = ax3d.plot_surface(
                sx,
                sy,
                sz,
                color=b["hex"],
                shade=True,
                linewidth=0.0,
                antialiased=is_static,
            )
            dynamic_artists.append(surf)
            if b["is_candidate"]:
                rh = b["r_vis"] * 1.48
                halo = ax3d.plot(
                    px + rh * np.cos(ring_th),
                    py + rh * np.sin(ring_th),
                    np.full_like(ring_th, pz),
                    color="#ffd966",
                    linestyle="--",
                    linewidth=1.5,
                    alpha=0.95,
                )[0]
                dynamic_artists.append(halo)
                txt = ax3d.text(
                    px,
                    py,
                    pz + b["r_vis"] + 0.17,
                    f"CANDIDATE ({b['id']})",
                    color="#ffd966",
                    fontsize=8.3,
                    fontweight="bold",
                    ha="center",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="#050811", edgecolor="#ffd966", alpha=0.90),
                )
            else:
                txt = ax3d.text(
                    px,
                    py,
                    pz + b["r_vis"] + 0.13,
                    b["label"],
                    color=b["hex"],
                    fontsize=7.8,
                    fontweight="bold",
                    ha="center",
                )
            dynamic_artists.append(txt)

    elev0 = 14 if (spec["profile"] == "exoplanet_transit" or spec["is_eclipsing"]) else 24
    ax3d.view_init(elev=elev0, azim=-48)

    if is_static and out_path is not None:
        _draw_frame(0)
        fig.savefig(str(out_path), dpi=dpi, facecolor="#050811")
        plt.close(fig)
        return out_path

    # Ventana emergente interactiva animada en vivo
    fig.text(
        0.50,
        0.012,
        "[Mouse: Rotar/Zoom 3D  |  Espacio: Pausar/Reanudar  |  Esc / q / X: Cerrar]",
        ha="center",
        fontsize=8.2,
        color="#6ec1ff",
    )

    def _stop_and_close(_event: Any = None) -> None:
        anim_state["closed"] = True
        if anim_holder:
            try:
                anim_holder[0].event_source.stop()
            except Exception:
                pass
        try:
            plt.close(fig)
        except Exception:
            pass

    def _on_key(event: Any) -> None:
        k = (event.key or "").lower()
        if k in ("escape", "q"):
            _stop_and_close()
        elif k == " ":
            anim_state["paused"] = not anim_state["paused"]

    fig.canvas.mpl_connect("close_event", _stop_and_close)
    fig.canvas.mpl_connect("key_press_event", _on_key)
    try:
        fig.canvas.manager.set_window_title(f"Pocho 3D + Real Sky -- {spec['display_name']} (Esc/q to close)")
    except Exception:
        pass

    _draw_frame(0)
    anim = FuncAnimation(fig, _draw_frame, frames=None, interval=180, blit=False, cache_frame_data=False)
    anim_holder.append(anim)
    plt.show()
    return None


def build_finding_technical_summary(
    spec: dict[str, Any],
    view_mode: str = "sim3d",
    image_path: Optional[Path] = None,
    taxonomy: Optional[dict[str, Any]] = None,
) -> str:
    ra_s = f"{spec['ra_deg']:.5f} deg" if spec.get("ra_deg") is not None else "N/A"
    dec_s = f"{spec['dec_deg']:+.5f} deg" if spec.get("dec_deg") is not None else "N/A"
    d_s = f"{spec['dist_pc']:.1f} pc" if spec.get("dist_pc") is not None else "N/A"
    g_s = f"{spec['gmag']:.2f}" if spec.get("gmag") is not None else "N/A"
    dg_s = f" | dG = {spec['comov_dg']:.2f}" if spec.get("comov_dg") is not None else ""
    img_lbl = Path(spec["real_image_path"]).name if spec.get("real_image_path") else "N/A"
    lines = []
    if taxonomy:
        tags = " ".join(f"[{t}]" for t in (taxonomy.get("traits") or []))
        lines.append(f"CATEGORIA / SUBTIPO    : {taxonomy.get('category_label')} > {taxonomy.get('subcategory')}")
        if tags:
            lines.append(f"PARTICULARIDADES       : {tags}")
    lines.extend([
        f"ARQUITECTURA DETECTADA : {spec['es_arch_label']}  [{spec['hud_label']}]",
        f"JUSTIFICACION FISICA   : {spec['justification_es']}",
        f"IDENTIFICACION         : {spec['display_name']}" + (f" | TIC {spec['tic_id']}" if spec.get("tic_id") else ""),
        f"COORDENADAS / DIST.    : RA {ra_s} | Dec {dec_s} | d = {d_s} | G = {g_s}{dg_s} | Imagen real: {img_lbl}",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import config
    import db

    parser = argparse.ArgumentParser(description="Pocho 3D Animated Orbit + Real Optical Sky Window")
    parser.add_argument("--candidate-id", type=int, default=None)
    parser.add_argument("--hallazgo", type=Path, default=None)
    parser.add_argument("--db", type=Path, default=config.DB_PATH)
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--save-png", type=Path, default=None)
    parser.add_argument("--save-html", type=Path, default=None)
    parser.add_argument("--backend", choices=("html", "matplotlib"), default="html")
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)

    cand = db.get_candidate_by_id(args.candidate_id, db_path=args.db) if args.candidate_id else None
    h_text = args.hallazgo.read_text(encoding="utf-8", errors="ignore") if (args.hallazgo and args.hallazgo.exists()) else ""
    out_dir = (config.OUTPUT_DIR / args.hallazgo.stem) if args.hallazgo else None
    if out_dir is None and cand is not None:
        # Buscar carpeta output coincidente por target_id
        tid_slug = re.sub(r"[^A-Za-z0-9]+", "_", str(cand.get("target_id", ""))).strip("_")
        if config.OUTPUT_DIR.exists():
            for sub in sorted(config.OUTPUT_DIR.iterdir()):
                if sub.is_dir() and tid_slug in sub.name:
                    out_dir = sub
                    break
    audit = _load_audit_json_for_finding(out_dir)
    spec = classify_system_profile(
        candidate=cand,
        audit_report=audit,
        hallazgo_text=h_text,
        profile_override=args.profile,
        output_dir=out_dir,
    )
    if args.save_png is not None or args.backend == "matplotlib":
        render_adaptive_3d_preview(spec, save_png=args.save_png, dpi=args.dpi)
        return 0

    from utils.sim3d_html import generate_stellar_lab_html, open_stellar_lab_html

    if args.save_html is not None:
        html_dest = args.save_html
    elif out_dir is not None and out_dir.exists():
        html_dest = out_dir / "sim3d_interactive.html"
    else:
        slug = re.sub(r"[^a-z0-9]+", "-", str(spec.get("short_name") or "target").lower()).strip("-") or "target"
        html_dest = Path("/tmp") / f"pocho_sim3d_{slug}.html"

    generate_stellar_lab_html(spec, html_dest, audit_report=audit, output_dir=out_dir)
    if not args.no_open:
        open_stellar_lab_html(html_dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
