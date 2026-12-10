"""
Generador HTML5 Canvas 3D interactivo (Stellar Lab -- Pocho Edition).

Adapta la plantilla visual `sistema_estelar_3d.html` para generar automaticamente
una escena orbital 3D en 60 FPS acorde a los parametros fisicos reales del objeto
detectado por Pocho (5 arquitecturas fisicas + catalogo completo de tipos celestes),
en layout dividido de 2 paneles:
  - Izquierda: simulador orbital 3D interactivo (orbitas keplerianas, proporciones
    de radio/color segun Teff, halo dorado CANDIDATE, cuadricula espacial, drag 3D).
  - Derecha: imagen optica real del cielo (PanSTARRS-1 / DSS2 embebida en base64)
    + ficha fisica + panel de controles interactivos Stellar Lab.

Cero dependencias externas (100% offline/autocontenido) y cero emojis.
"""

from __future__ import annotations

import base64
import html
import json
import math
import shutil
import subprocess
import webbrowser
from pathlib import Path
from typing import Any, Optional


def _sf(val: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        s = str(val).strip()
        if not s or s in ("None", "nan", "NaN", "--", "N/A", "masked"):
            return default
        f = float(s)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _infer_star_body_type(teff_k: float, r_rsun: float, is_pulsator: bool) -> str:
    if is_pulsator:
        return "pulsator"
    if r_rsun >= 8.0:
        return "giant"
    if r_rsun >= 2.2:
        return "subgiant"
    if teff_k <= 3900.0 and r_rsun <= 0.75:
        return "red_dwarf"
    return "star"


def _infer_primary_mass(teff_k: float, r_rsun: float) -> float:
    if r_rsun >= 2.5 and teff_k <= 5400.0:
        return 1.35
    if teff_k >= 7000.0:
        return 1.65
    if teff_k >= 6000.0:
        return 1.20
    if teff_k >= 5200.0:
        return 0.98
    if teff_k >= 4200.0:
        return 0.78
    return 0.45


def _infer_companion_type(spec: dict[str, Any], audit: dict[str, Any]) -> tuple[str, str, float, float, str]:
    """Devuelve (type, label, mass_msun, radius_rsun, color_hex) coherente con la evidencia."""
    profile = spec["profile"]
    teff = float(spec.get("teff_k") or 5778.0)
    r_p = float(spec.get("r_primary_rsun") or 1.2)
    rv_amp = _sf(spec.get("rv_amp"))
    comp_hex = spec.get("comp_hex") or "#ff9c6e"
    comp_r = float(spec.get("comp_r_rsun") or max(0.35, r_p * 0.48))

    if profile == "exoplanet_transit":
        exo = audit.get("exoplanet_vet", {}) or {}
        rp_re = _sf(exo.get("rp_rearth"))
        if rp_re is not None:
            if rp_re < 2.0:
                ptype, plbl, pcol = "rocky", f"Super-Tierra b ({rp_re:.1f} Re)", "#7fa9d9"
            elif rp_re < 6.0:
                ptype, plbl, pcol = "ice", f"Sub-Neptuno b ({rp_re:.1f} Re)", "#6ec1ff"
            else:
                ptype, plbl, pcol = "gas", f"Gigante b ({rp_re / 11.209:.2f} Rj)", "#e0b084"
            return (ptype, plbl, 0.001, max(0.05, rp_re / 109.076), pcol)
        return ("gas", "Planeta candidato b", 0.001, max(0.08, r_p * 0.11), "#6ec1ff")

    if profile == "wide_comoving_pair":
        dg = _sf(spec.get("comov_dg")) or 2.6
        if dg >= 3.5:
            return ("red_dwarf", "Companera co-movil B (K/M)", 0.45, max(0.35, min(0.75, comp_r)), "#ff8a5c")
        return ("star", "Companera co-movil B", 0.72, max(0.55, comp_r), comp_hex)

    # Binaria no resuelta o triple jerarquico
    if rv_amp is not None and rv_amp >= 60.0:
        return ("neutron", "Companera compacta / oscura", 1.40, 0.28, "#b8a0ff")
    if rv_amp is not None and rv_amp >= 20.0:
        return ("red_dwarf", "Companera RV (K/M o WD)", 0.58, max(0.45, min(0.95, r_p * 0.30)), "#ff9b6a")
    return ("star", "Companera B (no resuelta)", 0.65, max(0.45, min(1.05, comp_r)), comp_hex)


def _encode_image_data_uri(img_path: Optional[Path]) -> tuple[Optional[str], str]:
    if not img_path or not img_path.exists():
        return None, "Sin imagen optica"
    try:
        from io import BytesIO
        from PIL import Image

        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            if max(rgb.width, rgb.height) > 900:
                rgb.thumbnail((900, 900), Image.Resampling.LANCZOS)
            buf = BytesIO()
            rgb.save(buf, format="WEBP", quality=86, method=5)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/webp;base64,{b64}", img_path.name
    except Exception:
        ext = img_path.suffix.lower().lstrip(".")
        mime = {
            "png": "image/png",
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "webp": "image/webp",
        }.get(ext, "image/png")
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}", img_path.name


def build_stellar_lab_config(
    spec: dict[str, Any],
    *,
    audit_report: Optional[dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Convierte el `spec` fisico de Pocho en el objeto JSON `CONFIG` del motor HTML5 3D."""
    audit = audit_report or {}
    g_deep = audit.get("gaia_deep", {}) or {}
    dr4 = g_deep.get("dr4_summary", {}) or {}
    dr4_rvs = g_deep.get("dr4_all_source_rvs", {}) or {}
    tess_p = audit.get("tess_photometry", {}) or {}

    profile = spec["profile"]
    short_name = spec["short_name"]
    teff = float(spec.get("teff_k") or 5778.0)
    r_p = float(spec.get("r_primary_rsun") or 1.2)
    p_hex = spec.get("primary_hex") or "#ffd36b"
    p_type = _infer_star_body_type(teff, r_p, bool(spec.get("is_pulsator")))
    p_mass = _infer_primary_mass(teff, r_p)

    # Radio visual en pixeles escalado de forma proporcional y legible (entre 10 y 26 px)
    r_p_px = round(max(11.0, min(24.0, 9.5 + 4.8 * math.log1p(r_p))), 1)

    comp_type, comp_label, comp_mass, comp_r_rsun, comp_hex = _infer_companion_type(spec, audit)
    r_c_px = round(
        max(5.5, min(r_p_px * 0.85, r_p_px * ((comp_r_rsun / max(r_p, 0.25)) ** 0.55))),
        1,
    )
    if profile == "exoplanet_transit":
        r_c_px = round(max(4.5, min(8.5, r_p_px * 0.28)), 1)

    # Estimacion razonable de excentricidad (ajustable en vivo con slider)
    rv_skew = _sf(dr4_rvs.get("rv_skewness"))
    if profile == "exoplanet_transit":
        ecc = 0.04
    elif profile == "wide_comoving_pair":
        ecc = 0.28
    elif rv_skew is not None and abs(rv_skew) >= 1.0:
        ecc = round(min(0.68, max(0.32, 0.24 + 0.16 * abs(rv_skew))), 2)
    elif spec.get("is_eclipsing"):
        ecc = 0.08
    else:
        ecc = 0.35

    # Inclinacion de camara inicial (de canto para transitos/eclipsantes, oblicua para el resto)
    tilt_deg = 78 if (profile == "exoplanet_transit" or spec.get("is_eclipsing")) else 54

    # Datos de pulsacion (si aplica)
    tess_freqs: list[str] = []
    if output_dir and output_dir.exists():
        for p_tm in sorted(output_dir.glob("*_tess_multisector.json")):
            try:
                tm = json.loads(p_tm.read_text(encoding="utf-8"))
                secs = tm.get("sectors_analyzed") or []
                if secs:
                    for pk in (secs[-1].get("top5_peaks") or [])[:3]:
                        tess_freqs.append(f"{pk['freq_cd']:.3f} c/d ({pk['amp_ppt']:.2f} ppt)")
            except Exception:
                pass
            break

    # Periodo visual de animacion (segundos por vuelta en velocidad 1x)
    period_vis = 6.2
    if profile == "exoplanet_transit":
        period_vis = 5.5
    elif profile == "wide_comoving_pair":
        period_vis = 18.0
    elif profile == "hierarchical_triple":
        period_vis = 4.6

    primary_obj = {
        "id": "Aa" if profile == "hierarchical_triple" else "A",
        "name": f"{short_name} (CANDIDATA)",
        "shortLabel": f"{short_name} Aa [CANDIDATA]" if profile == "hierarchical_triple" else f"{short_name} [CANDIDATA]",
        "type": p_type,
        "mass": p_mass,
        "radiusRsun": round(r_p, 2),
        "radius": r_p_px,
        "teffK": int(round(teff)),
        "color": p_hex,
        "isCandidate": True,
        "pulsating": bool(spec.get("is_pulsator")),
    }

    companion_obj = {
        "id": "Ab" if profile == "hierarchical_triple" else "B",
        "name": comp_label,
        "shortLabel": "Ab (comp. RV interna)" if profile == "hierarchical_triple" else comp_label,
        "type": comp_type,
        "mass": comp_mass,
        "radiusRsun": round(comp_r_rsun, 2),
        "radius": r_c_px,
        "color": comp_hex,
        "isCandidate": False,
        "pulsating": False,
    }

    outer_obj = None
    if profile == "hierarchical_triple":
        r_out_px = round(max(6.5, min(11.0, r_p_px * 0.44)), 1)
        outer_obj = {
            "id": "B",
            "name": "Perturbador externo B (hipotetico)",
            "shortLabel": "B (perturbador astrom.)",
            "type": "star",
            "mass": 0.62,
            "radiusRsun": round(max(0.55, r_p * 0.25), 2),
            "radius": r_out_px,
            "color": "#ff9e74",
            "isCandidate": False,
            "pulsating": False,
            "outerPeriod": 15.5,
            "outerEcc": 0.26,
            "outerInclination": 22.0,
        }

    # Cuerpos extra para el modo "planetary" / exoplanet_transit
    extra_bodies: list[dict[str, Any]] = []
    exo = audit.get("exoplanet_vet", {}) or {}
    if profile == "exoplanet_transit":
        rp_re = _sf(exo.get("rp_rearth"))
        rp_tag = f" ({rp_re:.1f} Re)" if rp_re is not None else ""
        extra_bodies.append({
            "name": f"{short_name} b [CANDIDATO]{rp_tag}",
            "shortLabel": f"{short_name} b [CANDIDATO]{rp_tag}",
            "type": comp_type,
            "mass": comp_mass,
            "orbit": 1.48,
            "period": 5.2,
            "e": ecc,
            "phase": 0.2,
            "inclination": 1.8,
            "color": comp_hex,
            "radius": r_c_px,
            "ring": bool(rp_re is not None and rp_re >= 7.0),
            "isCandidate": True,
        })

    # Telemetria real para el HUD y panel lateral
    ra_s = f"{spec['ra_deg']:.5f} deg" if spec.get("ra_deg") is not None else "N/A"
    dec_s = f"{spec['dec_deg']:+.5f} deg" if spec.get("dec_deg") is not None else "N/A"
    dist_s = f"{spec['dist_pc']:.1f} pc" if spec.get("dist_pc") is not None else "N/A"
    gmag_s = f"{spec['gmag']:.2f}" if spec.get("gmag") is not None else "N/A"

    metrics: list[dict[str, str]] = [
        {"k": "Arquitectura", "v": spec["hud_label"]},
        {"k": "Coordenadas", "v": f"{ra_s} / {dec_s}"},
        {"k": "Magnitud / Dist.", "v": f"G = {gmag_s} | d = {dist_s}"},
        {"k": "Estrella primaria", "v": f"Teff ~ {int(round(teff))} K | R ~ {r_p:.2f} R_sun"},
    ]
    if spec.get("ruwe") is not None:
        gof_s = f" | GOF_AL {spec['gof_al']:.1f}s" if spec.get("gof_al") is not None else ""
        metrics.append({"k": "Gaia DR4 Astrom.", "v": f"RUWE = {spec['ruwe']:.3f}{gof_s}"})
    if spec.get("rv_gof") is not None or spec.get("rv_amp") is not None:
        parts = []
        if spec.get("rv_gof") is not None:
            parts.append(f"RV_GOF = {spec['rv_gof']:.1f}s")
        if spec.get("rv_amp") is not None:
            parts.append(f"amp = {spec['rv_amp']:.2f} km/s")
        metrics.append({"k": "Gaia DR4 RVS", "v": " | ".join(parts)})
    if spec.get("comov_sep_arcsec") is not None:
        au_s = f" (~{spec['comov_sep_au']:.0f} UA)" if spec.get("comov_sep_au") else ""
        dg_s = f", dG={spec['comov_dg']:.2f}" if spec.get("comov_dg") is not None else ""
        metrics.append({"k": "Par co-movil DR4", "v": f"rho = {spec['comov_sep_arcsec']:.3f}\"{au_s}{dg_s}"})
    if exo:
        metrics.append({
            "k": "Transito TESS",
            "v": f"P={exo.get('period_days')}d | {exo.get('depth_ppm')} ppm | SNR={exo.get('transit_snr')}",
        })
        metrics.append({
            "k": "Planeta inferido",
            "v": f"Rp={exo.get('rp_rearth')} Re ({exo.get('rp_rjup')} Rj) | Teq={exo.get('teq_k')} K | HZ={exo.get('in_habitable_zone')}",
        })
        metrics.append({
            "k": "Morfologia / BEB",
            "v": f"{exo.get('shape_class')} | Odd/Even={exo.get('odd_even_sigma')}s | BEB 42\"={'OK' if exo.get('beb_clear') else 'RISK'}",
        })
    if tess_freqs:
        metrics.append({"k": "Modos TESS", "v": " | ".join(tess_freqs[:2])})
    elif tess_p.get("classification"):
        metrics.append({"k": "Fotometria TESS", "v": str(tess_p["classification"])})

    survey_label = (audit.get("cutout") or {}).get("survey") or (
        "DSS2 Color" if (spec.get("dec_deg") is not None and float(spec["dec_deg"]) <= -29.5) else "PanSTARRS-1"
    )

    return {
        "pochoVersion": "2.4.0",
        "scene": profile,
        "hudLabel": spec["hud_label"],
        "archLabelEs": spec["es_arch_label"],
        "justificationEs": spec["justification_es"],
        "displayName": spec["display_name"],
        "shortName": short_name,
        "ticId": spec.get("tic_id"),
        "surveyLabel": survey_label,
        "primary": primary_obj,
        "companion": companion_obj,
        "outerBody": outer_obj,
        "period": period_vis,
        "eccentricity": ecc,
        "tiltDeg": tilt_deg,
        "pmra": _sf(spec.get("pmra")) or _sf(dr4.get("pmra")) or 10.0,
        "pmdec": _sf(spec.get("pmdec")) or _sf(dr4.get("pmdec")) or -6.0,
        "comovSepArcsec": _sf(spec.get("comov_sep_arcsec")),
        "comovSepAu": _sf(spec.get("comov_sep_au")),
        "comovDg": _sf(spec.get("comov_dg")),
        "tessFreqs": tess_freqs,
        "bodies": extra_bodies,
        "metrics": metrics,
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pocho Stellar Lab 3D -- __PAGE_TITLE__</title>
<style>
:root{
  color-scheme:dark;
  --bg:#050711;
  --panel:#0b1020ee;
  --card:#0e1529;
  --line:#27334d;
  --muted:#98a5be;
  --cyan:#75d9ff;
  --gold:#ffd966;
  --green:#5fe38e;
}
*{box-sizing:border-box}
html,body{
  margin:0;width:100%;height:100%;overflow:hidden;
  background:var(--bg);color:#edf1ff;
  font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
}
.layout{
  display:grid;
  grid-template-columns:minmax(0,1.62fr) minmax(350px,0.95fr);
  width:100vw;height:100vh;
}
.stage{
  position:relative;overflow:hidden;
  border-right:1px solid var(--line);
  background:#040610;
  cursor:grab;
}
.stage:active{cursor:grabbing}
canvas#space{display:block;width:100%;height:100%}
.hud{position:absolute;z-index:3;pointer-events:none}
.brand{top:18px;left:22px;max-width:68%}
.brand h1{margin:0;font-size:18px;letter-spacing:.08em;color:#f4f7ff;text-shadow:0 2px 10px #000}
.brand p{margin:4px 0 0;color:var(--muted);font-size:11px;letter-spacing:.04em}
.pill{
  top:18px;right:18px;padding:7px 12px;
  border:1px solid #354463;border-radius:30px;
  background:#0a1020cc;color:var(--cyan);
  font-size:10px;letter-spacing:.1em;font-weight:600;
}
.info{
  position:absolute;z-index:3;left:20px;bottom:14px;right:20px;
  display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;
  color:#94a1ba;font-size:10.5px;pointer-events:none;text-shadow:0 1px 6px #000;
}
.info b{color:var(--gold);font-weight:600}
.sidebar{
  height:100vh;overflow-y:auto;padding:14px 16px 20px;
  background:linear-gradient(180deg,#090e1c 0%,#060a14 100%);
  display:flex;flex-direction:column;gap:12px;
}
.card{
  border:1px solid var(--line);border-radius:14px;
  background:var(--panel);padding:12px 14px;
  box-shadow:0 10px 30px #0006;
}
.card-head{
  display:flex;justify-content:space-between;align-items:center;gap:8px;
  margin-bottom:8px;
}
.card h2{
  font-size:11px;letter-spacing:.12em;color:#9fb4d8;margin:0;text-transform:uppercase;
}
.badge{
  font-size:10px;padding:3px 8px;border-radius:20px;
  background:#15203a;border:1px solid #33456b;color:var(--cyan);
}
.photo-wrap{
  position:relative;border-radius:10px;overflow:hidden;
  border:1px solid #2b3854;background:#03050c;
  display:flex;align-items:center;justify-content:center;
  min-height:220px;
}
.photo-wrap img{
  display:block;width:100%;max-height:320px;object-fit:contain;
  cursor:zoom-in;
}
.photo-empty{
  padding:28px 16px;text-align:center;color:var(--muted);font-size:11px;line-height:1.5;
}
.photo-cap{
  margin:7px 0 0;font-size:10.5px;color:var(--muted);line-height:1.4;
}
.metrics{
  display:grid;grid-template-columns:1fr;gap:5px;margin-top:8px;
}
.mrow{
  display:flex;justify-content:space-between;gap:10px;
  font-size:11px;padding:4px 0;border-bottom:1px solid #1b2439;
}
.mrow:last-child{border-bottom:0}
.mrow .mk{color:#8fa0bf;flex-shrink:0}
.mrow .mv{color:#e7eefc;text-align:right;font-variant-numeric:tabular-nums}
.justif{
  margin:8px 0 0;font-size:10.5px;line-height:1.45;color:#b8c6e0;
  padding:8px 10px;border-radius:8px;background:#10192f;border:1px solid #243252;
}
.group{padding:10px 0;border-top:1px solid #1f2a42}
.group:first-of-type{border-top:0;padding-top:2px}
label{
  display:flex;justify-content:space-between;align-items:center;
  font-size:11px;color:#c5cde0;margin:8px 0 4px;
}
output{color:#85dfff;font-variant-numeric:tabular-nums}
select,button{
  font:inherit;color:#e9efff;background:#162038;
  border:1px solid #354463;border-radius:8px;padding:7px 9px;width:100%;font-size:11px;
}
input[type=range]{width:100%;accent-color:#75d9ff;margin:0}
button{cursor:pointer;margin-top:7px;transition:background .15s}
button:hover{background:#243557}
.btnrow{display:flex;gap:7px}
.btnrow button{flex:1}
.check{
  display:flex;align-items:center;justify-content:flex-start;gap:8px;
  color:#c5cde0;font-size:11px;margin:7px 0;cursor:pointer;
}
.check input{accent-color:#75d9ff}
.note{font-size:10px;line-height:1.45;color:#8795b0;margin:8px 0 0}
.lightbox{
  position:fixed;inset:0;z-index:20;display:none;
  align-items:center;justify-content:center;
  background:rgba(2,4,10,.92);padding:24px;cursor:zoom-out;
}
.lightbox.open{display:flex}
.lightbox img{max-width:92vw;max-height:90vh;border:1px solid #3b4c70;border-radius:10px;box-shadow:0 20px 60px #000}
@media(max-width:960px){
  html,body{overflow:auto}
  .layout{grid-template-columns:1fr;height:auto}
  .stage{height:62vh;border-right:0;border-bottom:1px solid var(--line)}
  .sidebar{height:auto;overflow:visible}
}
</style>
</head>
<body>
<div class="layout">
  <section class="stage" id="stage">
    <canvas id="space"></canvas>
    <div class="hud brand">
      <h1 id="titleMain">POCHO STELLAR LAB 3D</h1>
      <p id="subtitle">MODELO KEPLERIANO ADAPTATIVO</p>
    </div>
    <div class="hud pill" id="sceneTag">3D ORBITAL VIEW</div>
    <div class="info">
      <span id="status">Baricentro comun | orbitas keplerianas</span>
      <span>[Arrastrar: rotar 3D | Rueda: zoom | Espacio: pausar]</span>
    </div>
  </section>

  <aside class="sidebar">
    <div class="card">
      <div class="card-head">
        <h2>Imagen Optica Real</h2>
        <span class="badge" id="surveyBadge">SKY CUTOUT</span>
      </div>
      <div class="photo-wrap" id="photoWrap">__PHOTO_HTML__</div>
      <p class="photo-cap" id="photoCap">__PHOTO_CAPTION__</p>
      <div class="metrics" id="metricsBox"></div>
      <p class="justif" id="justifBox"></p>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>Laboratorio Estelar</h2>
        <span class="badge">Pocho v2.4</span>
      </div>
      <div class="group">
        <label for="scene">Arquitectura fisica</label>
        <select id="scene">
          <option value="single_pulsator">1-Body Pulsator (estrella pulsante/rotante)</option>
          <option value="wide_comoving_pair">2-Body Wide Pair (par visual co-movil DR4)</option>
          <option value="unresolved_binary">2-Body Binary (binaria no resuelta)</option>
          <option value="exoplanet_transit">Star + Planet (exoplaneta en transito)</option>
          <option value="hierarchical_triple">3-Body Hierarchical (triple jerarquico)</option>
        </select>
        <div class="btnrow">
          <button id="pause">Pausar</button>
          <button id="reset">Reiniciar</button>
        </div>
      </div>

      <div class="group">
        <label>Velocidad temporal <output id="speedOut">1.0x</output></label>
        <input id="speed" type="range" min="0" max="6" step="0.1" value="1">
        <label>Inclinacion de camara <output id="tiltOut">54 deg</output></label>
        <input id="tilt" type="range" min="5" max="88" step="1" value="54">
        <label>Excentricidad orbital <output id="eccOut">0.35</output></label>
        <input id="ecc" type="range" min="0" max="0.88" step="0.01" value="0.35">
        <label>Escala visual <output id="zoomOut">1.0x</output></label>
        <input id="zoom" type="range" min="0.55" max="1.9" step="0.05" value="1">
        <label class="check"><input id="showOrbits" type="checkbox" checked> Mostrar orbitas</label>
        <label class="check"><input id="showGrid" type="checkbox" checked> Cuadricula espacial</label>
        <label class="check"><input id="showLabels" type="checkbox" checked> Etiquetas y halo CANDIDATA</label>
      </div>

      <div class="group">
        <h2>Agregar Cuerpo Celeste</h2>
        <label for="bodyType">Tipo de objeto</label>
        <select id="bodyType">
          <option value="rocky">Planeta rocoso</option>
          <option value="gas">Gigante gaseoso</option>
          <option value="ice">Gigante helado</option>
          <option value="star">Estrella secuencia principal</option>
          <option value="red_dwarf">Enana roja (M/K)</option>
          <option value="white_dwarf">Enana blanca</option>
          <option value="neutron">Estrella de neutrones</option>
          <option value="blackhole">Agujero negro</option>
          <option value="comet">Cometa</option>
          <option value="asteroid">Asteroide</option>
        </select>
        <button id="addBody">+ Anadir cuerpo a la escena</button>
        <button id="downloadConfig">Descargar configuracion JSON</button>
        <p class="note">Proyeccion 3D kepleriana generada con los parametros de Pocho (Teff, radio relativo, RUWE, RV y separacion proyectada). Escala visual orientativa, no sustituye una integracion N-cuerpos.</p>
      </div>
    </div>
  </aside>
</div>

<div class="lightbox" id="lightbox"><img id="lightboxImg" alt="Zoom imagen optica real"></div>

<script>
const CONFIG = __CONFIG_JSON__;

const TYPES = {
  rocky:       {label:"Planeta rocoso",       color:"#7fa9d9", radius:5,  glow:0},
  gas:         {label:"Gigante gaseoso",      color:"#d6b18b", radius:9,  glow:0},
  ice:         {label:"Gigante helado",       color:"#8ce4e9", radius:8,  glow:0},
  star:        {label:"Estrella",             color:"#ffd47a", radius:14, glow:1},
  pulsator:    {label:"Estrella pulsante",    color:"#cfe6ff", radius:15, glow:1},
  subgiant:    {label:"Subgigante",           color:"#ffb86c", radius:18, glow:1},
  giant:       {label:"Gigante",              color:"#ff965a", radius:22, glow:1},
  red_dwarf:   {label:"Enana roja",           color:"#ff7a52", radius:9,  glow:1},
  white_dwarf: {label:"Enana blanca",         color:"#e4f2ff", radius:6,  glow:1},
  neutron:     {label:"Estrella de neutrones",color:"#b8a0ff", radius:7,  glow:1},
  blackhole:   {label:"Agujero negro",        color:"#b49aff", radius:10, glow:1},
  comet:       {label:"Cometa",               color:"#a7e9ef", radius:3.5,glow:0},
  asteroid:    {label:"Asteroide",            color:"#a6a9b4", radius:2.5,glow:0}
};

const SCENE_TAGS = {
  single_pulsator:     "1-BODY PULSATOR",
  wide_comoving_pair:  "2-BODY WIDE PAIR",
  unresolved_binary:   "2-BODY BINARY",
  exoplanet_transit:   "STAR + EXOPLANET",
  hierarchical_triple: "3-BODY HIERARCHICAL"
};

const $ = id => document.getElementById(id);
const stage = $("stage"), canvas = $("space"), ctx = canvas.getContext("2d");
let W = 800, H = 600, DPR = 1, stars = [];
let time = 0, last = 0, running = true;
let speed = 1.0;
let tilt = (CONFIG.tiltDeg || 54) * Math.PI / 180;
let azim = -0.22;
let zoom = 1.0;
let ecc = typeof CONFIG.eccentricity === "number" ? CONFIG.eccentricity : 0.35;
let scene = CONFIG.scene || "unresolved_binary";
let bodies = JSON.parse(JSON.stringify(CONFIG.bodies || []));

// Poblar HUD y ficha derecha
$("titleMain").textContent = `${CONFIG.shortName} -- POCHO 3D`;
$("subtitle").textContent = `${CONFIG.archLabelEs.toUpperCase()} | ${CONFIG.displayName}`;
$("sceneTag").textContent = SCENE_TAGS[scene] || CONFIG.hudLabel || "3D ORBITAL VIEW";
$("surveyBadge").textContent = CONFIG.surveyLabel || "SKY CUTOUT";
$("justifBox").textContent = CONFIG.justificationEs || "";
$("scene").value = scene;
$("tilt").value = String(Math.round(CONFIG.tiltDeg || 54));
$("tiltOut").textContent = `${$("tilt").value} deg`;
$("ecc").value = String(ecc.toFixed(2));
$("eccOut").textContent = ecc.toFixed(2);

const metricsBox = $("metricsBox");
(CONFIG.metrics || []).forEach(m => {
  const row = document.createElement("div");
  row.className = "mrow";
  const k = document.createElement("span");
  k.className = "mk";
  k.textContent = m.k;
  const v = document.createElement("span");
  v.className = "mv";
  v.textContent = m.v;
  row.appendChild(k);
  row.appendChild(v);
  metricsBox.appendChild(row);
});

const realPhoto = document.querySelector("#photoWrap img");
if (realPhoto) {
  realPhoto.addEventListener("click", () => {
    $("lightboxImg").src = realPhoto.src;
    $("lightbox").classList.add("open");
  });
}
$("lightbox").addEventListener("click", () => $("lightbox").classList.remove("open"));

function resize() {
  const rect = stage.getBoundingClientRect();
  DPR = Math.min(window.devicePixelRatio || 1, 2);
  W = Math.max(320, Math.floor(rect.width));
  H = Math.max(320, Math.floor(rect.height));
  canvas.width = W * DPR;
  canvas.height = H * DPR;
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
  const nStars = Math.max(90, Math.floor((W * H) / 4200));
  stars = Array.from({length: nStars}, (_, i) => ({
    x: ((i * 7919) % 10000) / 10000 * W,
    y: ((i * 4517 + 137) % 10000) / 10000 * H,
    r: 0.35 + ((i * 31) % 100) / 100 * 1.2,
    a: 0.18 + ((i * 53) % 100) / 100 * 0.62,
    p: (i * 0.73) % (Math.PI * 2)
  }));
}
window.addEventListener("resize", resize);
resize();

// Drag 3D + rueda de zoom en el canvas
let dragging = false, lastX = 0, lastY = 0;
stage.addEventListener("pointerdown", e => {
  dragging = true; lastX = e.clientX; lastY = e.clientY;
  stage.setPointerCapture(e.pointerId);
});
stage.addEventListener("pointermove", e => {
  if (!dragging) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  azim += dx * 0.008;
  const newTiltDeg = Math.max(5, Math.min(88, (tilt * 180 / Math.PI) + dy * 0.35));
  tilt = newTiltDeg * Math.PI / 180;
  $("tilt").value = String(Math.round(newTiltDeg));
  $("tiltOut").textContent = `${Math.round(newTiltDeg)} deg`;
});
stage.addEventListener("pointerup", () => { dragging = false; });
stage.addEventListener("wheel", e => {
  e.preventDefault();
  zoom = Math.max(0.55, Math.min(1.9, zoom - e.deltaY * 0.0008));
  $("zoom").value = zoom.toFixed(2);
  $("zoomOut").textContent = `${zoom.toFixed(1)}x`;
}, {passive: false});
window.addEventListener("keydown", e => {
  if (e.code === "Space" && document.activeElement.tagName !== "INPUT" && document.activeElement.tagName !== "SELECT") {
    e.preventDefault();
    $("pause").click();
  }
});

function solveKepler(M, e) {
  let E = M;
  for (let i = 0; i < 12; i++) {
    E -= (E - e * Math.sin(E) - M) / (1 - e * Math.cos(E));
  }
  return E;
}

function project(x, y, z = 0) {
  const ca = Math.cos(azim), sa = Math.sin(azim);
  const xx = x * ca - y * sa;
  const yy = x * sa + y * ca;
  const depth = yy * Math.sin(tilt) + z * Math.cos(tilt);
  return {
    x: W * 0.50 + xx,
    y: H * 0.50 + (yy * Math.cos(tilt) - z * Math.sin(tilt)),
    depth
  };
}

function drawBackground() {
  const g = ctx.createRadialGradient(W * 0.50, H * 0.50, 12, W * 0.50, H * 0.50, Math.max(W, H) * 0.78);
  g.addColorStop(0, "#10182b");
  g.addColorStop(0.5, "#070b16");
  g.addColorStop(1, "#020309");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, W, H);
  for (const s of stars) {
    ctx.globalAlpha = s.a * (0.78 + 0.22 * Math.sin(time * 0.65 + s.p));
    ctx.fillStyle = "#dce6ff";
    ctx.beginPath();
    ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
}

function drawGrid(scale) {
  if (!$("showGrid").checked) return;
  ctx.save();
  ctx.strokeStyle = "rgba(105,132,184,0.14)";
  ctx.lineWidth = 1;
  for (let i = -6; i <= 6; i++) {
    const a = project(-scale * 3.8, i * scale * 0.62);
    const b = project(scale * 3.8, i * scale * 0.62);
    const c = project(i * scale * 0.62, -scale * 3.8);
    const d = project(i * scale * 0.62, scale * 3.8);
    ctx.beginPath();
    ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y);
    ctx.moveTo(c.x, c.y); ctx.lineTo(d.x, d.y);
    ctx.stroke();
  }
  ctx.restore();
}

function drawOrbitPath(a, eccen, inclinationDeg, color, scale, cx = 0, cy = 0, cz = 0, dashed = false) {
  if (!$("showOrbits").checked) return;
  ctx.save();
  ctx.beginPath();
  const inc = (inclinationDeg || 0) * Math.PI / 180;
  for (let i = 0; i <= 260; i++) {
    const E = (i / 260) * Math.PI * 2;
    const x = a * (Math.cos(E) - eccen);
    const y0 = a * Math.sqrt(Math.max(0.01, 1 - eccen * eccen)) * Math.sin(E);
    const y = y0 * Math.cos(inc);
    const z = y0 * Math.sin(inc);
    const p = project((cx + x) * scale, (cy + y) * scale, (cz + z) * scale);
    if (i === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }
  ctx.strokeStyle = color;
  ctx.globalAlpha = 0.72;
  ctx.lineWidth = 1.45;
  if (dashed) ctx.setLineDash([5, 5]);
  ctx.stroke();
  ctx.restore();
}

function drawCrosshair(p, size = 6, color = "rgba(220,227,255,0.62)") {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(p.x - size, p.y); ctx.lineTo(p.x + size, p.y);
  ctx.moveTo(p.x, p.y - size); ctx.lineTo(p.x, p.y + size);
  ctx.stroke();
  ctx.restore();
}

function drawBody(body, p) {
  const type = body.type || "star";
  let r = body.radius || (TYPES[type] ? TYPES[type].radius : 10);
  const color = body.color || (TYPES[type] ? TYPES[type].color : "#ffd47a");

  // Pulso real suave en estrellas pulsadoras (dSct / gDor)
  if (body.pulsating || type === "pulsator") {
    const pMode = Math.sin(time * 9.5) * 0.06;
    const gMode = Math.sin(time * 2.1) * 0.045;
    r = r * (1.0 + pMode + gMode);
    // Ondas concentricas de pulsacion
    for (let k = 0; k < 2; k++) {
      const ph = ((time * 0.55 + k * 0.5) % 1.0);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.globalAlpha = (1 - ph) * 0.34;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(p.x, p.y, r * (1.25 + ph * 2.1), 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }

  if (type === "blackhole") {
    // Disco de acrecion + horizonte de sucesos
    const acc = ctx.createRadialGradient(p.x, p.y, r * 0.85, p.x, p.y, r * 3.8);
    acc.addColorStop(0, "#ffb86c");
    acc.addColorStop(0.28, color + "aa");
    acc.addColorStop(1, "transparent");
    ctx.fillStyle = acc;
    ctx.beginPath(); ctx.arc(p.x, p.y, r * 3.8, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#020308";
    ctx.beginPath(); ctx.arc(p.x, p.y, r * 0.92, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#ffd9a0cc";
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(p.x, p.y, r * 0.98, 0, Math.PI * 2); ctx.stroke();
  } else if (type === "neutron") {
    // Estrella de neutrones con jets bipolares rotantes
    ctx.save();
    ctx.translate(p.x, p.y);
    ctx.rotate(time * 4.2);
    ctx.strokeStyle = "rgba(184,160,255,0.65)";
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    ctx.moveTo(0, -r * 3.4); ctx.lineTo(0, r * 3.4);
    ctx.stroke();
    ctx.restore();
    drawStarGlow(p.x, p.y, r, color);
  } else if (["star", "pulsator", "subgiant", "giant", "red_dwarf", "white_dwarf"].includes(type)) {
    drawStarGlow(p.x, p.y, r, color);
  } else {
    // Planeta, cometa o asteroide
    if (body.ring) {
      ctx.save();
      ctx.translate(p.x, p.y);
      ctx.rotate(-0.28);
      ctx.strokeStyle = "rgba(230,214,169,0.68)";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.ellipse(0, 0, r * 2.1, r * 0.65, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
    const pg = ctx.createRadialGradient(p.x - r * 0.3, p.y - r * 0.3, 0, p.x, p.y, r);
    pg.addColorStop(0, "#ffffff");
    pg.addColorStop(0.35, color);
    pg.addColorStop(1, "#182238");
    ctx.fillStyle = pg;
    ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, Math.PI * 2); ctx.fill();
    if (type === "comet") {
      ctx.strokeStyle = color + "88";
      ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(p.x - 22, p.y + 8); ctx.stroke();
    }
  }

  // Halo dorado CANDIDATA
  if (body.isCandidate && $("showLabels").checked) {
    ctx.save();
    ctx.strokeStyle = "#ffd966";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.arc(p.x, p.y, r + 7, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
  }

  if ($("showLabels").checked) {
    const lbl = body.shortLabel || body.name || "";
    ctx.save();
    ctx.font = body.isCandidate ? "bold 11.5px Inter,system-ui,sans-serif" : "11px Inter,system-ui,sans-serif";
    const tx = p.x + r + 11, ty = p.y - r - 4;
    if (body.isCandidate) {
      const tw = ctx.measureText(lbl).width;
      ctx.fillStyle = "rgba(7,12,24,0.85)";
      ctx.strokeStyle = "#ffd966";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(tx - 5, ty - 12, tw + 10, 17, 5);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#ffd966";
      ctx.fillText(lbl, tx, ty);
    } else {
      ctx.fillStyle = color;
      ctx.fillText(lbl, tx, ty);
    }
    ctx.restore();
  }
}

function drawStarGlow(x, y, r, color) {
  const grad = ctx.createRadialGradient(x, y, 0, x, y, r * 4.1);
  grad.addColorStop(0, color);
  grad.addColorStop(0.24, color + "55");
  grad.addColorStop(1, "transparent");
  ctx.fillStyle = grad;
  ctx.beginPath(); ctx.arc(x, y, r * 4.1, 0, Math.PI * 2); ctx.fill();

  const core = ctx.createRadialGradient(x - r * 0.25, y - r * 0.25, 0, x, y, r);
  core.addColorStop(0, "#ffffff");
  core.addColorStop(0.42, color);
  core.addColorStop(1, color);
  ctx.fillStyle = core;
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
}

function drawPmArrow(origin, dx, dy, labelTxt) {
  const mag = Math.hypot(dx, dy) || 1;
  const ux = (dx / mag) * 44, uy = (-dy / mag) * 44;
  const ex = origin.x + ux, ey = origin.y + uy;
  ctx.save();
  ctx.strokeStyle = "#5fe38e";
  ctx.fillStyle = "#5fe38e";
  ctx.lineWidth = 1.8;
  ctx.beginPath(); ctx.moveTo(origin.x, origin.y); ctx.lineTo(ex, ey); ctx.stroke();
  const ang = Math.atan2(uy, ux);
  ctx.beginPath();
  ctx.moveTo(ex, ey);
  ctx.lineTo(ex - 8 * Math.cos(ang - 0.4), ey - 8 * Math.sin(ang - 0.4));
  ctx.lineTo(ex - 8 * Math.cos(ang + 0.4), ey - 8 * Math.sin(ang + 0.4));
  ctx.closePath(); ctx.fill();
  if (labelTxt && $("showLabels").checked) {
    ctx.font = "10px Inter,system-ui,sans-serif";
    ctx.fillText(labelTxt, ex + 6, ey + 3);
  }
  ctx.restore();
}

function drawExtraBodies(scale, cx = 0, cy = 0) {
  const renderQueue = [];
  bodies.forEach(b => {
    const a = b.orbit || 2.1;
    const e = b.e || 0.03;
    const per = b.period || Math.max(2.5, Math.sqrt(a * a * a) * 2.2);
    const M = ((time / per) * Math.PI * 2 + (b.phase || 0)) % (Math.PI * 2);
    const E = solveKepler(M, e);
    const x = a * (Math.cos(E) - e);
    const y0 = a * Math.sqrt(Math.max(0.01, 1 - e * e)) * Math.sin(E);
    const inc = (b.inclination || 0) * Math.PI / 180;
    const y = y0 * Math.cos(inc), z = y0 * Math.sin(inc);
    drawOrbitPath(a, e, b.inclination || 0, b.color || "#75d9ff", scale, cx, cy, 0);
    renderQueue.push({body: b, p: project((cx + x) * scale, (cy + y) * scale, z * scale)});
  });
  return renderQueue;
}

function drawSinglePulsator(scale) {
  const p0 = project(0, 0, 0);
  // Eje de rotacion
  const top = project(0, 0, scale * 0.95), bot = project(0, 0, -scale * 0.95);
  ctx.save();
  ctx.strokeStyle = "rgba(117,217,255,0.45)";
  ctx.setLineDash([4, 5]);
  ctx.beginPath(); ctx.moveTo(bot.x, bot.y); ctx.lineTo(top.x, top.y); ctx.stroke();
  ctx.restore();
  drawPmArrow({x: p0.x, y: p0.y + 34}, CONFIG.pmra, CONFIG.pmdec, "PM Gaia");
  const extras = drawExtraBodies(scale * 0.72);
  const queue = [{body: {...CONFIG.primary, pulsating: true}, p: p0}, ...extras];
  queue.sort((u, v) => u.p.depth - v.p.depth);
  queue.forEach(item => drawBody(item.body, item.p));
}

function drawWideComovingPair(scale) {
  const aSep = 1.95;
  const per = 22.0;
  const ang = (time / per) * Math.PI * 2;
  const x1 = -0.62 * aSep * Math.cos(ang * 0.15) - 0.55;
  const y1 = -0.62 * aSep * Math.sin(ang * 0.15);
  const x2 = 0.88 * aSep * Math.cos(ang * 0.15) + 0.75;
  const y2 = 0.88 * aSep * Math.sin(ang * 0.15);
  drawOrbitPath(aSep * 0.95, Math.min(0.45, ecc), 6, "rgba(117,217,255,0.35)", scale, 0.1, 0, 0, true);
  const p1 = project(x1 * scale, y1 * scale, 0);
  const p2 = project(x2 * scale, y2 * scale, 0);
  const bar = project(0.1 * scale, 0, 0);
  drawCrosshair(bar, 5);

  // Linea de separacion proyectada
  ctx.save();
  ctx.strokeStyle = "rgba(255,217,102,0.55)";
  ctx.setLineDash([4, 6]);
  ctx.beginPath(); ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y); ctx.stroke();
  ctx.restore();
  if ($("showLabels").checked) {
    const mx = (p1.x + p2.x) * 0.5, my = (p1.y + p2.y) * 0.5 - 10;
    const sepTxt = CONFIG.comovSepArcsec
      ? `rho = ${CONFIG.comovSepArcsec.toFixed(3)}"` + (CONFIG.comovSepAu ? ` (~${Math.round(CONFIG.comovSepAu)} UA)` : "")
      : "Par co-movil Gaia DR4";
    ctx.font = "10.5px Inter,system-ui,sans-serif";
    ctx.fillStyle = "#ffd966";
    ctx.fillText(sepTxt, mx - 42, my);
  }
  drawPmArrow({x: p1.x, y: p1.y + 28}, CONFIG.pmra, CONFIG.pmdec, "PM A");
  drawPmArrow({x: p2.x, y: p2.y + 24}, CONFIG.pmra, CONFIG.pmdec, "PM B (co-movil)");

  const extras = drawExtraBodies(scale * 0.65);
  const queue = [{body: CONFIG.primary, p: p1}, {body: CONFIG.companion, p: p2}, ...extras];
  queue.sort((u, v) => u.p.depth - v.p.depth);
  queue.forEach(item => drawBody(item.body, item.p));
}

function drawUnresolvedBinary(scale) {
  const m1 = CONFIG.primary.mass || 1.1;
  const m2 = CONFIG.companion.mass || 0.7;
  const tot = m1 + m2;
  const aTot = 2.35;
  const bTot = aTot * Math.sqrt(Math.max(0.02, 1 - ecc * ecc));
  const M = ((time / (CONFIG.period || 6.0)) * Math.PI * 2) % (Math.PI * 2);
  const E = solveKepler(M, ecc);
  const rx = aTot * (Math.cos(E) - ecc);
  const ry = bTot * Math.sin(E);
  const x1 = -rx * (m2 / tot), y1 = -ry * (m2 / tot);
  const x2 = rx * (m1 / tot),  y2 = ry * (m1 / tot);

  drawOrbitPath(aTot * (m2 / tot), ecc, 0, CONFIG.primary.color || "#ffd36b", scale);
  drawOrbitPath(aTot * (m1 / tot), ecc, 0, CONFIG.companion.color || "#a991ff", scale);

  const p1 = project(x1 * scale, y1 * scale, 0);
  const p2 = project(x2 * scale, y2 * scale, 0);
  const bar = project(0, 0, 0);
  ctx.save();
  ctx.strokeStyle = "rgba(214,217,238,0.28)";
  ctx.setLineDash([3, 7]);
  ctx.beginPath(); ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y); ctx.stroke();
  ctx.restore();
  drawCrosshair(bar, 6);

  const extras = drawExtraBodies(scale * 0.75);
  const queue = [{body: CONFIG.primary, p: p1}, {body: CONFIG.companion, p: p2}, ...extras];
  queue.sort((u, v) => u.p.depth - v.p.depth);
  queue.forEach(item => drawBody(item.body, item.p));
}

function drawExoplanetTransit(scale) {
  const pStar = project(0, 0, 0);
  const planetList = bodies.length > 0 ? bodies : [{
    name: `${CONFIG.shortName} b [CANDIDATO]`,
    type: "gas",
    orbit: 1.55,
    period: 5.5,
    e: ecc,
    phase: 0.0,
    inclination: 2.0,
    color: "#6ec1ff",
    radius: 6.5,
    isCandidate: true
  }];
  const queue = [{body: {...CONFIG.primary, isCandidate: false, shortLabel: `${CONFIG.shortName} (Anfitriona)`}, p: pStar}];
  planetList.forEach(pl => {
    const a = pl.orbit || 1.55;
    const e = pl.e !== undefined ? pl.e : ecc;
    const per = pl.period || 5.5;
    const M = ((time / per) * Math.PI * 2 + (pl.phase || 0)) % (Math.PI * 2);
    const E = solveKepler(M, e);
    const x = a * (Math.cos(E) - e);
    const y0 = a * Math.sqrt(Math.max(0.02, 1 - e * e)) * Math.sin(E);
    const inc = (pl.inclination || 2.0) * Math.PI / 180;
    const y = y0 * Math.cos(inc), z = y0 * Math.sin(inc);
    drawOrbitPath(a, e, pl.inclination || 2.0, pl.color || "#6ec1ff", scale);
    queue.push({body: pl, p: project(x * scale, y * scale, z * scale)});
  });
  queue.sort((u, v) => u.p.depth - v.p.depth);
  queue.forEach(item => drawBody(item.body, item.p));
}

function drawHierarchicalTriple(scale) {
  const m1 = CONFIG.primary.mass || 1.3;
  const m2 = CONFIG.companion.mass || 0.6;
  const mIn = m1 + m2;
  const outer = CONFIG.outerBody || {
    name: "Perturbador B", shortLabel: "B (perturbador astrom.)", type: "star",
    mass: 0.62, radius: 8.5, color: "#ff9e74", outerPeriod: 15.5, outerEcc: 0.25, outerInclination: 22
  };
  const m3 = outer.mass || 0.62;
  const mTot = mIn + m3;

  // Orbita externa: baricentro interno (Aa+Ab) vs perturbador externo B
  const aOut = 2.65;
  const eOut = outer.outerEcc || 0.25;
  const incOut = (outer.outerInclination || 22) * Math.PI / 180;
  const MOut = ((time / (outer.outerPeriod || 15.5)) * Math.PI * 2) % (Math.PI * 2);
  const EOut = solveKepler(MOut, eOut);
  const rxO = aOut * (Math.cos(EOut) - eOut);
  const ryO0 = aOut * Math.sqrt(Math.max(0.02, 1 - eOut * eOut)) * Math.sin(EOut);
  const ryO = ryO0 * Math.cos(incOut);
  const rzO = ryO0 * Math.sin(incOut);

  const bxIn = -rxO * (m3 / mTot), byIn = -ryO * (m3 / mTot), bzIn = -rzO * (m3 / mTot);
  const x3 = rxO * (mIn / mTot),   y3 = ryO * (mIn / mTot),   z3 = rzO * (mIn / mTot);

  // Orbita interna: Aa + Ab alrededor de su baricentro movil (bxIn, byIn, bzIn)
  const aIn = 0.92;
  const eIn = ecc;
  const MIn = ((time / (CONFIG.period || 4.6)) * Math.PI * 2) % (Math.PI * 2);
  const EIn = solveKepler(MIn, eIn);
  const rxI = aIn * (Math.cos(EIn) - eIn);
  const ryI = aIn * Math.sqrt(Math.max(0.02, 1 - eIn * eIn)) * Math.sin(EIn);

  const x1 = bxIn - rxI * (m2 / mIn), y1 = byIn - ryI * (m2 / mIn), z1 = bzIn;
  const x2 = bxIn + rxI * (m1 / mIn), y2 = byIn + ryI * (m1 / mIn), z2 = bzIn;

  // Dibujar orbitas externa e interna
  drawOrbitPath(aOut * (m3 / mTot), eOut, outer.outerInclination || 22, "rgba(117,217,255,0.45)", scale, 0, 0, 0, true);
  drawOrbitPath(aOut * (mIn / mTot), eOut, outer.outerInclination || 22, outer.color || "#ff9e74", scale);
  drawOrbitPath(aIn * (m2 / mIn), eIn, 0, CONFIG.primary.color || "#ffd36b", scale, bxIn, byIn, bzIn);
  drawOrbitPath(aIn * (m1 / mIn), eIn, 0, CONFIG.companion.color || "#a991ff", scale, bxIn, byIn, bzIn);

  const pBarSys = project(0, 0, 0);
  const pBarIn = project(bxIn * scale, byIn * scale, bzIn * scale);
  const p1 = project(x1 * scale, y1 * scale, z1 * scale);
  const p2 = project(x2 * scale, y2 * scale, z2 * scale);
  const p3 = project(x3 * scale, y3 * scale, z3 * scale);

  ctx.save();
  ctx.strokeStyle = "rgba(214,217,238,0.26)";
  ctx.setLineDash([3, 6]);
  ctx.beginPath();
  ctx.moveTo(p1.x, p1.y); ctx.lineTo(p2.x, p2.y);
  ctx.moveTo(pBarIn.x, pBarIn.y); ctx.lineTo(p3.x, p3.y);
  ctx.stroke();
  ctx.restore();
  drawCrosshair(pBarSys, 6, "rgba(255,217,102,0.75)");
  drawCrosshair(pBarIn, 4, "rgba(117,217,255,0.65)");

  const extras = drawExtraBodies(scale * 0.72);
  const queue = [{body: CONFIG.primary, p: p1}, {body: CONFIG.companion, p: p2}, {body: outer, p: p3}, ...extras];
  queue.sort((u, v) => u.p.depth - v.p.depth);
  queue.forEach(item => drawBody(item.body, item.p));
}

function draw(now) {
  requestAnimationFrame(draw);
  if (!last) last = now;
  const dt = Math.min((now - last) / 1000, 0.05);
  last = now;
  if (running) time += dt * speed;

  drawBackground();
  const scale = Math.min(W * 0.165, H * 0.20, 128) * zoom;
  drawGrid(scale);

  if (scene === "single_pulsator") drawSinglePulsator(scale);
  else if (scene === "wide_comoving_pair") drawWideComovingPair(scale);
  else if (scene === "exoplanet_transit") drawExoplanetTransit(scale);
  else if (scene === "hierarchical_triple") drawHierarchicalTriple(scale);
  else drawUnresolvedBinary(scale);

  $("status").innerHTML = `t = ${time.toFixed(1)} s | <b>${SCENE_TAGS[scene] || scene}</b> | e = ${ecc.toFixed(2)} | inc = ${Math.round(tilt * 180 / Math.PI)} deg`;
}
requestAnimationFrame(draw);

// Controles del panel Stellar Lab
$("scene").onchange = e => {
  scene = e.target.value;
  time = 0;
  $("sceneTag").textContent = SCENE_TAGS[scene] || scene;
};
$("pause").onclick = () => {
  running = !running;
  $("pause").textContent = running ? "Pausar" : "Continuar";
};
$("reset").onclick = () => {
  time = 0; running = true; azim = -0.22;
  tilt = (CONFIG.tiltDeg || 54) * Math.PI / 180;
  ecc = typeof CONFIG.eccentricity === "number" ? CONFIG.eccentricity : 0.35;
  zoom = 1.0; speed = 1.0;
  $("pause").textContent = "Pausar";
  $("speed").value = "1"; $("speedOut").textContent = "1.0x";
  $("tilt").value = String(Math.round(CONFIG.tiltDeg || 54)); $("tiltOut").textContent = `${$("tilt").value} deg`;
  $("ecc").value = ecc.toFixed(2); $("eccOut").textContent = ecc.toFixed(2);
  $("zoom").value = "1"; $("zoomOut").textContent = "1.0x";
};
$("speed").oninput = e => { speed = +e.target.value; $("speedOut").textContent = `${speed.toFixed(1)}x`; };
$("tilt").oninput = e => { tilt = (+e.target.value) * Math.PI / 180; $("tiltOut").textContent = `${e.target.value} deg`; };
$("ecc").oninput = e => { ecc = +e.target.value; $("eccOut").textContent = ecc.toFixed(2); };
$("zoom").oninput = e => { zoom = +e.target.value; $("zoomOut").textContent = `${zoom.toFixed(1)}x`; };
$("addBody").onclick = () => {
  const type = $("bodyType").value;
  const t = TYPES[type] || TYPES.rocky;
  const i = bodies.length;
  const a = 2.1 + i * 0.65;
  bodies.push({
    name: `${t.label} ${i + 1}`,
    shortLabel: `${t.label} ${i + 1}`,
    type,
    mass: type === "star" ? 0.5 : 0.0001,
    orbit: a,
    period: Math.max(3.5, Math.sqrt(a * a * a) * 2.0),
    e: 0.06,
    phase: i * 1.7,
    inclination: (i * 9) % 26,
    color: t.color,
    radius: t.radius,
    isCandidate: false
  });
};
$("downloadConfig").onclick = () => {
  const data = {
    ...CONFIG,
    scene,
    bodies,
    view: {speed, tiltDeg: Math.round(tilt * 180 / Math.PI), eccentricity: ecc, zoom}
  };
  const blob = new Blob([JSON.stringify(data, null, 2)], {type: "application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${(CONFIG.shortName || "pocho").toLowerCase().replace(/[^a-z0-9]+/g, "-")}-stellar-lab.json`;
  a.click();
  URL.revokeObjectURL(a.href);
};
</script>
</body>
</html>
"""


def generate_stellar_lab_html(
    spec: dict[str, Any],
    dest_html: Path,
    *,
    audit_report: Optional[dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
) -> Path:
    """Genera el visor HTML5 3D interactivo + imagen optica real embebida en `dest_html`."""
    dest_html = Path(dest_html)
    dest_html.parent.mkdir(parents=True, exist_ok=True)

    cfg = build_stellar_lab_config(spec, audit_report=audit_report, output_dir=output_dir)
    real_img_path = Path(spec["real_image_path"]) if spec.get("real_image_path") else None
    data_uri, img_name = _encode_image_data_uri(real_img_path)

    if data_uri:
        photo_html = f'<img src="{data_uri}" alt="Imagen optica real de {html.escape(spec["short_name"])}">'
        photo_cap = (
            f"Recorte optico real ({html.escape(cfg['surveyLabel'])}, {html.escape(img_name)}). "
            "Click en la foto para ampliar a pantalla completa."
        )
    else:
        photo_html = (
            '<div class="photo-empty">Sin recorte optico local en output/ para este candidato.<br>'
            "Audita el objeto en [2] AUDIT para descargar el cutout real PanSTARRS-1 / DSS2.</div>"
        )
        photo_cap = "Imagen optica real no disponible aun para este objeto."

    cfg_json = json.dumps(cfg, ensure_ascii=True).replace("</", "<\\/")
    page_html = (
        _HTML_TEMPLATE.replace("__PAGE_TITLE__", html.escape(spec["display_name"]))
        .replace("__PHOTO_HTML__", photo_html)
        .replace("__PHOTO_CAPTION__", photo_cap)
        .replace("__CONFIG_JSON__", cfg_json)
    )
    dest_html.write_text(page_html, encoding="utf-8")
    return dest_html


def open_stellar_lab_html(html_path: Path) -> bool:
    """Abre el HTML5 3D en una ventana emergente del navegador (no bloqueante)."""
    uri = Path(html_path).resolve().as_uri()
    for browser_cmd in (
        ["firefox", "--new-window", uri],
        ["chromium", f"--app={uri}"],
        ["google-chrome", f"--app={uri}"],
        ["xdg-open", uri],
    ):
        if shutil.which(browser_cmd[0]):
            try:
                subprocess.Popen(
                    browser_cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                return True
            except Exception:
                continue
    try:
        return bool(webbrowser.open_new(uri))
    except Exception:
        return False
