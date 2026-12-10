"""Simulador 3D animado de orbitas a priori y comparacion de tamanos a escala (ASCII TUI + Matplotlib 3D)."""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
from rich.text import Text

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import db

# Cuerpos celestes de referencia conocidos (radios en R_sun y colores representativos)
REF_STARS_GIANT = [
    {"name": "Sun (G2V)", "short": "SUN", "r_rsun": 1.00, "color": "#ffd966", "ansi": "bright_yellow"},
    {"name": "Sirius A (A1V)", "short": "SIRIUS", "r_rsun": 1.71, "color": "#cfe4ff", "ansi": "bright_cyan"},
    {"name": "Pollux (K0III)", "short": "POLLUX", "r_rsun": 8.80, "color": "#ff8c42", "ansi": "red"},
]

REF_STARS_MAIN = [
    {"name": "Proxima Cen (M5V)", "short": "PROX", "r_rsun": 0.15, "color": "#ff5c4d", "ansi": "red"},
    {"name": "Sun (G2V)", "short": "SUN", "r_rsun": 1.00, "color": "#ffd966", "ansi": "bright_yellow"},
    {"name": "Sirius A (A1V)", "short": "SIRIUS", "r_rsun": 1.71, "color": "#cfe4ff", "ansi": "bright_cyan"},
]

REF_PLANETS_RE = [
    {"name": "Earth", "short": "EARTH", "r_rearth": 1.00, "color": "#4ea8de", "ansi": "bright_blue"},
    {"name": "Neptune", "short": "NEPT", "r_rearth": 3.88, "color": "#5e60ce", "ansi": "cyan"},
    {"name": "Jupiter", "short": "JUPIT", "r_rearth": 11.21, "color": "#e09f67", "ansi": "yellow"},
]


def _teff_to_colors(teff_k: float) -> tuple[str, str]:
    """Devuelve (hex_color, rich_ansi_color) aproximados segun temperatura efectiva."""
    if teff_k >= 7500:
        return "#cfe4ff", "bright_cyan"
    if teff_k >= 6000:
        return "#f5f5dc", "bright_white"
    if teff_k >= 5200:
        return "#ffd966", "bright_yellow"
    if teff_k >= 4200:
        return "#ff9f43", "yellow"
    return "#ff5c4d", "red"


def infer_system_spec(
    candidate: Optional[dict[str, Any]] = None,
    hallazgo_text: str = "",
    model_override: Optional[str] = None,
) -> dict[str, Any]:
    """
    Construye un modelo fisico 3D a priori a partir de los datos en SQLite y/o el reporte MD.
    Soporta: 'triple' (3 estrellas jerarquico), 'binary' (2 estrellas), 'planet' (exoplaneta).
    """
    target_id = candidate["target_id"] if candidate else "UNKNOWN TARGET"
    signal_type = candidate["signal_type"] if candidate else "astrometric_anomaly"
    pd_data = candidate.get("plot_data", {}) if candidate else {}
    astrom = pd_data.get("astrometric_metrics", {}) if isinstance(pd_data, dict) else {}

    # Alias legible (ej. TYC 1477-344-1, CD-34 111, BD+37 2712, HIP 78750)
    alias = astrom.get("tyc_id")
    if not alias and hallazgo_text:
        for pat in (
            r"TYC\s+\d+-\d+-\d+",
            r"CD[+-]\d+\s+\d+",
            r"BD[+-]\d+\s+\d+",
            r"HD\s+\d+",
            r"HIP\s+\d+",
        ):
            m_al = re.search(pat, hallazgo_text)
            if m_al:
                alias = m_al.group(0)
                break
    display_name = f"{alias} ({target_id})" if alias else target_id
    short_name = alias or target_id

    # Radio de la estrella primaria (en R_sun)
    r_primary = None
    if astrom.get("radius_tic_rsun") is not None:
        try:
            r_primary = float(astrom["radius_tic_rsun"])
        except Exception:
            pass
    if r_primary is None and hallazgo_text:
        for r_pat in (
            r"R\s*(?:~|=|\\approx)?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:\\,)?R_\\?sun",
            r"`([0-9]+(?:\.[0-9]+)?)\s*R_sun`",
        ):
            m_r = re.search(r_pat, hallazgo_text)
            if m_r:
                try:
                    r_primary = float(m_r.group(1))
                    break
                except Exception:
                    pass
    if r_primary is None:
        # Estimacion a priori aproximada desde M_G si es Gaia
        mg = candidate.get("features", {}).get("abs_mag_g") if candidate else None
        if mg is not None:
            r_primary = max(0.25, min(15.0, 10.0 ** (0.2 * (4.83 - float(mg)))))
        else:
            r_primary = 1.0

    # Temperatura efectiva
    teff = 5778.0
    if astrom.get("teff_tic_k") is not None:
        try:
            teff = float(astrom["teff_tic_k"])
        except Exception:
            pass
    elif hallazgo_text:
        for t_pat in (
            r"Teff\s*(?:~|=)\s*([0-9]{4,5})",
            r"`([0-9]{4,5}(?:\.[0-9]+)?)\s*K`",
        ):
            m_t = re.search(t_pat, hallazgo_text)
            if m_t:
                try:
                    teff = float(m_t.group(1))
                    break
                except Exception:
                    pass

    hex_col, ansi_col = _teff_to_colors(teff)

    # Elegir arquitectura fisica a priori segun la evidencia real (NO forzar triple por defecto)
    ht_low = hallazgo_text.lower()
    has_comoving = (
        "co-moving companion" in ht_low
        or "companera co-movil" in ht_low
        or bool(re.search(r"`[1-9]`\s*companera\(s\)\s*co-movil", ht_low))
    )
    is_pulsator = "pulsating" in ht_low or "dsct" in ht_low or "gdor" in ht_low or "pulsadora" in ht_low
    mentions_triple = ("sistema triple" in ht_low) or ("triple jerarquico" in ht_low) or ("hierarchical triple" in ht_low)

    if model_override in ("triple", "binary", "planet"):
        model_type = model_override
    elif signal_type in ("exoplanet_candidate", "single_transit_candidate"):
        model_type = "planet"
    elif signal_type == "eclipsing_binary":
        model_type = "binary"
    elif mentions_triple and not has_comoving:
        model_type = "triple"
    else:
        # Default honesto y conservador para astrometric_anomaly / co-moving companion: sistema binario (2 estrellas)
        model_type = "binary"

    # Cuerpos y parametros orbitales a priori (marcando explicitamente `is_candidate=True` en la estrella candidata)
    if model_type == "triple":
        bodies = [
            {
                "id": "Aa",
                "label": f"[CANDIDATE] {short_name} Aa (Observed primary, {r_primary:.2f} R_sun)",
                "short": "Aa*CAND",
                "r_rsun": r_primary,
                "r_vis": 0.24,
                "color": hex_col,
                "ansi": ansi_col,
                "mass_rel": 1.35,
                "is_candidate": True,
            },
            {
                "id": "Ab",
                "label": "Companion Ab (Unseen inner, ~0.65 R_sun)",
                "short": "Ab",
                "r_rsun": max(0.35, min(1.0, r_primary * 0.18)),
                "r_vis": 0.12,
                "color": "#58a6ff",
                "ansi": "bright_cyan",
                "mass_rel": 0.65,
                "is_candidate": False,
            },
            {
                "id": "B",
                "label": "Perturber B (Outer hypothesis, ~0.80 R_sun)",
                "short": "B",
                "r_rsun": max(0.45, min(1.2, r_primary * 0.22)),
                "r_vis": 0.14,
                "color": "#f85149",
                "ansi": "bright_red",
                "mass_rel": 0.80,
                "is_candidate": False,
            },
        ]
        model_desc = (
            f"A PRIORI HIERARCHICAL TRIPLE HYPOTHESIS: Observed candidate {short_name} Aa "
            "+ unseen inner companion Ab + outer perturber B (binary eccentric orbit also viable)"
        )
    elif model_type == "binary":
        if has_comoving and is_pulsator:
            comp_label = f"Co-moving companion B (Gaia DR4 resolved, ~{max(0.3, r_primary * 0.35):.2f} R_sun)"
            model_desc = (
                f"BINARY SYSTEM (RESOLVED CO-MOVING): Observed pulsating candidate {short_name} A "
                "+ physical co-moving Gaia DR4 companion B"
            )
        elif has_comoving:
            comp_label = f"Co-moving companion B (Gaia DR4 resolved, ~{max(0.3, r_primary * 0.35):.2f} R_sun)"
            model_desc = (
                f"BINARY SYSTEM (CO-MOVING): Observed candidate {short_name} A "
                "+ physical co-moving companion B"
            )
        else:
            comp_label = f"Companion B (Unresolved, ~{max(0.3, r_primary * 0.25):.2f} R_sun)"
            model_desc = (
                f"A PRIORI BINARY SYSTEM: Observed candidate {short_name} A "
                "+ unresolved companion B orbiting common barycenter"
            )
        bodies = [
            {
                "id": "A",
                "label": f"[CANDIDATE] {short_name} A (Observed star, {r_primary:.2f} R_sun)",
                "short": "A*CAND",
                "r_rsun": r_primary,
                "r_vis": 0.26,
                "color": hex_col,
                "ansi": ansi_col,
                "mass_rel": 1.2,
                "is_candidate": True,
            },
            {
                "id": "B",
                "label": comp_label,
                "short": "B",
                "r_rsun": max(0.3, r_primary * 0.25),
                "r_vis": 0.14,
                "color": "#58a6ff",
                "ansi": "bright_cyan",
                "mass_rel": 0.7,
                "is_candidate": False,
            },
        ]
    else:
        depth = float(candidate.get("depth_or_amp") or 0.01) if candidate else 0.01
        r_planet_rsun = max(0.01, min(0.25, math.sqrt(max(depth, 1e-5)) * r_primary))
        r_planet_rearth = r_planet_rsun * 109.1
        bodies = [
            {
                "id": "Star",
                "label": f"Host Star {short_name} ({r_primary:.2f} R_sun)",
                "short": "STAR",
                "r_rsun": r_primary,
                "r_vis": 0.28,
                "color": hex_col,
                "ansi": ansi_col,
                "mass_rel": 1.0,
                "is_candidate": False,
            },
            {
                "id": "b",
                "label": f"[CANDIDATE] Planet b (~{r_planet_rearth:.1f} R_earth)",
                "short": "PL*CAND",
                "r_rsun": r_planet_rsun,
                "r_rearth": r_planet_rearth,
                "r_vis": 0.09,
                "color": "#3fb950",
                "ansi": "bright_green",
                "mass_rel": 0.001,
                "is_candidate": True,
            },
        ]
        model_desc = f"A PRIORI EXOPLANET TRANSIT: Host star + candidate planet b (~{r_planet_rearth:.1f} R_earth)"

    # Elegir referencias de comparacion de tamano
    if model_type == "planet":
        p_re = bodies[1].get("r_rearth", 6.0)
        compare_mode = "planet_rearth"
        compare_bodies = [
            {"name": f"{short_name} b", "short": "TARGET", "radius": p_re, "unit": "R_earth", "color": "#3fb950", "ansi": "bright_green", "is_target": True},
        ] + [
            {"name": b["name"], "short": b["short"], "radius": b["r_rearth"], "unit": "R_earth", "color": b["color"], "ansi": b["ansi"], "is_target": False}
            for b in REF_PLANETS_RE
        ]
    else:
        refs = REF_STARS_GIANT if r_primary >= 2.0 else REF_STARS_MAIN
        compare_mode = "star_rsun"
        compare_bodies = [
            {"name": short_name, "short": "TARGET", "radius": r_primary, "unit": "R_sun", "color": hex_col, "ansi": ansi_col, "is_target": True},
        ] + [
            {"name": b["name"], "short": b["short"], "radius": b["r_rsun"], "unit": "R_sun", "color": b["color"], "ansi": b["ansi"], "is_target": False}
            for b in refs
        ]

    return {
        "target_id": target_id,
        "display_name": display_name,
        "short_name": short_name,
        "model_type": model_type,
        "model_desc": model_desc,
        "r_primary_rsun": round(float(r_primary), 3),
        "teff_k": round(float(teff), 1),
        "bodies": bodies,
        "compare_mode": compare_mode,
        "compare_bodies": compare_bodies,
    }


def compute_orbital_positions(spec: dict[str, Any], phase: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Calcula posiciones 3D instantaneas (x, y, z) y trazas de orbitas para `phase` (radianes).
    Retorna (positions_per_body, orbit_trails).
    """
    mtype = spec["model_type"]
    theta_grid = np.linspace(0.0, 2.0 * np.pi, 140)

    if mtype == "triple":
        # Sistema triple jerarquico:
        # Baricentro interno (Aa + Ab) y companera externa B orbitan el baricentro global en plano inclinado
        w_out = phase * 0.28
        w_in = phase * 2.2
        inc_out = math.radians(28.0)
        inc_in = math.radians(12.0)

        a_in_bary = 0.55   # radio de orbita del baricentro interno respecto al centro global
        a_B = 1.65         # radio de orbita de la estrella externa B
        r_Aa = 0.24        # radio de orbita de Aa alrededor del baricentro interno
        r_Ab = 0.48        # radio de orbita de Ab alrededor del baricentro interno

        def _rot_x(x: np.ndarray, y: np.ndarray, z: np.ndarray, ang: float) -> np.ndarray:
            c, s = math.cos(ang), math.sin(ang)
            return np.stack([x, y * c - z * s, y * s + z * c], axis=-1)

        # Baricentro interno y estrella B
        bary_in = _rot_x(
            np.array(a_in_bary * math.cos(w_out)),
            np.array(a_in_bary * math.sin(w_out)),
            np.array(0.0),
            inc_out,
        )
        pos_B = _rot_x(
            np.array(-a_B * math.cos(w_out)),
            np.array(-a_B * math.sin(w_out)),
            np.array(0.0),
            inc_out,
        )

        # Posiciones relativas de Aa y Ab respecto al baricentro interno (orbita eliptica suave e=0.18)
        ecc = 0.18
        rel_x = math.cos(w_in) - ecc
        rel_y = math.sqrt(1.0 - ecc**2) * math.sin(w_in)
        off_Aa = _rot_x(np.array(r_Aa * rel_x), np.array(r_Aa * rel_y), np.array(0.0), inc_in)
        off_Ab = _rot_x(np.array(-r_Ab * rel_x), np.array(-r_Ab * rel_y), np.array(0.0), inc_in)

        pos_Aa = bary_in + off_Aa
        pos_Ab = bary_in + off_Ab

        # Trazas 3D
        trail_B = _rot_x(-a_B * np.cos(theta_grid), -a_B * np.sin(theta_grid), np.zeros_like(theta_grid), inc_out)
        trail_bary = _rot_x(a_in_bary * np.cos(theta_grid), a_in_bary * np.sin(theta_grid), np.zeros_like(theta_grid), inc_out)
        rx_g = np.cos(theta_grid) - ecc
        ry_g = math.sqrt(1.0 - ecc**2) * np.sin(theta_grid)
        trail_Ab = bary_in + _rot_x(-r_Ab * rx_g, -r_Ab * ry_g, np.zeros_like(theta_grid), inc_in)

        return [pos_Aa, pos_Ab, pos_B], [trail_B, trail_bary, trail_Ab]

    if mtype == "binary":
        inc = math.radians(22.0)
        a1, a2 = 0.55, 1.15
        w = phase * 1.4
        c_i, s_i = math.cos(inc), math.sin(inc)
        p1 = np.array([a1 * math.cos(w), a1 * math.sin(w) * c_i, a1 * math.sin(w) * s_i])
        p2 = np.array([-a2 * math.cos(w), -a2 * math.sin(w) * c_i, -a2 * math.sin(w) * s_i])
        t1 = np.stack([a1 * np.cos(theta_grid), a1 * np.sin(theta_grid) * c_i, a1 * np.sin(theta_grid) * s_i], axis=-1)
        t2 = np.stack([-a2 * np.cos(theta_grid), -a2 * np.sin(theta_grid) * c_i, -a2 * np.sin(theta_grid) * s_i], axis=-1)
        return [p1, p2], [t1, t2]

    # Exoplanet
    inc = math.radians(8.0)
    a_p = 1.45
    w = phase * 1.5
    c_i, s_i = math.cos(inc), math.sin(inc)
    p_star = np.array([0.0, 0.0, 0.0])
    p_pl = np.array([a_p * math.cos(w), a_p * math.sin(w) * c_i, a_p * math.sin(w) * s_i])
    t_pl = np.stack([a_p * np.cos(theta_grid), a_p * np.sin(theta_grid) * c_i, a_p * np.sin(theta_grid) * s_i], axis=-1)
    return [p_star, p_pl], [t_pl]


def _project_3d(pts: np.ndarray, azim: float, elev: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Proyeccion 3D con rotacion de camara (azim, elev) -> (sx, sy, depth)."""
    ca, sa = math.cos(azim), math.sin(azim)
    ce, se = math.cos(elev), math.sin(elev)
    x = pts[..., 0]
    y = pts[..., 1]
    z = pts[..., 2]
    x1 = x * ca - y * sa
    y1 = x * sa + y * ca
    y2 = y1 * ce - z * se
    z2 = y1 * se + z * ce
    # Perspectiva suave
    cam_d = 6.0
    persp = cam_d / np.maximum(cam_d - y2, 1.5)
    return x1 * persp, z2 * persp, y2


def render_ascii_3d_frame(
    spec: dict[str, Any],
    phase: float,
    width: int = 86,
    height: int = 21,
) -> Text:
    """
    Renderiza un frame 3D animado en ASCII puro (cero emojis) con Rich Text:
      - Mitad izquierda: simulacion orbital 3D rotando en vivo con z-buffer.
      - Mitad derecha: comparacion de esferas 3D a escala real contra cuerpos celestes conocidos.
    """
    w = max(44, int(width))
    h = max(10, int(height))
    left_w = max(20, (w - 3) // 2)
    right_w = max(20, w - left_w - 3)
    canvas_h = max(6, h - 4)

    # --- Panel Izquierdo: Orbitas 3D ---
    chars_l = [[" " for _ in range(left_w)] for _ in range(canvas_h)]
    cols_l = [["" for _ in range(left_w)] for _ in range(canvas_h)]
    zbuf_l = [[-1e9 for _ in range(left_w)] for _ in range(canvas_h)]

    azim = phase * 0.25 + 0.5
    elev = math.radians(24.0)
    positions, trails = compute_orbital_positions(spec, phase)

    scale_x = (left_w * 0.42) / 2.0
    scale_y = (canvas_h * 0.42) / 2.0
    cx_l = left_w / 2.0
    cy_l = canvas_h / 2.0

    # Dibujar centro de masa '+'
    ix0, iy0 = int(round(cx_l)), int(round(cy_l))
    if 0 <= ix0 < left_w and 0 <= iy0 < canvas_h:
        chars_l[iy0][ix0] = "+"
        cols_l[iy0][ix0] = "dim white"
        zbuf_l[iy0][ix0] = -10.0

    # Dibujar trazas orbitales 3D
    trail_styles = ("dim red", "dim yellow", "dim cyan")
    for t_idx, trail in enumerate(trails):
        sx, sy, depth = _project_3d(trail, azim, elev)
        st = trail_styles[t_idx % len(trail_styles)]
        for px, py, pz in zip(sx, sy, depth):
            gx = int(round(cx_l + px * scale_x))
            gy = int(round(cy_l - py * scale_y))
            if 0 <= gx < left_w and 0 <= gy < canvas_h and pz > zbuf_l[gy][gx]:
                zbuf_l[gy][gx] = float(pz)
                chars_l[gy][gx] = "."
                cols_l[gy][gx] = st

    # Dibujar esferas 3D de cada cuerpo con sombreado Lambertiano ASCII
    shade_ramp = ".:-=+*#%@"
    for body, pos in zip(spec["bodies"], positions):
        sx, sy, depth = _project_3d(pos, azim, elev)
        gx0 = cx_l + float(sx) * scale_x
        gy0 = cy_l - float(sy) * scale_y
        rad_y = max(1.0, body["r_vis"] * canvas_h * 0.42)
        rad_x = rad_y * 2.0  # compensacion de relacion de aspecto de caracteres en terminal
        color = body["ansi"]

        y_min = max(0, int(math.floor(gy0 - rad_y)))
        y_max = min(canvas_h - 1, int(math.ceil(gy0 + rad_y)))
        x_min = max(0, int(math.floor(gx0 - rad_x)))
        x_max = min(left_w - 1, int(math.ceil(gx0 + rad_x)))

        for yy in range(y_min, y_max + 1):
            ny = (gy0 - yy) / rad_y
            for xx in range(x_min, x_max + 1):
                nx = (xx - gx0) / rad_x
                r2 = nx * nx + ny * ny
                if r2 <= 1.0:
                    nz = math.sqrt(max(0.0, 1.0 - r2))
                    z_surf = float(depth) + nz * 0.5
                    if z_surf > zbuf_l[yy][xx]:
                        zbuf_l[yy][xx] = z_surf
                        # Luz direccional fija desde arriba-izquierda-frente
                        lum = max(0.15, min(1.0, -0.45 * nx + 0.45 * ny + 0.77 * nz))
                        ch = shade_ramp[min(len(shade_ramp) - 1, int(lum * (len(shade_ramp) - 1)))]
                        chars_l[yy][xx] = ch
                        cols_l[yy][xx] = f"bold {color}" if lum > 0.65 else color

        # Etiqueta corta al lado del cuerpo (destacando claramente la CANDIDATA)
        is_cand = bool(body.get("is_candidate"))
        lbl = f"[{body['short']}]" if is_cand else body["short"]
        lx = int(round(gx0 + rad_x + 1))
        if lx + len(lbl) >= left_w:
            lx = max(0, int(round(gx0 - rad_x - len(lbl))))
        ly = int(round(gy0))
        if 0 <= ly < canvas_h:
            lbl_style = "bold bright_yellow" if is_cand else f"bold {color}"
            for k, ch in enumerate(lbl):
                if 0 <= lx + k < left_w:
                    chars_l[ly][lx + k] = ch
                    cols_l[ly][lx + k] = lbl_style

    # --- Panel Derecho: Comparacion de Tamano 3D a Escala Real ---
    chars_r = [[" " for _ in range(right_w)] for _ in range(canvas_h)]
    cols_r = [["" for _ in range(right_w)] for _ in range(canvas_h)]

    comp = spec["compare_bodies"]
    max_rad = max(b["radius"] for b in comp) or 1.0
    slot_w = right_w / max(1, len(comp))
    max_ry = max(2.0, (canvas_h - 4) * 0.42)
    cy_r = (canvas_h - 2) * 0.50

    # Rotacion suave de la fuente de luz en las esferas de comparacion para efecto 3D vivo
    lx_dir = -0.55 * math.cos(phase * 0.5)
    ly_dir = 0.45
    lz_dir = max(0.55, math.sqrt(max(0.0, 1.0 - lx_dir * lx_dir - ly_dir * ly_dir)))

    for idx, b in enumerate(comp):
        cx_b = (idx + 0.5) * slot_w
        frac = b["radius"] / max_rad
        ry = max(0.7, frac * max_ry)
        rx = min(slot_w * 0.44, ry * 2.0)
        ry = min(ry, rx / 1.8)
        color = b["ansi"]

        y_min = max(0, int(math.floor(cy_r - ry)))
        y_max = min(canvas_h - 3, int(math.ceil(cy_r + ry)))
        x_min = max(0, int(math.floor(cx_b - rx)))
        x_max = min(right_w - 1, int(math.ceil(cx_b + rx)))

        if ry < 1.0:
            gx, gy = int(round(cx_b)), int(round(cy_r))
            if 0 <= gx < right_w and 0 <= gy < canvas_h - 2:
                chars_r[gy][gx] = "o"
                cols_r[gy][gx] = f"bold {color}"
        else:
            for yy in range(y_min, y_max + 1):
                ny = (cy_r - yy) / max(ry, 0.5)
                for xx in range(x_min, x_max + 1):
                    nx = (xx - cx_b) / max(rx, 0.5)
                    r2 = nx * nx + ny * ny
                    if r2 <= 1.0:
                        nz = math.sqrt(max(0.0, 1.0 - r2))
                        lum = max(0.15, min(1.0, lx_dir * nx + ly_dir * ny + lz_dir * nz))
                        ch = shade_ramp[min(len(shade_ramp) - 1, int(lum * (len(shade_ramp) - 1)))]
                        chars_r[yy][xx] = ch
                        cols_r[yy][xx] = f"bold {color}" if lum > 0.65 else color

        # Etiquetas abajo (nombre corto + radio)
        lbl1 = b["short"][: int(slot_w) - 1]
        lbl2 = f"{b['radius']:.2f}"
        for row_off, txt_lbl in ((canvas_h - 2, lbl1), (canvas_h - 1, lbl2)):
            start_x = max(0, int(round(cx_b - len(txt_lbl) / 2.0)))
            if 0 <= row_off < canvas_h:
                for k, ch in enumerate(txt_lbl):
                    if 0 <= start_x + k < right_w:
                        chars_r[row_off][start_x + k] = ch
                        cols_r[row_off][start_x + k] = f"bold {color}" if b["is_target"] else "white"

    # Ensamblar salida Rich.Text con marco box-drawing limpio (cero emojis, sin desbordes)
    out = Text(no_wrap=True)
    hdr_l = f" 3D ORBIT ({spec['model_type'].upper()}) "[:left_w].ljust(left_w, "-")
    hdr_r = f" REF SCALE ({comp[0]['unit']}) "[:right_w].ljust(right_w, "-")
    out.append(f"+{hdr_l}+{hdr_r}+\n", style="bold cyan")

    for row_i in range(canvas_h):
        out.append("|", style="dim white")
        for x in range(left_w):
            st = cols_l[row_i][x]
            out.append(chars_l[row_i][x], style=st if st else None)
        out.append("|", style="dim white")
        for x in range(right_w):
            st = cols_r[row_i][x]
            out.append(chars_r[row_i][x], style=st if st else None)
        out.append("|\n", style="dim white")

    out.append("+" + ("-" * left_w) + "+" + ("-" * right_w) + "+\n", style="dim white")

    # Linea resumen compacta (incluye quien es la CANDIDATA + ratios de escala, truncada a w)
    cand_body = next((b for b in spec["bodies"] if b.get("is_candidate")), spec["bodies"][0])
    t_body = comp[0]
    ratios = " | ".join(
        f"{t_body['radius'] / ref['radius']:.2f}x {ref['short']}"
        for ref in comp[1:]
        if ref["radius"] > 0
    )
    scale_line = f"[CAND={cand_body['id']}] {t_body['radius']:.2f}{t_body['unit']} ({ratios}) [M: HD 3D]"
    out.append(scale_line[:w], style="bold green")
    return out


def _sphere_mesh(cx: float, cy: float, cz: float, r: float, res: int = 22) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u = np.linspace(0, 2 * np.pi, res)
    v = np.linspace(0, np.pi, res // 2 + 1)
    x = cx + r * np.outer(np.cos(u), np.sin(v))
    y = cy + r * np.outer(np.sin(u), np.sin(v))
    z = cz + r * np.outer(np.ones_like(u), np.cos(v))
    return x, y, z


def launch_3d_matplotlib(
    spec: dict[str, Any],
    save_png: Optional[Path] = None,
    save_gif: Optional[Path] = None,
) -> None:
    """
    Abre ventana interactiva 3D animada en Matplotlib (o guarda PNG/GIF de alta resolucion):
      - Izquierda: simulacion orbital 3D animada (sistema triple / binario / exoplaneta a priori).
      - Derecha: comparacion 3D de esferas a escala real con cuerpos celestes conocidos.
    """
    import matplotlib

    if save_png is not None or save_gif is not None:
        matplotlib.use("Agg")
    else:
        for _bk in ("QtAgg", "TkAgg", "GTK3Agg"):
            try:
                matplotlib.use(_bk, force=True)
                break
            except Exception:
                continue
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    plt.style.use("dark_background")
    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "text.color": "#c9d1d9",
            "font.family": "monospace",
        }
    )

    fig = plt.figure(figsize=(14.5, 6.6), dpi=140)
    ax_orb = fig.add_subplot(1, 2, 1, projection="3d")
    ax_cmp = fig.add_subplot(1, 2, 2, projection="3d")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.10, wspace=0.06)

    fig.suptitle(
        f"POCHO 3D SIMULATOR | {spec['display_name']} | MODE: {spec['model_type'].upper()} (A PRIORI)",
        fontsize=11,
        fontweight="bold",
        color="#58a6ff",
    )

    # --- Configurar Panel Derecho (Comparacion 3D de Tamanos a Escala Real) ---
    ax_cmp.set_facecolor("#161b22")
    ax_cmp.set_title(
        f"Size Comparison vs Reference Bodies ({spec['compare_bodies'][0]['unit']} -- NOT in system)",
        fontsize=9.5,
        pad=10,
    )
    comp = spec["compare_bodies"]
    max_r = max(b["radius"] for b in comp) or 1.0

    # Colocar esferas a lo largo del eje X con separacion generosa manteniendo escala 1:1 exacta
    xs: list[float] = []
    cursor = 0.0
    gap = max_r * 0.75
    for idx, b in enumerate(comp):
        r = b["radius"]
        if idx == 0:
            xs.append(0.0)
            cursor = r
        else:
            cx = cursor + gap + r
            xs.append(cx)
            cursor = cx + r
    x_center = 0.5 * (xs[0] - comp[0]["radius"] + xs[-1] + comp[-1]["radius"])
    xs = [x - x_center for x in xs]
    span = max(max_r * 2.5, (xs[-1] + comp[-1]["radius"]) - (xs[0] - comp[0]["radius"])) * 0.56

    cmp_res = 28 if (save_png is not None or save_gif is not None) else 16
    for idx, (cx, b) in enumerate(zip(xs, comp)):
        sx, sy, sz = _sphere_mesh(cx, 0.0, 0.0, b["radius"], res=cmp_res)
        ax_cmp.plot_surface(
            sx,
            sy,
            sz,
            color=b["color"],
            shade=True,
            alpha=0.96 if b["is_target"] else 0.88,
            linewidth=0.0,
            antialiased=True,
        )
        lbl = (f"[CANDIDATE]\n{b['name']}\n({b['radius']:.2f} {b['unit']})" if b["is_target"] else f"{b['name']}\n({b['radius']:.2f} {b['unit']})")
        # Alternar etiquetas arriba/abajo para evitar colisiones entre estrellas pequenas
        place_above = (idx % 2 == 1) and (b["radius"] < max_r * 0.5)
        z_lbl = (b["radius"] + max_r * 0.42) if place_above else -(b["radius"] + max_r * 0.34)
        ax_cmp.text(
            cx,
            0.0,
            z_lbl,
            lbl,
            ha="center",
            va="bottom" if place_above else "top",
            fontsize=8.2,
            fontweight="bold" if b["is_target"] else "normal",
            color="#ffd966" if b["is_target"] else "#c9d1d9",
        )

    ax_cmp.set_xlim(-span, span)
    ax_cmp.set_ylim(-span, span)
    ax_cmp.set_zlim(-span * 0.68, span * 0.68)
    ax_cmp.set_box_aspect((1.0, 1.0, 0.72))
    ax_cmp.view_init(elev=12, azim=-82)
    ax_cmp.set_axis_off()

    # Ratios de escala y descripcion del modelo en dos lineas centradas sin solapamiento
    t_b = comp[0]
    ratio_txt = "  |  ".join(
        f"{t_b['radius'] / ref['radius']:.2f}x {ref['short']}"
        for ref in comp[1:]
        if ref["radius"] > 0
    )
    if spec["compare_mode"] == "star_rsun":
        r_jup = t_b["radius"] * 9.95
        r_earth = t_b["radius"] * 109.1
        ratio_txt += f"  |  ~{r_jup:.0f}x Jupiter  |  ~{r_earth:.0f}x Earth"
    fig.text(0.50, 0.055, spec["model_desc"], ha="center", fontsize=8.2, color="#8b949e")
    fig.text(0.50, 0.025, f"SCALE RATIOS: {ratio_txt}", ha="center", fontsize=8.8, fontweight="bold", color="#3fb950")
    if save_png is None and save_gif is None:
        fig.text(
            0.50,
            0.004,
            "[Mouse: Rotate/Zoom  |  Space: Pause/Play  |  Esc / q / X: Close Window]",
            ha="center",
            fontsize=8.0,
            color="#79c0ff",
        )

    # --- Configurar Panel Izquierdo (Orbitas 3D Animadas) ---
    ax_orb.set_facecolor("#0d1117")
    for pane in (ax_orb.xaxis.pane, ax_orb.yaxis.pane, ax_orb.zaxis.pane):
        pane.set_facecolor((0.08, 0.11, 0.15, 0.85))
        pane.set_edgecolor("#30363d")
    ax_orb.set_title(f"3D Orbital Architecture ({spec['model_type'].upper()} hypothesis)", fontsize=10, pad=10)
    ax_orb.set_xlim(-2.1, 2.1)
    ax_orb.set_ylim(-2.1, 2.1)
    ax_orb.set_zlim(-1.4, 1.4)
    ax_orb.set_box_aspect((1.0, 1.0, 0.68))
    ax_orb.set_xlabel("X [rel]", fontsize=8)
    ax_orb.set_ylabel("Y [rel]", fontsize=8)
    ax_orb.set_zlabel("Z [rel]", fontsize=8)
    ax_orb.grid(True, alpha=0.2)

    # Baricentro global (estatico, no hace falta redibujarlo en cada frame)
    ax_orb.scatter([0.0], [0.0], [0.0], color="#ffffff", marker="+", s=50, alpha=0.7)

    # Leyenda fija en el panel 3D identificando cada cuerpo y resaltando la CANDIDATA
    from matplotlib.lines import Line2D

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=b["color"],
            markeredgecolor="#ffd966" if b.get("is_candidate") else b["color"],
            markeredgewidth=2.0 if b.get("is_candidate") else 0.8,
            markersize=8.5 if b.get("is_candidate") else 6.5,
            label=b["label"],
        )
        for b in spec["bodies"]
    ]
    ax_orb.legend(
        handles=legend_handles,
        loc="upper left",
        fontsize=7.3,
        frameon=True,
        facecolor="#161b22",
        edgecolor="#30363d",
        labelcolor="#e6edf3",
    )

    # Elementos dinamicos que se actualizan en cada frame
    dynamic_artists: list[Any] = []
    sphere_res = 18 if (save_png is not None or save_gif is not None) else 10
    anim_state = {"paused": False, "closed": False, "phase_idx": 0}
    anim_holder: list[Any] = []

    def _draw_frame(frame_idx: int) -> None:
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

        if save_png is None and save_gif is None:
            anim_state["phase_idx"] += 1
            phase = anim_state["phase_idx"] * 0.14
        else:
            phase = frame_idx * 0.08
        positions, trails = compute_orbital_positions(spec, phase)

        # Trazas orbitales
        trail_colors = ("#f85149", "#d29922", "#58a6ff")
        for idx, tr in enumerate(trails):
            ln = ax_orb.plot(
                tr[:, 0],
                tr[:, 1],
                tr[:, 2],
                color=trail_colors[idx % len(trail_colors)],
                linestyle="--" if idx == 1 else "-",
                linewidth=1.1,
                alpha=0.55,
            )[0]
            dynamic_artists.append(ln)

        # Esferas 3D de los cuerpos (con halo marcador y etiqueta destacada en la CANDIDATA)
        ring_theta = np.linspace(0.0, 2.0 * np.pi, 36)
        for body, pos in zip(spec["bodies"], positions):
            px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
            is_cand = bool(body.get("is_candidate"))
            sx, sy, sz = _sphere_mesh(px, py, pz, body["r_vis"], res=sphere_res)
            surf = ax_orb.plot_surface(
                sx,
                sy,
                sz,
                color=body["color"],
                shade=True,
                linewidth=0.0,
                antialiased=(sphere_res > 12),
            )
            dynamic_artists.append(surf)

            if is_cand:
                # Anillo ecuatorial dorado brillante marcando claramente cual es la candidata
                r_halo = body["r_vis"] * 1.48
                halo = ax_orb.plot(
                    px + r_halo * np.cos(ring_theta),
                    py + r_halo * np.sin(ring_theta),
                    np.full_like(ring_theta, pz),
                    color="#ffd966",
                    linestyle="--",
                    linewidth=1.5,
                    alpha=0.95,
                )[0]
                dynamic_artists.append(halo)
                txt = ax_orb.text(
                    px,
                    py,
                    pz + body["r_vis"] + 0.16,
                    f"CANDIDATE ({body['id']})",
                    color="#ffd966",
                    fontsize=8.8,
                    fontweight="bold",
                    ha="center",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1117", edgecolor="#ffd966", alpha=0.88),
                )
            else:
                txt = ax_orb.text(
                    px,
                    py,
                    pz + body["r_vis"] + 0.12,
                    body["short"],
                    color=body["color"],
                    fontsize=8.2,
                    fontweight="bold",
                    ha="center",
                )
            dynamic_artists.append(txt)

        if save_png is not None:
            ax_orb.view_init(elev=24, azim=-48)

    if save_png is not None:
        _draw_frame(12)
        save_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_png), dpi=180)
        plt.close(fig)
        return

    if save_gif is not None:
        ax_orb.view_init(elev=22, azim=-50)
        anim = FuncAnimation(fig, _draw_frame, frames=60, interval=70, blit=False)
        save_gif.parent.mkdir(parents=True, exist_ok=True)
        anim.save(str(save_gif), writer="pillow", fps=14)
        plt.close(fig)
        return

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
        fig.canvas.manager.set_window_title(f"Pocho 3D -- {spec['display_name']} (Esc/q to close)")
    except Exception:
        pass

    ax_orb.view_init(elev=22, azim=-50)
    _draw_frame(0)
    _anim = FuncAnimation(fig, _draw_frame, frames=None, interval=200, blit=False, cache_frame_data=False)
    anim_holder.append(_anim)
    plt.show()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pocho 3D Orbital & Scale Simulator")
    parser.add_argument("--candidate-id", type=int, default=None)
    parser.add_argument("--hallazgo", type=Path, default=None)
    parser.add_argument("--db", type=Path, default=config.DB_PATH)
    parser.add_argument("--model", choices=("triple", "binary", "planet"), default=None)
    parser.add_argument("--save-png", type=Path, default=None)
    parser.add_argument("--save-gif", type=Path, default=None)
    args = parser.parse_args(argv)

    cand = db.get_candidate_by_id(args.candidate_id, db_path=args.db) if args.candidate_id else None
    h_text = args.hallazgo.read_text(encoding="utf-8", errors="ignore") if (args.hallazgo and args.hallazgo.exists()) else ""
    spec = infer_system_spec(cand, hallazgo_text=h_text, model_override=args.model)
    launch_3d_matplotlib(spec, save_png=args.save_png, save_gif=args.save_gif)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
