#!/usr/bin/env python3
"""Tareas 2 y 3 (SPECS3): Recorte optico (2x2 arcmin) + Figura cientifica de 3 paneles (300 DPI) para RNAAS."""

from __future__ import annotations

import math
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
from PIL import Image
from astroquery.gaia import Gaia
import lightkurve as lk

import config
from utils.deep_vet import download_optical_cutout

RA_DEG = 219.12307
DEC_DEG = 15.95801
TARGET_LABEL = "TYC 1477-344-1"
TIC_ID = "TIC 3993922"

# Parametros confirmados Gaia DR3 vs DR4
BP_RP = 1.1636
G_MAG = 10.3705
PLX_MAS = 3.2210
M_G = G_MAG + 5.0 * math.log10(PLX_MAS) - 10.0

DR3_PMRA, DR3_PMRA_ERR = -21.9779, 0.0337
DR3_PMDEC, DR3_PMDEC_ERR = -37.0786, 0.0312
DR4_PMRA, DR4_PMRA_ERR = -21.7830, 0.0161
DR4_PMDEC, DR4_PMDEC_ERR = -37.5458, 0.0134


def _fetch_cmd_background(n_stars: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    q = f"""
    SELECT TOP {int(n_stars)} phot_g_mean_mag, bp_rp, parallax
    FROM gaiadr4.gaia_source
    WHERE CONTAINS(POINT(ra, dec), CIRCLE({RA_DEG}, {DEC_DEG}, 3.5)) = 1
      AND parallax_over_error > 10.0
      AND parallax > 0.2
      AND bp_rp IS NOT NULL
      AND phot_g_mean_mag BETWEEN 7.0 AND 16.5
    """
    tbl = Gaia.launch_job(q).get_results()
    bprp = np.asarray(tbl["bp_rp"], dtype=float)
    gmag = np.asarray(tbl["phot_g_mean_mag"], dtype=float)
    plx = np.asarray(tbl["parallax"], dtype=float)
    mg = gmag + 5.0 * np.log10(plx) - 10.0
    mask = np.isfinite(bprp) & np.isfinite(mg)
    return bprp[mask], mg[mask]


def _fetch_tess_qlp_clean() -> tuple[np.ndarray, np.ndarray, float]:
    import io
    import urllib.request
    from astropy.io import fits

    s3_qlp = (
        "https://stpubdata.s3.amazonaws.com/tess/public/hlsp/qlp/"
        "s0050/0000/0000/0399/3922/hlsp_qlp_tess_ffi_s0050-0000000003993922_tess_v01_llc.fits"
    )
    t = f = None
    try:
        req = urllib.request.Request(s3_qlp, headers={"User-Agent": "Pocho/2.5"})
        with urllib.request.urlopen(req, timeout=18) as r:
            raw = r.read()
        with fits.open(io.BytesIO(raw)) as hdul:
            d1 = hdul[1].data
            t_raw = np.asarray(d1["TIME"], dtype=float)
            fcol = "KSPSAP_FLUX" if "KSPSAP_FLUX" in d1.names else "SAP_FLUX"
            f_raw = np.asarray(d1[fcol], dtype=float)
            ok = np.isfinite(t_raw) & np.isfinite(f_raw) & (f_raw > 0)
            t, f = t_raw[ok], f_raw[ok]
    except Exception:
        sr = lk.search_lightcurve(TIC_ID, mission="TESS", author="QLP")
        with tempfile.TemporaryDirectory(prefix="pocho_rnaas_") as td:
            lc = sr[-1].download(download_dir=td).remove_nans()
            t = np.asarray(lc.time.value, dtype=float)
            f = np.asarray(lc.flux.value, dtype=float)

    o = np.argsort(t)
    t, f = t[o], f[o]
    med = float(np.nanmedian(f))
    if med > 0:
        f = f / med
    quiet = np.abs(f - 1.0) < 0.015
    t_q, f_q = t[quiet], f[quiet]
    mad_std = 1.4826 * float(np.nanmedian(np.abs(f_q - np.nanmedian(f_q))))
    return t_q, f_q, mad_std


def build_rnaas_figure() -> dict:
    out_dir = config.get_object_output_dir(
        "GAIA_1234430539252391168",
        alias="TYC_1477-344-1",
        date_str="20261209",
    )

    # --- Tarea 2: Recorte optico 2x2 arcmin (reutilizar si ya existe localmente) ---
    cutout_path = out_dir / "tyc1477_cutout.png"
    raw_cut_existing = out_dir / "tyc1477_cutout_raw.png"
    if raw_cut_existing.exists() and cutout_path.exists():
        cut_res = {"ok": True, "survey": "PanSTARRS-1", "path": str(cutout_path), "raw_path": str(raw_cut_existing)}
    else:
        cut_res = download_optical_cutout(
            ra_deg=RA_DEG,
            dec_deg=DEC_DEG,
            out_png=cutout_path,
            fov_arcmin=2.0,
            circle_arcsec=8.0,
            title=f"{TARGET_LABEL} (2' x 2' Optical Cutout, r = 8\" circle)",
        )
    print(f"[TAREA 2] Cutout result: ok={cut_res['ok']} survey={cut_res['survey']} path={cut_res['path']}")

    # --- Datos para Panel A y Panel C ---
    bg_bprp, bg_mg = _fetch_cmd_background(1000)
    print(f"[TAREA 3] CMD background stars fetched: {len(bg_bprp)}")

    t_tess, f_tess, mad_std = _fetch_tess_qlp_clean()
    print(f"[TAREA 3] TESS QLP quiet points: {len(t_tess)}, MAD scatter={mad_std*100:.3f}%")

    # --- Estilo publicacion cientifica (fondo blanco, 300 DPI, cero emojis) ---
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#222222",
            "axes.linewidth": 0.9,
            "font.family": "serif",
            "font.size": 9,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.14, wspace=0.28)

    # =========================================================================
    # PANEL A: Diagrama Color-Magnitud (Gaia DR4)
    # =========================================================================
    ax_a = axes[0]
    ax_a.scatter(
        bg_bprp,
        bg_mg,
        s=7,
        color="#7a8490",
        alpha=0.35,
        edgecolors="none",
        label=f"Gaia DR4 field (N={len(bg_bprp)})",
    )
    ax_a.scatter(
        [BP_RP],
        [M_G],
        s=155,
        color="#d62728",
        marker="*",
        edgecolors="#111111",
        linewidths=0.7,
        zorder=6,
        label=TARGET_LABEL,
    )
    ax_a.annotate(
        f"{TARGET_LABEL}\n($G=10.37$, $M_G={M_G:.2f}$)",
        xy=(BP_RP, M_G),
        xytext=(BP_RP + 0.35, M_G - 1.35),
        fontsize=8,
        fontweight="bold",
        color="#b01e1e",
        arrowprops=dict(arrowstyle="->", color="#b01e1e", lw=1.0),
    )
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.2, 3.0)
    ax_a.set_ylim(11.5, -1.5)
    ax_a.set_xlabel(r"Gaia $G_{\mathrm{BP}} - G_{\mathrm{RP}}$ (mag)")
    ax_a.set_ylabel(r"Absolute Magnitude $M_G$ (mag)")
    ax_a.set_title("(a) Gaia DR4 Color-Magnitude Diagram", fontweight="bold")
    ax_a.grid(True, linestyle=":", alpha=0.45)
    ax_a.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.9)

    # =========================================================================
    # PANEL B: Comparacion de Movimiento Propio (DR3 vs DR4, contexto secundario)
    # =========================================================================
    ax_b = axes[1]
    # Elipses 1-sigma y 3-sigma formales para DR3 (34m) y DR4 (66m)
    for (x0, y0, ex, ey, color, lbl) in (
        (DR3_PMRA, DR3_PMDEC, DR3_PMRA_ERR, DR3_PMDEC_ERR, "#1f77b4", "Gaia DR3 (34m, ep. 2016.0)"),
        (DR4_PMRA, DR4_PMDEC, DR4_PMRA_ERR, DR4_PMDEC_ERR, "#d62728", "Gaia DR4 (66m, ep. 2017.5)"),
    ):
        ax_b.errorbar(
            [x0],
            [y0],
            xerr=[ex],
            yerr=[ey],
            fmt="o",
            color=color,
            markersize=4.5,
            capsize=2.5,
            lw=1.1,
            label=lbl,
            zorder=5,
        )
        e1 = Ellipse((x0, y0), width=2 * ex, height=2 * ey, edgecolor=color, facecolor=color, alpha=0.22, lw=1.0)
        e3 = Ellipse((x0, y0), width=6 * ex, height=6 * ey, edgecolor=color, facecolor="none", linestyle="--", lw=1.0, alpha=0.85)
        ax_b.add_patch(e1)
        ax_b.add_patch(e3)

    # Flecha DR3 -> DR4
    ax_b.annotate(
        "",
        xy=(DR4_PMRA, DR4_PMDEC),
        xytext=(DR3_PMRA, DR3_PMDEC),
        arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.55", color="#111111", lw=1.5, shrinkA=6, shrinkB=6),
        zorder=4,
    )
    mid_x = 0.5 * (DR3_PMRA + DR4_PMRA)
    mid_y = 0.5 * (DR3_PMDEC + DR4_PMDEC)
    ax_b.text(
        mid_x + 0.035,
        mid_y + 0.015,
        r"$|\Delta\mu| = 0.506\ \mathrm{mas\,yr}^{-1}$"
        + "\n"
        + r"($8.3\sigma$ w/ $0.05\ \mathrm{mas\,yr}^{-1}$ floor)"
        + "\n"
        + "Overlapping 34m/66m windows",
        fontsize=7.3,
        color="#111111",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8f9fa", edgecolor="#cccccc", lw=0.8),
    )
    ax_b.text(
        0.03,
        0.04,
        "Primary DR4 internal astrometry:\n"
        "RUWE = 2.369 | GOF_AL = 38.6 sigma | IPD = 0%\n"
        "DR4 RVS: amp = 26.5 km/s, GOF = 56.4 sigma (26 tr.)\n"
        "Dashed ellipses: 3-sigma formal",
        transform=ax_b.transAxes,
        fontsize=7.0,
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#bbbbbb", alpha=0.92),
    )

    ax_b.set_xlim(-22.15, -21.50)
    ax_b.set_ylim(-37.76, -36.90)
    ax_b.set_xlabel(r"$\mu_{\alpha}^*\ (\mathrm{mas\,yr}^{-1})$")
    ax_b.set_ylabel(r"$\mu_{\delta}\ (\mathrm{mas\,yr}^{-1})$")
    ax_b.set_title("(b) Gaia DR3 vs. DR4 Proper-Motion Shift", fontweight="bold")
    ax_b.grid(True, linestyle=":", alpha=0.45)
    ax_b.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

    # =========================================================================
    # PANEL C: Curva de Luz TESS Sector 50 + Inset de Recorte Optico
    # =========================================================================
    ax_c = axes[2]
    t0_ref = float(t_tess[0])
    ax_c.scatter(
        t_tess - t0_ref,
        f_tess,
        s=4,
        color="#2b6cb0",
        alpha=0.55,
        edgecolors="none",
        label=f"TESS S50 QLP (MAD = {mad_std*100:.2f}%)",
    )
    ax_c.axhline(1.0, color="#444444", linestyle="--", lw=0.8, alpha=0.7)
    ax_c.set_ylim(0.985, 1.022)
    ax_c.set_xlim(-0.5, float(t_tess[-1] - t0_ref) + 0.5)
    ax_c.set_xlabel(f"Time - {t0_ref:.1f} (BTJD days)")
    ax_c.set_ylabel("Normalized Flux")
    ax_c.set_title("(c) TESS S50 Photometry & Optical Field", fontweight="bold")
    ax_c.grid(True, linestyle=":", alpha=0.45)
    ax_c.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

    # Inset con recorte optico (Tarea 2)
    raw_cut = Path(cut_res["raw_path"]) if cut_res.get("ok") and cut_res.get("raw_path") else None
    if raw_cut and raw_cut.exists():
        im_arr = np.asarray(Image.open(raw_cut).convert("RGB"))
        ax_in = inset_axes(ax_c, width="38%", height="46%", loc="upper right", borderpad=0.6)
        ax_in.imshow(im_arr, origin="upper")
        ih, iw = im_arr.shape[:2]
        r_px = (8.0 / 120.0) * iw  # 8" circle inside 2' (120") field
        ax_in.add_patch(Circle((iw / 2.0, ih / 2.0), r_px, edgecolor="#ff3333", facecolor="none", lw=1.1, linestyle="--"))
        ax_in.set_xticks([])
        ax_in.set_yticks([])
        ax_in.set_title("2'x2' (r=8\")", fontsize=6.8, pad=2, color="#111111", backgroundcolor="white")
        for spine in ax_in.spines.values():
            spine.set_edgecolor("#222222")
            spine.set_linewidth(0.9)

    fig.suptitle(
        f"{TARGET_LABEL} (Gaia DR4 1234430539252391168 / {TIC_ID}) -- Astrometric, Spectroscopic & Photometric Summary",
        fontsize=11,
        fontweight="bold",
        y=0.97,
    )

    png_out = out_dir / "fig1_tyc1477_rnaas.png"
    pdf_out = out_dir / "fig1_tyc1477_rnaas.pdf"
    fig.savefig(str(png_out), dpi=300)
    fig.savefig(str(pdf_out), dpi=300)
    plt.close(fig)

    print(f"[TAREA 3] Saved RNAAS figures: {png_out} and {pdf_out}")
    return {
        "cutout": cut_res,
        "fig_png": str(png_out),
        "fig_pdf": str(pdf_out),
        "n_cmd_bg": int(len(bg_bprp)),
        "tess_mad_pct": round(mad_std * 100.0, 3),
    }


if __name__ == "__main__":
    build_rnaas_figure()
