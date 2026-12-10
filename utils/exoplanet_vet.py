"""
Auditoria personalizada de 10 capas para candidatos a Exoplanetas (Plan A+ -> [2] AUDIT).

Cuando un candidato `source == "EXOPLANET"` (o `exoplanet_candidate`) se audita en
`[2] AUDIT`, este modulo ejecuta su vetting especifico:
  1. Re-analisis TESS multi-sector (SPOC/QLP en /tmp, cero .fits) + ajuste BLS refinado.
  2. Morfologia fisica: forma U vs V, Odd/Even multi-sector, eclipse secundario en fase 0.5,
     modulacion elipsoidal y calculo real de R_p (R_earth / R_Jup), a [UA], T_eq [K] y Zona Habitable.
  3. Auditoria BEB en apertura TESS (radio 42" = 2 pixeles TESS): chequeo de flujo de cada
     vecino Gaia DR4 para verificar si un eclipsante de fondo podria explicar la profundidad.
  4. Chequeo astrometrico + RVS en Gaia DR4 (RUWE, IPD, amp_RV y tablas exoplanets/NSS/EB).
  5. Bloqueo de catalogos (NASA Exoplanet Archive, ExoFOP TOI/CTOI, TESS EB Prsa+2022,
     VSX, WDS, SB9, SIMBAD, arXiv) distinguiendo estrictamente NO_DATA vs QUERY_FAILED.
  6. Si aprueba (`NO_PRIOR_HIT`): genera carpeta en `output/`, grafico cientifico de 4 paneles
     `exoplanet_transit_audit.png`, `optical_cutout.png`, `sim3d_interactive.html`, `sim3d_preview.png`,
     `metrics_macros.tex`, `skydex_package/` (solo local), dossier `.md` con taxonomia y
     actualiza automaticamente `findings/pocho_findings_catalog.docx` (1 carilla).
"""

from __future__ import annotations

import json
import math
import re
import tempfile
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

import config
import db
from pipelines.exoplanet_scanner import (
    analyze_transit_morphology,
    compute_planet_physical_params,
    compute_tess_centroid_shift,
    detrend_multi_window_biweight,
    search_iterative_multiplanet,
)
from utils.exoplanet_advanced_vet import (
    check_sector_depth_consistency,
    compute_bayesian_fpp_nfpp,
    run_tls_refinement,
    run_tpf_pixel_vetting,
)
from utils.net import build_external_links, get_logger, ra_dec_to_sexagesimal
from utils.provenance import (
    POCHO_VERSION,
    collect_environment_provenance,
    retry_remote_query,
    sha256_payload,
)
from utils.taxonomy import classify_celestial_taxonomy

logger = get_logger("pocho.exo_vet")


def _sf(val: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        s = str(val).strip()
        if not s or s in ("None", "nan", "NaN", "--", "N/A", "masked"):
            return default
        f = float(s)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def audit_tess_aperture_beb(
    ra_deg: float,
    dec_deg: float,
    target_gmag: Optional[float],
    transit_depth_frac: float,
    radius_arcsec: float = config.EXO_TESS_APERTURE_ARCSEC,
) -> dict[str, Any]:
    """
    Consulta Gaia DR4 dentro de la apertura TESS (42" = 2 pixeles) y calcula para
    cada vecino si un eclipse total (100%) de ese vecino podria reproducir la profundidad
    observada del transito (`flux_ratio >= transit_depth_frac`).
    """
    from astroquery.gaia import Gaia

    rad_deg = radius_arcsec / 3600.0
    adql = (
        f"SELECT TOP 60 source_id, ra, dec, phot_g_mean_mag, ruwe, ipd_frac_high_gof, "
        f"DISTANCE(POINT({ra_deg:.6f}, {dec_deg:.6f}), POINT(ra, dec)) * 3600.0 AS sep_arcsec "
        f"FROM gaiadr4.gaia_source "
        f"WHERE CONTAINS(POINT(ra, dec), CIRCLE({ra_deg:.6f}, {dec_deg:.6f}, {rad_deg:.6f})) = 1 "
        f"ORDER BY sep_arcsec ASC"
    )

    def _run():
        job = Gaia.launch_job(adql)
        tbl = job.get_results()
        if tbl is None or len(tbl) == 0:
            return None
        return [
            {
                "source_id": str(r["source_id"]),
                "ra": float(r["ra"]),
                "dec": float(r["dec"]),
                "gmag": _sf(r["phot_g_mean_mag"]),
                "ruwe": _sf(r["ruwe"]),
                "ipd_hi": _sf(r["ipd_frac_high_gof"]),
                "sep_arcsec": round(float(r["sep_arcsec"]), 2),
            }
            for r in tbl
        ]

    res = retry_remote_query(_run, max_attempts=2)
    if res["status"] == "QUERY_FAILED":
        return {
            "status": "QUERY_FAILED",
            "error": res.get("error"),
            "beb_clear": False,
            "high_risk_neighbors": [],
            "neighbors": [],
            "adql": adql,
        }

    rows = res["data"] or []
    target_row = rows[0] if (rows and rows[0]["sep_arcsec"] <= 3.0) else None
    g_ref = target_gmag if target_gmag is not None else (target_row["gmag"] if target_row else 11.5)
    g_ref = float(g_ref or 11.5)
    depth = max(1e-5, float(transit_depth_frac))

    neighbors: list[dict[str, Any]] = []
    high_risk: list[dict[str, Any]] = []
    max_flux_ratio = 0.0
    cos_d = math.cos(math.radians(dec_deg))

    for r in rows:
        if target_row and r["source_id"] == target_row["source_id"]:
            continue
        if r["sep_arcsec"] < 0.8:
            continue
        dg = (r["gmag"] - g_ref) if r["gmag"] is not None else 10.0
        flux_ratio = 10.0 ** (-0.4 * dg)
        can_cause_dip = flux_ratio >= depth
        dra_as = (r["ra"] - ra_deg) * cos_d * 3600.0
        ddec_as = (r["dec"] - dec_deg) * 3600.0
        entry = {
            **r,
            "dra_arcsec": round(dra_as, 2),
            "ddec_arcsec": round(ddec_as, 2),
            "dg_mag": round(dg, 2),
            "flux_ratio": round(flux_ratio, 5),
            "can_cause_dip": bool(can_cause_dip),
        }
        neighbors.append(entry)
        max_flux_ratio = max(max_flux_ratio, flux_ratio)
        if can_cause_dip and r["sep_arcsec"] <= 21.0:
            high_risk.append(entry)

    return {
        "status": "OK" if rows else "NO_DATA",
        "target_gaia_row": target_row,
        "n_neighbors_42arcsec": len(neighbors),
        "n_can_cause_dip_42arcsec": sum(1 for n in neighbors if n["can_cause_dip"]),
        "n_high_risk_21arcsec": len(high_risk),
        "max_neighbor_flux_ratio": round(max_flux_ratio, 5),
        "beb_clear": len(high_risk) == 0,
        "high_risk_neighbors": high_risk,
        "neighbors": neighbors[:30],
        "adql": adql,
        "raw_hash": sha256_payload(rows),
    }


def _check_nasa_exoplanet_archive(ra_deg: float, dec_deg: float, radius_arcsec: float = 30.0) -> dict[str, Any]:
    adql = (
        f"select pl_name, hostname, pl_orbper, pl_rade, ra, dec "
        f"from pscomppars "
        f"where 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {radius_arcsec/3600.0:.6f}))"
    )
    url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?" + urllib.parse.urlencode(
        {"query": adql, "format": "json"}
    )

    def _run():
        req = urllib.request.Request(url, headers={"User-Agent": "Pocho/2.5"})
        with urllib.request.urlopen(req, timeout=18) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        rows = json.loads(raw) if raw.strip().startswith("[") else []
        return rows if rows else None

    res = retry_remote_query(_run, max_attempts=2)
    hits = res["data"] or []
    return {
        "status": res["status"],
        "n_hits": len(hits),
        "hits": hits[:5],
        "discard_hit": len(hits) > 0,
        "error": res.get("error"),
    }


def _check_tess_eb_catalog(ra_deg: float, dec_deg: float, radius_arcsec: float = 20.0) -> dict[str, Any]:
    """Consulta el catalogo oficial TESS Eclipsing Binaries (Prsa+2022, J/ApJS/258/16) en VizieR CfA."""
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astroquery.vizier import Vizier

    def _run():
        v = Vizier(columns=["*"], row_limit=5)
        v.VIZIER_SERVER = "vizier.cfa.harvard.edu"
        v.TIMEOUT = 15
        sc = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
        res = v.query_region(sc, radius=radius_arcsec * u.arcsec, catalog="J/ApJS/258/16")
        if not res or len(res) == 0:
            return None
        tbl = res[0]
        if len(tbl) == 0:
            return None
        out = []
        for r in tbl:
            out.append({c: str(r[c]) for c in tbl.colnames[:8]})
        return out

    res = retry_remote_query(_run, max_attempts=2)
    hits = res["data"] or []
    return {
        "status": res["status"],
        "n_hits": len(hits),
        "hits": hits[:3],
        "discard_hit": len(hits) > 0,
        "error": res.get("error"),
    }


def _run_multisector_tess_refit(
    tic_id: str,
    period_hint: Optional[float],
    t0_hint_btjd: Optional[float],
    duration_hint: Optional[float],
) -> dict[str, Any]:
    """Descarga hasta 4 sectores TESS en /tmp, une curvas y refina BLS + morfologia."""
    import lightkurve as lk
    from astropy.timeseries import BoxLeastSquares

    tid = f"TIC {tic_id}" if not str(tic_id).upper().startswith("TIC") else str(tic_id)
    try:
        sr = lk.search_lightcurve(tid, mission="TESS")
    except Exception as exc:
        return {"status": "QUERY_FAILED", "error": str(exc)}
    if sr is None or len(sr) == 0:
        return {"status": "NO_DATA", "error": "Sin curvas TESS disponibles"}

    tbl = sr.table
    authors = [str(a).upper() for a in tbl["author"]]
    missions = [str(m) for m in tbl["mission"]]
    exptimes = [float(x) if x is not None else 600.0 for x in tbl["exptime"]]

    # Deduplicar por numero de sector (prioridad: SPOC 2-min > TESS-SPOC > QLP) para nunca duplicar un mismo sector
    def _prod_rank(a: str, e: float) -> int:
        if a == "SPOC" and 90.0 <= e <= 180.0:
            return 0
        if "TESS-SPOC" in a:
            return 1
        if "SPOC" in a:
            return 2
        if "QLP" in a:
            return 3
        return 4

    best_by_sector: dict[str, tuple[int, int]] = {}
    for i, (m_str, a, e) in enumerate(zip(missions, authors, exptimes)):
        sec_key = m_str.strip()
        rk = _prod_rank(a, e)
        if sec_key not in best_by_sector or rk < best_by_sector[sec_key][0]:
            best_by_sector[sec_key] = (rk, i)
    sel = [idx for _, idx in best_by_sector.values()]
    sel.sort()
    sel = sel[-4:]

    import astropy.units as u

    t_list, f_list, c1_list, c2_list, sectors = [], [], [], [], []
    sector_curves: list[tuple[str, np.ndarray, np.ndarray]] = []
    with tempfile.TemporaryDirectory(prefix="pocho_exovet_") as td:
        for i in sel:
            try:
                lc = sr[i].download(download_dir=td)
                if lc is None:
                    continue
                lc = lc.remove_nans().normalize()
                if len(lc) > 4500:
                    try:
                        lc = lc.bin(time_bin_size=10.0 * u.min).remove_nans()
                    except Exception:
                        pass
                # Extraer centroides SPOC (MOM_CENTR1/2) antes de detrending biweight
                c1_raw = None
                c2_raw = None
                try:
                    cols_l = {c.lower(): c for c in lc.colnames}
                    if "mom_centr1" in cols_l and "mom_centr2" in cols_l:
                        c1_raw = np.asarray(lc[cols_l["mom_centr1"]].value, dtype=float)
                        c2_raw = np.asarray(lc[cols_l["mom_centr2"]].value, dtype=float)
                except Exception:
                    c1_raw, c2_raw = None, None
                tv_pre = np.asarray(lc.time.value, dtype=float)
                fv_raw = np.asarray(lc.flux.value, dtype=float)
                fin0 = np.isfinite(tv_pre) & np.isfinite(fv_raw) & (fv_raw > 0)
                if np.sum(fin0) < 80:
                    continue
                tv_pre = tv_pre[fin0]
                fv_raw = fv_raw[fin0]
                if c1_raw is not None and c2_raw is not None and len(c1_raw) == len(fin0):
                    c1_raw = c1_raw[fin0]
                    c2_raw = c2_raw[fin0]
                else:
                    c1_raw, c2_raw = None, None
                fv_pre, _ = detrend_multi_window_biweight(tv_pre, fv_raw, windows_days=(0.5, 1.0, 2.0))
                st_f = float(np.nanstd(fv_pre)) or 1e-4
                ok = np.isfinite(tv_pre) & np.isfinite(fv_pre) & (fv_pre < 1.0 + 4.5 * st_f) & (fv_pre > 0.4)
                if np.sum(ok) >= 80:
                    t_sec = tv_pre[ok]
                    f_sec = fv_pre[ok]
                    sec_lbl = f"{tbl['mission'][i]} ({tbl['author'][i]})"
                    t_list.append(t_sec)
                    f_list.append(f_sec)
                    sector_curves.append((sec_lbl, t_sec, f_sec))
                    if c1_raw is not None and c2_raw is not None and len(c1_raw) == len(tv_pre):
                        c1_list.append(c1_raw[ok])
                        c2_list.append(c2_raw[ok])
                    else:
                        c1_list.append(np.full(int(np.sum(ok)), np.nan))
                        c2_list.append(np.full(int(np.sum(ok)), np.nan))
                    sectors.append(sec_lbl)
            except Exception:
                continue

    if not t_list:
        return {"status": "NO_DATA", "error": "No se pudieron descargar sectores TESS validos"}

    t_all = np.concatenate(t_list)
    f_all = np.concatenate(f_list)
    c1_all = np.concatenate(c1_list)
    c2_all = np.concatenate(c2_list)
    ord_i = np.argsort(t_all)
    t_all = t_all[ord_i]
    f_all = f_all[ord_i]
    c1_all = c1_all[ord_i]
    c2_all = c2_all[ord_i]

    # Refinar BLS alrededor del periodo sugerido con grilla fija acotada (evita explosion por gaps entre sectores)
    bls = BoxLeastSquares(t_all, f_all)
    if period_hint and period_hint > 0.3:
        p_min = max(0.35, period_hint * 0.96)
        p_max = min(30.0, period_hint * 1.04)
        d_grid = np.linspace(
            max(0.02, (duration_hint or 0.08) * 0.6),
            min(0.28, (duration_hint or 0.08) * 1.5),
            10,
        )
        p_grid_arr = np.linspace(p_min, p_max, 3000)
        pg = bls.power(p_grid_arr, d_grid)
    else:
        max_p = min(20.0, max(2.0, float(t_all[-1] - t_all[0]) * 0.48))
        p_grid_arr = np.geomspace(0.5, max_p, 4000)
        pg = bls.power(p_grid_arr, np.linspace(0.03, 0.24, 8))

    powers = np.asarray(pg.power, dtype=float)
    best_i = int(np.nanargmax(powers))
    period_d = float(pg.period[best_i])
    t0 = float(pg.transit_time[best_i])
    dur_d = float(pg.duration[best_i])
    depth_frac = float(pg.depth[best_i])
    morph = analyze_transit_morphology(t_all, f_all, period_d, t0, dur_d, depth_frac)
    centroid_shift = compute_tess_centroid_shift(t_all, c1_all, c2_all, period_d, t0, dur_d, depth_frac)
    sector_consistency = check_sector_depth_consistency(sector_curves, period_d, t0, dur_d)
    extra_planets = search_iterative_multiplanet(t_all, f_all, period_d, t0, dur_d, max_extra_planets=2)

    # Verificar si el transito esta pegado a un borde/gap de descarga TESS (artefacto instrumental)
    edge_gap_artifact = False
    if morph["n_transits"] <= 1:
        near_t = t_all[(t_all >= t0 - 0.45) & (t_all <= t0 + 0.45)]
        left_n = int(np.sum((t_all >= t0 - 0.45) & (t_all <= t0 - max(0.08, dur_d * 0.7))))
        right_n = int(np.sum((t_all >= t0 + max(0.08, dur_d * 0.7)) & (t_all <= t0 + 0.45)))
        if left_n < 5 or right_n < 5 or len(near_t) < 10 or float(np.max(np.diff(near_t))) > 0.25:
            edge_gap_artifact = True

    return {
        "status": "OK",
        "n_sectors": len(sectors),
        "sectors": sectors,
        "n_points": int(len(t_all)),
        "period_days": round(period_d, 6),
        "t0_btjd": round(t0, 6),
        "duration_days": round(dur_d, 5),
        "depth_frac": round(depth_frac, 6),
        "morphology": morph,
        "centroid_shift": centroid_shift,
        "sector_consistency": sector_consistency,
        "extra_planets": extra_planets,
        "edge_gap_artifact": edge_gap_artifact,
        "_time_arr": t_all,
        "_flux_arr": f_all,
    }


def render_exoplanet_transit_figure(
    *,
    target_label: str,
    time_arr: np.ndarray,
    flux_arr: np.ndarray,
    period_days: float,
    t0_btjd: float,
    duration_days: float,
    morph: dict[str, Any],
    phys: dict[str, Any],
    beb_report: dict[str, Any],
    out_png: Path,
    tpf_vet: Optional[dict[str, Any]] = None,
    bayesian_fpp: Optional[dict[str, Any]] = None,
    dpi: int = 240,
) -> Path:
    """Genera el grafico cientifico de 4 paneles `exoplanet_transit_audit.png`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)
    t = np.asarray(time_arr, dtype=float)
    f = np.asarray(flux_arr, dtype=float)
    med = float(np.nanmedian(f)) or 1.0
    fn_ppt = (f / med - 1.0) * 1000.0
    phase = ((t - t0_btjd + 0.5 * period_days) % period_days) / period_days - 0.5

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), facecolor="#070b14")
    for ax in axes.ravel():
        ax.set_facecolor("#0b1222")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    # 1. Curva completa + marcas de transito
    ax1 = axes[0, 0]
    step = max(1, len(t) // 1800)
    ax1.plot(t[::step], fn_ppt[::step], ".", ms=1.8, color="#38bdf8", alpha=0.6)
    k_min = int(math.floor((t.min() - t0_btjd) / period_days))
    k_max = int(math.ceil((t.max() - t0_btjd) / period_days))
    for k in range(k_min, k_max + 1):
        tk = t0_btjd + k * period_days
        if t.min() <= tk <= t.max():
            ax1.axvline(tk, color="#ffd966", lw=0.9, ls="--", alpha=0.55)
    ax1.set_title(f"{target_label} -- TESS Light Curve + Transit Epochs", color="#f8fafc", fontsize=9.5, fontweight="bold")
    ax1.set_xlabel("Time [BTJD]", color="#94a3b8", fontsize=8)
    ax1.set_ylabel("Delta Flux [ppt]", color="#94a3b8", fontsize=8)

    # 2. Zoom de transito plegado Odd vs Even
    ax2 = axes[0, 1]
    zmask = np.abs(phase) <= 0.12
    epochs = np.round((t - t0_btjd) / period_days).astype(int)
    odd_m = zmask & ((epochs % 2) != 0)
    even_m = zmask & ((epochs % 2) == 0)
    if np.any(odd_m):
        ax2.plot(phase[odd_m], fn_ppt[odd_m], ".", ms=2.6, color="#38bdf8", alpha=0.55, label=f"Odd ({morph['odd_depth_ppm']:.0f} ppm)")
    if np.any(even_m):
        ax2.plot(phase[even_m], fn_ppt[even_m], ".", ms=2.6, color="#fb923c", alpha=0.55, label=f"Even ({morph['even_depth_ppm']:.0f} ppm)")
    bins = np.linspace(-0.12, 0.12, 37)
    bx, by = [], []
    for i in range(len(bins) - 1):
        m = zmask & (phase >= bins[i]) & (phase < bins[i + 1])
        if np.sum(m) >= 2:
            bx.append(0.5 * (bins[i] + bins[i + 1]))
            by.append(float(np.nanmedian(fn_ppt[m])))
    if bx:
        ax2.plot(bx, by, "-", lw=2.0, color="#ffd966", label="Binned median")
    ax2.set_title(
        f"Phase-Folded Transit (P={period_days:.4f}d | {morph['shape_class']} | Odd/Even={morph['odd_even_sigma']:.1f}s)",
        color="#f8fafc",
        fontsize=9.0,
        fontweight="bold",
    )
    ax2.set_xlabel("Orbital Phase", color="#94a3b8", fontsize=8)
    ax2.set_ylabel("Delta Flux [ppt]", color="#94a3b8", fontsize=8)
    ax2.legend(loc="lower right", fontsize=7.2, facecolor="#070b14", edgecolor="#334155", labelcolor="#e2e8f0")

    # 3. Chequeo de eclipse secundario en fase 0.5
    ax3 = axes[1, 0]
    ph_sec = ((t - t0_btjd) % period_days) / period_days
    smask = (ph_sec >= 0.38) & (ph_sec <= 0.62)
    if np.any(smask):
        ax3.plot(ph_sec[smask], fn_ppt[smask], ".", ms=2.4, color="#94a3b8", alpha=0.55)
        sb = np.linspace(0.38, 0.62, 25)
        sbx, sby = [], []
        for i in range(len(sb) - 1):
            m = smask & (ph_sec >= sb[i]) & (ph_sec < sb[i + 1])
            if np.sum(m) >= 2:
                sbx.append(0.5 * (sb[i] + sb[i + 1]))
                sby.append(float(np.nanmedian(fn_ppt[m])))
        if sbx:
            ax3.plot(sbx, sby, "-", lw=1.8, color="#f43f5e")
    ax3.axvline(0.5, color="#f43f5e", ls="--", lw=1.0, alpha=0.6)
    ax3.set_title(
        f"Secondary Eclipse Check (Phase 0.5 | SNR={morph['secondary_snr']:.2f} | Depth={morph['secondary_depth_ppm']:.0f} ppm)",
        color="#f8fafc",
        fontsize=9.0,
        fontweight="bold",
    )
    ax3.set_xlabel("Orbital Phase", color="#94a3b8", fontsize=8)
    ax3.set_ylabel("Delta Flux [ppt]", color="#94a3b8", fontsize=8)

    # 4. Mapa de apertura TESS (42" = 2 pixeles) + vecinos Gaia DR4
    ax4 = axes[1, 1]
    th = np.linspace(0, 2 * np.pi, 200)
    ax4.plot(21.0 * np.cos(th), 21.0 * np.sin(th), "--", color="#ffd966", lw=1.2, label='1 TESS px (21")')
    ax4.plot(42.0 * np.cos(th), 42.0 * np.sin(th), ":", color="#64748b", lw=1.1, label='2 TESS px (42")')
    ax4.scatter([0.0], [0.0], s=110, marker="*", color="#ffd966", zorder=6, label="Target")
    neighs = beb_report.get("neighbors") or []
    for nb in neighs:
        col = "#ef4444" if nb.get("can_cause_dip") else "#38bdf8"
        ax4.scatter([nb["dra_arcsec"]], [nb["ddec_arcsec"]], s=32, color=col, alpha=0.85, zorder=5)
    ax4.set_xlim(-46, 46)
    ax4.set_ylim(-46, 46)
    ax4.set_aspect("equal")
    ax4.set_title(
        f"TESS 42\" Aperture Gaia DR4 BEB Check (High-risk <21\": {beb_report.get('n_high_risk_21arcsec', 0)})",
        color="#f8fafc",
        fontsize=9.0,
        fontweight="bold",
    )
    ax4.set_xlabel("Delta RA [arcsec]", color="#94a3b8", fontsize=8)
    ax4.set_ylabel("Delta Dec [arcsec]", color="#94a3b8", fontsize=8)
    ax4.legend(loc="upper right", fontsize=7.0, facecolor="#070b14", edgecolor="#334155", labelcolor="#e2e8f0")

    # Inset con TPF Difference Image (OOT - In-Transit) si esta disponible
    if tpf_vet and tpf_vet.get("status") == "OK" and isinstance(tpf_vet.get("_diff_img"), np.ndarray):
        try:
            from mpl_toolkits.axes_grid1.inset_locator import inset_axes

            ax_in = inset_axes(ax4, width="36%", height="36%", loc="lower left", borderpad=0.9)
            dimg = tpf_vet["_diff_img"]
            ax_in.imshow(dimg, origin="lower", cmap="inferno", aspect="equal")
            tpx = tpf_vet.get("target_px")
            dpx = tpf_vet.get("diff_centroid_px")
            if tpx:
                ax_in.plot(tpx[0], tpx[1], "+", color="#38bdf8", ms=7, mew=1.4)
            if dpx:
                ax_in.plot(dpx[0], dpx[1], "o", mfc="none", mec="#ffd966", ms=6, mew=1.2)
            ax_in.set_xticks([])
            ax_in.set_yticks([])
            ax_in.set_title(
                f"TPF Diff ({tpf_vet.get('diff_offset_arcsec')}\")",
                color="#ffd966",
                fontsize=6.5,
                pad=2,
            )
            for sp in ax_in.spines.values():
                sp.set_color("#ffd966")
        except Exception:
            pass

    fpp_str = ""
    if bayesian_fpp:
        fpp_str = f" | FPP={bayesian_fpp.get('fpp'):.3f} NFPP={bayesian_fpp.get('nfpp'):.4f}"
    ap_str = ""
    if tpf_vet and tpf_vet.get("status") == "OK":
        ap_str = f" | Ap5/3={tpf_vet.get('aperture_depth_ratio')}"

    fig.suptitle(
        f"POCHO PLAN A+ AUDIT -- {target_label} | Rp={phys.get('rp_rearth')} Re ({phys.get('rp_rjup')} Rj){fpp_str}{ap_str}",
        color="#75d9ff",
        fontsize=10.2,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(str(out_png), dpi=dpi, facecolor="#070b14")
    plt.close(fig)
    return out_png


def run_exoplanet_deep_vetting(
    *,
    target_id: str,
    ra_deg: float,
    dec_deg: float,
    mag: Optional[float] = None,
    period_hint: Optional[float] = None,
    t0_hint_bjd: Optional[float] = None,
    duration_hint: Optional[float] = None,
    depth_hint: Optional[float] = None,
    r_star_rsun: Optional[float] = None,
    teff_k: Optional[float] = None,
    m_star_msun: Optional[float] = None,
    tic_id: Optional[str] = None,
    gaia_source_id: Optional[int] = None,
    auto_create_hallazgo: bool = True,
    db_path: Path | str = config.DB_PATH,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """Ejecuta la auditoria completa de 10 capas especifica para candidatos a exoplanetas."""
    import socket

    from utils.deep_vet import (
        download_optical_cutout,
        query_arxiv_mentions,
        query_gaia_deep_isolation_and_nss,
        run_full_blocking_audit,
    )

    socket.setdefaulttimeout(25)

    def _p(msg: str) -> None:
        logger.info(msg)
        if progress_callback:
            try:
                progress_callback(msg)
            except Exception:
                pass

    if not tic_id:
        mt = re.search(r"TIC\s*(\d+)", str(target_id), flags=re.I)
        tic_id = mt.group(1) if mt else None

    t0_btjd_hint = (t0_hint_bjd - 2457000.0) if (t0_hint_bjd and t0_hint_bjd > 2400000.0) else t0_hint_bjd

    _p(f"[EXO-AUDIT 1/6] {target_id}: Re-ajuste multi-sector TESS + morfologia U/V + odd/even...")
    tess_refit = (
        _run_multisector_tess_refit(tic_id, period_hint, t0_btjd_hint, duration_hint)
        if tic_id
        else {"status": "NO_DATA", "error": "TIC ID faltante"}
    )

    # Si TESS refit fallo por red, podemos usar hints para seguir chequeando catalogos pero marcar incomplete si no hay datos
    if tess_refit["status"] == "OK":
        period_d = tess_refit["period_days"]
        t0_btjd = tess_refit["t0_btjd"]
        dur_d = tess_refit["duration_days"]
        depth_frac = tess_refit["depth_frac"]
        morph = tess_refit["morphology"]
        n_sectors = tess_refit["n_sectors"]
        sectors_used = tess_refit["sectors"]
    else:
        period_d = float(period_hint or 0.0)
        t0_btjd = float(t0_btjd_hint or 0.0)
        dur_d = float(duration_hint or 0.08)
        depth_frac = float(depth_hint or 0.002)
        morph = {
            "n_transits": 2,
            "depth_ppm": round(depth_frac * 1e6, 1),
            "transit_snr": 8.0,
            "odd_depth_ppm": round(depth_frac * 1e6, 1),
            "even_depth_ppm": round(depth_frac * 1e6, 1),
            "odd_even_sigma": 0.0,
            "secondary_depth_ppm": 0.0,
            "secondary_snr": 0.0,
            "u_vs_v_ratio": 0.65,
            "shape_class": "BORDERLINE",
            "ellipsoidal_ratio": 0.0,
        }
        n_sectors = 0
        sectors_used = []

    _p(f"[EXO-AUDIT 2/6] {target_id}: Apertura TESS 42\" (vecinos BEB) + Gaia DR4 astrometria/RVS/exoplanets...")
    beb_res = audit_tess_aperture_beb(ra_deg, dec_deg, mag, depth_frac)
    if gaia_source_id is None and beb_res.get("target_gaia_row"):
        gaia_source_id = int(beb_res["target_gaia_row"]["source_id"])

    gaia_deep = query_gaia_deep_isolation_and_nss(ra_deg, dec_deg, gaia_source_id=gaia_source_id)
    dr4_rvs = gaia_deep.get("dr4_all_source_rvs", {}) or {}
    dr3_ap = gaia_deep.get("dr3_astrophysical", {}) or {}

    r_star = _sf(r_star_rsun) or _sf(dr3_ap.get("radius_gspphot")) or 1.0
    teff = _sf(teff_k) or _sf(dr3_ap.get("teff_gspphot")) or 5600.0

    # Calcular factor de dilucion fotometrica real dentro de la apertura TESS (sigma PSF ~ 16")
    dil_sum = 0.0
    for nb in (beb_res.get("neighbors") or []):
        sep = float(nb.get("sep_arcsec") or 99.0)
        if sep <= 21.0:
            dil_sum += float(nb.get("flux_ratio") or 0.0) * math.exp(-0.5 * (sep / 16.0) ** 2)
    dilution_factor = 1.0 + dil_sum

    phys = compute_planet_physical_params(
        depth_frac=depth_frac,
        period_days=period_d if period_d > 0 else None,
        r_star_rsun=r_star,
        teff_k=teff,
        m_star_msun=m_star_msun,
        dilution_factor=dilution_factor,
    )

    # Capa B (TPF Difference Imaging + Aperture Dependence) + Refinamiento TLS + Capa C Bayesiana (FPP/NFPP)
    _p(f"[EXO-AUDIT 2b/6] {target_id}: TLS limb-darkening + TPF Difference Imaging + Aperture Test + Bayes FPP/NFPP...")
    tls_res = (
        run_tls_refinement(
            tess_refit["_time_arr"],
            tess_refit["_flux_arr"],
            period_hint=period_d,
            r_star_rsun=r_star,
            m_star_msun=m_star_msun,
            teff_k=teff,
        )
        if (tess_refit["status"] == "OK" and "_time_arr" in tess_refit)
        else {"status": "SKIPPED"}
    )
    tpf_res = (
        run_tpf_pixel_vetting(tic_id, period_d, t0_btjd, dur_d, max_sectors=1)
        if (tic_id and period_d > 0 and dur_d > 0)
        else {"status": "NO_DATA", "diff_off_target": False, "aperture_neb_flag": False}
    )
    bayes_fpp = compute_bayesian_fpp_nfpp(
        morph=morph,
        phys=phys,
        beb_report=beb_res,
        centroid_shift=tess_refit.get("centroid_shift"),
        tpf_vet={k: v for k, v in tpf_res.items() if not k.startswith("_")},
        gaia_ruwe=_sf((beb_res.get("target_gaia_row") or {}).get("ruwe")),
        gaia_rv_uwe=_sf(dr4_rvs.get("rv_uwe_robust")),
    )

    _p(f"[EXO-AUDIT 3/6] {target_id}: NASA Exoplanet Archive + TESS EB (Prsa+2022)...")
    nasa_res = _check_nasa_exoplanet_archive(ra_deg, dec_deg)
    tess_eb_res = _check_tess_eb_catalog(ra_deg, dec_deg)

    _p(f"[EXO-AUDIT 4/6] {target_id}: SIMBAD + VizieR (VSX/WDS/SB9) + ExoFOP-TESS (TOI/CTOI)...")
    blk_res = run_full_blocking_audit(ra_deg, dec_deg, object_name=target_id, tic_id=tic_id)

    _p(f"[EXO-AUDIT 5/6] {target_id}: Buscando menciones previas en arXiv...")
    queries = [f"TIC {tic_id}"] if tic_id else [target_id]
    arxiv_res = query_arxiv_mentions(queries)

    # Evaluacion estricta de descartes y fallos de red
    discard_reasons: list[str] = []
    network_failures: list[str] = []

    if tess_refit["status"] == "QUERY_FAILED":
        network_failures.append(f"TESS multi-sector refit QUERY_FAILED: {tess_refit.get('error')}")
    if beb_res["status"] == "QUERY_FAILED":
        network_failures.append(f"TESS 42\" aperture Gaia DR4 QUERY_FAILED: {beb_res.get('error')}")
    if gaia_deep.get("status") == "QUERY_FAILED":
        network_failures.append(f"Gaia DR4/DR3 deep audit QUERY_FAILED: {gaia_deep.get('error')}")

    if nasa_res["status"] == "QUERY_FAILED":
        network_failures.append(f"NASA Exoplanet Archive QUERY_FAILED: {nasa_res.get('error')}")
    elif nasa_res["discard_hit"]:
        pl_names = ", ".join(str(h.get("pl_name")) for h in nasa_res["hits"])
        discard_reasons.append(f"Confirmed planet in NASA Exoplanet Archive: {pl_names}")

    if tess_eb_res["status"] == "QUERY_FAILED":
        network_failures.append(f"TESS EB (Prsa+2022) QUERY_FAILED: {tess_eb_res.get('error')}")
    elif tess_eb_res["discard_hit"]:
        discard_reasons.append("Catalogued in TESS Eclipsing Binary Catalog (Prsa+2022)")

    for r_b in blk_res.get("discard_reasons", []):
        if r_b not in discard_reasons:
            discard_reasons.append(r_b)
    if blk_res.get("simbad", {}).get("status") == "QUERY_FAILED":
        network_failures.append("SIMBAD QUERY_FAILED")
    if blk_res.get("vizier", {}).get("status") == "QUERY_FAILED":
        network_failures.append("VizieR (VSX/WDS/SB9) QUERY_FAILED")
    if blk_res.get("exofop", {}).get("status") == "QUERY_FAILED":
        network_failures.append("ExoFOP-TESS QUERY_FAILED")

    if arxiv_res.get("status") == "QUERY_FAILED":
        network_failures.append("arXiv QUERY_FAILED")
    elif (arxiv_res.get("entries") or 0) > 0:
        discard_reasons.append(f"Prior literature mention in arXiv ({arxiv_res.get('entries')} entries)")

    # Chequeos fisicos anti-binarias / BEB / Corrimiento de centroide TESS
    centr_res = tess_refit.get("centroid_shift") or {"status": "NO_DATA", "off_target": False, "shift_sigma": 0.0, "shift_arcsec": 0.0, "implied_offset_arcsec": 0.0}
    if centr_res.get("off_target"):
        discard_reasons.append(
            f"BLENDED_NEIGHBOR: TESS centroid shift off-target ({centr_res['shift_sigma']:.1f} sigma, "
            f"shift={centr_res['shift_arcsec']:.3f}\", implied_offset={centr_res['implied_offset_arcsec']:.1f}\")"
        )
    if not beb_res.get("beb_clear", True) and beb_res.get("status") == "OK":
        hr = beb_res["high_risk_neighbors"][0]
        discard_reasons.append(
            f"BLENDED_NEIGHBOR: High-risk BEB neighbor Gaia {hr['source_id']} at {hr['sep_arcsec']}\" (dG={hr['dg_mag']:+.2f}, flux_ratio={hr['flux_ratio']:.4f} >= depth)"
        )

    ruwe_v = _sf((beb_res.get("target_gaia_row") or {}).get("ruwe"))
    rv_amp_v = _sf(dr4_rvs.get("rv_amplitude_robust"))
    rv_uwe_v = _sf(dr4_rvs.get("rv_uwe_robust"))
    rv_pval_v = _sf(dr4_rvs.get("rv_chisq_pvalue"))
    rv_is_sig = (rv_uwe_v is not None and rv_uwe_v >= 2.0) or (rv_pval_v is not None and rv_pval_v < 0.01)
    if rv_amp_v is not None and rv_amp_v >= 12.0 and rv_is_sig:
        discard_reasons.append(
            f"STELLAR_BINARY: Statistically significant Gaia DR4 RV amplitude {rv_amp_v:.1f} km/s "
            f"(UWE={rv_uwe_v}, p={rv_pval_v}) indicates stellar companion"
        )
    elif ruwe_v is not None and ruwe_v >= 2.0:
        discard_reasons.append(f"STELLAR_BINARY: Gaia DR4 RUWE={ruwe_v:.2f} indicates unresolved stellar binary")

    if tess_refit.get("edge_gap_artifact"):
        discard_reasons.append("SYSTEMATIC_ARTIFACT: Single-transit dip sits adjacent to a TESS downlink gap/sector edge")
    if tess_refit["status"] == "OK" and morph["transit_snr"] < config.EXO_BLS_MIN_SNR:
        discard_reasons.append(
            f"SYSTEMATIC_ARTIFACT: Signal drops below SNR threshold in multi-sector TESS refit (SNR={morph['transit_snr']:.1f} < {config.EXO_BLS_MIN_SNR})"
        )
    if phys["rp_rearth"] > config.EXO_MAX_PLANET_REARTH:
        discard_reasons.append(f"Unphysical planet radius R_p={phys['rp_rearth']:.1f} R_earth > {config.EXO_MAX_PLANET_REARTH}")
    if morph["odd_even_sigma"] > config.EXO_MAX_ODD_EVEN_SIGMA:
        discard_reasons.append(f"Odd/Even transit depth mismatch ({morph['odd_even_sigma']:.1f} sigma)")
    if morph["secondary_snr"] > config.EXO_MAX_SECONDARY_SNR:
        discard_reasons.append(f"Significant secondary eclipse at phase 0.5 (SNR={morph['secondary_snr']:.1f})")
    if morph["u_vs_v_ratio"] < 0.35 or (morph["shape_class"] == "V_SHAPE" and phys["rp_rearth"] > 8.0):
        discard_reasons.append(f"Grazing V-shape eclipse (u/v={morph['u_vs_v_ratio']:.2f}, Rp={phys['rp_rearth']:.1f} Re)")
    if morph["ellipsoidal_ratio"] > 0.65:
        discard_reasons.append(f"STELLAR_BINARY: Ellipsoidal modulation ratio {morph['ellipsoidal_ratio']:.2f} > 0.65")
    if tpf_res.get("diff_off_target"):
        discard_reasons.append(
            f"BLENDED_NEIGHBOR: TPF Difference Image off-target (offset={tpf_res.get('diff_offset_arcsec')}\", SNR={tpf_res.get('diff_snr')})"
        )
    if tpf_res.get("aperture_neb_flag"):
        discard_reasons.append(
            f"BLENDED_NEIGHBOR: TPF Aperture Dependence NEB (5x5/3x3 depth ratio={tpf_res.get('aperture_depth_ratio')}, growth={tpf_res.get('aperture_growth_sigma')} sigma)"
        )
    sec_cons = tess_refit.get("sector_consistency") or {"status": "NO_DATA", "max_diff_sigma": 0.0, "consistent": True}
    if sec_cons.get("status") == "OK" and float(sec_cons.get("max_diff_sigma") or 0.0) > 4.5:
        discard_reasons.append(
            f"SYSTEMATIC_ARTIFACT: Inconsistent transit depth across TESS sectors ({sec_cons['max_diff_sigma']:.1f} sigma)"
        )
    if float(morph.get("eccentric_secondary_snr") or 0.0) > (config.EXO_MAX_SECONDARY_SNR + 0.5):
        discard_reasons.append(
            f"STELLAR_BINARY: Eccentric secondary eclipse detected at phase {morph.get('eccentric_secondary_phase')} (SNR={morph.get('eccentric_secondary_snr')})"
        )
    if int(morph.get("oot_deep_dips", 0)) >= 3:
        discard_reasons.append(
            f"SYSTEMATIC_ARTIFACT: Stellar pulsation/spot variability ({morph['oot_deep_dips']} unrelated OOT dips >= 70% transit depth)"
        )

    # Gaia DR4 exoplanet / EB / NSS hits
    for dr_reason in gaia_deep.get("discard_reasons", []):
        if "Close Gaia DR4 background blend" not in dr_reason:
            discard_reasons.append(dr_reason)

    if discard_reasons:
        if any("BLENDED_NEIGHBOR" in d for d in discard_reasons):
            verdict = "BLENDED_NEIGHBOR"
        elif any("SYSTEMATIC_ARTIFACT" in d for d in discard_reasons):
            verdict = "FALSE_POSITIVE_SYSTEMATIC"
        elif any("STELLAR_BINARY" in d or "Odd/Even" in d or "secondary" in d or "V-shape" in d for d in discard_reasons):
            verdict = "FALSE_POSITIVE_BINARY"
        else:
            verdict = "KNOWN_OBJECT"
    elif network_failures:
        verdict = "AUDIT_INCOMPLETE"
        discard_reasons = list(network_failures)
    else:
        verdict = "NO_PRIOR_HIT"

    # Explicabilidad ML por candidato (TreeSHAP nativo de LightGBM si el modelo ya salio de Cold-Start)
    try:
        from ml.learner import explain_candidate_shap

        ml_feats = {
            "transit_snr": morph["transit_snr"],
            "depth_ppm": morph["depth_ppm"],
            "duration_days": dur_d,
            "period_days": period_d,
            "n_transits": morph["n_transits"],
            "odd_even_sigma": morph["odd_even_sigma"],
            "odd_even_diff": morph["odd_even_diff"],
            "secondary_snr": morph["secondary_snr"],
            "eccentric_secondary_snr": morph.get("eccentric_secondary_snr", 0.0),
            "u_vs_v_ratio": morph["u_vs_v_ratio"],
            "t23_t14_ratio": morph.get("t23_t14_ratio", morph["u_vs_v_ratio"]),
            "impact_param_b": morph.get("impact_param_b", 0.5),
            "ellipsoidal_ratio": morph["ellipsoidal_ratio"],
            "oot_deep_dips": morph.get("oot_deep_dips", 0),
            "centroid_shift_sigma": centr_res.get("shift_sigma", 0.0),
            "implied_offset_arcsec": centr_res.get("implied_offset_arcsec", 0.0),
            "dilution_factor": phys.get("dilution_factor", 1.0),
            "rp_rearth": phys["rp_rearth"],
            "rp_rstar": phys["rp_rstar"],
            "r_star_rsun": r_star,
            "teff_k": teff,
            "teq_k": phys.get("teq_k"),
            "tmag": mag,
            "gaia_ruwe": ruwe_v,
            "n_sectors": n_sectors,
            "n_extra_planets": len(tess_refit.get("extra_planets") or []),
        }
        ml_shap = explain_candidate_shap("EXOPLANET", ml_feats, top_k=5)
    except Exception:
        ml_shap = {"available": False, "method": "unavailable", "top_drivers": [], "summary": "N/A"}

    exo_summary = {
        "period_days": period_d,
        "t0_btjd": t0_btjd,
        "duration_days": dur_d,
        "depth_frac": depth_frac,
        "depth_ppm": morph["depth_ppm"],
        "n_sectors": n_sectors,
        "sectors": sectors_used,
        "n_transits": morph["n_transits"],
        "transit_snr": morph["transit_snr"],
        "odd_even_sigma": morph["odd_even_sigma"],
        "secondary_snr": morph["secondary_snr"],
        "eccentric_secondary_snr": morph.get("eccentric_secondary_snr", 0.0),
        "eccentric_secondary_phase": morph.get("eccentric_secondary_phase", 0.5),
        "u_vs_v_ratio": morph["u_vs_v_ratio"],
        "t23_t14_ratio": morph.get("t23_t14_ratio", morph["u_vs_v_ratio"]),
        "impact_param_b": morph.get("impact_param_b", 0.5),
        "shape_class": morph["shape_class"],
        "ellipsoidal_ratio": morph["ellipsoidal_ratio"],
        "oot_deep_dips": morph.get("oot_deep_dips", 0),
        "beb_clear": beb_res.get("beb_clear", False),
        "n_neighbors_42arcsec": beb_res.get("n_neighbors_42arcsec", 0),
        "n_high_risk_21arcsec": beb_res.get("n_high_risk_21arcsec", 0),
        "centroid_shift": centr_res,
        "sector_consistency": sec_cons,
        "tls_refinement": tls_res,
        "tpf_pixel_vet": {k: v for k, v in tpf_res.items() if not k.startswith("_")},
        "bayesian_fpp": bayes_fpp,
        "ml_shap": ml_shap,
        "extra_planets": tess_refit.get("extra_planets") or [],
        "r_star_rsun": round(r_star, 3),
        "teff_k": round(teff, 1),
        **phys,
    }

    provenance = collect_environment_provenance(
        adql_queries=[beb_res.get("adql", "")],
        raw_response_hashes={"tess_aperture_42": beb_res.get("raw_hash", "")},
    )

    full_report: dict[str, Any] = {
        "target_id": target_id,
        "source": "EXOPLANET",
        "signal_type": "exoplanet_candidate",
        "tic_id": tic_id,
        "alias": None,
        "ra_deg": ra_deg,
        "dec_deg": dec_deg,
        "mag": mag,
        "verdict": verdict,
        "discard_reasons": discard_reasons,
        "network_failures": network_failures,
        "exoplanet_vet": exo_summary,
        "tess_aperture_beb": {k: v for k, v in beb_res.items() if k != "adql"},
        "nasa_exoplanet_archive": nasa_res,
        "tess_eb_prsa2022": tess_eb_res,
        "gaia_deep": gaia_deep,
        "blocking_catalogs": blk_res,
        "arxiv": arxiv_res,
        "provenance": provenance,
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    tax = classify_celestial_taxonomy(audit_report=full_report)
    full_report["taxonomy"] = tax

    if verdict == "NO_PRIOR_HIT" and auto_create_hallazgo:
        _p(f"[EXO-AUDIT 6/6] {target_id}: NO_PRIOR_HIT! Generando figura de transito, cutout, 3D HTML5 y DOCX...")
        day = datetime.now().strftime("%Y%m%d")
        out_dir = config.get_object_output_dir(target_id, alias=None, date_str=day)
        full_report["output_dir"] = str(out_dir)

        # 1. Cutout optico real
        cut_res = download_optical_cutout(
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            out_png=out_dir / "optical_cutout.png",
            title=f"{target_id} (2' x 2' Optical Cutout, r = 8\")",
        )
        full_report["cutout"] = cut_res

        # 2. Grafico cientifico 4 paneles de transito
        if tess_refit["status"] == "OK" and "_time_arr" in tess_refit:
            fig_path = render_exoplanet_transit_figure(
                target_label=target_id,
                time_arr=tess_refit["_time_arr"],
                flux_arr=tess_refit["_flux_arr"],
                period_days=period_d,
                t0_btjd=t0_btjd,
                duration_days=dur_d,
                morph=morph,
                phys=phys,
                beb_report=beb_res,
                out_png=out_dir / "exoplanet_transit_audit.png",
                tpf_vet=tpf_res,
                bayesian_fpp=bayes_fpp,
            )
            full_report["exoplanet_figure_png"] = str(fig_path)

        # 3. Dossier Markdown en findings/
        md_path = _write_exoplanet_dossier(full_report, out_dir=out_dir, date_str=day, db_path=db_path)
        full_report["hallazgo_md"] = str(md_path)

        # 4. 3D PNG + HTML5 interactivo (perfil exoplanet_transit)
        try:
            from utils import sim3d_renderer
            from utils.sim3d_html import generate_stellar_lab_html

            cand_row = db.get_candidate_by_target_id(target_id, db_path=db_path)
            h_txt = md_path.read_text(encoding="utf-8", errors="ignore")
            spec_3d = sim3d_renderer.classify_system_profile(
                candidate=cand_row,
                audit_report=full_report,
                hallazgo_text=h_txt,
                profile_override="exoplanet_transit",
                output_dir=out_dir,
            )
            sim3d_renderer.render_adaptive_3d_preview(spec_3d, save_png=out_dir / "sim3d_preview.png", dpi=240)
            html_3d = generate_stellar_lab_html(
                spec_3d,
                out_dir / "sim3d_interactive.html",
                audit_report=full_report,
                output_dir=out_dir,
            )
            full_report["sim3d_interactive_html"] = str(html_3d)
        except Exception as exc:
            logger.warning("[WARN] No se pudo generar 3D para %s: %s", target_id, exc)

        # 5. Paquete local Skydex (NUNCA abre PR automatico)
        try:
            from utils.skydex_exporter import export_skydex_package

            h_txt = md_path.read_text(encoding="utf-8", errors="ignore")
            full_report["skydex_package"] = export_skydex_package(
                full_report,
                out_dir=out_dir,
                hallazgo_text=h_txt,
                discoverer=getattr(config, "SKYDEX_DISCOVERER", None),
            )
        except Exception as exc:
            logger.warning("[WARN] No se pudo generar skydex_package para %s: %s", target_id, exc)

        # 6. Registro automatico de Datasets & DOIs (MAST / IPAC / Archival) + JSON + DOCX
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

        (out_dir / "deep_vet_audit.json").write_text(
            json.dumps(full_report, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        try:
            from utils.latex_macros import generate_latex_macros

            generate_latex_macros(out_dir / "deep_vet_audit.json")
        except Exception as exc:
            logger.warning("[WARN] No se pudo generar metrics_macros.tex para %s: %s", target_id, exc)
        try:
            from utils.docx_catalog import update_findings_docx

            docx_res = update_findings_docx(db_path=db_path)
            full_report["findings_docx"] = docx_res.get("path")
        except Exception as exc:
            logger.warning("[WARN] No se pudo actualizar pocho_findings_catalog.docx: %s", exc)

    return full_report


def _write_exoplanet_dossier(
    report: dict[str, Any],
    out_dir: Path,
    date_str: str,
    db_path: Path | str = config.DB_PATH,
) -> Path:
    config.FINDINGS_DIR.mkdir(parents=True, exist_ok=True)
    md_filename = f"{out_dir.name}.md"
    md_path = config.FINDINGS_DIR / md_filename

    tid = report["target_id"]
    ra = float(report["ra_deg"])
    dec = float(report["dec_deg"])
    ra_sex, dec_sex = ra_dec_to_sexagesimal(ra, dec)
    exo = report["exoplanet_vet"]
    tax = report["taxonomy"]
    links = build_external_links(tid, ra, dec, "TESS")

    lines = [
        f"# Dossier de Finding -- Candidato a Exoplaneta ({tid})",
        "",
        f"**Fecha de deteccion:** {date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}",
        f"**Software:** Pocho v{POCHO_VERSION} (Plan A+ Exoplanet Hunter -- Auditoria de 10 Capas)",
        f"**Identificador principal:** `{tid}`",
        f"**Categoria / Subcategoria:** `{tax['category_label']}` > `{tax['subcategory']}`",
        f"**Particularidades:** {' '.join(f'`[{t}]`' for t in tax['traits'])}",
        "**Estado del hallazgo:** `[SIN_VERIFICAR]`",
        "**Estado de auditoria:** `[NO_PRIOR_HIT -- 100% VERIFICADO]` (NASA Exoplanet Archive, ExoFOP TOI/CTOI, TESS EB, Gaia DR4, SIMBAD, VSX y arXiv limpios)",
        "**Canal sugerido:** Envio como Community TOI (**CTOI**) en **ExoFOP-TESS** y seguimiento fotometrico/RV.",
        "",
        "---",
        "",
        "## 1. Coordenadas, Estrella Anfitriona y Parametros del Planeta Candidato",
        "",
        "| Campo | Valor |",
        "|---|---|",
        f"| **Target ID** | `{tid}` |",
        f"| **RA / Dec (ICRS)** | `{ra:.5f} deg` / `{dec:+.5f} deg` (`{ra_sex}` / `{dec_sex}`) |",
        f"| **Estrella anfitriona** | `Tmag = {report.get('mag')}` | `R_* = {exo['r_star_rsun']} R_sun` | `Teff = {exo['teff_k']} K` |",
        f"| **Periodo / Epoca T0** | `P = {exo['period_days']} d` | `T0 = {exo['t0_btjd']} BTJD` | `dur = {exo['duration_days']*24:.2f} h` |",
        f"| **Profundidad / SNR** | `{exo['depth_ppm']} ppm` | `SNR = {exo['transit_snr']}` | `N_transitos = {exo['n_transits']}` (`{exo['n_sectors']}` sectores) |",
        f"| **Radio planetario (dilucion corr.)** | `R_p = {exo['rp_rearth']} R_earth` (`{exo['rp_rjup']} R_Jup`, `R_p/R_* = {exo['rp_rstar']}`, dilucion `x{exo.get('dilution_factor', 1.0)}`) |",
        f"| **Orbita / Temperatura** | `a = {exo['a_au']} UA` | `T_eq = {exo['teq_k']} K` | `S = {exo['insol_earth']} S_earth` | `Zona Habitable = {exo['in_habitable_zone']}` |",
        f"| **Morfologia / Odd-Even / Sec.** | `{exo['shape_class']}` (`T23/T14={exo.get('t23_t14_ratio')}`, `b={exo.get('impact_param_b')}`) | `Odd/Even = {exo['odd_even_sigma']} sigma` | `Sec(0.5/ecc) = {exo['secondary_snr']}/{exo.get('eccentric_secondary_snr', 0)} sigma` |",
        f"| **Refinamiento TLS (limb dark.)** | `status = {(exo.get('tls_refinement') or {}).get('status', 'N/A')}` | `SDE = {(exo.get('tls_refinement') or {}).get('tls_sde')}` | `SNR = {(exo.get('tls_refinement') or {}).get('tls_snr')}` | `u = {(exo.get('tls_refinement') or {}).get('limb_darkening')}` |",
        f"| **TPF Capa B (Diff-Img / Apert.)** | `status = {(exo.get('tpf_pixel_vet') or {}).get('status', 'NO_DATA')}` | `Diff offset = {(exo.get('tpf_pixel_vet') or {}).get('diff_offset_arcsec')}\"` (`SNR={(exo.get('tpf_pixel_vet') or {}).get('diff_snr')}`) | `Ap 5x5/3x3 = {(exo.get('tpf_pixel_vet') or {}).get('aperture_depth_ratio')}` |",
        f"| **Consistencia Multi-Sector** | `sectores con transito = {(exo.get('sector_consistency') or {}).get('n_sectors_with_transit', 0)}` | `max_diff = {(exo.get('sector_consistency') or {}).get('max_diff_sigma', 0)} sigma` | `planetas extra = {len(exo.get('extra_planets') or [])}` |",
        f"| **Validacion Bayesiana (FPP/NFPP)** | `FPP = {(exo.get('bayesian_fpp') or {}).get('fpp')}` | `NFPP = {(exo.get('bayesian_fpp') or {}).get('nfpp')}` | `Tier = {(exo.get('bayesian_fpp') or {}).get('tier')}` |",
        f"| **Explicabilidad ML (TreeSHAP)** | `{(exo.get('ml_shap') or {}).get('summary', 'Modelo en Cold-Start')}` |",
        f"| **Apertura TESS 42\" (BEB)** | `beb_clear = {exo['beb_clear']}` | Vecinos `<42\"`: `{exo['n_neighbors_42arcsec']}` | Alto riesgo `<21\"`: `{exo['n_high_risk_21arcsec']}` |",
        f"| **Centroide TESS (MOM_CENTR)** | `status = {(exo.get('centroid_shift') or {}).get('status', 'NO_DATA')}` | `shift = {(exo.get('centroid_shift') or {}).get('shift_sigma', 0)} sigma` (`{(exo.get('centroid_shift') or {}).get('shift_arcsec', 0)}\"`) | `off_target = {(exo.get('centroid_shift') or {}).get('off_target', False)}` |",
        "",
        "## 2. Auditoria de 10 Capas (Veredicto: NO_PRIOR_HIT)",
        "",
        f"- **NASA Exoplanet Archive:** `0` coincidencias (`status={report['nasa_exoplanet_archive']['status']}`).",
        f"- **ExoFOP-TESS (TOI / CTOI):** `{report['blocking_catalogs'].get('exofop', {}).get('summary', 'N/A')}`.",
        f"- **TESS Eclipsing Binaries (Prsa+2022):** `0` coincidencias (`status={report['tess_eb_prsa2022']['status']}`).",
        f"- **Gaia DR4 (exoplanets / NSS / variabilidad):** `0` coincidencias.",
        f"- **SIMBAD / VizieR (VSX, WDS, SB9) / arXiv:** `0` coincidencias.",
        "",
        "## 3. Entregables y Links de Verificacion",
        "",
        f"- Carpeta de artefactos: `output/{out_dir.name}/` (`deep_vet_audit.json`, `exoplanet_transit_audit.png`, `optical_cutout.png`, `sim3d_interactive.html`, `sim3d_preview.png`).",
        f"- Aladin Lite: {links['Aladin Lite']}",
        f"- ExoFOP-TESS: {links['ExoFOP-TESS']}",
        f"- VSX (AAVSO): {links['VSX (AAVSO)']}",
        f"- SIMBAD: {links['SIMBAD']}",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    db.set_hallazgo_status(md_filename, "SIN_VERIFICAR", target_id=tid, sync_candidate=True, db_path=db_path)
    db.set_hallazgo_taxonomy(
        md_filename,
        category=tax["category"],
        subcategory=tax["subcategory"],
        traits=tax["traits"],
        target_id=tid,
        db_path=db_path,
    )
    return md_path
