r"""Generador automatico de macros LaTeX (\newcommand) desde deep_vet_audit.json."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional


def _fmt_num(val: Any, decimals: int = 2, default: str = "--") -> str:
    try:
        s = str(val).strip()
        if not s or s in ("None", "nan", "NaN", "--", "N/A"):
            return default
        f = float(s)
        if not math.isfinite(f):
            return default
        return f"{f:.{decimals}f}"
    except Exception:
        return default


def _fmt_int(val: Any, default: str = "--") -> str:
    try:
        s = str(val).strip()
        if not s or s in ("None", "nan", "NaN", "--", "N/A"):
            return default
        return str(int(round(float(s))))
    except Exception:
        return default


def _escape_tex(val: Any, default: str = "--") -> str:
    if val is None:
        return default
    s = str(val).strip()
    if not s or s in ("None", "nan", "NaN"):
        return default
    for ch, rep in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
        s = s.replace(ch, rep)
    return s


def build_latex_macros_dict(report: dict[str, Any]) -> dict[str, str]:
    """Extrae todos los valores numericos y metadatos clave del reporte de auditoria para LaTeX."""
    g_deep = report.get("gaia_deep", {}) or {}
    dr4 = g_deep.get("dr4_summary", {}) or {}
    dr4_rvs = g_deep.get("dr4_all_source_rvs", {}) or {}
    dr4_ap = g_deep.get("dr4_ap_rvs", {}) or {}
    dr3 = g_deep.get("dr3_summary", {}) or {}
    astrom = g_deep.get("astrometric_comparison", {}) or {}
    dr3_dr4 = astrom.get("dr3_to_dr4", {}) or {}
    tyc_dr4 = astrom.get("tycho2_to_dr4", {}) or {}
    fcp = report.get("field_control_percentiles", g_deep.get("field_control_percentiles", {})) or {}
    pcts = fcp.get("percentiles", {}) or {}
    lam = report.get("lamost_and_tycho", {}) or {}
    rv_ana = lam.get("rv_variability_analysis", {}) or {}
    tess_p = report.get("tess_photometry", {}) or {}
    prov = report.get("provenance", {}) or {}

    plx = None
    try:
        plx = float(dr4.get("parallax"))
    except Exception:
        pass
    dist_pc = (1000.0 / plx) if (plx and plx > 0) else None

    macros: dict[str, str] = {
        "PochoTargetID": _escape_tex(report.get("target_id")),
        "PochoAlias": _escape_tex(report.get("alias") or report.get("target_id")),
        "PochoTIC": _escape_tex(report.get("tic_id")),
        "PochoVerdict": _escape_tex(report.get("verdict")),
        "PochoRADeg": _fmt_num(report.get("ra_deg"), 5),
        "PochoDecDeg": _fmt_num(report.get("dec_deg"), 5),
        "PochoGmag": _fmt_num(dr4.get("gmag") if dr4.get("gmag") is not None else report.get("mag"), 3),
        "PochoBPRP": _fmt_num(dr4.get("bp_rp"), 4),
        "PochoParallaxMas": _fmt_num(dr4.get("parallax"), 4),
        "PochoDistancePc": _fmt_num(dist_pc, 1),
        # Astrometria interna Gaia DR4 (primaria)
        "PochoDRFourRUWE": _fmt_num(dr4.get("ruwe"), 3),
        "PochoDRFourExcessNoiseMas": _fmt_num(dr4.get("astrometric_excess_noise"), 3),
        "PochoDRFourGofAL": _fmt_num(dr4.get("astrometric_gof_al"), 2),
        "PochoDRFourNGoodObsAL": _fmt_int(dr4.get("astrometric_n_good_obs_al")),
        "PochoDRFourMatchedTransits": _fmt_int(dr4.get("astrometric_matched_transits")),
        "PochoDRFourIPDAmp": _fmt_num(g_deep.get("ipd_amp"), 3),
        "PochoDRFourIPDHighGofPct": _fmt_int(g_deep.get("ipd_hi")),
        # Gaia DR4 RVS (all_source_rvs + ap_rvs)
        "PochoDRFourRV": _fmt_num(dr4.get("radial_velocity"), 2),
        "PochoDRFourRVErr": _fmt_num(dr4.get("radial_velocity_error"), 2),
        "PochoDRFourRVNTransits": _fmt_int(dr4.get("rv_nb_transits")),
        "PochoDRFourRVDurationDays": _fmt_num(dr4_rvs.get("rv_time_duration"), 1),
        "PochoDRFourRVMin": _fmt_num(dr4_rvs.get("rv_min_robust"), 2),
        "PochoDRFourRVMax": _fmt_num(dr4_rvs.get("rv_max_robust"), 2),
        "PochoDRFourRVAmpRobust": _fmt_num(dr4_rvs.get("rv_amplitude_robust"), 2),
        "PochoDRFourRVStdRobust": _fmt_num(dr4_rvs.get("rv_std_dev_robust"), 2),
        "PochoDRFourRVMeanErr": _fmt_num(dr4_rvs.get("rv_mean_of_errors_robust"), 2),
        "PochoDRFourRVUWE": _fmt_num(dr4_rvs.get("rv_uwe_robust"), 2),
        "PochoDRFourRVGof": _fmt_num(dr4.get("rv_renormalised_gof"), 2),
        "PochoDRFourRVSkewness": _fmt_num(dr4_rvs.get("rv_skewness"), 2),
        "PochoDRFourRVAbbe": _fmt_num(dr4_rvs.get("rv_abbe_value"), 2),
        "PochoDRFourVbroad": _fmt_num(dr4_rvs.get("vbroad"), 2),
        "PochoDRFourVbroadErr": _fmt_num(dr4_rvs.get("vbroad_error"), 2),
        "PochoDRFourFracDoubleLined": _fmt_num(dr4_rvs.get("fraction_double_lined"), 3),
        "PochoDRFourTeffGSPSpec": _fmt_num(dr4_ap.get("teff_gspspec_calib"), 0),
        "PochoDRFourLoggGSPSpec": _fmt_num(dr4_ap.get("logg_gspspec_calib"), 2),
        "PochoDRFourMHGSPSpec": _fmt_num(dr4_ap.get("mh_gspspec_calib"), 2),
        # Comparacion astrometrica secundaria DR3->DR4 y Tycho-2->DR4
        "PochoDRThreeRUWE": _fmt_num(dr3.get("ruwe"), 3),
        "PochoDRThreeRVAmpRobust": _fmt_num(dr3.get("rv_amp_robust"), 2),
        "PochoDPMDRThreeDRFourMasYr": _fmt_num(dr3_dr4.get("dpm_mas_yr", g_deep.get("dr3_to_dr4_dpm_mas_yr")), 3),
        "PochoDPMDRThreeDRFourNomRatio": _fmt_num(dr3_dr4.get("nominal_ratio", g_deep.get("dr3_to_dr4_dpm_nominal_ratio")), 2),
        "PochoDPMDRThreeDRFourConsSigma": _fmt_num(dr3_dr4.get("conservative_sigma", g_deep.get("dr3_to_dr4_dpm_sigma_conservative")), 2),
        "PochoDPMDRThreeDRFourSysFloor": _fmt_num(dr3_dr4.get("systematic_floor_mas_yr", 0.05), 2),
        "PochoDPMTychoDRFourMasYr": _fmt_num(tyc_dr4.get("dpm_mas_yr"), 2),
        "PochoDPMTychoDRFourSigma": _fmt_num(tyc_dr4.get("dpm_sigma"), 2),
        # Percentiles respecto a muestra de control del mismo campo
        "PochoFieldControlN": _fmt_int(fcp.get("n_control")),
        "PochoPctRUWE": _fmt_num(pcts.get("ruwe", {}).get("percentile"), 2),
        "PochoPctRVGof": _fmt_num(pcts.get("rv_renormalised_gof", {}).get("percentile"), 2),
        "PochoPctRVUWE": _fmt_num(pcts.get("rv_uwe", {}).get("percentile"), 2),
        # Cosecha RV multi-survey
        "PochoArchivalRVNValid": _fmt_int(rv_ana.get("n_valid_epochs")),
        "PochoArchivalRVNRejected": _fmt_int(rv_ana.get("n_rejected_low_snr")),
        "PochoArchivalRVDeltaMax": _fmt_num(rv_ana.get("delta_rv_max_km_s"), 2),
        "PochoArchivalRVDeltaSigma": _fmt_num(rv_ana.get("delta_rv_sigma"), 2),
        "PochoArchivalRVBaselineDays": _fmt_num(rv_ana.get("baseline_days"), 1),
        "PochoArchivalRVChiTwoRed": _fmt_num(rv_ana.get("reduced_chi2"), 2),
        # Fotometria TESS y provenance
        "PochoTESSClass": _escape_tex(tess_p.get("classification")),
        "PochoVersion": _escape_tex(prov.get("pocho_version", "2.4.0")),
        "PochoRunTimestampUTC": _escape_tex(prov.get("timestamp_utc")),
    }
    return macros


def generate_latex_macros(
    audit_source: Path | str | dict[str, Any],
    out_tex_path: Optional[Path | str] = None,
) -> Path:
    r"""
    Lee `deep_vet_audit.json` (o un dict de reporte) y escribe un archivo LaTeX
    con macros `\newcommand{\Pocho...}{...}` listo para `\input{metrics_macros.tex}`.
    """
    if isinstance(audit_source, dict):
        report = audit_source
        default_out = Path(report.get("output_dir") or ".") / "metrics_macros.tex"
    else:
        src_path = Path(audit_source)
        report = json.loads(src_path.read_text(encoding="utf-8"))
        default_out = src_path.parent / "metrics_macros.tex"

    dest = Path(out_tex_path) if out_tex_path is not None else default_out
    dest.parent.mkdir(parents=True, exist_ok=True)

    macros = build_latex_macros_dict(report)
    lines = [
        "% Auto-generated by Pocho (utils/latex_macros.py) from deep_vet_audit.json",
        "% Include in your LaTeX manuscript via: \\input{metrics_macros.tex}",
        f"% Target: {report.get('alias') or report.get('target_id')} | Verdict: {report.get('verdict')}",
        "",
    ]
    for name, val in macros.items():
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    lines.append("")

    # Incluir bloque AAS \dataset[DOI]{https://doi.org/DOI} separado por MAST / IPAC / Archival
    try:
        from utils.dataset_provenance import build_dataset_provenance, format_provenance_latex_block

        prov_json = dest.parent / "dataset_provenance.json"
        if prov_json.exists():
            ds_prov = json.loads(prov_json.read_text(encoding="utf-8", errors="ignore"))
        else:
            ds_prov = build_dataset_provenance(report, out_dir=dest.parent)
        mast_cmd = ", ".join(ds_prov.get("aas_latex", {}).get("MAST", []))
        ipac_cmd = ", ".join(ds_prov.get("aas_latex", {}).get("IPAC", []))
        lines.append(f"\\newcommand{{\\PochoDatasetsMAST}}{{{mast_cmd}}}")
        lines.append(f"\\newcommand{{\\PochoDatasetsIPAC}}{{{ipac_cmd}}}")
        lines.append("")
        lines.append(format_provenance_latex_block(ds_prov).rstrip())
        lines.append("")
    except Exception:
        pass

    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest
