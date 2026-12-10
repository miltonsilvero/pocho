"""
Taxonomia unificada de cuerpos celestes para Pocho v2.5.

Clasifica automaticamente cualquier candidato o finding (Plan A+, Plan B+, Plan C,
Plan A o Plan B) en 3 niveles basados en evidencia fisica real:
  1. category      : EXOPLANETA_CANDIDATO | ESTRELLA_VARIABLE | SISTEMA_ESTELAR |
                     OBJETO_COMPACTO_CANDIDATO | OTRO
  2. subcategory   : subtipo fisico preciso (ej. Jupiter Caliente, Sub-Neptuno,
                     Super-Tierra, Pulsadora Hibrida DSCT+GDOR, Binaria Astrometrica-RV,
                     Triple Jerarquico Hipotetico, Par Visual Co-Movil)
  3. traits        : particularidades destacadas (tags cortos derivados de mediciones)

Cero emojis en todas las salidas.
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional

CATEGORY_LABELS: dict[str, str] = {
    "EXOPLANETA_CANDIDATO": "Exoplaneta Candidato",
    "ESTRELLA_VARIABLE": "Estrella Variable",
    "SISTEMA_ESTELAR": "Sistema Estelar Multiple",
    "OBJETO_COMPACTO_CANDIDATO": "Objeto Compacto Candidato",
    "OTRO": "Objeto Astronomico",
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


def _spectral_trait(teff_k: Optional[float], r_rsun: Optional[float]) -> Optional[str]:
    if teff_k is None:
        return None
    if teff_k >= 7200:
        sp = "A/F"
    elif teff_k >= 6000:
        sp = "F"
    elif teff_k >= 5200:
        sp = "G"
    elif teff_k >= 3900:
        sp = "K"
    else:
        sp = "M"
    if r_rsun is not None:
        if r_rsun >= 5.0:
            return f"Gigante_{sp}"
        if r_rsun >= 2.2:
            return f"Subgigante_{sp}"
        return f"Enana_{sp}"
    return f"Tipo_{sp}"


def classify_exoplanet_subtype(
    rp_rearth: Optional[float],
    period_days: Optional[float],
    teq_k: Optional[float] = None,
    n_transits: Optional[int] = None,
    in_hz: bool = False,
) -> tuple[str, list[str]]:
    """Clasifica un candidato a exoplaneta por radio, periodo y zona habitable."""
    traits: list[str] = []
    if n_transits is not None and n_transits <= 1:
        sub = "Monotransito (Periodo Largo)"
        traits.append("Transito_Unico")
    elif rp_rearth is None:
        sub = "Exoplaneta en Transito (Radio sin restringir)"
    elif rp_rearth >= 8.0:
        if period_days is not None and period_days < 10.0:
            sub = "Jupiter Caliente"
        elif period_days is not None and period_days < 100.0:
            sub = "Jupiter Tibio"
        else:
            sub = "Gigante Gaseoso Frio"
    elif rp_rearth >= 4.0:
        sub = "Saturno / Neptuno Caliente" if (period_days is not None and period_days < 15.0) else "Gigante Helado / Neptuniano"
    elif rp_rearth >= 1.75:
        sub = "Sub-Neptuno"
    elif rp_rearth >= 1.25:
        sub = "Super-Tierra"
    else:
        sub = "Planeta Rocoso Terrestre"

    if rp_rearth is not None:
        if rp_rearth >= 8.0:
            traits.append(f"Rp={rp_rearth / 11.209:.2f}Rj")
        else:
            traits.append(f"Rp={rp_rearth:.1f}Re")
    if period_days is not None and period_days > 0:
        traits.append(f"P={period_days:.2f}d")
    if teq_k is not None:
        traits.append(f"Teq={int(round(teq_k))}K")
    if in_hz:
        traits.append("Zona_Habitable")
    return sub, traits


def classify_celestial_taxonomy(
    *,
    candidate: Optional[dict[str, Any]] = None,
    audit_report: Optional[dict[str, Any]] = None,
    hallazgo_text: str = "",
    spec_3d: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Infiere (category, category_label, subcategory, traits, summary_line) desde
    los metadatos reales del candidato, deep_vet_audit.json, dossier MD y spec 3D.
    """
    cand = candidate or {}
    audit = audit_report or {}
    spec = spec_3d or {}
    ht_low = (hallazgo_text or "").lower()

    source = str(audit.get("source") or cand.get("source") or "").upper()
    signal_type = str(audit.get("signal_type") or cand.get("signal_type") or "").lower()
    profile = str(spec.get("profile") or "")

    exo = audit.get("exoplanet_vet", {}) or {}
    g_deep = audit.get("gaia_deep", {}) or {}
    dr4 = g_deep.get("dr4_summary", {}) or {}
    dr4_rvs = g_deep.get("dr4_all_source_rvs", {}) or {}
    tess_p = audit.get("tess_photometry", {}) or {}
    feats = cand.get("features", {}) if isinstance(cand.get("features"), dict) else {}

    ruwe = _sf(spec.get("ruwe")) or _sf(dr4.get("ruwe")) or _sf(feats.get("ruwe"))
    rv_amp = _sf(spec.get("rv_amp")) or _sf(dr4_rvs.get("rv_amplitude_robust"))
    rv_gof = _sf(spec.get("rv_gof")) or _sf(dr4.get("rv_renormalised_gof"))
    frac_sb2 = _sf(dr4_rvs.get("fraction_double_lined"))
    ipd_hi = _sf(g_deep.get("ipd_hi"))
    teff = _sf(spec.get("teff_k"))
    r_star = _sf(spec.get("r_primary_rsun"))
    comov_sep = _sf(spec.get("comov_sep_arcsec"))
    n_neigh = g_deep.get("n_neighbors_10arcsec")

    traits: list[str] = []
    sp_tag = _spectral_trait(teff, r_star)

    # 0. BINARIA ECLIPSANTE (incluye candidatos de Plan A+ reclasificados como EA excentrica)
    reclass_cat = str(audit.get("reclassified_category") or "").upper()
    ecc_snr = _sf(exo.get("eccentric_secondary_snr")) or 0.0
    ecc_phase = _sf(exo.get("eccentric_secondary_phase"))
    is_reclass_eb = (
        reclass_cat == "ESTRELLA_VARIABLE"
        or signal_type == "eclipsing_binary"
        or "binaria eclipsante" in ht_low
        or (
            bool(exo)
            and ecc_snr >= 4.0
            and str(audit.get("verdict") or "").upper()
            in ("STELLAR_BINARY", "FALSE_POSITIVE_BINARY", "FALSE_POSITIVE_SYSTEMATIC", "NO_PRIOR_HIT_EB")
        )
    )

    # 1. EXOPLANETA CANDIDATO (Plan A+ o deteccion de transito planetario)
    is_exo = (
        not is_reclass_eb
        and (
            source == "EXOPLANET"
            or bool(exo)
            or profile == "exoplanet_transit"
            or "exoplanet" in signal_type
            or "transito planetario" in ht_low
            or "exoplaneta candidato" in ht_low
        )
    )
    if is_reclass_eb:
        cat = "ESTRELLA_VARIABLE"
        per_d = _sf(exo.get("period_days")) or _sf(cand.get("period_days")) or _sf(feats.get("period_days"))
        is_ecc = (ecc_snr >= 4.0) or ("excentric" in ht_low)
        sub = "Binaria Eclipsante Excentrica (EA)" if is_ecc else "Binaria Eclipsante (EA)"
        traits.append("EA_Excentrica" if is_ecc else "Eclipsante_EA")
        if per_d is not None and per_d > 0:
            traits.append(f"P={per_d:.3f}d")
        if is_ecc and ecc_phase is not None and abs(ecc_phase - 0.5) > 0.02:
            e_min = abs(ecc_phase - 0.5) * math.pi / 2.0
            traits.append(f"e>={e_min:.2f}")
        tpf_v = exo.get("tpf_pixel_vet") or {}
        if tpf_v.get("status") == "OK" and not tpf_v.get("diff_off_target") and not tpf_v.get("aperture_neb_flag"):
            traits.append("On-Target_TPF")
        if (exo.get("n_sectors") or 0) >= 2:
            traits.append(f"Multi-Sector({exo['n_sectors']})")
        if sp_tag:
            traits.append(sp_tag)
    elif is_exo:
        rp_re = _sf(exo.get("rp_rearth")) or _sf(feats.get("rp_rearth"))
        per_d = _sf(exo.get("period_days")) or _sf(cand.get("period_days")) or _sf(feats.get("period_days"))
        teq_k = _sf(exo.get("teq_k")) or _sf(feats.get("teq_k"))
        n_tr = exo.get("n_transits") or feats.get("n_transits")
        in_hz = bool(exo.get("in_habitable_zone"))
        sub, exo_traits = classify_exoplanet_subtype(
            rp_re, per_d, teq_k=teq_k, n_transits=int(n_tr) if n_tr is not None else None, in_hz=in_hz
        )
        traits.extend(exo_traits)
        if exo.get("shape_class") == "U_SHAPE":
            traits.append("Forma_U")
        if (exo.get("n_sectors") or 0) >= 2:
            traits.append(f"Multi-Sector({exo['n_sectors']})")
        if sp_tag:
            traits.append(sp_tag)
        if exo.get("beb_clear"):
            traits.append("Apertura_42\"_Limpia")
        cat = "EXOPLANETA_CANDIDATO"

    # 2. PAR CO-MOVIL + PULSADORA / ESTRELLA VARIABLE
    elif profile == "wide_comoving_pair" or comov_sep is not None or "dsct+gdor" in ht_low or "pulsadora hibrida" in ht_low:
        is_hybrid = "dsct+gdor" in ht_low or "dsct" in str(tess_p.get("classification", "")).lower() or "gdor" in str(tess_p.get("classification", "")).lower()
        if is_hybrid and (comov_sep is not None or "co-movil" in ht_low):
            cat = "ESTRELLA_VARIABLE"
            sub = "Pulsadora Hibrida DSCT+GDOR + Par Visual Co-Movil"
            traits.append("DSCT+GDOR")
            if comov_sep is not None:
                traits.append(f"Par_DR4_{comov_sep:.2f}\"")
            traits.append("Multi-Sector_TESS")
        elif is_hybrid or profile == "single_pulsator":
            cat = "ESTRELLA_VARIABLE"
            sub = "Pulsadora Hibrida DSCT+GDOR" if is_hybrid else "Estrella Variable / Pulsante"
            traits.append("Variable_TESS")
        else:
            cat = "SISTEMA_ESTELAR"
            sub = "Par Visual Co-Movil Gaia DR4"
            if comov_sep is not None:
                traits.append(f"Par_DR4_{comov_sep:.2f}\"")
        if sp_tag:
            traits.append(sp_tag)

    # 3. OBJETO COMPACTO CANDIDATO (RV extremo sin doble linea sobre PSF limpia)
    elif (rv_amp is not None and rv_amp >= 65.0) and (frac_sb2 is None or frac_sb2 == 0.0):
        cat = "OBJETO_COMPACTO_CANDIDATO"
        sub = "Binaria con Companera Oscura Masiva (WD/NS/BH)"
        traits.append(f"RV_{int(round(rv_amp))}km/s")
        if ruwe is not None:
            traits.append(f"RUWE={ruwe:.2f}")
        if sp_tag:
            traits.append(sp_tag)

    # 4. SISTEMA ESTELAR MULTIPLE (Triple jerarquico o Binaria astrometrica-RV)
    elif profile in ("hierarchical_triple", "unresolved_binary") or (ruwe is not None and ruwe >= 1.4) or (rv_gof is not None and rv_gof >= 5.0):
        cat = "SISTEMA_ESTELAR"
        if profile == "hierarchical_triple" or "sistema triple" in ht_low or "triple jerarquico" in ht_low:
            sub = "Triple Jerarquico Hipotetico / Binaria Excentrica"
        elif rv_amp is not None and rv_amp >= 8.0 and (frac_sb2 is None or frac_sb2 == 0.0):
            sub = "Binaria Astrometrica-RV (SB1)"
        elif rv_gof is not None and rv_gof >= 8.0:
            sub = "Binaria Astrometrica + Dispersion RVS"
        else:
            sub = "Binaria Astrometrica (Gaia DR4)"

        if ruwe is not None:
            traits.append(f"RUWE={ruwe:.2f}")
        if rv_amp is not None:
            traits.append(f"RV_{int(round(rv_amp))}km/s")
        elif rv_gof is not None:
            traits.append(f"RV_GOF={int(round(rv_gof))}s")
        if ipd_hi is not None and ipd_hi <= 2:
            traits.append("PSF_Limpia")
        if n_neigh == 0:
            traits.append('0_Vecinas_<10"')
        tess_cls = str(tess_p.get("classification") or "")
        if "PULSATING" in tess_cls or "PERIODIC" in tess_cls:
            traits.append("Modulacion_TESS")
        elif "ECLIPSING" in tess_cls:
            traits.append("Eclipsante_TESS")
        if sp_tag:
            traits.append(sp_tag)
    else:
        cat = "OTRO"
        sub = "Candidato Astronomico"
        if sp_tag:
            traits.append(sp_tag)

    # Deduplicar y acotar a 5 particularidades mas informativas
    dedup_traits: list[str] = []
    for t in traits:
        if t and t not in dedup_traits:
            dedup_traits.append(t)
    dedup_traits = dedup_traits[:5]

    cat_label = CATEGORY_LABELS.get(cat, cat)
    tags_str = " ".join(f"[{t}]" for t in dedup_traits)
    summary_line = f"{cat_label} > {sub}" + (f" | {tags_str}" if tags_str else "")

    return {
        "category": cat,
        "category_label": cat_label,
        "subcategory": sub,
        "traits": dedup_traits,
        "summary_line": summary_line,
    }
