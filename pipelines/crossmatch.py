"""Módulo de verificación oficial contra VSX (VizieR), NASA Exoplanet Archive y SIMBAD."""

from __future__ import annotations

import math
from typing import Any

from astropy import units as u
from astropy.coordinates import SkyCoord
from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive
from astroquery.simbad import Simbad
from astroquery.vizier import Vizier

from config import (
    API_DELAY_SEC,
    CROSSMATCH_RADIUS_ARCSEC,
    NETWORK_TIMEOUT_SEC,
    SIMBAD_EXCLUDED_OTYPES,
    SIMBAD_GENERIC_OTYPES,
    SIMBAD_SERVERS,
    VIZIER_SERVERS,
)
from utils.net import get_logger, rate_limit_pause, with_network_retry

logger = get_logger("pocho.crossmatch")

# Caché en memoria del mirror funcional durante la sesión para evitar 404 repetidos
_ACTIVE_VIZIER_SERVER: str | None = None
_ACTIVE_SIMBAD_SERVER: str | None = None


def _safe_str(val: Any) -> str:
    if val is None:
        return ""
    try:
        if hasattr(val, "mask") and bool(val.mask):
            return ""
    except Exception:
        pass
    text = str(val).strip()
    if text in ("--", "nan", "NaN", "None"):
        return ""
    return text


def _get_col_ci(row: Any, colnames: list[str], candidates: tuple[str, ...]) -> str:
    lower_map = {c.lower(): c for c in colnames}
    for cand in candidates:
        actual = lower_map.get(cand.lower())
        if actual is not None:
            return _safe_str(row[actual])
    return ""


def _ordered_servers(servers: tuple[str, ...], active: str | None) -> list[str]:
    if active and active in servers:
        return [active] + [s for s in servers if s != active]
    return list(servers)


@with_network_retry
def _query_vsx_server(coord: SkyCoord, radius_arcsec: float, server: str) -> list[dict[str, str]]:
    vizier = Vizier(columns=["Name", "Type", "Period"])
    vizier.VIZIER_SERVER = server
    vizier.TIMEOUT = NETWORK_TIMEOUT_SEC
    result = vizier.query_region(
        coord,
        radius=radius_arcsec * u.arcsec,
        catalog="B/vsx/vsx",
    )
    if not result or len(result) == 0:
        return []

    table = result[0]
    colnames = list(table.colnames)
    matches: list[dict[str, str]] = []
    for row in table:
        matches.append(
            {
                "name": _get_col_ci(row, colnames, ("Name",)),
                "type": _get_col_ci(row, colnames, ("Type",)),
                "period": _get_col_ci(row, colnames, ("Period",)),
            }
        )
    return matches


def _query_vsx(coord: SkyCoord, radius_arcsec: float) -> list[dict[str, str]]:
    global _ACTIVE_VIZIER_SERVER
    last_exc: Exception | None = None
    for server in _ordered_servers(VIZIER_SERVERS, _ACTIVE_VIZIER_SERVER):
        try:
            matches = _query_vsx_server(coord, radius_arcsec, server)
            _ACTIVE_VIZIER_SERVER = server
            return matches
        except Exception as exc:
            last_exc = exc
            logger.warning("Mirror VizieR %s falló (%s); probando siguiente mirror.", server, exc)
    assert last_exc is not None
    raise last_exc


@with_network_retry
def _query_nasa_pscomppars(coord: SkyCoord, radius_arcsec: float) -> list[dict[str, str]]:
    NasaExoplanetArchive.TIMEOUT = NETWORK_TIMEOUT_SEC
    table = NasaExoplanetArchive.query_region(
        coordinates=coord,
        radius=radius_arcsec * u.arcsec,
        table="pscomppars",
    )
    if table is None or len(table) == 0:
        return []

    colnames = list(table.colnames)
    matches: list[dict[str, str]] = []
    for row in table:
        matches.append(
            {
                "table": "pscomppars",
                "name": _get_col_ci(row, colnames, ("pl_name", "hostname")),
                "hostname": _get_col_ci(row, colnames, ("hostname",)),
                "period": _get_col_ci(row, colnames, ("pl_orbper",)),
            }
        )
    return matches


@with_network_retry
def _query_nasa_toi(coord: SkyCoord, radius_arcsec: float) -> list[dict[str, str]]:
    """
    La tabla `toi` de NASA Archive no tiene columna espacial HTM20 para query_region;
    se consulta por caja en RA/Dec (ajustada por cos(dec)) y se filtra por separación angular exacta.
    """
    NasaExoplanetArchive.TIMEOUT = NETWORK_TIMEOUT_SEC
    radius_deg = radius_arcsec / 3600.0
    ra0 = float(coord.ra.deg)
    dec0 = float(coord.dec.deg)

    dec_min = max(-90.0, dec0 - radius_deg)
    dec_max = min(90.0, dec0 + radius_deg)
    cos_dec = max(math.cos(math.radians(dec0)), 0.05)
    delta_ra = min(180.0, radius_deg / cos_dec)

    ra_min = ra0 - delta_ra
    ra_max = ra0 + delta_ra
    if ra_min < 0.0:
        ra_clause = f"(ra >= {ra_min + 360.0:.6f} OR ra <= {ra_max:.6f})"
    elif ra_max > 360.0:
        ra_clause = f"(ra >= {ra_min:.6f} OR ra <= {ra_max - 360.0:.6f})"
    else:
        ra_clause = f"(ra BETWEEN {ra_min:.6f} AND {ra_max:.6f})"

    where = f"{ra_clause} AND dec BETWEEN {dec_min:.6f} AND {dec_max:.6f}"
    table = NasaExoplanetArchive.query_criteria(
        table="toi",
        select="toi,tid,tfopwg_disp,pl_orbper,ra,dec",
        where=where,
    )
    if table is None or len(table) == 0:
        return []

    colnames = list(table.colnames)
    matches: list[dict[str, str]] = []
    for row in table:
        try:
            row_ra = float(row["ra"])
            row_dec = float(row["dec"])
            sep = coord.separation(SkyCoord(ra=row_ra * u.deg, dec=row_dec * u.deg)).arcsec
            if sep > radius_arcsec:
                continue
        except Exception:
            pass
        matches.append(
            {
                "table": "toi",
                "name": _get_col_ci(row, colnames, ("toi", "tid")),
                "tid": _get_col_ci(row, colnames, ("tid",)),
                "disposition": _get_col_ci(row, colnames, ("tfopwg_disp",)),
                "period": _get_col_ci(row, colnames, ("pl_orbper",)),
            }
        )
    return matches


@with_network_retry
def _query_simbad_server(coord: SkyCoord, radius_arcsec: float, server: str) -> list[dict[str, str]]:
    from astroquery.simbad import conf as simbad_conf

    simbad_conf.server = server
    simbad = Simbad()
    simbad.TIMEOUT = NETWORK_TIMEOUT_SEC
    simbad.add_votable_fields("otype")
    table = simbad.query_region(coord, radius=radius_arcsec * u.arcsec)
    if table is None or len(table) == 0:
        return []

    colnames = list(table.colnames)
    matches: list[dict[str, str]] = []
    for row in table:
        matches.append(
            {
                "main_id": _get_col_ci(row, colnames, ("MAIN_ID", "main_id")),
                "otype": _get_col_ci(row, colnames, ("OTYPE", "otype")),
            }
        )
    return matches


def _query_simbad(coord: SkyCoord, radius_arcsec: float) -> list[dict[str, str]]:
    global _ACTIVE_SIMBAD_SERVER
    last_exc: Exception | None = None
    for server in _ordered_servers(SIMBAD_SERVERS, _ACTIVE_SIMBAD_SERVER):
        try:
            matches = _query_simbad_server(coord, radius_arcsec, server)
            _ACTIVE_SIMBAD_SERVER = server
            return matches
        except Exception as exc:
            last_exc = exc
            logger.warning("Mirror SIMBAD %s falló (%s); probando siguiente mirror.", server, exc)
    assert last_exc is not None
    raise last_exc


def check_official_catalogs(
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = CROSSMATCH_RADIUS_ARCSEC,
    delay_sec: float = API_DELAY_SEC,
) -> dict[str, Any]:
    """
    Verifica si las coordenadas ya corresponden a un objeto catalogado como interesante
    en VSX (AAVSO), NASA Exoplanet Archive (pscomppars / toi) o SIMBAD.

    Retorna un diccionario con `is_known_object` (bool) y el detalle por catálogo.
    """
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    reasons: list[str] = []

    result: dict[str, Any] = {
        "radius_arcsec": radius_arcsec,
        "is_known_object": False,
        "reasons": reasons,
        "vsx": {"matched": False, "matches": [], "error": None},
        "nasa_archive": {
            "matched": False,
            "pscomppars": [],
            "toi": [],
            "error": None,
        },
        "simbad": {
            "matched": False,
            "is_excluded_type": False,
            "matches": [],
            "error": None,
        },
    }

    # 1. VSX (AAVSO)
    try:
        vsx_matches = _query_vsx(coord, radius_arcsec)
        result["vsx"]["matches"] = vsx_matches
        if vsx_matches:
            result["vsx"]["matched"] = True
            names = ", ".join(m["name"] for m in vsx_matches[:3] if m.get("name"))
            reasons.append(f"VSX: {names or 'match encontrado'}")
    except Exception as exc:
        logger.warning("Error consultando VSX en (%.5f, %.5f): %s", ra_deg, dec_deg, exc)
        result["vsx"]["error"] = str(exc)

    rate_limit_pause(delay_sec)

    # 2. NASA Exoplanet Archive (pscomppars y toi)
    nasa_errors: list[str] = []
    for table_name, query_fn in (
        ("pscomppars", _query_nasa_pscomppars),
        ("toi", _query_nasa_toi),
    ):
        try:
            nasa_matches = query_fn(coord, radius_arcsec)
            result["nasa_archive"][table_name] = nasa_matches
            if nasa_matches:
                result["nasa_archive"]["matched"] = True
                names = ", ".join(m["name"] for m in nasa_matches[:3] if m.get("name"))
                reasons.append(f"NASA Archive ({table_name}): {names or 'match'}")
        except Exception as exc:
            logger.warning(
                "Error consultando NASA Archive (%s) en (%.5f, %.5f): %s",
                table_name,
                ra_deg,
                dec_deg,
                exc,
            )
            nasa_errors.append(f"{table_name}: {exc}")
        rate_limit_pause(delay_sec)

    if nasa_errors:
        result["nasa_archive"]["error"] = "; ".join(nasa_errors)

    # 3. SIMBAD
    try:
        simbad_matches = _query_simbad(coord, radius_arcsec)
        result["simbad"]["matches"] = simbad_matches
        if simbad_matches:
            result["simbad"]["matched"] = True
            excluded_hits: list[str] = []
            for m in simbad_matches:
                otype = m.get("otype", "")
                if otype in SIMBAD_EXCLUDED_OTYPES:
                    excluded_hits.append(f"{m.get('main_id', '?')} ({otype})")
                elif otype and otype not in SIMBAD_GENERIC_OTYPES:
                    logger.info(
                        "SIMBAD otype no listado '%s' para %s; pasa filtro por defecto.",
                        otype,
                        m.get("main_id", "?"),
                    )
            if excluded_hits:
                result["simbad"]["is_excluded_type"] = True
                reasons.append(f"SIMBAD: {', '.join(excluded_hits[:3])}")
    except Exception as exc:
        logger.warning("Error consultando SIMBAD en (%.5f, %.5f): %s", ra_deg, dec_deg, exc)
        result["simbad"]["error"] = str(exc)

    result["is_known_object"] = bool(
        result["vsx"]["matched"]
        or result["nasa_archive"]["matched"]
        or result["simbad"]["is_excluded_type"]
    )
    return result
