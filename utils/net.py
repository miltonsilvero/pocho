"""Utilidades de red (retry con backoff exponencial), logging y coordenadas para Pocho."""

from __future__ import annotations

import logging
import re
import socket
import time
from functools import wraps
from typing import Any, Callable, TypeVar

import requests
from astropy import units as u
from astropy.coordinates import SkyCoord
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from config import (
    API_DELAY_SEC,
    LOGS_DIR,
    NETWORK_MAX_RETRIES,
    NETWORK_TIMEOUT_SEC,
    SCAN_LOG_PATH,
)

T = TypeVar("T")

RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}


def get_logger(name: str = "pocho") -> logging.Logger:
    """Devuelve un logger configurado que escribe en logs/scan.log y consola."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(SCAN_LOG_PATH, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    logger.propagate = False
    return logger


logger = get_logger("pocho.net")


def _is_retryable_exception(exc: BaseException) -> bool:
    """Determina si una excepción corresponde a error de red o HTTP transitorio."""
    if isinstance(
        exc,
        (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
            TimeoutError,
            ConnectionError,
            socket.timeout,
        ),
    ):
        return True

    if isinstance(exc, requests.exceptions.HTTPError):
        resp = getattr(exc, "response", None)
        if resp is not None and resp.status_code in RETRYABLE_HTTP_CODES:
            return True

    # Errores de astroquery / pyvo / urllib que envuelven HTTP 429/500/503 o timeouts
    msg = str(exc).lower()
    if "404 not found" in msg or "404 client error" in msg:
        return False
    transient_markers = (
        "429",
        "too many requests",
        "http 500",
        "500 server error",
        "502 bad gateway",
        "503 service unavailable",
        "504 gateway",
        "timed out",
        "timeout",
        "temporarily unavailable",
        "connection reset",
        "connection aborted",
        "remote end closed",
        "service unavailable",
    )
    if any(marker in msg for marker in transient_markers):
        return True

    return False


def with_network_retry(func: Callable[..., T]) -> Callable[..., T]:
    """Decorador con timeout 30s y 3 reintentos con backoff exponencial (2s, 4s, 8s)."""

    @retry(
        reraise=True,
        stop=stop_after_attempt(NETWORK_MAX_RETRIES),
        wait=wait_exponential(multiplier=2, min=2, max=8),
        retry=retry_if_exception(_is_retryable_exception),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> T:
        prev_timeout = socket.getdefaulttimeout()
        socket.setdefaulttimeout(NETWORK_TIMEOUT_SEC)
        try:
            return func(*args, **kwargs)
        finally:
            socket.setdefaulttimeout(prev_timeout)

    return wrapper


def retry_network_call(func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Ejecuta una llamada externa puntual envuelta en la política de retry/timeout."""
    wrapped = with_network_retry(func)
    return wrapped(*args, **kwargs)


def rate_limit_pause(delay_sec: float = API_DELAY_SEC) -> None:
    """Pausa configurable entre llamadas remotas para evitar bloqueos por rate-limit."""
    if delay_sec > 0:
        time.sleep(delay_sec)


def ra_dec_to_sexagesimal(ra_deg: float, dec_deg: float) -> tuple[str, str]:
    """Convierte (RA, Dec) en grados a formato sexagesimal (HH:MM:SS.ss, ±DD:MM:SS.s)."""
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    ra_str = coord.ra.to_string(unit=u.hourangle, sep=":", precision=2, pad=True)
    dec_str = coord.dec.to_string(
        unit=u.deg, sep=":", precision=1, alwayssign=True, pad=True
    )
    return ra_str, dec_str


def extract_tic_number(target_id: str) -> str | None:
    """Extrae el número TIC si target_id es del tipo 'TIC 12345678'."""
    match = re.search(r"TIC\s*(\d+)", str(target_id), flags=re.IGNORECASE)
    return match.group(1) if match else None


def build_external_links(
    target_id: str,
    ra_deg: float,
    dec_deg: float,
    source: str = "TESS",
) -> dict[str, str]:
    """Genera links directos a Aladin Lite, ExoFOP-TESS, VSX y SIMBAD."""
    ra_fmt = f"{ra_deg:.6f}"
    dec_fmt = f"{dec_deg:+.6f}"
    coord_encoded = f"{ra_fmt}%20{dec_fmt}".replace("+", "%2B")

    tic_num = extract_tic_number(target_id)
    if tic_num:
        exofop_url = f"https://exofop.ipac.caltech.edu/tess/target.php?id={tic_num}"
    else:
        exofop_url = (
            "https://exofop.ipac.caltech.edu/tess/gototicid.php"
            f"?target={coord_encoded}"
        )

    aladin_url = (
        f"https://aladin.cds.unistra.fr/AladinLite/"
        f"?target={coord_encoded}&fov=0.15&survey=P%2FDSS2%2Fcolor"
    )

    vsx_url = (
        "https://www.aavso.org/vsx/index.php?view=results.submit1&ql=1"
        "&getCoordinates=0&plotType=Search&ident=&constid=0"
        f"&targetcenter={ra_fmt}%20{dec_fmt.replace('+', '%2B')}"
        "&format=d&fieldsize=2&fieldunit=2&geometry=r&filter=0&order=9"
    )

    simbad_url = (
        f"https://simbad.cds.unistra.fr/simbad/sim-coo"
        f"?Coord={coord_encoded}&Radius=15&Radius.unit=arcsec"
    )

    return {
        "Aladin Lite": aladin_url,
        "ExoFOP-TESS": exofop_url,
        "VSX (AAVSO)": vsx_url,
        "SIMBAD": simbad_url,
    }
