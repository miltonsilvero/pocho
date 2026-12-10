"""Configuración centralizada de Pocho."""

from datetime import datetime
import os
from pathlib import Path
import re

# --- Branding y Rutas ---
APP_NAME = "Pocho"
APP_VERSION = "2.6"
APP_SUBTITLE = "Pipeline de Descubrimiento Astronomico con Aprendizaje Continuo"

BASE_DIR = Path(__file__).resolve().parent
RELEASES_PATH = BASE_DIR / "RELEASES.md"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
FINDINGS_DIR = BASE_DIR / "findings"
HALLAZGOS_DIR = FINDINGS_DIR  # Alias retrocompatible
OUTPUT_DIR = BASE_DIR / "output"

DB_PATH = DATA_DIR / "pocho.db"
SCAN_LOG_PATH = LOGS_DIR / "scan.log"


def get_object_output_dir(
    target_id: str,
    alias: str | None = None,
    date_str: str | None = None,
    stem_override: str | None = None,
) -> Path:
    """
    Devuelve (y crea) la subcarpeta de output para un cuerpo celeste siguiendo el mismo
    criterio de nombre que hallazgos/: `output/aaaammdd_<identificador>/`.
    """
    if stem_override:
        folder_name = re.sub(r"[^A-Za-z0-9._-]+", "_", stem_override).strip("_")
    else:
        day = date_str or datetime.now().strftime("%Y%m%d")
        raw = f"{target_id}_{alias}" if alias else target_id
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_")
        folder_name = f"{day}_{slug}"
    out_path = OUTPUT_DIR / folder_name
    out_path.mkdir(parents=True, exist_ok=True)
    return out_path

# --- Política de Red y Resiliencia ---
NETWORK_TIMEOUT_SEC = 30
NETWORK_MAX_RETRIES = 3
NETWORK_RETRY_DELAYS = (2, 4, 8)  # Backoff exponencial: 2s, 4s, 8s
API_DELAY_SEC = 0.5

# --- Plan A: Escáner TESS ---
TESS_TMAG_MIN = 11.0
TESS_TMAG_MAX = 13.5
TESS_OBJ_TYPE = "STAR"
TESS_MAX_CONTRATIO = 0.5
TESS_DEFAULT_RADIUS_DEG = 2.0
TESS_PREFERRED_AUTHORS = ("SPOC", "QLP")
TESS_MAX_SECTORS = 2

# Regiones predefinidas de baja densidad galáctica (|b| > 20 deg) para reducir contaminación
TESS_DEFAULT_REGIONS = [
    {"name": "Sextans-Hydra (High-b)", "ra": 150.0, "dec": -30.0, "radius_deg": 2.0},
    {"name": "South Ecliptic Pole (CVZ-S)", "ra": 90.0, "dec": -66.56, "radius_deg": 2.0},
    {"name": "North Ecliptic Pole (CVZ-N)", "ra": 270.0, "dec": 66.56, "radius_deg": 2.0},
    {"name": "Coma Berenices (NGP)", "ra": 192.86, "dec": 27.13, "radius_deg": 2.0},
    {"name": "Sculptor (SGP)", "ra": 12.86, "dec": -27.13, "radius_deg": 2.0},
    {"name": "Leo-Virgo (High-b)", "ra": 170.0, "dec": 15.0, "radius_deg": 2.0},
    {"name": "Tucana-Phoenix (High-b)", "ra": 10.0, "dec": -60.0, "radius_deg": 2.0},
]

# Catalogo rotativo de regiones limpias |b| > 35 deg (norte y sur) para botones de escaneo rapido en [5] SCAN
SKY_PRESET_REGIONS = [
    {"name": "Fornax (South High-b)", "ra": 45.0, "dec": -35.0, "ra_min": 42.0, "ra_max": 48.0},
    {"name": "Canes Venatici (North High-b)", "ra": 198.0, "dec": 42.0, "ra_min": 195.0, "ra_max": 201.0},
    {"name": "Cetus-Sculptor (South High-b)", "ra": 25.0, "dec": -15.0, "ra_min": 22.0, "ra_max": 28.0},
    {"name": "Draco-Bootes (North High-b)", "ra": 230.0, "dec": 52.0, "ra_min": 227.0, "ra_max": 233.0},
    {"name": "Virgo-Corvus (High-b)", "ra": 185.0, "dec": -12.0, "ra_min": 182.0, "ra_max": 188.0},
    {"name": "Lynx-Leo Minor (North High-b)", "ra": 145.0, "dec": 38.0, "ra_min": 142.0, "ra_max": 148.0},
    {"name": "Eridanus (South High-b)", "ra": 60.0, "dec": -25.0, "ra_min": 57.0, "ra_max": 63.0},
    {"name": "Pegasus-Pisces (South-b)", "ra": 350.0, "dec": 15.0, "ra_min": 347.0, "ra_max": 353.0},
    {"name": "Crater-Hydra (High-b)", "ra": 172.0, "dec": -18.0, "ra_min": 169.0, "ra_max": 175.0},
    {"name": "Aquarius-Capricornus (South-b)", "ra": 330.0, "dec": -18.0, "ra_min": 327.0, "ra_max": 333.0},
    {"name": "Corona Borealis (North High-b)", "ra": 235.0, "dec": 30.0, "ra_min": 232.0, "ra_max": 238.0},
    {"name": "Phoenix-Grus (South High-b)", "ra": 355.0, "dec": -48.0, "ra_min": 352.0, "ra_max": 358.0},
    {"name": "Ursa Minor / NEP Edge", "ra": 255.0, "dec": 68.0, "ra_min": 252.0, "ra_max": 258.0},
    {"name": "Dorado / SEP Edge (CVZ-S)", "ra": 82.0, "dec": -64.0, "ra_min": 79.0, "ra_max": 85.0},
]

# Limpieza de curva de luz
TESS_SIGMA_LOWER = 10.0
TESS_SIGMA_UPPER = 5.0
TESS_MIN_POINTS = 100

# Detector 1: Lomb-Scargle (Variabilidad)
LS_MIN_PERIOD_DAYS = 0.1
LS_MAX_PERIOD_DAYS = 15.0
LS_MAX_FAP = 1e-6
LS_MIN_AMPLITUDE = 0.005
LS_MIN_POWER = 0.15  # Evita falsos positivos por deriva instrumental (<1% varianza) en curvas largas de TESS

# Detector 2: Box Least Squares (Tránsitos / Eclipses)
BLS_MIN_PERIOD_DAYS = 0.5
BLS_MAX_PERIOD_DAYS = 12.0
BLS_MIN_DURATION_DAYS = 0.02
BLS_MAX_DURATION_DAYS = 0.25
BLS_MIN_SDE = 7.5
BLS_MIN_SNR = 8.0
BLS_MIN_TRANSITS = 3

# Umbrales de vetting heurístico (TESS)
VET_EXOPLANET_MAX_DEPTH = 0.03
VET_MAX_ODD_EVEN_DIFF = 0.30
VET_MAX_SECONDARY_SNR = 4.0

# Compresión para gráficos Plotly (política < 100 MB)
PLOT_RAW_MAX_POINTS = 1200
PLOT_FOLDED_POINTS = 300
PLOT_FOLDED_BINS = 50
PLOT_PERIODOGRAM_MAX_POINTS = 500

# --- Plan B: Escáner Gaia DR4 ---
GAIA_TABLE = "gaiadr4.gaia_source"
GAIA_FALLBACK_TABLE = "gaiadr3.gaia_source"
GAIA_PARALLAX_SNR_MIN = 10.0
GAIA_GMAG_MIN = 10.0
GAIA_GMAG_MAX = 15.0
GAIA_RUWE_MIN = 1.4
GAIA_RUWE_MAX = 10.0
GAIA_EXCESS_NOISE_SIG_MIN = 2.0
GAIA_IF_CONTAMINATION = 0.03
GAIA_IF_RANDOM_STATE = 42
GAIA_HR_BG_SAMPLE_SIZE = 400
GAIA_DEFAULT_RA_MIN = 100.0
GAIA_DEFAULT_RA_MAX = 105.0

# --- Plan C: Motor Multi-Vista + Fusión RRF ---
MULTIVIEW_UNIFORM_LEN = 1000
MULTIVIEW_MP_WINDOW = 25
MULTIVIEW_AE_HIDDEN = (32, 8, 32)
MULTIVIEW_AE_MAX_ITER = 200
MULTIVIEW_IF_CONTAMINATION = 0.05
MULTIVIEW_IF_RANDOM_STATE = 42
MULTIVIEW_RRF_K = 60
MULTIVIEW_RRF_WEIGHTS = (1.0, 1.2, 1.0)  # (w_physical, w_morph, w_struct)
MULTIVIEW_TOP_FRACTION = 0.10
MULTIVIEW_VIEW_TOP_K = 3
MULTIVIEW_AUTOCORR_LAGS = 10
MULTIVIEW_SPECTRAL_BANDS = 10

# --- PU Learning (Plan C: TESS_MULTIVIEW) ---
PU_N_BAGGING_MODELS = 10
PU_NEGATIVE_WEIGHT = 2.0
PU_LGBM_N_ESTIMATORS = 100
PU_LGBM_MAX_DEPTH = 4
PU_LGBM_LEARNING_RATE = 0.05
SCORE_WEIGHT_RRF = 0.40
SCORE_WEIGHT_PU_ML = 0.60

# --- Cross-Match Oficial ---
CROSSMATCH_RADIUS_ARCSEC = 15.0
VIZIER_SERVERS = ("vizier.cds.unistra.fr", "vizier.cfa.harvard.edu")
SIMBAD_SERVERS = ("simbad.cds.unistra.fr", "simbad.harvard.edu")

# OTYPEs de SIMBAD que descartan el objeto por ya estar catalogado como interesante
SIMBAD_EXCLUDED_OTYPES = {
    "Pl",
    "Pl?",
    "EB*",
    "SB*",
    "V*",
    "RR*",
    "Cep",
    "LP*",
    "PulsV*",
    "RotV*",
    "BY*",
    "RS*",
    "CV*",
    "WD*",
}

# OTYPEs genéricos que SÍ pasan (estrella conocida sin anomalía/planeta reportado)
SIMBAD_GENERIC_OTYPES = {
    "*",
    "Star",
    "PM*",
    "HighPM*",
    "IR",
    "X",
}

# --- Motor de Aprendizaje Continuo (ML) ---
ML_MIN_SAMPLES = 20
ML_MIN_POSITIVES = 5
ML_MIN_NEGATIVES = 5
ML_AUTO_RETRAIN_EVERY = 10

SCORE_WEIGHT_HEURISTIC = 0.35
SCORE_WEIGHT_ML = 0.65

# Configurable: True si el usuario descarta binarias como FP en el entrenamiento
ML_TREAT_FP_BINARY_AS_NEGATIVE = True

ML_POSITIVE_STATUSES = {
    "CONFIRMED_PLANET",
    "CONFIRMED_VARIABLE",
    "CONFIRMED_ANOMALY",
}

ML_NEGATIVE_STATUSES = {
    "FP_NOISE",
    "FP_CONTAMINATION",
    "FP_OTHER",
} | ({"FP_BINARY"} if ML_TREAT_FP_BINARY_AS_NEGATIVE else set())

USER_STATUS_OPTIONS = (
    "PENDING",
    "CONFIRMED_PLANET",
    "CONFIRMED_VARIABLE",
    "CONFIRMED_ANOMALY",
    "FP_NOISE",
    "FP_BINARY",
    "FP_CONTAMINATION",
    "FP_OTHER",
)

SIGNAL_TYPES = (
    "exoplanet_candidate",
    "single_transit_candidate",
    "eclipsing_binary",
    "variable_star",
    "astrometric_anomaly",
    "morphological_anomaly",
)

SOURCES = ("TESS", "GAIA", "TESS_MULTIVIEW")

TESS_FEATURE_COLUMNS = [
    "tmag",
    "contratio",
    "lc_std",
    "lc_points",
    "baseline_days",
    "ls_period",
    "ls_power",
    "ls_log_fap",
    "ls_amplitude",
    "bls_period",
    "bls_sde",
    "bls_snr",
    "bls_depth",
    "bls_duration_ratio",
    "bls_n_transits",
    "odd_even_diff_ratio",
    "secondary_eclipse_snr",
    "v_shape_metric",
]

GAIA_FEATURE_COLUMNS = [
    "ruwe",
    "astrometric_excess_noise",
    "astrometric_excess_noise_sig",
    "parallax",
    "phot_g_mean_mag",
    "bp_rp",
    "abs_mag_g",
    "flux_scatter_proxy",
    "rv_error",
    "ipd_frac_high_gof",
    "ipd_gof_harmonic_amplitude",
    "rv_renormalised_gof",
]

# Vector completo de features para Plan C (TESS_MULTIVIEW)
MULTIVIEW_STRUCTURAL_COLUMNS = (
    ["p05", "p10", "p25", "p50", "p75", "p90", "p95", "skewness", "kurtosis"]
    + [f"autocorr_lag_{i}" for i in range(1, MULTIVIEW_AUTOCORR_LAGS + 1)]
    + [f"spec_band_{i}" for i in range(1, MULTIVIEW_SPECTRAL_BANDS + 1)]
)

PU_BATCH_DEPENDENT_COLUMNS = {
    "ae_mse",
    "if_anomaly_score",
    "score_physical",
    "score_morph",
    "score_struct",
    "rrf_score",
}

MULTIVIEW_FEATURE_COLUMNS = (
    TESS_FEATURE_COLUMNS
    + [
        "mp_discord_score",
        "mp_motif_score",
        "mp_discord_depth",
        "ae_mse",
        "if_anomaly_score",
        "score_physical",
        "score_morph",
        "score_struct",
        "rrf_score",
    ]
    + MULTIVIEW_STRUCTURAL_COLUMNS
)

# Features intrinsecas por estrella para entrenar PU Learning (sin leakage de lote)
PU_INTRINSIC_FEATURE_COLUMNS = [
    col for col in MULTIVIEW_FEATURE_COLUMNS if col not in PU_BATCH_DEPENDENT_COLUMNS
]

# Features para Plan A+ (EXOPLANET)
EXOPLANET_FEATURE_COLUMNS = [
    "bls_sde",
    "transit_snr",
    "depth_ppm",
    "duration_days",
    "period_days",
    "n_transits",
    "odd_even_sigma",
    "odd_even_diff",
    "secondary_snr",
    "eccentric_secondary_snr",
    "u_vs_v_ratio",
    "t23_t14_ratio",
    "impact_param_b",
    "ellipsoidal_ratio",
    "oot_deep_dips",
    "centroid_shift_sigma",
    "implied_offset_arcsec",
    "dilution_factor",
    "rp_rearth",
    "rp_rstar",
    "r_star_rsun",
    "teff_k",
    "teq_k",
    "tmag",
    "contratio",
    "gaia_ruwe",
    "gaia_ipd_hi",
    "n_sectors",
    "n_extra_planets",
]

# --- Plan A+: Escáner Exclusivo de Exoplanetas (TESS + Pre-filtro Gaia DR4) ---
EXO_TMAG_MIN = 8.0
EXO_TMAG_MAX = 13.0
EXO_MAX_RSTAR_RSUN = 2.0
EXO_MAX_CONTRATIO = 0.12
EXO_MAX_GAIA_RUWE = 1.40
EXO_MAX_GAIA_IPD_HI = 5.0
EXO_DEFAULT_RADIUS_DEG = 2.5
EXO_MAX_TARGETS_PER_SCAN = 25
EXO_BLS_MIN_PERIOD_DAYS = 0.5
EXO_BLS_MAX_PERIOD_DAYS = 20.0
EXO_BLS_MIN_SNR = 7.5
EXO_BLS_MIN_SDE = 7.0
EXO_BLS_MIN_TRANSITS = 2
EXO_MAX_PLANET_REARTH = 22.0   # <= ~2 R_Jup (corta estrellas/enanas marrones grandes)
EXO_MIN_DEPTH_PPM = 150.0      # 0.015% minimo realista para TESS
EXO_MAX_DEPTH_PPM = 35000.0    # 3.5% maximo razonable para planeta en enana
EXO_MAX_ODD_EVEN_SIGMA = 3.0
EXO_MAX_SECONDARY_SNR = 3.5
EXO_TESS_APERTURE_ARCSEC = 42.0  # 2 pixeles TESS (21"/px) para chequeo BEB

# --- Integracion Skydex (https://skydex.org/submit.txt -> macrogrants/skydex) ---
# Solo prepara el paquete local validado en output/<finding>/skydex_package/.
# NUNCA envia ni abre Pull Requests automaticamente: el envio a Skydex es siempre manual bajo aviso del usuario.
SKYDEX_AUTO_EXPORT = True
SKYDEX_AUTO_SUBMIT_PR = False
SKYDEX_DISCOVERER = os.environ.get("POCHO_SKYDEX_DISCOVERER", "Milton (@miltonsilvero)")
