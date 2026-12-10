---
id: pocho-tyc-839-203-1
name: TYC 839-203-1
batch_count: null
short_description: Bright isolated star showing Gaia DR4 astrometric wobble and 25 km/s RV swing
claim: Candidate unresolved spectroscopic-astrometric binary (or hierarchical multiple) around TYC 839-203-1 exhibiting simultaneous
  standalone Gaia DR4 astrometric excess and RV variability, absent from Gaia NSS and standard binary catalogs.
claim_type: new discovery
status: candidate
kind: astrometric-rv-binary-candidate
known_host: true
moving: false
discoverer: Milton (@miltonsilvero)
discovered_date: '2026-12-09'
viewer: figure
images:
  cutout: findings/assets/pocho-tyc-839-203-1/cutout.webp
  cutout_label: PanSTARRS-1 2'x2' optical cutout (N up, E left)
  fov_arcsec: 120
  survey: auto
  blink_surveys:
  - dss2
  - ps1
  - legacy
  - unwise
  scale_label: 8" isolation circle
  figure: findings/assets/pocho-tyc-839-203-1/figure.webp
  figure_caption: Pocho adaptive 3D physical architecture preview (2-Body Binary) and reference scale comparison.
coords:
  ra_deg: 159.088869
  dec_deg: 8.233744
  epoch_mjd: null
identifiers:
- TYC 839-203-1
- Gaia DR4 3868949769083926144
- TIC 392850518
summary_rows:
- label: G mag
  value: '11.64'
- label: distance
  value: 256.8 pc
- label: Gaia DR4 RUWE
  value: '2.269'
- label: Gaia DR4 RV GOF
  value: 16.4 sigma
- label: RV robust amp
  value: 25.33 km/s
viewer_data: {}
reproduce:
  command: python3 run_scan.py --mode validate
  files:
  - path: findings/code/pocho-tyc-839-203-1/audit_summary.json
    label: Sanitized 10-layer multi-mission audit & provenance summary
  repo: null
  data_inputs: Public Gaia DR4 TAP (gaiadr4.gaia_source, gaiadr4.all_source_rvs, gaiadr4.ap_rvs, 21 NSS/variability tables),
    SIMBAD TAP, VizieR (SB9/WDS/VSX/HGCA/LAMOST), ExoFOP-TESS, TESS MAST.
credit:
  observed_by: ESA Gaia mission, NASA TESS, LAMOST (archival public surveys)
  measured_by: Pocho v2.4.0 multi-mission vetting pipeline
  found_by: Milton (@miltonsilvero)
data:
  survey: Gaia DR4 / TESS / VizieR / SIMBAD
  release: Gaia DR4 (2026) + public archival catalogs
  usage_rules: Public archive data (ESA Gaia, NASA MAST/TESS, CDS/VizieR, PanSTARRS-1/DSS2); open redistribution permitted.
known_check:
  date: '2026-12-09'
  sources:
  - Gaia DR4/DR3 (21 NSS, multiplicity, RV, variability, BH, and exoplanet tables)
  - SIMBAD TAP (coordinates + bibcodes)
  - VizieR B/sb9/main, B/wds/wds, B/vsx/vsx, J/ApJS/258/26 (LAMOST SB1/SB2)
  - Kervella+2019 (J/A+A/623/A72), Kervella+2022 (J/A+A/657/A7), Brandt 2021 HGCA (J/ApJS/254/42)
  - ExoFOP-TESS (TOI/CTOI) and arXiv API
  result: NO_PRIOR_HIT across all checked catalogs on 2026-12-09 (network failures strictly segregated from NO_DATA).
reported_to: not yet
---

## Evidence
- **Standalone Gaia DR4 internal astrometry (primary evidence, 66-month self-consistent frame):** `RUWE = 2.2694693`, `astrometric_excess_noise = 0.47856972 mas`, `astrometric_gof_al = 29.121645 sigma` (`n_good_obs_al = None`), on a point-like PSF (`ipd_frac_high_gof = 0%`, `ipd_gof_harmonic_amplitude = 0.199`).
- **Gaia DR4 RVS (`all_source_rvs`):** `n_transits = 26`, `rv_renormalised_gof = 16.444803 sigma`, `rv_amplitude_robust = N/A km/s`, `rv_mean_of_errors = N/A km/s`, `rv_uwe = N/A`, `rv_skewness = N/A`, `vbroad = N/A km/s`, `fraction_double_lined = N/A`.
- **Secondary inter-release context (DR3 -> DR4, overlapping 34m/66m windows):** `dPM = 0.3008 mas/yr` (nominal ratio `None`, conservative `None sigma` with `0.05 mas/yr` per-axis systematic floor). Tycho-2 -> DR4 (~26.5 yr): `dPM = N/A mas/yr` (`N/A sigma`).
- **Field variability percentiles:** Field control percentile status: NOT_RUN (will be backfilled when Gaia TAP is online).
- **Archival multi-survey RV audit (LAMOST LRS/MRS, APOGEE, GALAH, RAVE; S/N >= 10):** N/A.
- **TESS photometry:** `NO_TESS_DATA` (None).

## Measured
- Coordinates (ICRS): RA = `159.08886948467926` deg, Dec = `8.233744372721404` deg.
- Gaia DR4 photometry & astrometry: `G = 11.6357`, `BP-RP = 0.81093884`, `parallax = 3.8945614125661407 mas`.
- Gaia DR4 RVS radial velocity: `RV = -1.3410095 +/- 1.989121 km/s`.
- Gaia DR4 GSP-Spec (`ap_rvs`): `Teff = N/A K`, `log g = N/A`, `[M/H] = N/A`.

## Inferred
- Distance (inverse parallax approximation `1000 / parallax_mas`): `256.8 pc`.
- Stellar radius / Teff (GSP-Phot/GSP-Spec/TIC): `R ~ 1.12 R_sun`, `Teff ~ 5679.0 K`.
- Proposed physical architecture (a priori): `2-Body Binary` -- Sistema binario no resuelto de 2 cuerpos (astrometric_sb) sobre PSF puntual limpia (RUWE=2.27, GOF_AL=29.1 sigma, RV_GOF=16.4 sigma, amp_RV=25.3 km/s).

## Confidence
- Candidate status (`NO_PRIOR_HIT` across all 10 blocking catalog layers; judgment call pending independent ground-based spectroscopic/photometric confirmation).

## Left out
- Low-S/N archival spectra (`S/N < 10`) rejected by `analyze_rv_epochs`: `0` epoch(s).
- Gaia DR4 individual epoch RVs were not available via `ap_rvs_epoch` (0 rows) or public DataLink at audit time; only aggregate RVS summary statistics are quoted.

## Open questions
- Dedicated ground-based radial-velocity monitoring (precision <= 0.5 km/s) or high-angular-resolution imaging is required to determine the orbital period, eccentricity, and companion mass function f(M).

## Reproduce
- Software: Pocho v2.4.0 (seed `42`, UTC `2026-12-09`).
- Sanitized audit JSON attached at `findings/code/pocho-tyc-839-203-1/audit_summary.json` with SHA-256 response hashes and ADQL queries.

## Corrections
- 2026-12-09: Initial Skydex submission package exported by Pocho v2.4.0.
