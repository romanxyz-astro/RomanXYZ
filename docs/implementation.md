# Implementation

This document describes what each step of RomanXYZ does, the data products, the
noise model and the conventions. It is the reference for reviewing the code.
Function signatures are in [api.md](api.md).

The design follows the SAPPHIRES JWST/NIRCam WFSS reduction step for step: manifests,
groups, one directory per step, ECSV status tables, `spec_2d_*`/`spec_1d_*` products
with the same extension names. The Roman-specific parts are the trace models, the
trace-following continuum filter, the contamination model, the noise propagation and
the optimal extraction.

## Contents

1. [Conventions](#1-conventions)
2. [Pipeline overview](#2-pipeline-overview)
3. [Steps](#3-steps)
4. [Data products](#4-data-products)
5. [Noise model](#5-noise-model)
6. [Wavelength uncertainties](#6-wavelength-uncertainties)
7. [Configuration reference](#7-configuration-reference)
8. [Known limitations](#8-known-limitations)

## 1. Conventions

| quantity | convention |
|---|---|
| pixel coordinates | 0-indexed NumPy positions, `x` = column, `y` = row. FITS/aXe/MOT 1-indexed values are converted on read |
| dispersion direction | order 1 runs along **+y** (detector rows); cross dispersion is `x`. Traces tilt by up to ~3° |
| detector | 4088 × 4088 science pixels per SCA, 0.11″ px⁻¹, 18 SCAs |
| wavelength | µm in all products; Å inside the line search |
| flux | f_λ in units of 10⁻¹⁷ erg s⁻¹ cm⁻² Å⁻¹ (`grism.extraction.flux_scale`), per cross-dispersion pixel in 2-D |
| input count rate | e⁻ s⁻¹ (L2 rate images); `ERR` is the 1σ rate uncertainty |
| weights | `WHT = 1/ERR²`; zero means no data |
| sensitivity | e⁻ s⁻¹ per (erg s⁻¹ cm⁻² Å⁻¹), applied per wavelength sample |
| apertures | 2-D cutout half-width 10 px (21 rows, 1.1″); 1-D boxcar ±2 px around the re-centred trace |

## 2. Pipeline overview

```
rate images (grism + direct) ──► scan ─► group ─┬─► imaging: prepare ─► astrometry ─► catalog ─┐
                                                │                                             │ direct_catalog.ecsv
                                                └─► grism:   prepare ─► source-lists ◄────────┘
                                                             ─► tracecal ─► contamination ─► extract2d
                                                             ─► extract1d ─► line-search ─► [prune] ─► [stamps] ─► plots
                                                post (optional): [photz] ─► lineid ─► [tfit] ─► zbest ─► [model]
```

`romanxyz.reduce.run_reduce` drives the whole chain. `scan` reads headers only
(`metadata.read_rate_metadata`) and writes `manifest_all.ecsv`. `grouping.assign_groups`
groups exposures by field label: either the file name or the `RG_FIELD` header, or
by sky position within `grouping.radius_arcmin` when neither is present. Each group gets a
manifest under `group_manifests/` and is reduced independently. All roll angles and
dithers of a field are in one group and are coadded together.

Every step writes `status/<chain>_status_<step>.ecsv` (`step, input_file, output_file,
status, notes, utc`). A step whose status table shows it completed is skipped on a
re-run unless `--overwrite` is given. Per-file work is parallelised with
`parallel.map_workers` (process pool, BLAS threads capped at 1 per worker).

### Inputs

| format | reader | notes |
|---|---|---|
| FITS with `SCI`/`ERR`/`DQ` | `io.read_exposure` | Wang et al. 2022 sims; roman_disperser-derived rates (`RG_*` header labels) |
| romancal / I-Sim L2 ASDF (`*_cal.asdf`, `*_l2.asdf`) | `io.read_exposure` via `roman_datamodels` | `data`, `err`, `dq`, `var_poisson`; `meta.wcs` (gwcs) converted to a TAN-SIP header. Rates in DN s⁻¹ are converted to e⁻ s⁻¹ with the CRDS gain reference named in `meta.ref_file.gain` (looked up under `$CRDS_PATH`, or `asdf.gain_e_per_dn`). Kind from `meta.instrument.optical_element` (`GRISM`) or `meta.exposure.type` (`WFI_SPECTRAL`); roll from `meta.wcsinfo.roll_ref`; field from the observation identifiers, else sky position; dither from the exposure number, else the start time |

`RG_KIND` (grism/direct), `RG_SCA`, `RG_FIELD`, `RG_ROLL`, `RG_DITH`, `RG_ELEM` and
`RG_FLAV` let any FITS producer set the metadata explicitly. When a direct catalog is
supplied in the configuration (`direct_catalog:`), the imaging chain is skipped. That
catalog must have `ID, RA, DEC, kron_flux, snr, a, b, theta, flux_radius`.

## 3. Steps

### 3.1 Imaging

| step | module | what it does |
|---|---|---|
| `prepare` | `imaging/artifacts.py`, `imaging/background.py` | optionally mask hot pixels and spikes (`imaging.artifacts`, below); `photutils.Background2D` (box 128, filter 5, sigma-clipped median), subtract; optionally 1/f removal (`imaging.background.one_over_f_channels`, `one_over_f_columns`; §3.2) |
| `astrometry` | `imaging/astrometry.py` | SAPPHIRES port. DAOStarFinder point sources are matched to a reference catalog (Gaia for real data, `truth` for sims). A 2-D histogram of offsets gives the initial shift, then a clipped least-squares fit solves shift and rotation. Written to `astrometry_offsets.ecsv` and applied to the WCS of the grism exposure paired with each direct image |
| `catalog` | `imaging/catalog.py` | SEP detection (2.5σ, 8 px, 1.5 px FWHM Gaussian kernel), Kron photometry, `flux_radius`, ellipse `a, b, theta`, S/N. Per-exposure catalogs are merged (`merge_catalogs`, 0.25″) keeping the highest-S/N detection. F158 zero point 26.435 AB for e⁻ s⁻¹. Each source's segmentation-masked cutout and local sky Jacobian are saved (`*_cat_thumbs.npz`, merged into `direct_catalog_thumbs.npz`) for the contamination model (§3.6) |

**Artifact masking** (`imaging/artifacts.py`, SAPPHIRES's `imaging/artifacts.py` adapted
to Roman; `imaging.artifacts.enabled`, and `grism.artifacts.enabled` for grism frames,
both off by default). Two tests are used:
- *Spikes*: islands above 5σ with at most 4 pixels whose peak exceeds 5× the mean of
  its 4 direct neighbours (+ 1σ). Roman's PSF is undersampled, so a compact star can
  be a 1–4 px island, but even a star centred on a pixel corner keeps two bright
  direct neighbours (sharpness < 3).
- *Recurring hot pixels*: with two or more exposures of an SCA, compact islands at
  the same detector pixel in at least min(3, N) of them (sources move between dithers).

Masked pixels (dilated by 1 px) become NaN with `DQ |= 1`. A single exposure cannot
separate a multi-pixel cosmic ray from a compact star; romancal's ramp fitting removes
most cosmic rays before L2. NIRCam's wisp and jump-threshold steps are not ported. On
the first external L2 test the step removed 302 of 304 single-pixel detections; all 20
galaxies were kept, with no masked pixel within 4 px of any of them.

**Bad pixels and hot pixels** (both chains, in `prepare`):
- L2 DQ flags (`grism.dq_mask`; detection uses `imaging.source_detection.dq_mask`): dead, hot, warm, low-QE,
  unreliable slope, persistence, no gain, other bad pixels → NaN. About 1 % of pixels; saturated and
  jump-corrected pixels keep their valid slopes.
- With `artifacts.enabled`, the SAPPHIRES common hot-pixel mask (`artifacts.common_hot_pixels`) is built per SCA
  from all exposures of the group, direct and grism together, and shared by both chains
  (`<group>/hotpixels/hotpixels_common_SCAxx.fits`).
  - Hot island: fewer than 6 px, above 5σ over a local background in 50 px cells.
  - Masked if hot in ≥ min(3, N) exposures, and in both a direct and a grism exposure when both exist
    (`both_kinds`). Emission-line knots and stars don't recur at one pixel across both kinds.
- Single-frame spikes (sharpness test) are masked as before.
- SAPPHIRES's jump mask is available (`jump_mask`, compact islands only), but its NIRCam thresholds rarely fire
  on Roman data.
- On a typical real frame the DQ flags dominate the mask, with a few hundred common hot pixels and several thousand
  spike pixels per frame; bright-star cores and emission-line knots should not be hit (check the masks).

**Spurious detections** (`imaging.source_detection`): hot pixels and cosmic rays pass SEP's `npixels`,
because that counts pixels of the *smoothed* image, which spreads one bright pixel over the 5×5 kernel.
Three cuts remove them:

- pixels with a DQ flag in `dq_mask` (`DO_NOT_USE, DEAD, HOT, WARM, TELEGRAPH, OTHER_BAD_PIXEL,
  NON_SCIENCE, REFERENCE_PIXEL`) are ignored;
- `max_peak_fraction` (0.7): a source whose brightest pixel holds more than this share of the light in the
  3×3 box around it is rejected. Roman stars and galaxies stay ≤ 0.35 (Wang+22 stars: ≤ 0.31; CyVerse
  galaxies: 0.13–0.35), while spikes are at 0.7–1;
- `min_raw_pixels` (2): pixels above threshold in the unsmoothed image (SEP `tnpix`).

The catalog gets `peak_frac` and `raw_npix` columns, and the status note counts the rejections.
- CyVerse F106 L2 image without 1/f removal or artifact masking: 324 → 20 detections, all galaxies the
  old cuts found kept.
- Wang+22 SCA 9: 7,070 → 6,724.

Check `peak_frac` of stars for the bluest filters (F062, F087), where the PSF is most undersampled.

### 3.2 Grism `prepare` (`grism/background.py`)

1. Read the rate image and apply the astrometric solution of the paired direct image.
2. With at least `median_min_frames` exposures of an SCA, subtract a sigma-clipped
   median sky built from them (`create_median_sky`).
3. Subtract a `photutils.Background2D` model (sigma-clipped median, box 128, filter 5;
   boxes with more than `exclude_percentile` % masked pixels are rejected).
4. Optionally remove correlated read noise ("1/f", `romanxyz/destripe.py`;
   `one_over_f_channels: 32` for real H4RG data, off for simulations without it).
   The H4RG reads out in 32 channels of 128 columns; in the 4088-px science array
   the channel boundaries are at x = 128 k − 4. Uncorrected 1/f noise leaves an
   offset per channel and row-to-row stripes within each channel. Both are removed
   by subtracting the sigma-clipped median of each row within each channel, with
   sources masked (3σ, dilated by 2 px). In grism frames a row is perpendicular to
   the dispersion, so the spectra are untouched. Columns are never touched in grism
   frames, because a column is a spectrum. Direct images can also take a column
   pass (`imaging.background.one_over_f_columns`), as in SAPPHIRES's
   `remove_one_over_f`.

   On the first external L2 test (validation.md §5), this reduces:
   - the steps at channel boundaries from 0.020 to 0.004 e⁻ s⁻¹ (grism) and from
     0.015 to 0.001 (direct);
   - the column structure of the direct image from 0.010 to 0.001.

   Hα S/N is unchanged, and the scatter of the 1-D spectra relative to their errors
   goes from 1.04 to 1.00.

Output: `prepared/<stem>_prep.fits` with `SCI`, `ERR`, `DQ` and the WCS.

### 3.3 `source-lists` (`grism/source_lists.py`)

The catalog is first thinned to `snr >= source_selection.min_snr` (`select_extraction_sources`).
Each source's RA/Dec is projected into each grism exposure through its WCS, giving the
undispersed position `(x0, y0)`. Sources up to 200 px outside in x and 1100 px outside
in y are considered, because their traces can still fall on the detector. A source is kept for an
exposure when at least `min_coverage` of its order-1 trace, at the full 2-D aperture,
lands on the detector (`trace_coverage`). Output: `<stem>_sources.ecsv` with `ID, x0, y0, coverage`.

### 3.4 Trace models (`grism/trace.py`)

All backends implement `TraceModel.curve(sca, x0, y0) -> TraceCurve(dx, dy, wave)`,
finely sampled in wavelength relative to the source position. `TraceModel.trace()`
resamples it onto integer detector rows: for each row `y0 + dy` it returns `dx`, `dy`
and the wavelength. This is the SAPPHIRES "GRISMC" branch, with dispersion along
columns.

| backend | source | use with |
|---|---|---|
| `optical_model` | `roman_disperser` optical model (pre-flight; field-dependent, per SCA, orders 0/1/2; order 1 used) | the default; roman_disperser simulations |
| `gdps` | official in-flight WFI grism optical model of the Roman SSC grism pipeline (`roman_gdps_optical_model`, optional; orders 0/1/2) | flight data (`configs/flight.yaml`) |
| `axe_conf` | aXe `Roman.det<N>.*.conf` polynomials | the Wang et al. 2022 aXeSIM simulations |

`axe_conf` mapping (fitted on 65 stars in the Wang sims, 0.045 px rms): field
polynomials are evaluated at the 1-indexed pixel `(x+1, y+1)`; `dy = −dx_aXe` and
`dx = +dy_aXe`.

`grism.trace.model_path` may contain `{sca}` (one roman_disperser model file per SCA, e.g. an in-flight
rebuild fitted SCA by SCA); each SCA's trace is then evaluated with its own file.

`gdps` evaluates the [GDPS optical model](https://github.com/RomanSpaceTelescope/GDPS_optical_model)
(pinned commit `7a5de6c`; install with `pixi install -e gdps`, or `pip install -e ".[gdps]"`). Its
default `model_path` is the model shipped with the package, `roman_wfi_grism_optmodel_20261214.yaml`
(the first in-flight calibration, from programs 1012 and 1014, including per-SCA chip distortion); a newer
`optmodel` YAML can be given instead. CRDS (https://roman-crds.stsci.edu/) holds the authoritative model
files; the GitHub repository is a fork that the official pipeline supersedes.

GDPS places a source from its sky position and the exposure's pointing, not from its detector pixel, so
the backend works per exposure: `for_frame(path)` (or `bind_pointing(path)`) binds the grism exposure,
whose prepared frame carries the L2 pointing keywords (`RG_V1RA`, `RG_V1DEC`, `RG_V3PA`, `RG_TAPER`,
`RG_TRA`, `RG_TDEC`, `RG_PAAP`, `RG_VASC`, `RG_CALV`, copied by `prepare`) and the frame WCS. The WFI_CEN
pointing is taken as GDPS prescribes: the target keywords when the target aperture is `WFI_CEN`, else
`wfi_cen_pointing` of the V1 keywords (calibration programs use other apertures); the velocity-aberration
scale is `meta.velocity_aberration.scale_factor` (1 for romancal 1.0.x). A source at `(x0, y0)` goes to
RA, Dec through the frame WCS, then sky → FPA (`calculate_fpa_pos`), trace reference point,
inverse-dispersion and curvature polynomials, and back to SCA with the chip distortion, vectorised over
sources (equal to GDPS `_get_beam_trace` to < 10⁻⁵ px). An unbound model raises; frames prepared
before the pointing keywords were recorded need `prepare` re-run. Feeding the L2 pixel through GDPS's
`convert_sca_to_fpa` instead puts the traces 20–320 px off on the EDF-N commissioning data.

GDPS SCA pixels are 0-indexed NumPy positions with `x` = column, as in RomanXYZ (the package's demo
overlays its traces on the L2 array with pixel centres at 0 … 4087; confirmed on EDF-N stars, where a
1-px shift would add +1 px across), so they are used unchanged; roman_disperser positions are 1-indexed
and shifted by 1. Measured on EDF-N commissioning stars, the official model with per-exposure
self-calibration is good to ~0.15 px across and ~1.25 px (~13 Å) along the dispersion per star, with
per-SCA wavelength zero points within ~6.5 Å rms of the internal in-flight model; per-exposure pointing
offsets of up to ~3 px need `tracecal` with any model. The sensitivity stays on the `optical_model`
curves (or an in-flight set in the same layout): the GDPS absolute-flux file is in DN (it needs each
SCA's gain) and is still provisional.

A `TraceOffsets` table (from `tracecal`) adds a per-SCA linear field correction
`c0 + cx·x/4088 + cy·y/4088` to `dx` and `dy` when
`grism.trace.apply_self_calibration: true` (the default) and the SCA passed the
`tracecal` gate. With the correction off, the table still sets the wavelength errors.
The `dy` offset relabels wavelengths along the model's path (row `y` gets the model's
wavelength at `y − dy`), and `dx` moves the path across the dispersion. That is how
`tracecal` measures them. Sliding the whole curve by `dy` would also move a tilted
trace sideways, by slope × `dy` (2–4 px on Wang+22 before this was fixed).

### 3.5 `tracecal` (`grism/tracecal.py`)

This step measures how far the trace model is off, using the science exposures themselves.

- **Calibrators** (`select_calibrators`): catalog S/N ≥ `min_snr` (50), `flux_radius` ≤ 2.5 px,
  ≥ 95 % of the trace on the detector, and no other source within 6 px in x and 900 px
  in y brighter than 15 % of the calibrator (its trace would overlap). The brightest
  `max_sources` per frame are used.
- **dx**: a coarse offset first, the peak of the frame's median along the model path within
  ±`search_x_pix` (15 px). Then a Gaussian fit (with linear background) to the
  cross-dispersion profile, ±6 px around the model trace plus that offset, on every fourth
  row between 1.1 and 1.8 µm. The offset is the median of at least 20 accepted centroids.
- Calibrators whose measurement fails are kept, as NaN. The table meta records
  `n_calibrators`, `n_measured_dx` and `n_measured_dy`, so that "no stars" can be told
  apart from "stars, but not where the model puts them".
- **dy** (wavelength zero point): the observed along-trace count profile (±3 px) is
  fitted with `S(λ(y − shift))·dλ/dy·(a + bλ)` on a 2 px grid over ±`search_pix`,
  then refined in 0.25 px steps. The
  sensitivity cut-on and cut-off fix the shift, and the linear term absorbs the SED slope.
- A `dy` whose best shift is at the edge of the search (±`search_pix`) is a failed
  measurement and is dropped.
- Per SCA, a linear field model is fitted to each offset (a constant when there are
  fewer than 8 calibrators). The fit starts from a least-absolute-deviation plane, then
  clips at 3 × MAD, so a third of wild measurements cannot pull it away.
- **Gate** (`solve_sca`), per SCA:
  - `rejected` if fewer than `min_sources` (3), or fewer than `min_keep_fraction` (0.4) of
    the measured calibrators, survive clipping, or their residual rms exceeds
    `max_rms_pix` (15 px);
  - `small` if the measured offsets' robust rms is below `min_apply_pix` (5 px). The
    estimator's own bias (about −1.4 px on exact models) would then dominate;
  - otherwise `linear` or `constant`, and applied.

  `rejected` and `small` SCAs are not corrected.
- **Wavelength errors**, per SCA (used for `wave_err_sys`, §6):
  - `dy_sigma`, after correction: the residual rms × √(1 + n_par/n_used);
  - `dy_sigma_raw`, without correction: √(median² + (1.4826 MAD)²) of the measured offsets.

  An SCA without calibrators gets the median over SCAs.
- **Check without a truth table**: stars measured in more than one exposure give the
  robust rms of their exposure-to-exposure `dy` differences, raw and corrected
  (`pair_rms_raw`, `pair_rms_corrected` in the table meta and the status note). A
  multi-roll coadd mis-aligns its lines by about the raw value when the correction is off.

`trace_offsets.ecsv` columns: `sca, dx_c0, dx_cx, dx_cy, dx_rms, dy_c0, dy_cx, dy_cy, dy_rms,
n_sources, n_used_dy, n_measured_dy, dy_sigma, dy_sigma_raw, status`. Tables written before
the gate existed (no `status`) are read as before.

On the roman_disperser simulation with its exact optical model, `dx` comes out
0.00 ± 0.04 px and `dy` −1.4 ± 1.5 px (estimator bias). All 18 SCAs are `small` (raw
2.1–3.1 px) and stay uncorrected. On Wang+22 all 18 are `linear` (raw 23–103 px); see
[validation.md](validation.md).

### 3.6 `contamination` (`grism/contamination.py`)

For every catalogued source brighter than `mag_limit` (27), the traces of a flat-f_ν
spectrum at the source's direct-image magnitude are deposited into a model of each
grism frame. The orders are set by `grism.contamination.orders` (default
`["1", "0", "2"]`), each with its own roman_disperser trace and sensitivity curve.
The spatial profile is the source's own direct-image cutout, as in grizli
(`grism.contamination.morphology`, default on, for sources with direct-image
S/N ≥ `morphology_min_snr` = 20). The segmentation-masked cutout from the catalog
step is mapped into each grism frame (`morphology_kernel`). When the direct and grism
images share an orientation the mapping is exact; otherwise every cutout pixel goes
through J_g⁻¹ J_d and is spread bilinearly. The point-source trace is then convolved
with it, so every cutout pixel is dispersed.

Sources without a cutout (a supplied catalog, faint sources) keep a Gaussian with
σ = √((a cos θ)² + (b sin θ)² + 0.65²) on columns `rint(x) ± 4`.

**Refinement** (`grism.contamination.refine`, default on; grizli's `refine_list`). For
sources brighter than `refine.mag_limit` (24), brightest first, the flat-f_ν spectrum
is multiplied by a Legendre polynomial in λ (order `refine.poly_order` = 2). It is
fitted to the frame after subtracting every other source's model, with 3σ clipping
against emission lines and residuals. A refined source's SED error becomes
`refine.sed_uncertainty` (0.05) plus the fit error. A fitted amplitude ≤ 0 removes the
source's model. Every source's model parameters (cutout used or not, refined or not,
polynomial coefficients, ε²) are written to `prepared/<stem>_contam_spectra.ecsv`, so
any later step can rebuild that source's model exactly (`contamination.source_model`).

Effect, measured as (data − model)/σ on the pixels the model covers:
- **Quick-start scene**: the excess χ² over noise is 0.45 with no model and 0.14 with
  the Gaussian and flat spectrum. It is 0.22 with the cutout and a flat spectrum, 0.04
  with the Gaussian refined, and 0.03 with the cutout refined.
- **Wang+22 frame** (HLSS density, 11,388 sources): the robust scatter where the model
  is 3–10σ drops from 3.5 to 1.7, and where it is 10–100σ from 10.4 to 5.4.
- **Brightest pixels** (model > 100σ, about 2 %): worse, because the direct-image cores
  of bright stars are sharper than the grism PSF (§8).

The cutout only pays off together with the refinement; on its own the spectral
mismatch dominates. Cost on that frame: 7 s (Gaussian), 28 s (cutouts), 57 s (with
refinement), against ~70 s per frame for the 2-D extraction.

| order | where (relative to the source) | why it matters |
|---|---|---|
| 1 | dy ≈ −890 … +190 px, ~10.5 Å px⁻¹ | the main contaminant of neighbouring spectra |
| 0 | a ~40-row knot at dy ≈ −1700 px, dx ≈ +60 px, ~260 Å px⁻¹ | only 0.6 % of the flux, but per row up to ~60 % of the order-1 peak: in another source's spectrum it mimics an emission line |
| 2 | dy ≈ 0 … +2000 px, dx ≈ −30 … −130 px, ~5 Å px⁻¹ | ~1 % of order 1 per row; matters only for bright stars |

A source is included for an order when that order's trace, with a 100 px margin,
can reach the detector. With the `axe_conf` backend only order 1 is modelled (the
aXe files are parsed for beam A only).

Output: `prepared/<stem>_contam.fits`: the model in the primary HDU (e⁻ s⁻¹; header
`ORDERS`, `SEDUNC`) and its 1σ uncertainty in `ERR`. Each source's model m_i is uncertain
by a fraction ε_i, with ε_i² = (σ_F/F)² + f_SED²: the direct-image flux error plus the
error of the flat-f_ν assumption (`grism.contamination.sed_uncertainty`, f_SED = 0.2 by
default). Different sources are independent, so `ERR` = √(Σ_i ε_i² m_i²). This is a
systematic error: within one source it is fully correlated along the trace and between
exposures, and is propagated linearly (not in quadrature) through the cutout
interpolation, calibration, coadds and 1-D sums. `ERR` is not included in `WHT2D` or `fluxerr`.

At extraction (and in the kinematic stamps), the source's own order-1 model is rebuilt
from `<stem>_contam_spectra.ecsv` with the same `source_model`, sampled with the cutout's
own interpolation (`contamination.rectify_local`) and subtracted, so `CONTAM2D`
contains neighbours only (`extract2d.own_source_model`). Its term ε² m_own² is removed
from `CONTAMERR2D` in quadrature. The cancellation is exact for both the cutout and
the Gaussian model, refined or not. The source's own orders 0 and 2 fall outside its order-1 aperture.

### 3.7 `extract2d` (`grism/extract2d.py`)

**Per frame** (`extract_2d_spec`): for each detector row `r = rint(y0 + dy)` along the
trace, the cutout row is centred on `x_s = x0 + dx`:

```
s_k = (1 − w)·I[r, ⌊x_s⌋ − 10 + k] + w·I[r, ⌊x_s⌋ − 10 + k + 1],   w = x_s − ⌊x_s⌋,   k = 0..20
```

The same weights are applied to the rate image (`SPEC2D`), the contamination model
(`CONTAM2D`) and, when `continuum.mode: image`, SAPPHIRES's `EMLINE` map. `DQ2D` takes
the maximum of the two pixels, and samples off the detector get `DQ = 1`,
`WHT = 0` and NaN data. Variance and covariance are in §5.

**Flux calibration** (`apply_sensitivity`): every per-sample plane is divided by
`S(λ)·dλ` (dλ in Å per row) and by `flux_scale`. Samples where the sensitivity is below 5 %
of its peak are masked.

**Continuum filter.** `LINE2D = SPEC2D − trace_continuum(SPEC2D)`, with
SAPPHIRES's two-pass gapped running median (`l_box = 25` with the central `l_mask = 5`
excluded; then pixels above 2σ are replaced by a `long_box` median and a `short_box`
median is taken). It runs along wavelength in the rectified, flux-calibrated cutout, so
it follows tilted traces, and on f_λ, where the continuum is smooth. In counts the
continuum carries the sensitivity curve, and a 51-px median cannot follow its cut-on
knee, which leaves false "lines" near 1.0 µm. Masked samples are filled from their
finite neighbours before filtering. With `continuum.mode: image`, the SAPPHIRES
image-level `EMLINE` map is cut out instead.

**Wavelength uncertainties**: the `WAVE` table gets `wave_err_sys` and `wave_err_pos` (§6).

**Coadd** (`_combine_2d_source`): each frame is resampled onto the common grid
`wavelength_min_um … wavelength_max_um` in steps of `wavelength_step_um` (default
0.95–1.95 µm, 10 Å, close to the native ~10.8 Å per row):

- if the grid is at or finer than 1.2× native: linear interpolation between the two
  bracketing native samples, `(1 − t)a_i + t·a_{i+1}`;
- if coarser: inverse-variance mean of the native samples in each bin.

Frames are then combined pixel by pixel with inverse-variance weights. With more than
two frames, values beyond 2.5σ across frames are clipped (weight 0). `COV2D` counts
the contributing frames.

**Per-roll coadds.** Exposures at the same roll angle (within 0.5°) are also coadded
on their own, with the same algorithm (`<PLANE>-ROLL<r>`). Each roll sees the source
with the dispersion along a different sky direction. Coadding within a roll keeps
the velocity signature, which a combined coadd smears.

**Per-exposure cutouts.** With `save_frames: true` (the default), every exposure's
cutout is stored in the same file on its native sampling: one column per detector
row, no wavelength resampling, no clipping. Each exposure records its orientation on
the sky (`ROLL`, `PA_DISP`, `JAC*`) and the trace Jacobian (`t_*` in `WAVE-i`).
Together with the cutouts, these are what a kinematic-lensing fit uses.

**Roll-consistency check** (`grism/rollcheck.py`, `grism.roll_check`). Before
trusting a coadd, the check asks whether the source's exposures agree on its
strongest line. A coadd puts each exposure on its own wavelength solution. If those
solutions disagree, one line lands twice; a 130–140 Å split mimics the [O III]
4960/5008 doublet (Wang+22 ID 1831, §3 of validation.md). A neighbour's line can also
fall into one exposure only, or off the target's trace. The check runs on each
exposure's own `LINE2D` (native sampling):

1. **Profile**: the central 7 rows are summed, smoothed over 3 samples, and taken in
   S/N units. The 500 Å band-edge zones are ignored.
2. **Reference**: the exposure with the strongest peak. Below S/N 8 there is no test
   (`none`).
3. **Shift**: in every other exposure, the lag (±30 px) that best matches the
   reference within ±15 px of its line.
4. The line's S/N there is compared with what the reference flux predicts at that
   exposure's noise. Below 0.3 of that, the status is `missing`.
5. **Centroid**: the line's centroid across the trace is measured in each exposure.
   More than 2 px from the centre is `offtrace`.
6. Otherwise `|shift|` > 5 px is `shift`, else `ok`. Sources with one exposure are
   `single`.

The order of precedence is `missing`, `offtrace`, `shift`. Results:
- per exposure in `STATS` (`line_shift_pix, line_snr, line_xcen_pix`);
- in the header (`ROLLCHK, ROLLSHFT, ROLLREF, ROLLWAVE`);
- in `extract2d/roll_check.ecsv` (one row per source);
- as status counts in the extract2d status note.

`line-search` sets `clean = False` for `shift`, `missing` and `offtrace`.

**Per-line roll rule** (sources seen at two or more roll angles, `N_ROLL` ≥ 2;
`grism.line_search_quality.roll_line_rule`). The check above judges a whole source from
its strongest feature in single exposures. One feature missing in one roll then flags
every line of the source, and with more exposures fewer sources reach S/N 8 in one
exposure. For these sources the line search tests each candidate line on the per-roll
coadds (`LINE2D-ROLL<r>`, `WHT2D-ROLL<r>`) instead:

1. **Flux per roll**: `F_r` is the continuum-filtered 2-D spectrum summed over the
   central 7 rows and ±30 Å about the candidate's centre, with its error `σ_r` from
   the weights. A roll covers the line when 80 % of those pixels have data. The
   fitted centre of a weak line can sit 20–30 Å from the feature; a ±20 Å box then
   measures beside it.
2. **Agreement**: `χ² = Σ_r (F_r − F̄)² / (σ_r² + (0.1 F̄)²)` about the inverse-variance
   mean `F̄` must be below its 99.9 % point for (rolls − 1) degrees of freedom. The
   10 % floor allows for calibration differences between detectors.
3. **One covering roll**: the line cannot be tested; it passes, and `roll_n_line` = 1
   flags it.
4. **Contamination per roll** (`per_roll_contam`): `contam_frac` < 0.3 must hold in at
   least one covering roll (on that roll's `SPEC2D`/`CONTAM2D`, central 7 rows), not in
   the all-roll coadd, which carries the neighbours of every roll. When no roll covers
   the line, in at least one roll with data in the box.

Columns: `n_roll, roll_n_line, roll_chi2, roll_consistent, roll_contam_frac`. The 2-D products are read
through `spec2d.open_2d` (per-source FITS or the run's Zarr store); a product that cannot be read gets
`n_roll` = −1, keeps the source-level check, and is counted in the line-search status and a warning. To make
the test possible, compact sources at two or more roll angles keep
`SPEC2D/WHT2D/LINE2D/CONTAM2D-ROLL<r>` (about 0.35 MB per roll).

Tested on a 2′ × 2′ COSMOS patch (program 1091, PA_V3 100/110/120, 20 exposures, 216
targets, one injected feature per target, nominal S/N 8/15/30; measured with a ±20 Å
box and the all-roll contamination test when no roll covers the line):

| kept (clean and `line_ontrace`) | source-level check | per-line rule |
|---|---|---|
| real lines in every exposure (349/349/180) | 29/40/38 % | 41/64/75 % |
| compact features in one roll's exposures only (120 each) | 2/13/1 % | 0/0/0 % |
| lines of a target away from its own injected feature (per 648/648/432 spectra) | 15/44/22 | 28/36/18 |

Without `per_roll_contam` the rule keeps 29/44/54 % of the real lines and 12/14/13
lines away from the targets' own features: purity over completeness. Sources with one
roll angle are unchanged.

On RDSIM (exact traces, rolls 0° and 170°) no true emitter is flagged. Every flag
falls on a star (135) or a wrong-redshift galaxy (4), the false lines the check
is for. On Wang+22 the sources flagged `shift` drop from 14 to 4 of 150 once
`tracecal` is applied (validation.md).

### 3.8 `extract1d` (`grism/extract1d.py`)

Two estimators are written side by side for each of `flux` (total), `line_flux`
(`LINE2D`) and `contam` (`CONTAM2D`), all with the same weights:

- **Boxcar**: the sum over `2·aperture_pix + 1` rows (±2 px) centred on the
  re-centred trace. `cross_dispersion_center` takes the weighted centroid of the
  wavelength-collapsed profile, within `recenter_max_pix` (3) of nominal and only
  when its S/N ≥ 5. Bins with any missing row in the box are NaN. The boxcar measures
  the flux inside ±2 px, which is 0.80 of the total for a point source and
  0.5–0.7 for r_e = 0.15–0.35″ disks (see validation).
- **Optimal** (Horne 1986): `F = Σ_k c_k D_k` with `c_k = (P_k/V_k) / Σ_k (P_k²/V_k)`.
  - By default (`extract1d.profile: direct`) `P` is the direct image's profile: each
    band's aligned cut-out (`ALIGN_<band>`) collapsed along the dispersion, kept from the
    peak outwards while it falls, and placed at the band's pivot wavelength. `P` at each
    bin is interpolated linearly between the bands with profile S/N ≥ 20, so it follows
    the PSF's growth with λ. F146 has no pivot and is not used. With one usable band its
    profile is used at all λ; with no `ALIGN` cut-out, the 2-D data (below). Profiles
    measured from the 2-D data are noisy and end at the first negative row, so they are
    narrower than the source and bias the flux low. On the truth test bed, line fluxes
    were 0.76 of the truth with `auto` and 0.79 with `direct`, at lower scatter, and
    completeness at S/N ≥ 5 rose from 37% to 40%.
  - With `profile: auto` or `data`, `P` (`spatial_profile`) is measured from `SPEC2D − CONTAM2D`
    in 8 wavelength chunks. Chunks with profile S/N ≥ 10 are interpolated linearly in
    wavelength, because the PSF widens with λ. If no chunk qualifies, one
    wavelength-averaged profile is used; if that is below S/N 10 too, a Gaussian with
    the catalog width.
  - In each chunk, `P` is the contiguous run of positive rows around the peak, with
    the peak taken within 3 rows of the trace centre; `P` is zero beyond that run.
    Each column of `P` sums to one. Real PSF and galaxy wings are positive, so the
    estimate is the flux of the whole profile out to the 2-D aperture edge, whatever
    the source size. A threshold cut (e.g. 1σ) would instead return only the core
    flux. Where a wing goes negative, because of noise or a contamination model that
    over-subtracts a neighbour, the run ends there. Keeping negative wing values would
    lower the normalisation and bias the flux low by the over-subtracted fraction.
  - Missing rows do not bias the estimate: `Σ P D / Σ P²` over the good pixels
    still returns the profile's total.

- **Total flux.** The optimal estimate is the flux inside the profile's rows. The 1-D header
  carries `APCORR_OPT`, 1 / the direct image's light fraction in those rows, counting light
  within `APCORR_R` = clip(4 r50, 10, 20) px of the source, without clipping negative pixels.
  The total is `F × APCORR_OPT / EE(λ, APCORR_R)`, where `EE` (`psf_encircled_energy`) is the
  encircled energy of the order-1 grism PSF: the STPSF models in the roman_disperser cache,
  averaged over the 18 SCAs and 4×4 positions (spread ≤ 1.2% at 10 px). EE(10 px) is 0.94
  at 0.9 µm and 0.88 at 2.0 µm. The line search reports `line_flux_tot` this way. On the
  test bed it is 0.89 of the truth (0.91 at S/N ≥ 20, NMAD 0.16). Compact sources come out
  at 1.06 and r_e ≥ 0.5″ disks at 0.79, because the catalog r50 underestimates large
  galaxies' sizes.

Uncertainties for both estimators: `var(F) = Σ c_k² V_k + 2 Σ c_k c_{k+1} COVX_k`.
The covariance with the next wavelength bin is `Σ_k c_k(j) c_k(j+1) COVL_k(j)`
(`flux_cov`, `flux_cov_opt`).

### 3.9 `line-search` (`grism/line_search.py`)

This is SAPPHIRES's peak finder and Gaussian fit, run on `line_flux_opt` (or
`line_flux` with `line_search_quality.estimator: boxcar`):

1. Peaks are found with `scipy.signal.find_peaks` at S/N ≥ 3. A Gaussian is fitted
   ±12 bins around each peak.
2. A line is kept when the window S/N ≥ `min_snr` (5). The window error includes
   the neighbour-bin covariance (`window_sigma`).
3. `identify_redshift` tries every detected line as each anchor ∈ {Hα, [OIII]5008,
   [OII]3728, Hβ}. The score of a hypothesis is the anchor's S/N plus the S/N of every
   partner line (table `LINES`) measured at its predicted position with S/N ≥ 2. Partners
   blended with the anchor at R ≈ 460 are skipped. [OIII]5008 needs 4960, Hβ needs
   [OIII]5008, and [OII] needs at least one partner. A lone line gets a +0.5 prior
   toward Hα. The highest score wins.
4. `contam_frac` is the share of the continuum within ±100 Å that the contamination
   model attributes to neighbours.
5. `clean = contam_frac < max_contam_frac and fwhm < max_fwhm_A`, and the roll check (§3.7) is not
   `shift`, `missing` or `offtrace` (`require_roll_consistency`). For sources at two or
   more roll angles the per-line roll rule (§3.7) replaces the roll check, and the
   cleanest covering roll's `contam_frac` replaces the coadd's (`roll_line_rule`).
   The defaults no longer apply the contamination-fraction or the width test
   (`max_contam_frac` 1.01, `max_fwhm_A` 10000; they were 0.3 and 100 Å), and
   `line_ontrace` allows 1.5 px (was 1.2 px); see "Line-search criteria on COSMOS" below.

**Line-search criteria on COSMOS.** The three defaults above were set on the 2′ COSMOS
patch (program 1091, PA_V3 100/110/120, 20 exposures, 216 targets). Lines were
injected in six sets (nominal S/N 8, 15, 30, two draws each): 815 real lines, present in
every exposure or in part of them, and 360 compact features in one roll's exposures only,
standing in for artifacts. Artifacts among the lines found WITHOUT injection were
estimated three ways: the COSMOS2020 photometric and compiled spectroscopic redshifts
(a line consistent with a strong rest-frame line, against a chance rate of 0.33 per line
from shuffled redshifts), the line search on sign-flipped spectra, and inspection by eye.
False lines per 100 spectra are the injection-caused ones (one-roll features and lines on
the wrong source, over 1,296 spectra) plus the estimated artifacts (over 216 spectra).

| measured on COSMOS | before (0.3, 100 Å, 1.2 px) | now |
|---|---|---|
| real lines kept, of 815 | 500 (61.3 %) | 538 (66.0 %) |
| lines in every exposure kept at S/N 8 / 15 / 30, of 180 each | 74 / 111 / 137 | 81 / 122 / 148 |
| injection-caused false lines per 100 spectra | 3.2 | 4.6 |
| estimated artifacts per 100 spectra (redshifts) | 2.5 ± 1.1 | 4.1 ± 1.6 |
| all false lines per 100 spectra | 5.7 | 8.6 |

- The width cut rejected real broad lines (a z = 0.90 broad-line QSO's Hα at S/N 448, Hα
  of extended galaxies). Dropping it causes most of the rise in false lines: broad continuum
  features of bright stars, and neighbours' broad lines at the same wavelength in every roll,
  which no roll test removes. A continuum (equivalent-width) test that removes most of them is
  being evaluated.
- The contamination fraction and the tighter on-trace limit, scored on held-out sets (tuned on
  one draw per S/N, scored on the other): +11 and +12 real lines for +0.5 and +0.4 false lines
  per 100 spectra.
- Limits: one field and one person's inspection; the peak finder itself only detects lines
  11–174 Å wide, whatever `max_fwhm_A` is.

Peaks within `edge_A` (500 Å) of either end of a spectrum's usable range are not
lines. There the continuum filter and the falling sensitivity leave residuals: on
Wang+22, 13 % of all candidates (9 % of clean ones) sat within 250 Å of the band
ends. This is the same 0.05 µm zone that `post.lineid` rejects.

Output: `line_candidates.ecsv` with `ID, file, z, anchor, center_A, fwhm_A, snr,
line_flux, n_lines, partners, score, contam_frac, mag_ab, flux_radius, snr_direct,
clean, roll_check, roll_shift_pix, n_roll, roll_n_line, roll_chi2, roll_consistent, roll_contam_frac`. Line flux is in 10⁻¹⁷ erg s⁻¹ cm⁻².

**`prune`** (optional; `grism.prune.enabled`, or `--step prune`). The per-exposure planes are most of a 2-D
product. After the line search, sources without a line candidate at S/N ≥ `grism.prune.min_line_snr` (5) lose them
(`extract2d.prune_exposure_planes`): the coadds, per-roll coadds, `STATS`, direct cut-outs and `WAVE-0` stay, and the
file is marked `PRUNED = T`, `NFRAMEHD = 0`, so exposure loops skip it. In format 2, pruning deletes the sidecar, and
`EXPOSURES` and `EXPTRACE` stay in the coadd file. Sources with a candidate keep their exposures
for the exposure tests, the kinematic stamps and the line maps. Steps that read every exposure of every source
(extract1d, line-search) cannot be rerun on pruned files.

### 3.10 `stamps` (`grism/stamps.py`)

Native-pixel stamps for kinematic fits, centred on each emission line of each
target in each exposure. The step runs with `--step stamps`, or within `all` when
`grism.stamps.enabled` is true.

- **Targets** are `ID, z` pairs: a table given in `grism.stamps.targets`, or the
  best-scoring `clean` line-search candidate of every ID.
- **Lines**: for each line of `grism.stamps.lines` (default Hα, [OIII]5008, Hβ,
  [OII]3728, [SIII]9533; rest wavelengths in `stampmod.STAMP_LINES`), the observed
  wavelength λ = λ_rest (1 + z) is located on the exposure's trace:
  `(xline, yline) = (x0, y0) + trace(λ)`. Lines that miss the trace are skipped.
- **Stamp**: `size_pix` × `size_pix` (51) detector pixels centred on
  `(rint(xline), rint(yline))`, cut from the prepared rate image with no resampling.
  Stamps with less than `min_valid_frac` (0.5) of valid pixels are dropped.
- **Planes** (e⁻ s⁻¹):

  | plane | content |
  |---|---|
  | `SCI`, `VAR`, `DQ` | prepared image, `ERR²`, DQ (`DQ & 1` marks unusable pixels, including off-detector padding) |
  | `CONTAM`, `CONTAMERR` | the frame's contamination model and its 1σ error (§3.6) with the target's own order-1 trace removed, exactly as in `CONTAM2D` |
  | `CONT`, `CONTVAR` | the target's continuum: a strip of ±(25 + long_box/2) rows of `SCI − CONTAM` around the line is sampled along the trace (cubic spline, 0.25 px steps in cross-dispersion), filtered with SAPPHIRES's gapped running median (`trace_continuum`, the filter behind `LINE2D`) with the rows within ±`continuum_mask_rows` (20) of the line masked and interpolated across, and mapped back onto the native pixels. `CONTVAR` is the median-filtered variance × π/(2·short_box), the variance of a median of short_box samples; it is correlated along the trace |
  | `PSF` | roman_disperser's order-1 grism PSF (STPSF `OVERDIST`) at `(xline, yline)` and λ, resampled to `psf_oversample` (5) samples per pixel over `psf_size_pix` (21) pixels, odd-sized, centred on the central sample, unit sum, not integrated over the pixel. Needs the PSF cache from `pixi run fetch-simdata`; left out otherwise |

- **Geometry**, per stamp (`STAMPS` table):
  - J, the direct image's d(ξ, η)/d(x, y) at the source (`jac11..22`, arcsec px⁻¹; ξ east, η north);
  - T, the trace Jacobian at λ (`t11..22`);
  - `M = T J⁻¹` (`m11..22`, px arcsec⁻¹), which maps a sky offset from the catalog
    position to a stamp-pixel offset from the line pixel;
  - the dispersion vector `(dxdlam, dydlam)` (px Å⁻¹);
  - `pa_disp`, the roll, the sensitivity at λ, and the stamp origin.

  To first order, light from sky offset (ξ, η) at wavelength λ_line + Δλ lands at
  `(xline, yline) + M (ξ, η) + (dxdlam, dydlam) Δλ`. The `TRACE` table gives, for
  every stamp row, the wavelength, the trace centre, Å per row, T, the wavelength
  errors (§6) and the sensitivity, for models that need more than the linear map.
- **Quick look**: per line and roll angle, the exposures' stamps are shifted
  (bilinear) to put the line centre on the central pixel and averaged with inverse
  variance weights (`QL_*`). The shift correlates neighbouring pixels, so fits
  should use the native stamps.

Validation: on the kinematic-lensing simulation, all 160 Hα stamps equal the detector
pixels exactly. The line centroid lies within 0.1 px of the line pixel (0.3 px at
10⁻¹⁵). Off-line pixels of `SCI − CONTAM − CONT` have pulls of mean +0.01σ and width 1.09.
Shear fits to the stamps reproduce fits to the full 2-D spectra (validation.md §4).

Without the line mask, the running median absorbed the wings of extended lines: in
line maps of the kinematic-lensing disks, only 0.40–0.74 of the true Hα flux remained
within 2″. With the ±20-row mask the maps keep 0.88–0.96 for F ≥ 5 × 10⁻¹⁶ (0.60 at
2.5 × 10⁻¹⁶, S/N ≈ 8). The shear floor is unchanged (Δg× −0.000 / 0.020).

### 3.11 `linemaps` (`grism/linemaps.py`)

Emission-line maps on the sky, built from the kinematic stamps, as in grizli's line maps.
`grism.linemaps.enabled` turns the step on (off by default), and it needs the stamps.
- *Mapping*: for each target and line, every exposure's `SCI − CONTAM − CONT` stamp is
  sampled on a north-up grid (`pixscale` 0.055″, `size_arcsec` 4″) through that
  exposure's own map, (x, y) = line pixel + M (ξ, η), with bilinear weights. Noise is
  propagated exactly through the weights.
- *Flux*: each sample becomes line flux per map pixel: counts / sens × pixscale² ×
  |det M|.
- *Combination*: the exposures are combined with inverse-variance weights. Exposures
  at different rolls see the galaxy at different detector orientations; through this
  mapping they line up on the sky.
- *Not removed*: velocity and line-width smearing along the dispersion (≲ 1 px at
  300 km/s).

The header gives `LFLUX` / `LFLUXERR`, the line flux in r < `aperture_arcsec` (1″).

On the first external L2 test (20 galaxies, Hα at z = 1.5) the maps show resolved,
tilted Hα morphologies at a median S/N of 182. With matched apertures (map r < 1.2″,
1-D ±100 Å), the map flux equals the 1-D optimal line flux: 0.99 ± 0.07. On the 40
kinematic-lensing disks (r_d = 0.3–0.5″), map flux / true Hα flux within r < 2″ is
0.88–0.96 for F ≥ 5 × 10⁻¹⁶.

### 3.12 `plots` (`grism/plots.py`)

This step makes a diagnostic PNG per line candidate (clean ones first) and for the
brightest sources, up to `plots.max`. Each plot shows the direct-image stamp, the
coadded `SPEC2D` and `LINE2D`, and the 1-D boxcar and optimal spectra with errors,
the contamination and the identified lines.

### 3.13 Post-processing (`post/`, `romanxyz run-post-group`)

Post-processing turns extracted spectra into redshifts by two routes. Both write a
table with the same leading columns, `ID, method, z, p_best, label, z_second,
p_second, n_lines, flags`, to `post/redshifts_<method>.ecsv`. `reduce` runs the
post-processing when `post.enabled` is true.

**`photz`** (`post/photz.py`; optional `post` environment): EAZY photometric
redshifts from a photometry table (`post.photz.photz_catalog`: `ID, f_<band>,
e_<band>` in µJy, Roman bands F062–F213).
- The fit is SAPPHIRES's: eazy-py's `blue_sfhz_13` templates with IGM, fitted one
  template at a time (with few bands, eazy's non-negative combination fits almost
  any redshift), with a 5 % flux floor and eazy's template error function. p(z) is
  marginalised over templates.
- The Roman filter curves are eazy-py's (`FILTER.RES.latest` 425–432).
- Sources need ≥ 3 bands.
- Output: `post/photz/photz.fits` and `photz_pz.npz`. An external p(z) (same npz
  layout) can be given instead with `post.photz.photz_pz`.

**`lineid`** (`post/lineid.py`, `post/lines.py`): SAPPHIRES's v2 scorer, a
constrained line-template fit.
- *Template*: every line in `post.lines.REST_LINES` (Lyα; the Balmer, Paschen and
  Brackett series; [OII], [OIII], [NII], [SII], [SIII], HeI, HeII, [FeII], H₂) is
  measured with a Gaussian matched filter at the position a redshift predicts.
- *Components*: the line fluxes are fitted by components with internal ratios fixed
  by atomic physics. Case B hydrogen carries a dust tolerance of −50 %/+30 %;
  doublets carry ±15 %. Metal and helium lines are children bounded relative to
  hydrogen or their parent. Lyα is a free component.
- *Gain*: `G = χ²(no lines) − χ²(template)`; a predicted line that is missing costs
  χ² by itself.
- *Posterior*: log posterior = `0.5 G + ln prior(anchor) + w ln p_phot(z) + ln P(break)`.
  The modes are normalised to give `p_best` and the runner-up. The photo-z term is
  tempered (`w = post.lineid.photz_weight`, 0.5) and floored at 5 %. The Lyman-break
  term penalises redshifts that would black out a detected Roman band.
- *Inputs*: the continuum-filtered 1-D spectrum (`line_flux_opt` / `fluxerr_opt`).
  The matched filter's noise is recalibrated on the data, which have correlated
  noise. Spikes and peaks within 0.05 µm of the band ends are rejected.
- *Constants*: the anchor priors are SAPPHIRES's, adjusted for G150 (Hα and [OIII]
  1; [OII] 0.2; Lyα 0.005); they still have to be tuned on Roman simulations.
- In G150, Hβ accompanies Hα for z > 1. A lone line at z > 1 is therefore more
  likely [OII] than dust-free Hα, unless the photometry says otherwise.

**`tfit`** (`post/tfit.py`; optional `post` environment): full-spectrum template
redshifts from the grism spectrum alone, as in grizli, with no photometry and no
prior. The line ID sees only the continuum-filtered lines; bright galaxies with weak
lines, and passive galaxies, carry their redshift in the continuum (the 4000 Å and
Balmer breaks, CaII H+K, Mgb, NaD, TiO, the 1.6 µm bump).
- *Data*: `flux_opt − contam_opt` in the usable range, with σ² = `fluxerr_opt`² +
  `contam_err_opt`² + (`sys_frac` · flux)².
- *Model*: a non-negative combination of eazy-py's `blue_sfhz_13` templates (their
  z ≈ 0 column; stellar continuum with nebular lines), smoothed to the G150
  line-spread function, plus additive Legendre polynomials of order `poly_order`
  (10, both signs) that absorb flux-calibration and continuum-shape errors.
- *Grid*: ln(1 + z) from `z_min` to `z_max` in steps of `dlnz` (10⁻³, finer than the
  LSF); one NNLS solve per step gives χ²(z).
- *Output*: `z` = the global χ² minimum, refined by a parabola; up to `n_candidates`
  local minima ≥ `min_sep_dlnz` apart (`candidates`: z and Δχ²); `dchi2` (runner-up
  minus best); `tfit_gain` = χ²(polynomial only) − χ²_min, how much the template
  structure adds. `p_best`/`p_second` are nominal exp(−χ²/2) weights over the
  candidates and are not calibrated (the pixel noise is correlated).
  `tfit_chi2.npz` keeps χ²(z) per source for downstream use.
- Cost: ~1 s per source (1260 grid steps) on one core; `--n-workers` parallelises.

**`emitters`** (`post/emitters.py`): the robust emission-line galaxies, at z_best. From the rank-1 line-search
candidate of each source it keeps `clean` lines with anchor S/N ≥ `snr`, contamination ≤ `max_contam`, FWHM within
`fwhm` and on the source's trace, and confirms the line in the exposures: S/N ≥ `exp_snr` in every exposure (up to
`max_each` exposures) or in each of two interleaved halves, with consistent fluxes. Stars are vetoed last (point-like
and bright, or matching the group's stellar absorption template; `star_class` when a classification exists). The
`tilted_line` columns flag grism streaks that read as lines (a flag, not a cut). Writes `<group>/emitters_robust.ecsv`,
`emitters_robust_stars.ecsv` and `star_flags.ecsv`; the product folder uses this sample.
`scripts/select_emitters.py` runs the same selection from the command line.

## 4. Data products

### 4.1 `spec_2d_<group>_GRISM_ID<id>_comb.fits`

Each file holds three levels of 2-D spectra for one source:

1. **individual exposures**: every exposure, on its native trace sampling;
2. **per-roll coadds**: the exposures taken at one roll angle, coadded;
3. **combined coadd**: all exposures at all roll angles.

| ext | type | content |
|---|---|---|
| `PRIMARY` | header | `RA0, DEC0, N_COADD, N_ROLL`, `ROLLCHK, ROLLSHFT, ROLLREF, ROLLWAVE` (roll check, §3.7), `PIPELINE = 'RomanXYZ'`, `PIPEVER`, every catalog column of the source (`HIERARCH`) |
| `SPEC2D` | image (21 × n_λ) | combined coadd, f_λ per pixel, contamination **not** removed |
| `WHT2D` | image | inverse variance of `SPEC2D` |
| `COV2D` | image | number of frames contributing to each pixel |
| `COVX2D` | image | covariance between rows k and k+1 at the same wavelength (stored at row k) |
| `COVL2D` | image | covariance between wavelength bins j and j+1 in the same row (stored at bin j) |
| `LINE2D` | image | continuum-filtered `SPEC2D` |
| `CONTAM2D` | image | contamination from neighbouring sources |
| `CONTAMERR2D` | image | 1σ systematic uncertainty of `CONTAM2D` (§3.6); `SPEC2D − CONTAM2D` is the decontaminated spectrum |
| `STATS` | table | one row per exposure: `index, name, sca, x0, y0, DIFF_X, DIFF_Y, wave_0, wave_1, sigma_dy_sys, sigma_dy_pos, roll, roll_index, pa_disp, line_shift_pix, line_snr, line_xcen_pix` (roll check, §3.7) |
| `<PLANE>-ROLL<r>` | image | the eight planes above for the coadd of roll angle r (`SPEC2D-ROLL0`, `WHT2D-ROLL0`, …); headers `ROLL` (deg) and `FRAMES` (exposure indices). Written for every roll angle, even when there is only one |
| `SPEC2D-i` | image (21 × n_rows,i) | exposure i on its native sampling. Header: `X0, Y0, SCA, DATAPATH`; `ROLL`; `PA_DISP` (position angle of the dispersion direction, +y, east of north); `JAC11, JAC12, JAC21, JAC22`, the local detector-to-sky Jacobian d(E, N)/d(x, y) in arcsec px⁻¹ at the source |
| `WHT2D-i`, `COVX2D-i`, `DQ2D-i`, `LINE2D-i`, `CONTAM2D-i`, `CONTAMERR2D-i` | image | as above, for exposure i |
| `WAVE-i` | table (one row per column) | `wavelength` (µm); `xs, ys` (detector position of the trace centre); `dxs, dys`; `frac` (sub-pixel weight w); `dlam` (Å per row); `wave_err_sys`, `wave_err_pos` (µm); `t_xx, t_xy, t_yx, t_yy`, the trace Jacobian. Header: `SIGDYSYS, SIGDYPOS` (px) |

Image headers carry `WAVE_1` (first-bin centre, µm), `D_WAVE` (µm), `APERTURE`,
`PIXSCALE` and `BUNIT`. The wavelength of coadd column j is `WAVE_1 + j·D_WAVE`. Row 10
is the trace centre. Roll angles within 0.5° of each other count as one roll
(`extract2d.roll_groups`). The per-exposure planes take about 0.43 MB per exposure, and
each roll coadd about 0.6 MB; `save_frames: false` drops the per-exposure planes.

**File format v2** (`grism.extraction.product_format: 2`, the default; `romanxyz.grism.spec2d`). The table above
is the content of a product. Format 1 writes it as one file. Format 2 writes two files with the same content:

- `spec_2d_<...>_comb.fits` (primary `PRODVER = 2`) keeps everything except the per-exposure planes, and adds
  `EXPOSURES` and `EXPTRACE`. `EXPOSURES` has one row per exposure k: `col0, ncol, ny` and `cards`, the headers of
  the exposure's extensions as JSON. `EXPTRACE` has one row per native sample of every exposure (rows
  `col0 … col0+ncol−1` are exposure k): `k, wavelength, xs, ys` and `dq_core`, the bitwise OR of `DQ2D-k` over
  the central ±3 rows. These hold everything the line-search checks need.
- `spec_2d_<...>_exp.fits` (named by the primary card `SIDECAR`) holds the per-exposure planes. Each plane is one
  image with the exposures side by side along the dispersion axis, and `WAVE` is one (column, sample) image. The
  images are compressed with lossless GZIP_2 (`sidecar_compression`). `DECONTAM2D-k` is not stored; readers
  compute it as `SPEC2D-k − CONTAM2D-k`.

Read either format with `spec2d.open_2d`. On that object, `h["SPEC2D-3"]` and `"LINE2D-0" in h` behave as on a
format-1 file. `extract2d.frame_hdu`, `frame_header` and `frame_count` accept a plain `fits.open` of either format.
Format 2 is lossless: converting the v0.5 products to it and back reproduces every extension and header card
exactly. It is 60% of the size of format 1, and the coadd file alone is about 2.5 MB per source.
`scripts/convert_2d_v2.py` converts existing products.

**Mapping a sky model into an exposure.** Kinematic and shear fits need two pieces of
geometry, both stored with the exposure:
- The `JAC` keywords convert a sky offset (ξ east, η north) from the catalog position
  into a direct-frame pixel offset: δp = JAC⁻¹ (ξ, η).
- The trace Jacobian `T = [[t_xx, t_xy], [t_yx, t_yy]]` places light from that offset,
  at wavelength λ, on the detector at the trace centre for λ plus T(λ) δp. In the
  cutout, the row is `ys − ys[0]` and the column is `10 + x − xs(row)`.

T is not the identity: for the roman_disperser model, t_yy ≈ 1.04 and the off-diagonal
terms are about −0.02. Omitting it biases the fitted cross shear by +0.013 on average,
and by +0.026 for the brightest test galaxies (see validation.md §4).
`scripts/validation/kl_fit.py` is a worked example.

### 4.2 `spec_1d_<group>_GRISM_ID<id>_comb.dat`

ASCII, `commented_header` format (`extract1d.read_1d_spectrum` returns an astropy Table).
The header comments repeat the source's catalog row and the extraction settings.

| column | content |
|---|---|
| `wavelength_um` | coadd grid |
| `flux`, `fluxerr` | boxcar total f_λ and 1σ |
| `line_flux` | boxcar of `LINE2D` |
| `contam` | boxcar of `CONTAM2D` |
| `flux_cov` | covariance of `flux` with the next bin |
| `flux_opt`, `fluxerr_opt`, `line_flux_opt`, `contam_opt`, `flux_cov_opt` | the same for the optimal estimator |
| `contam_err`, `contam_err_opt` | 1σ systematic uncertainty of `contam` and `contam_opt` (linear sum of `CONTAMERR2D`); add it in quadrature to `fluxerr` only after subtracting `contam` |

### 4.3 `stamps/stamps_<group>_ID<id>.fits` (kinematic stamps)

One file per target; `romanxyz/stamp_reader.py` (numpy + astropy only) reads it.
[stamps.md](stamps.md) is a user guide to the kinematic stamps.

| ext | type | content |
|---|---|---|
| `PRIMARY` | header | `PRODUCT = 'LINE_STAMPS'`, `ID, RA0, DEC0, Z, Z_SRC` (`targets` or `line-search`), `N_STAMP, LINES, STAMPSZ, PIXSCALE, BUNIT`, `PIPELINE, PIPEVER`, the catalog row |
| `SCI, VAR, DQ, CONTAM, CONTAMERR, CONT, CONTVAR` | cube (n_stamp × 51 × 51) | §3.10; stamp k pixel `[j, i]` is detector pixel `(x_orig + i, y_orig + j)` |
| `PSF` | cube (n_stamp × 105 × 105) | header `OVERSAMP` |
| `STAMPS` | table, one row per stamp | `stamp, line, lam_rest_A, lam_obs_um, exposure, roll, roll_index, sca, file, x0, y0, xline, yline, x_orig, y_orig, pa_disp, jac11..22, t11..22, m11..22, dxdlam, dydlam, sens, valid_frac` |
| `TRACE` | table, one row per stamp row | `stamp, row, y, on_trace, wavelength, x` (trace centre, stamp coordinates), `dlam, t_xx, t_xy, t_yx, t_yy, wave_err_sys, wave_err_pos, sens` |
| `QL_SCI, QL_VAR, QL_CONTAM, QL_CONT` | cube (n_ql × 51 × 51) | per-roll quick-look coadds |
| `QL_INDEX` | table | `line, roll, roll_index, n_exp, exposures` |

A stamp takes about 0.15 MB, of which the PSF is 0.04 MB. For one line in four
exposures that is 0.6 MB per target; the full 2-D spectrum file with its per-exposure
planes is about 4 MB.

### 4.4 `linemaps/linemap_<group>_ID<id>.fits` (emission-line maps)

The primary header holds `ID, RA0, DEC0, Z, Z_SRC, PIPELINE, PIPEVER, PRODUCT = 'LINE_MAPS', PIXSCALE, BUNIT`.
Each line has three images, `<LINE>` (e.g. `HALPHA`, `OIII5008`), `<LINE>_ERR` and
`<LINE>_NEXP`, in 10⁻¹⁷ erg s⁻¹ cm⁻² per map pixel. They carry a TAN WCS centred on the source and
the header keys `LINE, LAMOBS, NEXPTOT, LAPER, LFLUX, LFLUXERR`.

### 4.5 Other tables

| file | content |
|---|---|
| `manifest_all.ecsv`, `group_manifests/*.ecsv` | one row per input file: path, kind, SCA, field, roll, dither, exposure time, sky centre, `pair_key` (grism/direct pairing) |
| `imaging/catalogs/direct_catalog.ecsv` | merged direct catalog (or a copy of the supplied one) |
| `grism/source_lists/*_sources.ecsv` | `ID, x0, y0, coverage` per grism exposure |
| `grism/prepared/*_contam_spectra.ecsv` | per frame, the contamination model of each source: `ID, morph, refined, eps2, c0..cN` (Legendre coefficients of the multiplier of the flat-f_ν spectrum) |
| `imaging/catalogs/*_cat_thumbs.npz`, `direct_catalog_thumbs.npz` | segmentation-masked cutouts with corner, centre, shape and local Jacobian per source |
| `grism/tracecal/trace_offsets.ecsv` | per-SCA trace offsets (§3.5) |
| `grism/extract2d/roll_check.ecsv` | `ID, n_frames, roll_check, roll_shift_pix, roll_wave_um` per source (§3.7) |
| `grism/line_search/line_candidates.ecsv` | §3.9 |
| `post/redshifts_lineid.ecsv`, `post/redshifts_tfit.ecsv` | §3.13: common columns, then method-specific ones (`anchor_second, gain, logpost, prior_terms, line_snr`; `chi2_min, chi2_poly, chi2_red, tfit_gain, dchi2, npix, candidates`) |
| `post/tfit_chi2.npz` | §3.13: `ids`, `lnz` grid, `chi2` (sources × grid), `chi2_poly`, `npix` |
| `post/photz/photz.fits`, `photz_pz.npz` | §3.12 |

## 5. Noise model

The input variance is `V = ERR²` per detector pixel, assumed independent between
pixels (no 1/f or IPC correlation is modelled). Every resampling step is linear, so
variances and nearest-neighbour covariances are propagated exactly.

**Cutout** (§3.7). Row k of a cutout sample mixes detector pixels p_k = ⌊x_s⌋−10+k
and p_k+1 with weights 1−w and w:

```
VAR_k     = (1 − w)² V[p_k] + w² V[p_k + 1]
COVX_k    = cov(s_k, s_{k+1}) = w (1 − w) V[p_k + 1]          (rows share pixel p_k + 1)
```

Different detector rows are independent, so per-exposure cutouts have no wavelength
covariance. `WHT2D-i = 1/VAR`, and flux calibration scales `VAR` and `COVX` by the square of
the calibration factor.

**Wavelength resampling** with interpolation weight t between native samples i and i+1:

```
VAR_j      = (1 − t_j)² V_i + t_j² V_{i+1}
COVX_j     = (1 − t_j)² COVX_i + t_j² COVX_{i+1}
COVL_j     = (1 − t_j)(1 − t_{j+1}) V_i + t_j t_{j+1} V_{i+1}    if bins j, j+1 share bracket i
           = t_j (1 − t_{j+1}) V_{i+1}                          if bin j+1 starts at i+1
```

**Coadd** with `w_f = 1/VAR_f` and `W = Σ_f w_f`:

```
VAR  = 1 / W
COVX = Σ_f w_f,k w_f,k+1 COVX_f / (W_k W_k+1)
COVL = Σ_f w_f,j w_f,j+1 COVL_f / (W_j W_j+1)
```

Sigma clipping changes `W` and is treated as fixed weights.

**1-D** (§3.8): `var(F) = Σ c² VAR + 2 Σ c_k c_{k+1} COVX`, and
`cov(F_j, F_{j+1}) = Σ_k c_k(j) c_k(j+1) COVL_k(j)`. For a fit to a 1-D spectrum,
the covariance matrix is tridiagonal, with `fluxerr²` on the diagonal and `flux_cov`
off it.

These formulas are checked by Monte Carlo in `tests/test_noise.py` and on the
injection simulation. In the injection test the pixel pulls are σ = 1.000 per frame
and 1.008 for the coadd, the empirical/predicted COVX ratio is 0.98, and the 1-D
pulls are 1.009 (boxcar) and 1.015 (optimal).

## 6. Wavelength uncertainties

The wavelength assigned to cutout column (detector row) r is λ(r − y0) from the trace
model. An error δy in the source position, or in the trace zero point, shifts every
wavelength of that exposure by δy·dλ/dy. Two terms are tabulated per sample in
`WAVE-i` (µm):

| column | meaning | value |
|---|---|---|
| `wave_err_sys` | trace-model zero point at this source's position | `|dλ/dy| · σ_trace`; `σ_trace` from `tracecal` when it ran (`dy_sigma` if corrected, `dy_sigma_raw` if not, §3.5), else `grism.trace.sigma_dy_pix` (default 1.0 px) |
| `wave_err_pos` | this source's position in this exposure | `|dλ/dy| · σ_pos`, `σ_pos = √2 (r₅₀/1.1774) / SNR_direct ⊕ astrometry_sigma_pix` |

`σ_pos` is the centroid error of a Gaussian of half-light radius r₅₀ (catalog
`flux_radius`) at the catalog S/N, plus the direct-to-grism astrometric error in
quadrature. The per-exposure values (px) are also in the `STATS` table (`sigma_dy_sys`,
`sigma_dy_pos`).

How these enter a measurement:

- **Within one exposure** both terms are a rigid shift of the wavelength axis, so they
  move a line centroid but not a line tilt or a velocity gradient across the source.
- **Between exposures** `wave_err_pos` is independent (each dither or roll has its own
  astrometry), while `wave_err_sys` is common to exposures on the same SCA.
- **In the coadd** frames are averaged after each has been placed on its own
  wavelength solution, so a relative zero-point error between frames broadens lines
  slightly. It is not propagated into `WHT2D`.

Validation on the injection set: in noiseless frames the line centroids are unbiased
to 0.07 Å (0.007 px), with 0.3 Å scatter and no dependence on sub-pixel phase.
Shifting the catalog by 0.5 px in y moves every wavelength by
1.04 × 0.5 px × dλ/dy; the extra 4 % comes from the field dependence of the trace
solution.

## 7. Configuration reference

The configuration is YAML. `configs/default.yaml` is always loaded first; files given with
`--config` are deep-merged on top in order (`config.load_config`). Relative paths in a
file are resolved against that file's directory.

| key | default | meaning |
|---|---|---|
| `input_roots`, `file_patterns` | `[]`, Wang/ASDF/`*_grism_rate.fits` | where and what to scan |
| `output_root` | `work` | output directory |
| `direct_catalog`, `direct_catalog_truth` | – | use this catalog instead of the imaging chain |
| `n_workers` | half the cores | process-pool size |
| `simulation.wcs_from_truth` | `true` | fit a TAN-SIP WCS to the Wang MOT tables |
| `imaging.astrometry.reference_catalog` | `null` | ECSV/FITS with `ra, dec`, or `truth` |
| `imaging.source_detection.*` | see file | SEP settings and zero point |
| `grism.trace.backend` | `optical_model` | `optical_model`, `gdps` (flight data) or `axe_conf` (+ `conf_dir`) |
| `grism.trace.model_path` | `null` | model file; `null` = roman_disperser's pinned delivery (`optical_model`) or the model shipped with `roman_gdps_optical_model` (`gdps`) |
| `grism.trace.apply_self_calibration` | `true` | apply `trace_offsets.ecsv` (SCAs that pass the gate) |
| `grism.trace.sigma_dy_pix` | 1.0 | assumed trace zero-point error when `tracecal` did not run |
| `grism.sensitivity.backend` | `optical_model` | or `axe` (+ `file`) |
| `grism.contamination.orders`, `mag_limit` | `["1", "0", "2"]`, 27 | orders in the contamination model; sources fainter than `mag_limit` are left out |
| `grism.contamination.sed_uncertainty` | 0.2 | fractional error of the flat-f_ν assumption in `CONTAMERR2D` (§3.6) |
| `grism.contamination.morphology`, `morphology_min_snr` | `true`, 20 | disperse direct-image cutouts (§3.6) |
| `grism.contamination.refine.enabled`, `mag_limit`, `poly_order`, `iterations`, `sed_uncertainty` | `true`, 24, 2, 1, 0.05 | spectrum refinement of bright sources (§3.6) |
| `imaging.artifacts.*`, `grism.artifacts.*` | `enabled: false`, σ 5, area 4, sharpness 5 (grism 8) | hot-pixel / spike masking (§3.1) |
| `grism.linemaps.enabled`, `pixscale`, `size_arcsec`, `aperture_arcsec`, `lines` | `false`, 0.055, 4, 1, all | line maps (§3.11) |
| `grism.background.median_min_frames` | 5 | minimum exposures per SCA for a median sky |
| `grism.background.one_over_f_channels` | 0 | 1/f: per-channel row stripes (32 for real data) |
| `imaging.background.one_over_f_channels`, `one_over_f_columns` | 0, `false` | 1/f in direct images: per-channel row stripes, column stripes |
| `grism.continuum.*` | 25/5/150/51 | gapped-median filter |
| `grism.source_selection.min_snr`, `min_coverage` | 10, 0.3 | which sources are extracted |
| `grism.extraction.wavelength_{min,max,step}_um` | 0.95, 1.95, 0.001 | coadd grid |
| `grism.extraction.trace_aperture_pix` | 10 | 2-D half-width |
| `grism.extraction.save_frames` | `true` | keep per-exposure cutouts |
| `grism.extraction.product_format`, `sidecar_compression` | 2, `GZIP_2` | 2-D product files: coadd file + sidecar (1: one file); sidecar compression (`none`: larger, faster full reads) |
| `grism.extraction.astrometry_sigma_pix` | 0.0 | direct-to-grism astrometric error |
| `grism.extract1d.aperture_pix` | 2 | boxcar half-width |
| `grism.extract1d.optimal` | `true` | write optimal columns |
| `grism.tracecal.*` | 50, 60, 3, 250 | calibrator S/N, count, minimum, dy search (px) |
| `grism.tracecal.max_rms_pix, min_keep_fraction, min_apply_pix` | 15, 0.4, 5 | gate (§3.5) |
| `imaging.source_detection.max_peak_fraction`, `min_raw_pixels`, `dq_mask` | 0.7, 2, (see §3.1) | spurious-detection cuts |
| `grism.line_search_quality.estimator` | `optimal` | spectrum searched for lines |
| `grism.line_search_quality.max_contam_frac`, `max_fwhm_A` | 1.01, 10000 (no test; were 0.3, 100) | `clean` flag (§3.9, "Line-search criteria on COSMOS") |
| `grism.line_search_quality.ontrace.max_dy_pix` | 1.5 (was 1.2) | `line_ontrace`: the line's centroid offset from the source's trace |
| `grism.line_search_quality.edge_A`, `require_roll_consistency` | 500, `true` | band-edge zone without lines; `clean` needs the roll check |
| `grism.roll_check.*` | rows 3, snr_min 8, window 15, max_lag 30, max_shift 5, max_xcen 2, missing_ratio 0.3, edge 500 Å | §3.7 |
| `grism.line_search_quality.roll_line_rule.*` | enabled `true`, flux_floor 0.1, p 0.999, per_roll_contam `true` | per-line roll rule for ≥ 2 roll angles (§3.7) |
| `grism.stamps.enabled` | `false` | run `stamps` within `all` |
| `grism.stamps.targets` | `null` | table with `ID, z`; `null` = clean line-search candidates |
| `grism.stamps.lines`, `size_pix`, `min_valid_frac` | see file, 51, 0.5 | stamp lines, size and coverage |
| `grism.stamps.psf`, `psf_oversample`, `psf_size_pix` | `true`, 5, 21 | stamp PSFs |
| `grism.stamps.quicklook` | `true` | per-roll coadds |
| `grism.plots.enabled`, `max` | `true`, 60 | diagnostics |
| `asdf.gain_e_per_dn`, `asdf.crds_path` | `null` | L2 ASDF gain: the CRDS reference under `$CRDS_PATH` unless a value is given |
| `post.enabled` | `false` | run post-processing within `reduce` |
| `post.lineid.estimator`, `detect_snr` | `optimal`, 4 | spectrum searched; peak threshold (σ) |
| `post.lineid.photz_weight`, `lyman_break` | 0.5, `true` | photo-z weight w; Lyman-break term |
| `post.photz.enabled`, `photz_catalog`, `photz_pz` | `false`, `null`, `null` | EAZY on a photometry table, or an external p(z) |
| `post.tfit.enabled`, `z_min`, `z_max`, `dlnz` | `false`, 0.03, 3.6, 0.001 | full-spectrum template fit and its ln(1 + z) grid |
| `post.tfit.poly_order`, `sys_frac`, `templates` | 10, 0.03, `blue_sfhz_13` | Legendre nuisance order; fractional error floor; eazy-py template set |
| `post.emitters.snr`, `max_contam`, `exp_snr`, `fwhm` | 10, 0.2, 3, 15–250 Å | robust emitters (§3.13) |

## 8. Known limitations

- Only order 1 is extracted. Orders 0 and 2 enter only the contamination model, and only with the `optical_model` and `gdps` backends.
- The contamination model disperses direct-image cutouts and refines bright sources'
  spectra frame by frame. Fainter sources keep a flat f_ν, and the spectra are not
  yet fitted jointly across exposures. In the brightest pixels (model > 100σ) the
  direct-image cores are sharper than the grism PSF: no PSF matching between the
  direct band and the grism wavelength yet. Its error (`CONTAMERR*`, `contam_err`) is
  a systematic, fully correlated along a contaminating trace; it is kept separate
  from `WHT2D`/`fluxerr`.
- The input pixel noise is taken from `ERR`, with no correlated read noise. The
  romancal `ERR` of real data includes Poisson noise from the source.
- PSF light beyond ±10 px (about 6 % at 1.5 µm) is outside the 2-D aperture. The
  optimal estimate is the in-aperture flux, and no PSF aperture correction is
  applied yet.
- The `tracecal` dy estimator is biased by about −1.4 px on exact models. SCAs whose
  offsets are that small (`min_apply_pix`) are not corrected; they get the raw scatter
  (2–3 px) as their error, which overstates the error of an exact model.
- The roll check (§3.7) tests the strongest line only, and flags a source rather than
  realigning its exposures. A flagged source's coadd still holds the split line.
- The per-line roll rule (§3.7) is tested on one 2′ COSMOS patch with injected features
  only. It cannot test a line that one roll covers, nor a neighbour so close that its
  light falls on the target's trace in every roll.
- Imaging uses one direct image per pointing. Mosaics, flats and cosmic rays are
  left to romancal.

### Flight-data caveats

RomanXYZ has been run on the public commissioning grism data (EDF-N). On flight data:

- The pre-flight roman_disperser model (`optical_model`) is off by tens of pixels and
  needs the trace self-calibration (`tracecal` with `coarse_align`). The in-flight `gdps`
  model (§3.4) is much closer, but per-exposure pointing offsets (up to ~3 px) still need
  `tracecal`.
- The in-flight flux calibration is provisional.
- The per-SCA median sky built from the science frames (`grism.background.median_min_frames`,
  default 5) removes source flux when the dithers are small: with it disabled, measured line
  fluxes rose by ×1.16 and bright continua by ×1.41. For small-dither data, set
  `median_min_frames` above the number of exposures per SCA.
- The circular floor of the imaging Kron aperture (`imaging/catalog.py`) tests the
  dimensionless `kron_radius`, not the aperture size, so large galaxies can get the small
  floor aperture.
- `tracecal` returns no solution, silently, when its calibrator list is empty, and the
  extraction does not check the calibration status. Check `trace_offsets.ecsv`.
- The line search caps the line width at FWHM ≤ 8 resolution elements (~174 Å), so very
  broad lines (e.g. broad Hα) are rejected.
- The zeroth-order veto (`order0`) flags a line when any single exposure is hit.
- Wavelength zero points can differ between fields at the ~0.001 (1 + z) level.
- The 1-D errors underestimate the measured scatter by ~10–20 %.
