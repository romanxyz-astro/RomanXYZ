# Validation

The pipeline was tested on four simulated data sets, and its reader on an I-Sim L2 file. Every number below comes from
the scripts in [`scripts/validation/`](../scripts/validation/README.md), and the
quick start shows how to reproduce them.

| set | what it tests |
|---|---|
| [1. Injection](#1-injection-test) | wavelength zero point and errors, noise arrays, flux recovery: exact truth, noisy and noiseless copies |
| [2. roman_disperser, two rolls](#2-roman_disperser-full-field-two-roll-angles) | coadd, redshifts, flux calibration and trace self-calibration on a realistic full field |
| [3. Wang et al. 2022](#3-wang-et-al-2022-hlss-simulations) | imaging, trace geometry, crowding, computing cost at HLSS density |
| [4. Kinematic lensing](#4-kinematic-lensing-sheared-rotating-disks) | whether shear and rotation can be recovered from the per-exposure 2-D products |
| [5. I-Sim L2 ASDF](#5-i-sim-l2-asdf-input) | reading the real-data format: metadata, units, WCS |

## 1. Injection test

`make_injection_sim.py`: 33 sources on SCA 9 in a regular grid, alternating point
sources and exponential disks (r_e = 0.15–0.35″). Each has an F158 magnitude of
20.5–22.5, a flat-f_λ continuum and one Gaussian emission line (σ = 3 Å, 1–6 × 10⁻¹⁶
erg s⁻¹ cm⁻², at z = 0.7–1.75 for Hα). The scene is dispersed with the roman_disperser
optical model and wavelength-dependent PSFs into six exposures dithered by up to ±6 px
(301 s, 0.6 e⁻ s⁻¹ sky, 15 e⁻ read noise). Thirty-three blank positions give
pure-noise extractions. The same exposures are written with and without noise and
reduced identically (`configs/inject.yaml`). The difference noisy − noiseless is then
pure noise, so every error array can be checked directly.

### Noise arrays

| quantity | expected | measured |
|---|---|---|
| per-exposure 2-D pixels, (noisy − noiseless)·√WHT2D-i (blanks) | σ = 1 | 1.000 |
| coadded 2-D pixels, (noisy − noiseless)·√WHT2D | σ = 1 | 1.008 |
| cross-dispersion covariance, empirical / COVX2D-i | 1 | 0.98 |
| 1-D boxcar, (noisy − noiseless)/fluxerr | σ = 1 | 1.009 |
| 1-D optimal, (noisy − noiseless)/fluxerr_opt | σ = 1 | 1.015 |

The Monte Carlo tests in `tests/test_noise.py` cover the rest: the coadd
wavelength covariance (`COVL2D`, within 10 %) and the 1-D errors for both
estimators on a tilted trace that sweeps all sub-pixel phases.

### Wavelengths

Line centroids come from a Gaussian fit to the ±2 px boxcar of `LINE2D-i`, per
exposure on the native trace sampling. For the coadd they come from the 1-D spectrum.

| quantity | result |
|---|---|
| per-exposure zero point, noiseless − true (176 line measurements) | **+0.07 Å (0.007 px)**, scatter 0.31 Å; points +0.06 Å, disks +0.08 Å; no trend with the sub-pixel phase of the source |
| coadd zero point (optimal / boxcar) | −0.07 / +0.10 Å, scatter 0.25 / 0.22 Å |
| centroid error, per exposure / coadd (median) | 2.6 Å / 0.86 Å |
| centroid pulls, peak S/N > 8: per exposure / coadd optimal / coadd boxcar | 0.93 / 0.96 / 1.07 |
| centroid pulls, peak S/N ≤ 8 (per exposure) | 1.30: the Gaussian-fit covariance underestimates errors for weak lines |
| catalog shifted by +0.5 px in y: wavelength shift / (0.5 px × dλ/dy) | 1.038 ± 0.006 |

The last row tests the law behind `wave_err_pos` and `wave_err_sys`: a position error
δy moves every wavelength of that exposure by δy·dλ/dy. The extra 4 % comes from the
field dependence of the trace solution, which moves with the assumed position.

### Flux recovery (noiseless, 1.15–1.85 µm, median over sources)

| | boxcar ±2 px | optimal | sum of all 21 rows |
|---|---|---|---|
| point sources, continuum | 0.80 | **0.94** | 0.94 |
| disks, continuum | 0.65 | **0.94** | 0.94 |
| point sources, line flux | – | 0.91 | – |
| disks, line flux | – | 0.88 | – |

The optimal estimate equals the full 2-D aperture sum for every source size. The
remaining 6 % is PSF light beyond ±10 px (1.1″). Line fluxes are a further 3–6 % lower
because the continuum filter absorbs part of the line wings.

Two bugs were found with this test and fixed:
- The optimal profile was truncated at 1σ and renormalised, which returned only the
  core flux (0.86).
- The source's own contamination model was built differently from the frame-level
  one and left a ~5 % self-residual in `CONTAM2D` for compact sources.

## 2. roman_disperser full field, two roll angles

Two 18-SCA pointings of the same field (RA 10°, Dec 0°, 301 s each) at PA 0° and
170° (`scripts/validation/rdsim/`). They were made with roman_disperser 0.15 (optical
model v0.8, orders 0/1/2, wavelength-dependent PSFs, catalog v2) and converted with
`prepare_rdsim.py` (sky, Poisson and read noise, a TAN-SIP WCS fitted to the
undispersed positions). The truth catalog serves as the direct catalog: 12,303
sources, 1,599 galaxies. Each roll is reduced alone and both together
(`configs/rdsim.yaml`), and scored with `validate_rdsim.py`.

### Coadd and cost

| | PA 0 only | PA 0 + PA 170 |
|---|---|---|
| 2-D spectra (1 / 2 / 3 exposures) | 5,316 / 9 / 0 | 4,307 / 3,134 / 16 |
| wall time, 24 workers | 1 min 34 s | 2 min 39 s (extract2d 86 s, tracecal 31 s) |
| `extract2d/` size | 4.4 GB | 9.6 GB (coadd + per-exposure cutouts) |

Per-exposure cutouts from the two rolls are aligned to 0.1 px in cross dispersion
on bright stars.

### Redshifts (galaxies; correct = |Δz|/(1+z) < 0.005)

The contamination model includes orders 0, 1 and 2 (the simulation has all three).

On the 195 galaxies covered by both rolls:

| | candidates | correct | clean | clean correct | clean purity |
|---|---|---|---|---|---|
| PA 0 alone | 32 | 14 | 19 | 14 | 0.74 |
| PA 0 + PA 170 coadd | 45 | 22 | 27 | 21 | 0.78 |

The second roll yields 50 % more correct redshifts at slightly higher purity (the
counts are small).

| full field | PA 0 | PA 0 + PA 170 |
|---|---|---|
| galaxy spectra | 334 | 465 |
| line candidates | 52 | 88 |
| `clean` candidates, fraction correct | 34, 71 % | 58, 71 % |
| flagged candidates, fraction correct | 18, 0 % | 30, 7 % |
| σ(Δz/(1+z)) of correct redshifts | 0.0004 | 0.0008 |
| completeness, true line flux > 3 × 10⁻¹⁶ erg s⁻¹ cm⁻² | 70 % | 78 % |
| completeness, 1–3 × 10⁻¹⁶ | 8 % | 13 % |

Definitions:
- A **line candidate** is a spectrum with at least one line at S/N ≥ 5 and an accepted
  redshift hypothesis.
- **Clean** means `contam_frac` < 0.3 (the contamination model attributes less than 30 % of
  the local continuum to neighbours) and line FWHM < 100 Å (the resolution is about 22 Å).
- **Purity** is the fraction of candidates whose redshift is correct.
- **Completeness** is the fraction of galaxies above a true line flux that get a correct
  redshift.

| two rolls, galaxies | candidates | correct | purity |
|---|---|---|---|
| all candidates | 88 | 43 | 0.49 |
| clean | 58 | 41 | 0.71 |
| clean, S/N ≥ 10 | 21 | 21 | **1.00** |
| clean, 5 ≤ S/N < 10 | 37 | 20 | 0.54 |
| clean, ≥ 2 lines | 38 | 28 | 0.74 |

Every wrong clean candidate has 5 ≤ S/N < 10. The S/N ≥ 5 threshold is too permissive
for this depth (one 301 s exposure per roll). An empirically calibrated S/N, as in the
SAPPHIRES matched-filter branch, is the next step. Line candidates on stars (1,081)
are excluded throughout; most are spurious features of L/T-dwarf templates.

Wrong `clean` candidates in the two-roll run (17):
- 4 are real lines of the source with the wrong identity ([OIII] taken as Hα).
- 13 are not lines of the source: low-S/N noise features and emission lines of
  overlapping neighbours.

Five of the latter have line fluxes that differ between the two rolls at p < 10⁻³,
while no correct candidate does. A per-exposure consistency test is therefore a
useful extra flag, but those five are already flagged as not clean.

**Order-0 contamination.** For 21 stars with H < 19 on SCA 9, the modelled order-0
knots land within 1 px of the simulated ones in x and y. The modelled flux is 1.17×
the simulated (10–90 %: 0.98–1.27), the expected error of a flat-f_ν spectrum.
Adding orders 0 and 2 to the model:
- flags the order-0 false lines (`contam_frac` = 1.0);
- reduces wrong `clean` candidates from 21 to 17 (two rolls), with the 41 correct ones unchanged;
- raises clean purity from 66 % to 71 %.

### Post-processing redshifts (`post`: line templates and photo-z prior)

`post.lineid` (SAPPHIRES's v2 template scorer) was run on the same two-roll 1-D
spectra, alone and with an EAZY p(z). The p(z) came from synthetic F106/F129/F158/F184
photometry (`make_rdsim_photometry.py`): the roman_disperser SEDs through the eazy-py
Roman filters, with HLWAS-like 5σ depths of 26.5/26.4/26.3/25.8. The synthetic F158
agrees with the catalog magnitude to 0.001 mag.

The four-band photo-z is coarse: NMAD of Δz/(1+z) is 0.12, 0.32 and 0.58 for
F158 < 23, 23–24.5 and 24.5–26. With no optical band, the Balmer break sits at the
blue edge of F106. That is still enough to tell Hα from [OIII] and [OII].

| galaxies (two rolls) | redshifts | correct | purity |
|---|---|---|---|
| `line_search`, all candidates | 88 | 43 | 0.49 |
| `lineid`, lines only | 77 | 43 | 0.56 |
| `lineid` + photo-z (w = 0.5) + Lyman break | 77 | 42 | 0.55 |
| lines only, `p_best` ≥ 0.8 | 25 | 18 | 0.72 |
| + photo-z, `p_best` ≥ 0.8 | 42 | 32 | 0.76 |
| `clean` and `p_best` ≥ 0.8, lines only | 18 | 18 | 1.00 |
| `clean` and `p_best` ≥ 0.8, + photo-z | 32 | 31 | **0.97** |
| for comparison: `clean`, S/N ≥ 10 (`line_search`) | 21 | 21 | 1.00 |

What the table shows:
- `lineid` finds the same number of correct redshifts as `line_search`, with 11 fewer
  wrong ones.
- Its posterior is a usable quality measure.
- The photo-z prior turns more of the 5 ≤ S/N < 10 spectra into confident
  identifications: 13 such clean spectra reach `p_best` ≥ 0.8, 12 of them correctly.
  A 97 %-pure sample is therefore 50 % larger than the S/N ≥ 10 cut.
- The prior does not add correct redshifts overall. With four bands it mainly
  sharpens or flattens the posterior.
- The anchor priors and the photo-z weight are SAPPHIRES's (NIRCam) values and have
  not been tuned on Roman simulations yet.

The placeholder learned model (`post.model`, a random forest on 344 training
galaxies) is correct for 24 % of galaxies, train and test together. It exists to
exercise the interface and the restricted-weights handling, not for science.

### Flux calibration

The continuum f_λ (1.2–1.8 µm) of galaxies with S/N > 30 and contamination < 5 %
was compared with the input SED.

| | boxcar ±2 px | optimal |
|---|---|---|
| PA 0 + PA 170 | 0.57 | 0.89 |
| PA 0 | 0.57 | 0.87 |

(118 galaxies with two rolls and 82 with one pass the cut once orders 0 and 2 are modelled.)

The catalog's half-light radii are 0.22–0.33″. The boxcar loss matches the injected
exponential disks of that size; the optimal deficit is larger than for disks
because these Sérsic profiles put more light beyond 1.1″. An earlier value of 0.77
(boxcar) came from a 17-object sample selected by the self-contamination bug of §1.

### Trace self-calibration (`tracecal_injection.py`)

A random per-SCA offset (|dx| < 2 px, |dy| < 25 px) was injected into the trace model,
and `tracecal` was run on the PA 0 data. The recovered corrections equal minus the
injected offsets:
- dx: within −0.10 ± 0.32 px;
- dy: within −1.37 ± 0.27 px (18 SCAs, ~40 calibrators each).

The dy estimator therefore carries a −1.4 px (≈ 15 Å) bias of its own, and the dy
correction is not applied by default.

## 3. Wang et al. (2022) HLSS simulations

FOV0, rolls 0 and 5, dither 0, 18 SCAs per roll (IRSA, aXeSIM). They are reduced with
the `axe_conf` trace backend (`configs/wang2022.yaml`).

### Inputs and conventions (measured)

| item | finding |
|---|---|
| MOT truth positions | 1-indexed: direct-image centroids sit at MOT − 1.05 px (MAD 0.05 px, 1006 stars) |
| header WCS | placeholder (CRPIX = 512, HST keywords), as the release notes warn; replaced by a TAN-SIP fit to the MOT pixel/sky pairs (residual 0.006 px) |
| RA/Dec sentinels | some stars carry RA/Dec = −1000; excluded from WCS fits and reference catalogs |
| F158 zero point | 26.435 AB for Kron flux in e⁻ s⁻¹ (median of 18 < H < 23 matches) |

### Imaging

- The merged catalog has 126,723 sources from roll 0 and 156,940 from both rolls. Completeness against truth is ≥ 90 % to
  H ≈ 25, 80 % at 25.5–26 and 45 % at 26–26.5.
- Kron magnitudes agree with truth to −0.05 mag median (S/N > 30).

### Trace geometry (`validate_trace.py`)

The aXe → Roman frame mapping was fitted on bright-star traces measured with a wide
(±100 px) search:
- field polynomials are evaluated at `(x+1, y+1)`;
- `dy = −dx_aXe`, `dx = +dy_aXe`.

| backend | stars | offset (median, robust rms) | slope residual |
|---|---|---|---|
| `axe_conf` | 65 | −0.041 px, 0.045 px | 2 × 10⁻⁴ |
| `optical_model` (roman_disperser v0.8) | 65 | −72 px, 155 px | 0.044 |

The Wang et al. images were made with a different trace solution from roman_disperser.
The trace backend must match the data.

### Galaxies do not follow the truth table

In this release, the dispersed galaxy spectra are not where the truth table puts them.
The stars are consistent. The evidence:
- 66 % of bright stars sit within 0.5 px of the model trace, against 8 % of 213 bright
  galaxies (`wang_star_vs_galaxy.py`).
- The brightest truth Hα emitters show no line at the predicted pixel.
- A shift search finds no more line coincidences than chance.

Redshift and line-flux validation therefore use the roman_disperser simulation
(§2). This set remains useful for imaging, trace geometry, crowding and cost.

The stars' along-dispersion offset varies by up to ~190 px across an SCA (next
subsection). The line tests above were made without that correction, so they should
be rechecked with it applied. The cross-dispersion mismatch is not explained by it.

### Wavelength zero point varies across the field (`tracecal`)

Against the conf zero point, the stars' along-dispersion offset varies by 50–190 px
across each SCA; the per-SCA robust rms about zero is 23–103 px. The reduction in
`work_wang2022` did not apply the correction (`apply_self_calibration: false`), so a
source seen at the two rolls lands at different detector positions and gets two
different wavelength errors. Its two exposures then disagree on the line wavelength.

ID 1831 shows this. One Hα-or-[O III] line sits at 1.3493 µm at roll 0 and at
1.3354 µm at roll 5, a 12.9 px split (139 Å). The coadd puts the line in twice, at
close to the [O III] 4960/5008 spacing, and the line search calls it a doublet. The
line is centred on the target's trace in both exposures (−0.06 and +0.07 px across
it), so it is not a neighbour's line.

Re-run of `tracecal` only, with the edge rejection, robust start and gate
(`scratch/session_2026-10-17/`):

| check (no truth table needed) | raw | corrected |
|---|---|---|
| same star in two exposures, dy difference (225 pairs), robust rms | 19.3 px | 5.2 px |
| bright two-roll emitters, line shift between rolls (70, cross-correlation), robust rms | 4.8 px | 1.1 px |
| the same, 5th–95th percentile | −27.8 … +24.9 px | −1.5 … +29.9 px |
| ID 1831 | −12.9 px | −3.0 px |

Remaining > 10 px shifts (11 %) are sources whose strongest line is not the same
feature in both exposures: a line in one exposure only, or a peak at the band edge.

**Re-reduction in place (2026-10-17, `apply_self_calibration: true`, roll check and
band-edge cut).** Same frames, 20 workers, 47 min, `scripts/status_summary.py`:

- **`tracecal`:** all 18 SCAs `linear`, `dx` ≤ 0.74 px; same stars in both rolls 19.6 → 5.2 px.
- **Roll check (117,243 sources):** `ok` 8,942, `shift` 3,018, `missing` 23,553,
  `offtrace` 3,081, `none` 59,746, `single` 18,903. The median |shift| is 1.5 px.
- **Line candidates:** 54,579, of which 8,388 are clean (6,994 before). None remain in the
  band-edge zone.
- **ID 1831:** one line at 1.3647 µm, roll check `ok` (3.0 px), `SIGDYSYS` 4.5 px (was 1.0).

`missing` dominates the flags here. On the self-consistent sets the check does not flag
real lines: the injection set (4 exposures per source) has 15 of 15 testable injected lines
`ok` at the injected wavelength and 33 of 33 blanks `none`, and RDSIM has 3 of 3 true emitters
`ok`. In this release, then, `missing` reflects features seen in one roll only: neighbours'
zeroth orders and lines, and galaxy spectra that already do not follow the truth table.

Before the edge rejection, SCAs 3, 15 and 18 had diverged fits (rms 95–116 px,
`dy_c0` up to +859 px). Many single-star measurements there had stopped at the ±250 px
search limit, and the clipping never converged. Applying that table would have
moved those SCAs' spectra by hundreds of pixels. With the fix, all 18 SCAs pass the gate
(rms 2.6–11.8 px), and their models follow the same pattern across the focal plane.

### Two-roll run and cost

| | roll 0 | rolls 0 + 5 |
|---|---|---|
| exposures (grism + direct) | 36 | 72 |
| 2-D spectra (1 / 2 / 3 exposures) | 93,834 | 117,233 (19,853 / 96,869 / 511) |
| wall time, 24 workers (shared node) | 7 min 15 s | 30 min 14 s (extract2d 26 min) |
| output size | 53 GB | 203 GB: `extract2d/` 175 GB, `extract1d/` 13 GB, `prepared/` 9 GB, imaging 7 GB |

About 1.5 MB per source is written for a two-exposure source (coadd planes plus
two per-exposure cutouts). `save_frames: false` removes the per-exposure part.

**Star flux calibration** (`validate_wang.py`): the mean optimal f_λ over 1.40–1.75 µm
of stars with H = 16–21 and contamination < 10 % (462 stars) is 0.92 ± 0.16 (robust
rms) of a flat-f_ν spectrum at the truth F158 magnitude. By magnitude it is 0.96
(H = 16–19), 0.86 (19–20) and 0.72 (20–21); the ±2 px boxcar gives 0.75–0.69.
Two effects contribute to the lower value for faint stars, and they have not been
separated. In this release the contamination model misplaces neighbouring galaxies.
At lower S/N, the run of positive profile rows ends earlier, so less of the wing
flux is collected. Stellar SEDs also deviate from flat f_ν, so this is a coarse check
(the robust rms is 0.16).



## 4. Kinematic lensing: sheared rotating disks

`make_kl_sim.py` simulates 40 disk galaxies on SCA 9, eight at each Hα flux of 2.5, 5,
10, 20 and 40 × 10⁻¹⁶ erg s⁻¹ cm⁻². Each galaxy:
- is a thin exponential disk with r_d = 0.3–0.5″, inclination 30–70° and random
  orientation;
- has an arctan rotation curve, v_max = 150–250 km/s and r_t = 0.4 r_d, with
  intrinsic σ_v = 30 km/s;
- is lensed by a constant shear with |g₁|, |g₂| ≤ 0.1, and has a faint continuum with
  the same morphology.

The line emission is split into 15 km/s velocity slices, and each slice is dispersed by
roman_disperser at its Doppler-shifted wavelength. There are four exposures, at roll
0° and 170° with two dithers each, of 301 s. Noisy and noiseless copies are reduced
with `configs/kl.yaml`.

`kl_fit.py` fits all exposures' `SPEC2D-i` of a galaxy jointly with a forward model
built only from the products:
- `JAC*` for sky → pixel;
- `WAVE-i` for wavelength → row;
- `t_*` for the trace Jacobian;
- the roman_disperser PSF at the line;
- the cutout's own two-pixel interpolation.

The line flux and a straight-line continuum per cutout row are solved linearly.
Starting values come from the second moments of the (sheared, PSF-blurred) image,
as a direct image would give, and the coadded line. Shear is reported as g₊ and g×
relative to each galaxy's major axis. The Tully-Fisher-like prior on v_max has 10 %
scatter.

**Precision** is the median Fisher error at the true parameters, using the `WHT2D-i`
noise:

| line flux (10⁻¹⁶) | σ(g×), 2 rolls | σ(g₊), 2 rolls + TF | σ(g×), 1 roll | σ(g₊), 1 roll + TF |
|---|---|---|---|---|
| 2.5 | 0.82 | 1.09 | 3.5 | 3.8 |
| 5 | 0.40 | 0.75 | 2.5 | 2.8 |
| 10 | 0.18 | 0.32 | 0.82 | 1.17 |
| 20 | 0.12 | 0.23 | 0.67 | 0.79 |
| 40 | 0.065 | 0.14 | 0.35 | 0.40 |

- g× comes from the kinematics alone; with or without the prior its error is the same.
- Without the prior, g₊, inclination, size and v_max are exactly degenerate (σ(g₊) > 10).
- The second roll reduces the errors by 3–5×: at the two rolls the rotation tilts the
  line image differently relative to the morphology.
- Errors scale ∝ 1/F, and should fall ∝ 1/√N with more exposures.

**Noisy fits** (two rolls + TF prior):
- χ²/dof has a median of 0.96.
- The robust width (1.48 MAD) of (g× − true)/σ is 0.92, and 0.90 without the prior.
- The tails are heavier than Gaussian (standard deviation 1.43). Large errors come
  with ±15° errors in the disk angle, along the φ–g× degeneracy, where the likelihood
  is not Gaussian.
- In the two faintest bins the fits pile up at the |g| ≤ 0.4 bounds.

**Systematics floor:** the same fits on the noiseless data, for galaxies with
F ≥ 10⁻¹⁵:

| fit | Δg× median bias / rms |
|---|---|
| two rolls | +0.001 / 0.021 |
| two rolls, without the trace Jacobian | +0.013 / 0.022 (+0.026 at 4 × 10⁻¹⁵) |
| one roll | −0.002 / 0.101 |

The floor of ~0.02 rms is a third of the statistical error of the brightest galaxies.
It comes from residual model mismatch: χ² at the true parameters is ~1 above the best
fit on noiseless data.

Two bugs in the first version of the fitter were found with this test:
- a Gaussian PSF instead of the real one;
- cutout rows rendered with the wrong pixel base where the trace crosses a pixel
  boundary.

Both are fixed in `kl_fit.py`. On the pipeline side, the test led to two additions to
the products: the per-exposure orientation keywords (`ROLL`, `PA_DISP`, `JAC*`) and the
trace Jacobian (`t_*` in `WAVE-i`).

### Fits to the kinematic stamps (`kl_fit_stamps.py`)

`stamps` was run on the same reductions, with the truth redshifts as targets. The
fits used only the 51 × 51 Hα stamps of the four exposures, read with `stamp_reader.py`.
The forward model renders the same disk directly on native pixels:
- the sky → pixel map is `(xline, yline) + M (ξ, η) + (dxdlam, dydlam) Δλ`, with
  `M = T J⁻¹`;
- the stamp's 5× PSF;
- one line flux;
- data `SCI − CONTAM − CONT` with variance `VAR + CONTAMERR² + CONTVAR`.

Starting values and scoring are those of `kl_fit.py`.

| | stamps | full 2-D spectra |
|---|---|---|
| noiseless, two rolls + TF: Δg× median / rms (F ≥ 10⁻¹⁵) | +0.000 / 0.020 | +0.001 / 0.021 |
| noiseless, without the trace Jacobian: Δg× median / rms | +0.011 / 0.031 | +0.013 / 0.022 |
| noiseless, one roll + TF: Δg× rms | 0.094 | 0.101 |
| noisy, two rolls + TF: χ²/dof median | 0.97 | 0.96 |
| noisy, two rolls + TF: Δg× median; pull width (1.48 MAD) | +0.009; 1.11 | +0.028; 0.92 |
| noisy, two rolls, no prior: pull width | 0.80 | 0.90 |
| Fisher σ(g×), two rolls, at F = 2.5 / 5 / 10 / 20 / 40 × 10⁻¹⁶ | 0.96 / 0.47 / 0.22 / 0.145 / 0.076 | 0.82 / 0.40 / 0.18 / 0.12 / 0.065 |

What the comparison shows:
- The stamps reproduce the systematics floor of the full 2-D fit.
- Without T, the stamps show the same cross-shear bias as the full 2-D fit. `M` and
  the dispersion vector therefore carry the geometry that a shear measurement needs.
- The stamp errors are 15–20 % larger. This is not information lost by cutting
  stamps. In the 2-D cutout every sample interpolates two detector pixels, which
  lowers its variance to (1−w)² + w² of the pixel's, 2/3 on average, and correlates
  neighbouring samples. A diagonal likelihood on `WHT2D-i` ignores that covariance and
  so overstates the information by about √1.5. Native-pixel stamps have independent
  pixels, and their errors are the honest ones.
- Fitting the stamps is cheap: the four 51 × 51 Hα stamps of a galaxy are 0.6 MB
  against 4 MB for its 2-D spectra. A fit takes about as long as one on the 2-D
  cutouts (3.4 min for the 160 noisy fits on 56 cores).

## 5. I-Sim L2 ASDF input

Real Roman L2 products have the format of romanisim (I-Sim) output: `roman_datamodels`
`ImageModel` files in DN s⁻¹. One roman_disperser grism exposure (SCA 9, PA 0) was
passed through romanisim's L2 path. This needs CRDS context `roman_0058`: references
from `roman_0060` on are in a newer datamodels format than romanisim's pinned
`roman_datamodels` can read. `io.read_exposure` read the file as follows:
- **Metadata**: kind `grism` (`optical_element` = `GRISM`, `exposure.type` =
  `WFI_SPECTRAL`), SCA, roll from `wcsinfo.roll_ref`, exposure time and sky centre.
  The observation identifiers were the `-999999` placeholders, so the field falls
  back to the sky position and the dither to the start time.
- **Units**: the CRDS gain reference named in the file (`roman_wfi_gain_0020`,
  median 1.84 e⁻/DN, 4096² cropped to the science array) converts the rates to e⁻ s⁻¹.
  The median science rate is 3.71 e⁻ s⁻¹.
- **WCS**: the gwcs is fitted by a TAN-SIP header that reproduces `ra_ref`/`dec_ref`
  at the reference pixel.
- **Flags**: non-finite pixels and pixels with `err ≤ 0` get `DQ & 1`.

`tests/test_core.py::test_asdf_l2_reader` covers the same path on a
`create_fake_data` model.

**Open issue (simulation chain, not the reader).** romanisim places the scene with
the CRDS distortion. roman_disperser disperses it with its own sky → SCA geometry.
The two differ by (+134, −258) px at the centre of SCA 9, and by 60–330 px across the
field. An I-Sim file built from a roman_disperser scene therefore cannot be
extracted with the roman_disperser trace model. Each half is consistent on its own,
so the end-to-end test waits for a consistent pair:
- either roman_disperser adopts the CRDS distortion;
- or a native I-Sim grism simulation is used.

CRDS `roman_0073` (2026-10-02) delivered the first WSM grism and prism `optmodel`,
`absflux`, `relflux`, `sflat` and `specpsf` references. They are a candidate trace
and sensitivity backend once their format is fixed.

### First external L2 simulation (CyVerse, F. Hervas Peters)

This test used one grism and one F106 `WfiImage` (SCA 1, roll 60°) containing 20
galaxies with only Hα at z = 1.5, without 1/f or artefact cleaning. Setup, figures
and numbers are in `test_data/cyverse_first_sims/README.md`.
- **I/O**: everything read correctly, including the CRDS gain `roman_wfi_gain_0022`.
- **Trace offset**: the Hα knots sit at a constant (−58, +42) px from the direct-image
  positions. Relative to the roman_disperser trace that is about −50 px across and
  −4 px along the dispersion. The ±10 px aperture misses it and `tracecal` cannot
  detect it.
- **After an offset fit on the knots**: the line search finds 11–12 of 20 at
  z = 1.5. The other 8–9 pick the Hα of the galaxy one grid row below, which lands
  in the trace at 1.067 µm.
- **1/f** (`romanxyz.destripe`): see §3.2 of implementation.md.

### Contamination model, artifact masking and line maps (13 Oct 2026)

**Contamination model** (implementation.md §3.6). The figure of merit is
(data − model)/σ on the pixels each model covers.

Quick-start scene (33 sources, SCA 9, both exposures), excess χ² over pure noise:

| | everywhere the model > 0.3σ | model > 2σ |
|---|---|---|
| no model | 0.45 | – |
| Gaussian, flat f_ν | 0.14 | 0.64 |
| direct-image cutout, flat f_ν | 0.22 | 1.6–1.9 |
| Gaussian, refined spectra | 0.04 | 0.09–0.13 |
| **cutout, refined spectra** (default) | **0.03** | **0.03–0.07** |

Wang+22 SCA 9, roll 0 (11,388 sources, 1,421 refined), robust scatter of (data − model)/σ:

| model brightness | Gaussian, flat | cutout, flat | cutout, refined |
|---|---|---|---|
| 1–3σ | 1.47 | 1.44 | 1.26 |
| 3–10σ | 3.50 | 3.44 | 1.73 |
| 10–100σ | 10.4 | 18.5 | 5.4 |
| > 100σ (2 % of pixels) | 92 | 119 | 122 |

What the tables show:
- The cutout helps only together with the refinement.
- Over 1–100σ the default model halves the residuals.
- The brightest star cores are worse: the direct image is sharper than the grism PSF.
- The own-model cancellation in `CONTAM2D` is exact in all variants
  (`tests/test_morphology.py`).

**Artifacts** (F. Hervas Peters' L2 test, F106).

| | detections | single-pixel detections |
|---|---|---|
| before | 359 | 302 |
| after | 54 | 2 |

All 20 galaxies were kept, with no masked pixel within 4 px of any of them.

**Line maps.**
- *Two rolls*: an elongated test galaxy seen at 0° and 170° maps back to the right sky
  position, orientation and flux (2 %; `tests/test_linemaps.py`).
- *L2 test*: the 20 galaxies have resolved Hα maps at a median S/N of 182. Over
  matched apertures, map flux / 1-D optimal line flux = 0.99 ± 0.07.

