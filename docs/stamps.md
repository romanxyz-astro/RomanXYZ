# Kinematic stamps: a user guide

RomanXYZ writes one file per target, `grism/stamps/stamps_<group>_ID<id>.fits`. For each
exposure and each emission line on the trace, the file holds a **51 × 51 native
detector stamp centred on the line**, with:
- the contamination and continuum models and their uncertainties;
- the PSF at the line;
- the geometry that maps a sky-plane model onto the stamp.

You do not need the full trace: a kinematic fit uses only the rows around the
line. Per-roll coadds are included for quick look.

The full layout is in [implementation.md §3.10 and §4.3](implementation.md); the
validation is in [validation.md §4](validation.md#4-kinematic-lensing-sheared-rotating-disks).

## 1. Reading

`src/romanxyz/stamp_reader.py` needs only numpy and astropy. Copy it into your
environment; it does not import RomanXYZ, so your numpy and jax pins do not matter.

```python
from stamp_reader import read_stamps

prod = read_stamps("stamps_group_001_ID12.fits")
prod.header["Z"], prod.lines                  # redshift used, lines with stamps
for st in prod.select(line="Halpha"):         # one stamp per exposure
    data, var, mask = st.combined()           # SCI - CONTAM - CONT, VAR + CONTAMERR^2 + CONTVAR
    st.meta["roll"], st.meta["roll_index"], st.meta["exposure"]
    st.psf                                    # 105 x 105, 5 samples / pixel, unit sum
```

`combined(decontaminate, subtract_continuum)` gives the four versions: with or without
the contamination model removed, and with or without the continuum removed. Its
`mask` is True for valid pixels, and invalid pixels are set to `data = 0`,
`var = 1`, ready for a masked diagonal likelihood. `indexing="ij"` returns arrays
as `arr[x, y]`, for `ImagePars(..., indexing='ij')`; the default is FITS order
`arr[y, x]`.

| plane | meaning |
|---|---|
| `sci`, `var`, `dq` | detector pixels (e⁻ s⁻¹) as reduced, their variance, flags (`dq & 1` = do not use) |
| `contam`, `contam_err` | neighbours' light (flat-f_ν model from the direct image) and its 1σ error |
| `cont`, `cont_var` | the target's continuum (running median along the trace) and its variance |
| `psf` | grism PSF at the line position and wavelength; odd size, centred on the central sample, **not** integrated over the pixel |

## 2. Forward model

A stamp pixel is a detector pixel. To first order, light from sky offset (ξ, η)
(arcsec from the catalog position; ξ east, η north) at wavelength λ_line + Δλ lands
at the stamp position

```
(x, y) = st.line_pixel + st.sky_to_pixel @ (xi, eta) + st.dispersion * dlam_A
```

- `line_pixel` is where the trace reaches λ_line = λ_rest(1 + z), in stamp pixels.
- `sky_to_pixel = M = T J⁻¹`. J is the direct image's d(ξ, η)/d(x, y)
  (`pixel_to_sky`), and T is the trace Jacobian (`trace_jacobian`). T is close to the
  identity but not equal to it: t_yy ≈ 1.04, with off-diagonal terms of about −0.02.
  Leaving T out biases the cross shear by about +0.011 (validation.md §4).
- `dispersion = (dx/dλ, dy/dλ)` in px Å⁻¹. A velocity v shifts the light by
  `dispersion * λ_line * v / c`.

`st.predict_pixel(xi, eta, dlam_A)` evaluates this map. The `TRACE` table
(`st.trace`) has the wavelength, trace centre and T for every stamp row, if you need
more than the linear map.

**Rendering recipe** (`scripts/validation/kl_fit_stamps.py` is a complete example):
1. Evaluate the sheared disk's surface brightness and line-of-sight velocity on a
   sky grid.
2. Map every grid point to the stamp with the expression above.
3. Deposit the points on a grid oversampled 5× (sample s ↔ pixel (s + 0.5)/5 − 0.5).
4. Convolve with `st.psf`. It is odd and centred, so `fftconvolve(mode="same")`
   introduces no shift.
5. Sum 5 × 5 blocks to get pixels; this integrates over the pixel.
6. Multiply by `st.meta["sens"]` (e⁻ s⁻¹ per erg s⁻¹ cm⁻² Å⁻¹ at the line) to tie
   all exposures to one line flux.

With galsim, `galsim.InterpolatedImage(galsim.Image(st.psf, scale=0.11 / 5))` is the
pixel-free PSF; draw with the default method, which adds the pixel. Remember that the
stamp axes are **detector** axes. Each exposure's sky orientation enters only through
M: rolls differ by `st.meta["pa_disp"]`, the position angle of detector +y east of
north.

## 3. Uncertainties

| term | nature | suggested use |
|---|---|---|
| `var` | pixel noise; independent between pixels (no resampling) | diagonal likelihood |
| `contam_err` | systematic: the flat-f_ν assumption (20 %) and the neighbour's flux error, fully correlated along a neighbour's trace and between exposures | add `contam_err²` to `var` (the default in `combined`), or fit a free scale on `contam` per exposure |
| `cont_var` | the variance of a running median of 51 samples, correlated along the trace | small (≈ 3 % of `var`); add it, or fit the continuum yourself from `sci − contam` (per-row offsets) |

The continuum is measured on `SCI − CONTAM`, so `combined(decontaminate=False,
subtract_continuum=True)` leaves the neighbours' light in. Rows within ±20 of the line
(`grism.stamps.continuum_mask_rows`) are masked when the continuum is filtered, and the
continuum there is interpolated from both sides. Without this, the running median
absorbed the wings of spatially extended lines and removed up to half of the line flux.
Off-line pixels of `SCI − CONTAM − CONT` now average +0.01σ. For the best accuracy, fit a
per-row continuum as a nuisance term and compare the two (test 6 below).

## 4. Conventions, mapped to kl_pipe

| quantity | RomanXYZ product | kl_pipe |
|---|---|---|
| sky axes | ξ east, η north (arcsec) | model plane (x, y) = (ξ, η) |
| disk angle | φ, counter-clockwise from +ξ | `theta_int` (astronomical PA = 90° − φ) |
| shear | g₁, g₂ on the (ξ, η) axes | `g1`, `g2` (same axes and signs) |
| stamp axes | detector (x, y), FITS order `arr[y, x]` | `ImagePars(shape=(nx, ny), indexing='ij')`; use `combined(indexing="ij")` and `st.image_pars()` |
| mask | `True` = valid | same |
| PSF | 5× oversampled, odd, pixel-free | galsim `InterpolatedImage` (odd oversampling) |
| units | e⁻ s⁻¹ per pixel; `sens` converts a line flux | – |

kl_pipe's `render(..., 'grism')` is not implemented yet. A grism likelihood takes the
stamps above and the map of §2 per exposure. kl_pipe images are sky-aligned; ours are
not, so the sky → pixel map belongs in the grism renderer, not in `ImagePars`.

## 5. Tests worth running in a kinematics pipeline

1. **Handedness**: inject a disk with g₁ only, then with g₂ only, at both rolls; the
   recovered sign must match. Getting `M` transposed or sign-flipped shows up here
   first.
2. **Geometry round trip**: for a point at (ξ, η) and Δλ, `predict_pixel` must agree
   with a direct evaluation of the WCS plus the trace to < 0.02 px
   (`tests/test_stampmod.py` does this for a rotated WCS).
3. **Stamp = detector**: the stamp pixels must equal the prepared frame's pixels
   (checked for all 160 test stamps).
4. **Injection–recovery**: on the RomanXYZ KL simulation
   (`scripts/validation/make_kl_sim.py`, 40 sheared disks, 2 rolls × 2 dithers), the
   noiseless Δg× bias should be < 0.3σ. Ours is +0.000, with rms 0.020.
5. **Noise pulls**: the χ²/dof of noisy fits should be ≈ 1 (ours 0.97), and the
   width of (g − g_true)/σ_Fisher should be ≈ 1 (ours 1.1).
6. **Continuum**: subtract `cont`, or fit a per-row continuum instead; the shear must
   not change beyond the noise.
7. **Contamination**: refit with `contam` scaled by 0.8 and 1.2, or with a free scale;
   look for shifts larger than the error in targets with bright neighbours.
8. **Wavelength zero point**: shift λ_line by ±1 px (`wave_err_sys` in `st.trace`);
   g× must be insensitive, since the systemic redshift is a fit parameter.
9. **One roll vs two**: errors should drop 3–5× with the second roll
   (validation.md §4).

## 6. Data policy

Products made with a restricted (commissioning-based) trace model have `RESTRICT = T`
in the primary header (`prod.header["RESTRICT"]`). They must stay on the machine where
the restricted data live and must not be shared. Products of the public model carry no
such keyword.
