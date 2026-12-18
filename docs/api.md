# API reference

This is the public Python interface, module by module. Names starting with `_` are
internal and may change. The algorithms are described in [implementation.md](implementation.md).

Typical use is the CLI (`romanxyz reduce …`). The functions below are for running
single pieces, for example re-extracting 1-D spectra with other settings or using the
trace model in an analysis.

```python
from romanxyz.config import load_config
from romanxyz.reduce import run_reduce

config = load_config("configs/rdsim.yaml")            # default.yaml + overlay
run_reduce(config, n_workers=8)
```

---

## `romanxyz.config`

**`load_config(*paths) -> dict`**: loads `configs/default.yaml` and deep-merges each
YAML file in `paths` over it, in order. Path-valued keys (`input_roots`, `output_root`,
`direct_catalog`, `conf_dir`, `file`, …) are resolved relative to the file they appear in.

**`deep_merge(base, override) -> dict`**: recursive dictionary merge; `override` wins.

## `romanxyz.reduce`

**`scan(config) -> dict[str, Path]`**: scans `config["input_roots"]` and writes
`manifest_all.ecsv`, `groups.ecsv` and one manifest per group. Returns
`{group_id: manifest_path}`.

**`run_reduce(config, groups=None, steps=("imaging", "grism"), overwrite=False, n_workers=None, scas=None) -> list[dict]`**:
runs the full chain for every group, or for the `groups` listed. `scas` restricts the
run to some SCAs. When `config["direct_catalog"]` is set, that catalog is copied into
`imaging/catalogs/` and the imaging chain is skipped. Returns one summary per group
with timings per step.

## `romanxyz.cli`

**`main(argv=None)`**: the `romanxyz` command. Subcommands `scan`, `reduce`,
`run-imaging-group`, `run-grism-group` (see [quickstart.md](quickstart.md#4-run)).

## `romanxyz.io`

**`read_exposure(path, wcs_from_truth=True, kind=None, asdf_options=None) -> Exposure`**: reads a rate
image (FITS `SCI/ERR/DQ` or romancal / I-Sim L2 ASDF). For Wang et al. files with
`wcs_from_truth`, the placeholder header WCS is replaced by a fit to the MOT table.
ASDF rates are converted from DN s⁻¹ to e⁻ s⁻¹ (`asdf_options`: `gain_e_per_dn`,
`crds_path`), the gwcs becomes a TAN-SIP header, and pixels with non-finite data or
`err ≤ 0` are flagged `DQ & 1`.

**`asdf_labels(model, path) -> dict`**: kind, field, roll, dither, exposure time and
sky centre of a `roman_datamodels` model (missing values `-999999` are ignored).
**`asdf_gain(model, gain=None, crds_path=None) -> ndarray`**: the gain image, from the CRDS
reference in `meta.ref_file.gain` (under `$CRDS_PATH/references/roman/wfi/`).

**`class Exposure`**: dataclass with `sci, err, dq` (arrays), `header` (holds the
celestial WCS), `meta` (dict), `path` and an optional `emline`. The properties `wcs`
(astropy WCS) and `sca` (int) are derived from it.

**`write_exposure(exposure, path, history=None) -> Path`**: writes FITS
(PRIMARY + `SCI`/`ERR`/`DQ`, plus `EMLINE` when present).

**`fit_wcs_from_truth(truth, shape=(4088, 4088), sip_degree=3) -> WCS`**: fits a TAN-SIP WCS to
the truth pixel/sky pairs (MOT positions are 1-indexed).

**`read_mot(path) -> Table`**, **`truth_catalog_path(path) -> Path | None`**,
**`valid_sky(ra, dec) -> ndarray`**, **`parse_filename(path) -> dict`**: helpers for
simulation truth tables and file-name metadata.

## `romanxyz.metadata`, `romanxyz.grouping`, `romanxyz.status`, `romanxyz.parallel`

- `find_rate_files(roots, patterns)`, `scan_rate_files(roots, patterns) -> Table`,
  `read_rate_metadata(path) -> dict`: manifest rows from headers. The columns are
  `MANIFEST_COLUMNS`.
- `assign_groups(manifest, radius_arcmin=30) -> Table`, `summarize_groups(manifest)`,
  `write_group_products(manifest, output_root) -> dict`.
- `status_row(step, input_file, output_file, status, notes) -> dict`,
  `write_status(rows, path)`, `read_status(path)`.
- `map_workers(func, tasks, n_workers=1) -> list` (order-preserving process pool),
  `default_workers()`, `limit_thread_oversubscription(threads=1)`.

## `romanxyz.imaging`

**`imaging.workflow.run_imaging_group(group_manifest, output_root, config, step="all", run=True, overwrite=False, n_workers=1) -> dict`**:
runs the steps `prepare`, `astrometry`, `catalog` and `all` for one group.

**`imaging.workflow.merge_catalogs(paths, pair_keys, match_arcsec=0.25) -> Table`**:
concatenates per-exposure catalogs and keeps the highest-S/N detection within `match_arcsec`.

**`imaging.background.background_subtract(image, config=None) -> (background, image - background)`**.

**`imaging.catalog.build_direct_catalog(sci, header, output_path, config=None, overwrite=False) -> Path`**:
SEP detection and photometry on a background-subtracted image. Columns: `ID, RA, DEC, x, y,
kron_flux, kron_fluxerr, snr, mag_ab, a, b, theta, flux_radius, segment_flux, area, src_exposure`.

**`imaging.astrometry`**:
- `detect_point_sources(sci, header, config=None) -> Table`
- `solve_astrometric_offset(cal_file, sources, ref_ra, ref_dec, plots_dir=None, config=None, plot_label=None, center=None) -> dict`
  returns `{n_detected, n_match, dRA, dDEC, dRA_err, dDEC_err, theta, theta_err, residual_rms_arcsec}` (arcsec, deg)
- `apply_wcs_correction(header, solution) -> Header`
- `reference_from_truth(truth_files, mag_max=22.0) -> Table`, `read_reference_coordinates(path)`

## `romanxyz.grism.workflow`

**`run_grism_group(group_manifest, output_root, config, step="all", run=True, overwrite=False, n_workers=1, direct_catalog=None) -> dict`**:
runs the grism chain for one group. `step` is one of `prepare, source-lists, tracecal,
contamination, extract2d, extract1d, line-search, prune, stamps, linemaps, plots, all`. Returns
`{"group_id", "dirs", "status": [status rows]}`.

**`grism_dirs(output_dir) -> dict[str, Path]`**: the output directory layout.

## `romanxyz.grism.trace`

**`build_trace_model(config: dict) -> TraceModel`**: constructs a trace model from the
`grism.trace` config section. Keys: `backend` (`optical_model` | `gdps` | `axe_conf`),
`wave_range_um`, `order`, `model_path`, `conf_dir`, `offsets_file`, `sigma_dy_pix`.

**`class TraceModel(wave_range=(0.95, 1.95), offsets=None, sigma_dy_pix=1.0)`**: the
common interface.

| method | returns |
|---|---|
| `curve(sca, x0, y0)` | `TraceCurve(dx, dy, wave)`, finely sampled, relative to `(x0, y0)`; implemented by backends |
| `trace(sca, x0, y0)` | `(dxs, dys, wavs)` on integer detector rows within `wave_range`, with offsets applied |
| `trace_extent(sca, x, y)` | blue/red end points `(xb, yb, xr, yr)` for arrays of sources |
| `dispersion(sca, x0, y0, wave_um=1.5)` | local dispersion, Å px⁻¹ |
| `sigma_dy(sca)` | 1σ along-dispersion zero-point uncertainty (px): from the `tracecal` table when one was read (`dy_sigma` / `dy_sigma_raw`), else `sigma_dy_pix` |

**`class OpticalModelTrace(model_path=None, order="1", wave_step=0.0005, **kw)`**: the
roman_disperser backend. `model_path=None` uses the delivery pinned by roman_disperser.
`curves(sca, x0, y0)` is vectorised over sources.

**`class GdpsTrace(model_path=None, order="1", wave_step=0.0005, **kw)`**: the official in-flight
GDPS optical model (optional `roman_gdps_optical_model`). `model_path=None` uses the model shipped
with the package (`GDPS_DEFAULT_MODEL`). Same interface as `OpticalModelTrace`, but it must be bound
to a grism exposure first: `for_frame(path)` / `bind_pointing(path)` (the prepared frame, or a per-frame
product such as its source list) supply the exposure's WFI_CEN pointing (`gdps_pointing(header)`, from
the `RG_*` pointing keywords) and the frame WCS; unbound calls raise `RuntimeError`.
`curves(sca, x0, y0, wave=None)` (detector positions of the bound frame) and
`sky_curves(sca, ra, dec, pointing, wave=None)` return absolute SCA positions, shape (N, n_wave),
vectorised over sources; GDPS pixels are 0-indexed, `x` = column, used unchanged.
`TraceModel.bind_pointing` is a no-op for the other backends.

**`class AxeConfTrace(conf_dir, pattern="Roman.det{sca}.*.conf", step=0.25, **kw)`**:
the aXe backend. `conf(sca)` returns the parsed beam-A keywords; `sensitivity_file(sca)`
returns the sensitivity file the conf refers to.

**`class TraceOffsets`**: per-SCA linear corrections. `TraceOffsets.read(path, apply=True)` reads
`trace_offsets.ecsv`; `rejected` and `small` SCAs get no correction, and `apply=False` keeps only
the wavelength errors. Also `get(sca, x, y) -> (dx, dy)`, the `dy_sigma` dict, and `default_sigma`.
`build_trace_model` takes `offsets_file` and `offsets_apply`.

**`read_axe_conf(path) -> dict`**.

```python
from romanxyz.grism.trace import build_trace_model
tm = build_trace_model({"backend": "optical_model"})
dxs, dys, wavs = tm.trace(9, 2044.0, 2044.0)      # SCA 9, source at the detector centre
tm.dispersion(9, 2044.0, 2044.0)                   # ~10.8 A/px
```

## `romanxyz.grism.sensitivity`

**`class Sensitivity(config=None)`**: `config["backend"]` is `optical_model` (per-SCA
roman_disperser curves; `config["order"]` = `"0"`, `"1"` or `"2"`) or `axe` (with `file`). Calling `sens(sca, wave_um)` returns
e⁻ s⁻¹ per (erg s⁻¹ cm⁻² Å⁻¹). `path(sca)` gives the curve's file.

## `romanxyz.grism.source_lists`

- **`select_extraction_sources(catalog, min_snr=0.0, max_sources=0) -> (Table, note)`**
- **`trace_coverage(trace_model, sca, x0, y0, npix=4088, edge=4, aperture=10) -> ndarray`**:
  the fraction of each source's trace that falls on the detector
- **`build_grism_source_list(header, sca, catalog, trace_model, output_path, min_coverage=0.3, npix=4088, aperture=10, x_margin=200.0, y_margin=1100.0) -> Path`**

## `romanxyz.grism.background`

- **`subtract_background(sci, median_sky=None, config=None) -> (clean_sci, notes)`**
- **`create_median_sky(arrays, sca, output_dir) -> Path`**, **`median_sky_path(output_dir, sca) -> Path`**
- **`one_over_f_subtraction(sci_data, backg_mask=None, n_channels=1)`**

## `romanxyz.grism.continuum`

**`emline_map(img, config=None) -> ndarray`**: SAPPHIRES's image-level continuum-filtered
map (`continuum.mode: image`). The default `trace` mode filters inside each cutout
instead (`extract2d.trace_continuum`).

## `romanxyz.grism.tracecal`

- **`calibrate_traces(frames, source_lists, catalog, trace_model, sensitivity, output_path, config=None) -> Table`**:
  `frames` and `source_lists` are dicts keyed by grism file. Writes and returns the
  per-SCA offsets table.
- **`select_calibrators(source_list, catalog, max_n=60, min_snr=50.0, max_flux_radius=2.5, isolation_pix=6.0, isolation_ratio=0.15) -> Table`**
- **`measure_source(image, sca, x0, y0, trace_model, sensitivity, wave_fit=(1.1, 1.8), search=250.0) -> (dx, dy, n_rows)`**: `dy` is NaN when the best shift is at the search edge
- **`solve_sca(x, y, dx, dy, max_rms_pix=15, min_keep_fraction=0.4, min_sources=3, min_apply_pix=5) -> dict`**: one SCA's field models, gate `status`, `dy_sigma`, `dy_sigma_raw`

## `romanxyz.grism.contamination`

- **`build_contamination_model(header, sca, catalog, trace_model, sensitivity, shape=(4088, 4088), zeropoint_ab=26.435, mag_limit=27.0, extra_orders=(), sed_uncertainty=0.2, with_error=False) -> ndarray | (ndarray, ndarray)`** (e⁻ s⁻¹; with `with_error`, also the 1σ map √(Σ ε_i² m_i²), see `relative_error2(catalog, sed_uncertainty)`): order 1 from `trace_model`/`sensitivity`; `extra_orders` is a list of `(trace_model, sensitivity)` pairs, e.g. for orders 0 and 2 built with `build_trace_model({"backend": "optical_model", "order": "0"})` and `Sensitivity({"backend": "optical_model", "order": "0"})`
- **`source_trace_counts(trace_model, sensitivity, sca, x0, y0, mag) -> (rows, x_centres, counts)`**
- **`deposit(model, rows, xc, counts, sigma, half=4)`**: adds a Gaussian-profile trace in place
- **`flat_fnu_flambda(mag_ab, wave_um)`**, **`cross_sigma(a, b, theta, floor=0.65)`**

**`build_contamination(header, sca, catalog, trace_model, sensitivity, shape, zeropoint_ab, mag_limit, extra_orders=(), sed_uncertainty=0.2, thumbnails=None, morph_min_snr=20, refine=None, sci=None, err=None) -> {"model", "error", "spectra"}`**:
the full model (§3.6 of implementation.md); `build_contamination_model` wraps it. Also
**`source_model(trace_model, sensitivity, sca, x0, y0, mag, sigma=None, kernel=None, coeffs=None) -> (r0, c0, local)`**
(one source on a local box), **`morphology_kernel(thumb, jac_grism) -> (K, ox, oy)`**,
**`load_thumbnails(path)`**, **`spectrum_factor(wave_um, coeffs)`**,
**`rectify_local(r0, c0, local, wave_table, aperture_len)`** and **`add_local(frame, r0, c0, local)`**.

## `romanxyz.imaging.artifacts`

**`spike_mask(img, good=None, sigma=5, max_area=4, sharpness=5, grow=1)`**,
**`recurring_hot_pixels(images, sigma=5, max_area=4, num_shot=None)`** and **`apply_mask(exposure, mask)`**.

## `romanxyz.grism.linemaps`

**`line_map(stamps, pixscale=0.055, size_arcsec=4.0) -> (map, err, nexp)`** for a list of `GrismStamp`;
**`write_line_maps(stamp_file, output_path, ...)`** and **`make_line_maps(stamps_dir, output_dir, target, cfg)`**.

## `romanxyz.grism.spec2d`

2-D product file formats (implementation.md §4.1): 1 = one file, 2 = coadd file + per-exposure sidecar.

**`open_2d(path, **fits_open_kwargs)`**: opens a product of either format (memory-mapped, lazy). Exposure extensions
`h["<PLANE>-<k>"]` of a format-2 file are built from the sidecar; they have `.data`, `.header` and `.columns` for
`WAVE-k`, and `.copy()` returns the astropy HDU.

**`exposure_trace(h, k, half_rows=3) -> dict | None`**: `wavelength, xs, ys, dq_core` (the OR of `DQ2D-k` over the
central ±`half_rows` rows, None without DQ). Format 2 reads only the coadd file.

**`exposure_header(h, k, plane="WAVE")`**: the header of `<plane>-<k>` without reading its data.

**`write_2d_product(hdul, path, version=2, compression="GZIP_2")`**: writes a product built in the one-file layout
(as `extract2d` builds it). The sidecar is written before the coadd file.

**`convert_to_v2(path) -> bool`**, **`to_v1(path) -> HDUList`**, **`sidecar_path(path)`**, **`prune_v2(path)`**.

## `romanxyz.grism.extract2d`

**`extract_2d_sources(source_lists, catalog, output_dir, config, trace_config, sens_config, target="group", overwrite=False, n_workers=1, logs_dir=None, continuum_cfg=None, zeropoint_ab=26.435, frame_info=None, sed_uncertainty=0.2) -> list[dict]`**:
extracts and coadds every source that lands on at least one frame and writes one
`spec_2d_*_comb.fits` per source, holding the individual exposures, one coadd per roll
angle and the combined coadd. `config` is a `GrismConfig`; `frame_info` maps each
grism file to `{"roll": deg}`. Returns one status dict per source.

**`roll_groups(rolls, tol_deg=0.5) -> list[list[int]]`**: exposure indices grouped by roll angle.

**`sky_orientation(header, x0, y0) -> dict`**: `{"jacobian": (dE/dx, dE/dy, dN/dx, dN/dy), "pa_disp": deg}`
at a source, from the frame WCS (arcsec px⁻¹; E towards east).

**`trace_jacobian(trace_model, sca, x0, y0, wave_um, step=2.0) -> ndarray (n, 2, 2)`**: d(trace x, y)/d(source x0, y0)
at each wavelength (the `t_*` columns of `WAVE-i`).

**`extract_2d_spec(img, wrange, x0, y0, dxs, dys, wave, img_wht, img_dq, img_line=None, aper=10, npix=4088, edge=4, img_contam=None, continuum=None, filter_continuum=True, img_contam_err=None) -> HDUList`**:
the single-frame cutout along a precomputed trace (counts). Extensions: `PRIMARY` (`X0, Y0`),
`SPEC2D, WHT2D, COVX2D, DQ2D, LINE2D, CONTAM2D, CONTAMERR2D, WAVE`. It raises `ValueError` when fewer than
21 samples are on the detector.

**`apply_sensitivity(hdul, sens_values, flux_scale=1e-17, min_relative=0.05, continuum=None)`**:
converts counts to f_λ in place (data planes, `WHT2D`, `COVX2D`). With `continuum`
(a `grism.continuum` dict), `LINE2D` is recomputed from the calibrated `SPEC2D`. This is
what the pipeline does; it calls `extract_2d_spec(..., filter_continuum=False)` first.

**`trace_continuum(spec, config=None) -> ndarray`**: the gapped running median along
wavelength in a rectified cutout.

**`position_sigma_pix(source_row, floor_pix=0.0) -> float`**: the source centroid error
(px) from the catalog `flux_radius` and `snr`.

**`source_frame_map(source_lists) -> dict`**, **`source_output_path(output_dir, target, source_id) -> Path`**.

**`prune_exposure_planes(path) -> int`**: strips the per-exposure planes (`<PLANE>-<i>`, `ALIGN_<band>`) from one
2-D product in place and keeps the coadds, the per-roll coadds (`-ROLL<r>`, `ALIGNROLL_<band>`), `STATS`, the direct
cut-outs and `WAVE-0`. Sets `PRUNED = T` and `NFRAMEHD = 0` in the primary header and returns the number of
extensions removed (0 if already pruned). In format 2 it deletes the sidecar. The `prune` step calls it for sources
without a line candidate.

**`frame_count(h)`**, **`frame_hdu(h, name, k)`**, **`frame_header(h, k)`**, **`frame_indices(h)`**: the number of
exposures, extension `<name>-<k>` (None if absent), and exposure k's metadata header (`X0, Y0, SCA, DATAPATH, ROLL,
PA_DISP, JAC*`). They work on either file format.

```python
from romanxyz.grism.spec2d import open_2d          # either format; fits.open works for format 1
h = open_2d("spec_2d_group_001_RDSIM_GRISM_ID7841_comb.fits")
for i in range(h[0].header["N_COADD"]):
    s, w = h[f"SPEC2D-{i}"].data, h[f"WAVE-{i}"].data
    print(h[f"SPEC2D-{i}"].header["DATAPATH"], w["wavelength"][[0, -1]], w["wave_err_sys"].mean())
```

## `romanxyz.grism.inject`

Synthetic sources for completeness tests, dispersed as `contamination.source_model` disperses catalogued sources
but with an arbitrary spectrum. No pipeline step; completeness drivers call these functions.

**`galaxy_image(re_pix, q=1.0, pa_deg=0.0, n_sersic=1.0, psf=None, size=None, offset=(0, 0), oversample=5) -> ndarray`**:
unit-flux Sérsic image on a sky-aligned grid, convolved with `psf`; `re_pix <= 0` gives a point source.
**`sky_thumbnail(img, pixel_arcsec, center=None) -> dict`**: the image as a `contamination.morphology_kernel` input.
**`row_flux(wave_um, continuum=None, lines=(), sigma_kms=60.0)`**: flux on each trace sample from a continuum
f_λ function and `(wave_A, flux)` lines (unresolved lines keep their flux). **`powerlaw_continuum(wave_A, mags)`**:
f_λ through AB magnitudes at pivot wavelengths.
**`dispersed_model(trace_model, sensitivity, sca, x0, y0, kernel, continuum=None, lines=(), sigma_kms=60.0, shift=(0, 0))`**:
`(r0, c0, local)`, the source's dispersed image (e⁻ s⁻¹) on a local box, or None off the model; `shift` moves it by
sub-pixel amounts. **`poisson_signal(local_rate, exptime, rng)`**: a Poisson realisation of the source's own signal.
**`OverlayPlane(base, add, mode="sum", scale=1.0)`**: reads `base + add` lazily for the index operations the extraction
uses; `mode="var"` gives `sqrt(base² + scale·max(add, 0))`, an error plane plus the injection's Poisson variance.

## `romanxyz.grism.stamps`

**`make_stamp_products(targets, frames, catalog, output_dir, cfg, target="group", overwrite=False, n_workers=1) -> list[dict]`**:
writes `stamps_<target>_ID<id>.fits` for every `{ID: z}` in `targets` that has frames
(`frames` from `extract2d.source_frame_map`, each entry with a `roll`). `cfg` is the
`grism.stamps` section plus `trace_cfg`, `sens_cfg`, `continuum`, `zeropoint_ab`,
`sed_uncertainty`, `astrometry_sigma_pix`. Returns one status dict per target.

**`stamp_targets(targets_path=None, line_candidates=None) -> {ID: z}`**: from a table with `ID, z`, or the best clean line-search candidate per ID.

**`make_stamps(source_id, z, source_row, frames, cfg) -> {"stamps": [...]}`** and
**`write_stamp_product(path, source_id, z, source_row, stamps, config=None)`**: one target.

**`line_geometry(trace_model, sca, x0, y0, lam_um, jac) -> dict | None`**: `xline, yline, T, M, dxdlam, dydlam` where the trace reaches `lam_um`.

**`native_continuum(...)`**, **`resample_psf(psf, os_in, os_out=5, size_pix=21)`**,
**`line_psf(sca, x, y, lam_um, os_out=5, size_pix=21)`** (`None` without the PSF cache),
**`quicklook(stamps, tol_deg=0.5)`**, **`cut(arr, xc, yc, half, fill=nan)`**. `STAMP_LINES` holds the vacuum rest wavelengths (Å).

## `romanxyz.stamp_reader` (standalone: numpy + astropy)

**`read_stamps(path) -> StampProduct`**: `.header` (dict), `.stamps` (list of
`GrismStamp`), `.quicklook` (list of dicts), `.lines`, `.select(line=None, roll_index=None, exposure=None)`.

**`GrismStamp`**: arrays `sci, var, dq, contam, contam_err, cont, cont_var, psf`;
`meta` (its `STAMPS` row) and `trace` (its `TRACE` rows).
- `combined(decontaminate=True, subtract_continuum=True, contam_in_variance=True, indexing="xy") -> (data, var, mask)`:
  `mask` is True for valid pixels, and invalid ones are set to data 0, var 1.
  `indexing="ij"` returns `arr[x, y]`.
- `image_pars(indexing="ij")`, `line_pixel`, `sky_to_pixel` (M), `pixel_to_sky` (J),
  `trace_jacobian` (T), `dispersion`, `predict_pixel(xi, eta, dlam_A=0)`.

```python
from stamp_reader import read_stamps      # copy src/romanxyz/stamp_reader.py anywhere
p = read_stamps("kl_group_001_KL_ID12.fits")
for st in p.select(line="Halpha"):
    data, var, mask = st.combined()          # SCI - CONTAM - CONT
    print(st.meta["roll"], st.line_pixel, st.sky_to_pixel)
```

## `romanxyz.post`

**`workflow.run_post_group(group_manifest, output_root, config, step="all", overwrite=False, n_workers=1) -> dict`**:
`step` is one of `photz, lineid, tfit, zbest, emitters, all`. `COMMON_COLUMNS` lists the leading
columns of every redshift table.

**`lineid.identify_spectrum(wave_um, flam, elam, phot=None, detect_snr=4.0, spatial_fwhm_px=None) -> LineIdResult`**:
`z, anchor, p_best, z_second, anchor_second, p_second, n_lines, gain, logpost,
prior_terms, meas_snr, flags, modes`.
**`lineid.PhotPrior(zgrid=None, pz=None, bands={}, weight=0.0, use_break=False)`** holds
the photo-z and band fluxes. **`lineid.score_redshifts(...)`** scores every redshift mode
from matched-filter arrays.

**`tfit.fit_spectrum(wave_um, flux, fluxerr, contam=None, contam_err=None, lnz=None, templates="blue_sfhz_13", poly_order=10, sys_frac=0.03, ...) -> TfitResult`**:
`z, chi2_min, chi2_poly, npix, candidates [(z, chi2)], chi2` (on the grid), `dchi2`, `chi2_red`.
**`tfit.fit_file(path, cfg=None)`**, **`tfit.run_tfit(spectra, post_dir, cfg=None, n_workers=1) -> dict`**,
**`tfit.chi2_minima(lnz, chi2, n=5, min_sep=0.01)`**, **`tfit.lnz_grid(z_min, z_max, dlnz)`**, **`tfit.load_templates(name)`**; `TFIT_DEFAULTS`.

**`photz.run_photz(photometry, out_dir, n_proc=1) -> dict`**, **`photz.fit_single_templates(flux, err, setup)`**,
**`photz.template_setup(bands, n_proc=1)`**, **`photz.load_pz(path) -> {ID: (zgrid, pz)}`**; `FILTER_NUMBER` (Roman bands → eazy filter numbers).

**`emitters.select_robust(group, cfg=None, out=None, zbest=None, strict_roll=None, n_workers=8, template_fn=None) -> Table`**:
the robust emitters (implementation.md §3.13; `cfg` keys as `EMITTER_DEFAULTS` / `post.emitters`), written to
`<group>/emitters_robust.ecsv`. **`emitters.star_flags_table(group, out=None, star_class="auto")`**,
**`emitters.exposure_snr(path, center_A)`**, **`emitters.exposure_test(ex, exp_snr, max_each=4)`**,
**`emitters.star_veto(group, t, ...)`**, **`emitters.add_tilt_flags(group, t, n_workers=8)`** (`tilted_line`).

**`lines.REST_LINES`**, **`lines.ROMAN_BANDS`**, **`lines.instrumental_sigma_A(wave_A, d_wave_A=None, spatial_fwhm_px=None)`**.

## `romanxyz.destripe`

**`destripe(img, good=None, n_channels=32, columns=False, mask_cfg=None) -> (clean, model, note)`**:
per-channel row-stripe removal with sources masked, then optionally column stripes
(direct images only). Also **`channel_edges(nx, n_channels=32)`** (0, 124, 252, …, 4088
for the Roman science array), **`stripe_mask(img, good=None, nsigma=3, npixels=10, dilate=2)`**,
**`remove_channel_stripes(img, good, n_channels)`** and **`remove_column_stripes(img, good)`**.

## `romanxyz.grism.extract1d`

**`extract_1d_spectrum(spec2d_path, output_path=None, aperture=2, recenter=True, recenter_max=3.0, min_valid_pixels=150, optimal=True, profile="direct") -> Path | None`**:
writes the boxcar and optimal spectra of a coadd product. It returns `None` when fewer
than `min_valid_pixels` bins have data. The columns are `extract1d.COLUMNS`. `profile`
picks the optimal weights: `direct` (direct-image profiles, interpolated between band
pivots), `auto` or `data`. The header carries `APCORR_OPT` and `APCORR_R`.

**`direct_profiles_by_wavelength(cubes, wave_um, n_rows, center=None, max_shift=3.0, min_snr=20.0) -> ndarray | None`**:
the optimal profile from several bands' `ALIGN` cut-outs, interpolated between their pivot
wavelengths; `None` with fewer than two usable bands.

**`psf_encircled_energy(lam_um, r_pix) -> float | ndarray`**: the grism PSF's encircled
energy within `r_pix` px at `lam_um`.

**`aperture_fraction(direct, rowpas, lo, hi, r50=2.0, r_factor=4.0, r_min=10.0, r_max=20.0) -> float`**:
the direct image's light fraction between rows `lo` and `hi`, within `total_radius(r50, ...)` px.

**`read_1d_spectrum(path) -> Table`**.

**`spatial_profile(spec2d, wht2d, n_chunks=8, min_snr=10.0, fallback_sigma=1.0, fallback_center=None) -> ndarray`**:
the optimal-extraction profile `P[row, bin]`; each column sums to 1.

**`weighted_sum(planes, weights, var, covx, covl) -> (dict, variance, cov_next)`**:
the linear combination `Σ_k c_k X_k` of each plane, with exact variance and
next-bin covariance.

**`cross_dispersion_center(spec2d, wht2d, nominal, max_shift=3.0, min_snr=5.0) -> (centre, snr)`**.

```python
from romanxyz.grism.extract1d import extract_1d_spectrum, read_1d_spectrum
p = extract_1d_spectrum("spec_2d_..._ID7841_comb.fits", "/tmp/id7841_ap3.dat", aperture=3)
t = read_1d_spectrum(p)
```

## `romanxyz.grism.line_search`

- **`aperture_correction(path, lam_um=None) -> float`**: the optimal-to-total factor of a 1-D
  product, `APCORR_OPT / psf_encircled_energy(lam_um, APCORR_R)`. Gives `APCORR_OPT` alone
  without `lam_um`, or for products written before `APCORR_R` existed.
- **`search_lines_in_file(path, min_snr=5.0, estimator="optimal") -> (solution | None, lines)`**:
  the redshift solution for one 1-D product, a dict with `z, anchor, center_A, fwhm_A,
  snr, line_flux, n_lines, partners, score, contam_frac`, and the list of detected
  lines `(centre_A, fwhm_A, snr, flux)`
- **`read_1d_spectrum(path, estimator="optimal") -> (wave_A, line_flux, err, flux, contam, cov)`**:
  falls back to the boxcar when the optimal columns are empty
- **`process_spectrum(wave, flux, error, min_snr=5.0, cov=None) -> list[(centre_A, fwhm_A, snr, flux)]`**
- **`identify_redshift(wave, flux, error, detected, partner_snr=2.0, cov=None) -> dict | None`**
- **`find_peaks`, `fit_gaussian`, `gaussian`, `window_sigma(error, cov, sl)`, `contamination_fraction(wave, total, contam, center, half_window=100.0)`**
- `LINES` (vacuum rest wavelengths, Å), `ANCHORS`, `RESOLUTION_FWHM_A`

## `romanxyz.grism.plots`

**`make_diagnostic_plot(spec2d_path, spec1d_path, output_path, direct_image=None, direct_wcs=None, solution=None, truth_z=None, aperture=2, dpi=110)`**.

## `romanxyz.grism.config`

**`build_grism_config(user: dict | None) -> GrismConfig`**: flattens the
`grism.extraction`, `grism.source_selection` and `grism.extract1d` sections into the
frozen dataclass `GrismConfig`. Fields: `wavelength_min_um, wavelength_max_um,
wavelength_step_um, trace_aperture_pix, extract1d_aperture_pix, extract1d_recenter,
extract1d_recenter_max_pix, extract1d_min_valid_pixels, min_frames, save_frames,
astrometry_sigma_pix, optimal, source_min_snr, source_max_count, source_min_coverage,
detector_npix, edge_pix, flux_scale, line_search, trace, sensitivity`.

## `romanxyz.simulation`

These helpers apply only to simulated inputs.

- **`match_catalog_to_truth(catalog, manifest, max_sep_pix=1.0) -> Table`**: attaches the Wang et al. truth (`truth_id, truth_z, truth_mag, truth_star, truth_sep_pix`)
- **`disperser_to_rate(grism_fits, sources_parquet, catalog_dir, output_dir, sky=0.6, read_noise=15.0, seed=0) -> dict`**: converts a roman_disperser SCA image into a noisy rate image with a fitted WCS
- **`truth_direct_catalog(manifest_rows, catalog_dir, zeropoint_ab=26.435, exptime_direct=141.0, sky_direct=0.25, read_noise=15.0) -> Table`**: builds a direct-image-like catalog from the roman_disperser truth, one row per source across all pointings
