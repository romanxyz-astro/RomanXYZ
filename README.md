# RomanXYZ

**Mapping the three-dimensional Universe with Roman grism spectroscopy**

A community-developed open-source toolkit for Roman WFI grism data.

RomanXYZ reduces Nancy Grace Roman Space Telescope Wide Field Instrument (WFI)
slitless spectroscopy taken with the G150 grism. It starts from count-rate (L2)
images and produces:

- source catalogs from the matching direct images,
- flux-calibrated 2-D spectra for every catalogued source at three levels: each
  exposure, a coadd per roll angle, and the combined coadd. Exposures carry their sky
  orientation and trace Jacobian for kinematic fits,
- 1-D spectra with both boxcar and optimal extraction, a contamination estimate with
  its uncertainty, and exact error and covariance propagation,
- per-exposure wavelength uncertainties (trace zero point and source position),
- emission-line redshifts and diagnostic plots, and redshift posteriors from a
  constrained line-template fit with an optional EAZY photo-z prior (post-processing),
- emission-line maps on the sky for every target (all exposures combined),
- a grizli-style contamination model (dispersed direct-image cutouts, refined spectra
  of bright neighbours) with its uncertainty,
- kinematic stamps: native-pixel cutouts centred on each emission line in
  every exposure, with contamination and continuum models, the PSF and the sky →
  pixel geometry, plus a standalone reader.

The step sequence, products and CLI follow the JWST/NIRCam WFSS reduction written for
the SAPPHIRES survey. Spectral traces and sensitivities come from the
[`roman_disperser`](https://github.com/roman-grs-pit/roman_disperser) optical model, or
from aXe configuration files for the Wang et al. (2022) simulations. For flight data,
traces come from the official in-flight WFI grism optical model of the Roman SSC
([`GDPS_optical_model`](https://github.com/RomanSpaceTelescope/GDPS_optical_model);
`pixi run -e gdps ...`, `configs/flight.yaml`); the CRDS deliveries
(https://roman-crds.stsci.edu/) are the authoritative model files. Please contact the
developers if you would like to test and run the code with our internal optical model.

> **Status:** v0.2.0. Validated on simulations and used on the public Roman
> commissioning grism data (EDF-N). Interfaces and product formats may still change.
> See the [flight-data caveats](docs/implementation.md#flight-data-caveats).

## Documentation

- [docs/quickstart.md](docs/quickstart.md): install, real and simulated test data, running, reading products
- [docs/implementation.md](docs/implementation.md): algorithms, data products, noise model, wavelength uncertainties, configuration keys
- [docs/api.md](docs/api.md): Python API
- [docs/validation.md](docs/validation.md): results on the injection, roman_disperser and Wang et al. simulations
- [docs/stamps.md](docs/stamps.md): the kinematic stamps, for kinematics pipelines

## Quick start

Reduce one detector of public Roman grism data (EDF-N, ~2 GB from MAST):

```bash
pixi install -e gdps && pixi run -e gdps fetch-refdata
pixi run -e gdps python examples/flight_one_sca/get_one_sca.py
pixi run -e gdps romanxyz reduce --config configs/flight.yaml --config examples/flight_one_sca/one_sca.yaml --n-workers 8
```

[examples/flight_one_sca](examples/flight_one_sca/README.md) downloads three G150
exposures of one detector and the F106/F158/F184 images over it, and the reduction
writes the source catalogue, 2-D and 1-D spectra, emission lines and redshifts.

Or on a simulated detector (~400 MB of roman_disperser catalog and PSFs):

```bash
pixi install && pixi run fetch-refdata && pixi run test
pixi run fetch-simdata --sca 9 && pixi run python examples/quickstart/run_quickstart.py   # ~1 min, one SCA
```

[examples/quickstart](examples/quickstart/README.md) simulates one detector at two roll
angles (grism + direct images), runs the whole chain step by step, and plots the
direct image, dispersed frames, 2-D and 1-D spectra and redshifts of the result.

Larger tests:

```bash
pixi run python scripts/validation/make_injection_sim.py ../test_data/inject
pixi run romanxyz reduce --config configs/inject.yaml --n-workers 8
```

`romanxyz reduce` runs `scan → group → imaging (prepare, astrometry, catalog) → grism
(prepare, source-lists, tracecal, contamination, extract2d, extract1d, line-search,
plots)`. Every step writes an ECSV status table and is skipped on re-runs unless
`--overwrite` is given.

## Layout

```
RomanXYZ/
├── configs/          default.yaml + overlays (flight, inject, rdsim, wang2022, kl)
├── src/romanxyz/
│   ├── cli.py, reduce.py, config.py
│   ├── io.py                  rate-image readers (FITS, romancal / I-Sim L2 ASDF), WCS from truth tables
│   ├── stamp_reader.py           standalone reader of the kinematic stamp products (numpy + astropy)
│   ├── metadata.py, grouping.py, status.py, parallel.py, destripe.py
│   ├── simulation.py          truth matching; roman_disperser → rate-image adapter
│   ├── imaging/               background, astrometry, SEP catalog, mosaics, cut-outs
│   ├── post/                  line-template redshifts (lineid), EAZY photo-z, template fits, z_best
│   ├── products/              product folder: emitters, VI pages, overview mosaic
│   └── grism/                 trace, tracecal, sensitivity, background, continuum,
│                              contamination, source_lists, extract2d, spec2d (2-D product files),
│                              extract1d, line_search, stamps, linemaps, plots, workflow
├── examples/         flight_one_sca/: one detector of public flight data; quickstart/: one-SCA simulation (outputs git-ignored)
├── scripts/
│   ├── prepare_rdsim.py       roman_disperser pointings → rate images + truth catalog
│   ├── convert_2d_v2.py       2-D products to file format v2
│   └── validation/            injection simulation and scoring scripts
├── docs/
├── tests/
├── roman_disperser_data.lock   pinned roman_disperser reference-data versions
└── LICENSE                     MIT
```

## Conventions

- Pixel coordinates are 0-indexed NumPy positions (`x` = column). Roman disperses along +y.
- Spectra are f_λ in units of 10⁻¹⁷ erg s⁻¹ cm⁻² Å⁻¹; wavelengths are in µm.
- The 2-D extraction half-width is 10 px (1.1″). The 1-D boxcar is ±2 px around the re-centred trace; the optimal extraction uses the full 2-D aperture.

## Roadmap

- Official in-flight calibration: the GDPS optical model is the `gdps` trace backend; next, its
  absolute flux calibration and new CRDS deliveries.
- WISE and Spitzer/IRAC photometry.
- STPSF point-spread functions for the mosaics.
- Prism mode.
- A joint contamination fit over all roll angles.
- Fixes for the [flight-data caveats](docs/implementation.md#flight-data-caveats).

## Acknowledging RomanXYZ

If you use RomanXYZ or its data products, please cite the RomanXYZ pipeline paper (Zhu, Yue, Ding et al. 2026, [arXiv:2612.27364](https://arxiv.org/abs/2612.27364);
see [CITATION.cff](CITATION.cff)) and consider including the following statement:

> This work made use of RomanXYZ, a pipeline for Roman grism spectroscopy developed by Y. Zhu, M. Yue, J. Ding, et al.
> We thank the RomanXYZ team for developing RomanXYZ and making it publicly available.

Contributions to RomanXYZ are summarized in [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

## License

MIT; see [LICENSE](LICENSE).
