# Flight-data quick start: one detector of public Roman grism data

Reduce one detector (SCA02) of real Roman WFI G150 grism data, from the public MAST
Level-2 files to 2-D/1-D spectra, emission-line candidates and redshifts, with three
commands from the repository root:

```bash
pixi install -e gdps && pixi run -e gdps fetch-refdata
pixi run -e gdps python examples/flight_one_sca/get_one_sca.py
pixi run -e gdps romanxyz reduce --config configs/flight.yaml --config examples/flight_one_sca/one_sca.yaml --n-workers 8
```

The `gdps` environment adds the official in-flight WFI grism optical model of the
Roman SSC ([`GDPS_optical_model`](https://github.com/RomanSpaceTelescope/GDPS_optical_model))
to RomanXYZ; `fetch-refdata` gets the sensitivity curves (~2 MB). Please contact the
developers if you would like to test and run the code with our internal optical model.

## What `get_one_sca.py` downloads (2.0 GB, anonymous; ~4 min)

| what | source | size |
|---|---|---|
| SCA02 of three 298 s G150 exposures of J269+65 (EDF-N, program 1012, one roll) | MAST, `*_cal.asdf` | 3 × 216 MB |
| the F106, F158 and F184 images that overlap it (SCAs 07 and 16 of the imaging visit) | MAST, `*_cal.asdf` | 6 × 207 MB |
| the three gain references the files name (DN s⁻¹ → e⁻ s⁻¹) | [CRDS](https://roman-crds.stsci.edu/) | 3 × 68 MB |

Everything goes to `examples/flight_one_sca/data/`. To keep the data on another disk,
give a directory: `get_one_sca.py /big/disk/roman_one_sca`; the files go there and
`examples/flight_one_sca/data` becomes a link to it. Re-running skips files that are
already complete. MAST serves romancal 1.2 products, which need `roman_datamodels`
≥ 1.2 (pinned in `pixi.toml`).

## What `reduce` does

`one_sca.yaml` is layered on the flight overlay `configs/flight.yaml` and only sets the
paths (relative to its own folder) and turns off the full-spectrum template fits, which
need the optional `post` environment. The run

- groups the nine exposures into one field (`group_001_sky000`);
- **imaging:** sky and 1/f-stripe removal, hot pixels and cosmic-ray spikes, a north-up
  mosaic per band, and a multi-band source catalogue detected on a deep stack with
  forced photometry in F106, F158 and F184. The astrometric step is off: the L2 WCS of
  these files already agrees with Gaia DR3 to < 0.01″ (solved with 94–103 stars per
  image, rotation < 0.001°), so `get_one_sca.py` does not fetch a Gaia catalogue;
- **grism:** sky, 1/f and artifacts; traces from the GDPS in-flight model with the
  exposures' pointing; the trace self-calibration (`tracecal`) on bright stars, which
  removes the per-exposure pointing offsets; contamination model; 2-D and 1-D
  extraction of every catalogued source; emission-line search; plots;
- **post:** line-template redshifts (`lineid`), one adopted redshift per source and the
  robust emission-line galaxies;
- writes the product folder `output/products_v0.2/group_001_sky000/`.

With `--n-workers 8` the run takes about 7 minutes (imaging 1 min, grism 4 min,
products 2.5 min on a 64-core Linux server) and up to 14 GB of memory in all (4 GB in
the largest process); the outputs take 7.9 GB. On a smaller machine use fewer workers
(memory scales with them). Write the outputs elsewhere with `--output-root DIR`.

## Outputs (git-ignored)

```
examples/flight_one_sca/output/
├── manifest_all.ecsv, groups.ecsv, group_manifests/
├── group_001_sky000/
│   ├── imaging/   prepared/, mosaics/, catalogs/direct_catalog.ecsv
│   ├── grism/     prepared/, source_lists/, tracecal/trace_offsets.ecsv,
│   │              extract2d/spec2d.zarr, extract1d/spec1d.parquet (all sources, one store each),
│   │              line_search/line_candidates.ecsv, plots/
│   ├── post/      redshifts_lineid.ecsv, redshifts_best.ecsv
│   └── emitters_robust.ecsv
└── products_v0.2/group_001_sky000/
    ├── catalogs/  spec_catalog.ecsv, emitters_robust.ecsv, emission_lines.ecsv, line_candidates.ecsv, ...
    ├── spectra/   2d/spec_2d_*_comb.fits (+ _exp.fits), 1d/spec_1d_*_comb.dat: one file per source
    ├── imaging/   F106/F158/F184 mosaics (ASDF + PNG), rgb_mosaic.png, overview.png
    ├── vi/        vi_*.png: direct image, per-exposure and coadded 2-D spectra, 1-D spectrum
    └── README.md  every file explained
```

Expected results (tested 2026-12-17; small run-to-run differences are normal):

- **catalogue:** ~6,700 sources over the F106/F158/F184 footprint (deep stack);
  ~2,000 pass the extraction cut (S/N ≥ 10, detected again in another image) and
  ~1,300 of them fall on SCA02: that many 2-D and 1-D spectra;
- **trace self-calibration:** SCA02 measured on ~134 of ~146 bright stars
  (`grism/tracecal/trace_offsets.ecsv`, status `small`: the GDPS model needs no
  field-dependent correction on this detector). Each exposure gets a constant pointing
  offset from ~45 stars (`trace_offsets_frames.ecsv`): dx = +0.3 to +0.5 px across and
  dy ≈ −1.2 px along the dispersion, applied to every trace;
- **emission lines:** ~1,700 line candidates in ~700 sources at S/N ≥ 5, ~760 adopted
  redshifts, and 15 robust emission-line galaxies, e.g. Hα at z = 0.935 (S/N 48),
  z = 1.586 (Hα S/N 30 with [OIII] and Hβ), z = 1.263 (Hα S/N 27 with [OIII]) and
  [OIII] + Hα at z = 1.652. All three exposures share one roll angle, so there is no
  roll-to-roll check: inspect the VI pages before using a line.

How to read the spectra and the other products: [docs/quickstart.md](../../docs/quickstart.md#5-outputs).
