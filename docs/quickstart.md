# Quick start

This guide installs RomanXYZ and reduces one detector of public Roman grism data, from
the MAST Level-2 files to spectra and redshifts. Simulated test sets follow in §3. The
algorithms are described in [implementation.md](implementation.md), the Python
interface in [api.md](api.md) and the validation results in [validation.md](validation.md).

## 1. Install

RomanXYZ uses [pixi](https://pixi.sh) for its environment:

```bash
git clone <this repository> RomanXYZ && cd RomanXYZ
pixi install -e gdps              # RomanXYZ + roman_disperser + the official in-flight optical model
pixi run -e gdps fetch-refdata    # roman_disperser optical model + sensitivity curves (~2 MB) -> data/roman_disperser/
pixi run -e gdps test
```

The `gdps` environment is the default one plus the official in-flight WFI grism optical
model of the Roman SSC grism pipeline
([`GDPS_optical_model`](https://github.com/RomanSpaceTelescope/GDPS_optical_model), pinned
commit), which flight data need (§2). The simulations (§3) need only the default
environment: `pixi install`, and the commands without `-e gdps`.

The pre-flight trace model and the sensitivity curves come from
[`roman_disperser`](https://github.com/roman-grs-pit/roman_disperser). `pixi.toml`
installs it from GitHub, pinned to the 0.15.0 release commit. Its reference data
are pinned separately in `roman_disperser_data.lock`. The environment sets
`ROMAN_DISPERSER_DATA=data/roman_disperser`, where `fetch-refdata` puts them; `data/` is
git-ignored.

The simulation scripts also need the source catalog and the PSF caches:

```bash
pixi run fetch-simdata --sca 9     # catalog (155 MB) + order-0/1 PSFs for SCA 9 (240 MB); omit --sca for all 18 (4.4 GB)
```

Post-processing with EAZY photometric redshifts, full-spectrum template fits and the
placeholder spectral model need an optional environment:

```bash
pixi install -e post            # adds eazy-py and scikit-learn
pixi run -e post fetch-eazy     # eazy-py templates and filter curves (~220 MB, incl. the Roman WFI filters)
```

The reduction and line-template redshifts (`post.lineid`) do not need it.

With pip instead of pixi: `pip install -e ".[asdf,gdps]"`. To work on roman_disperser
itself, point the dependency at a local checkout in `pixi.toml`:
`roman_disperser = { path = "../roman_disperser", editable = true }`.

## 2. Real data: one detector of public flight data

```bash
pixi run -e gdps python examples/flight_one_sca/get_one_sca.py      # 2.0 GB from MAST + CRDS, anonymous, ~4 min
pixi run -e gdps romanxyz reduce --config configs/flight.yaml --config examples/flight_one_sca/one_sca.yaml --n-workers 8
```

`get_one_sca.py` downloads detector SCA02 of three 298 s G150 exposures of the EDF-N
field J269+65 (program 1012), the six F106, F158 and F184 images that overlap it, and the
three CRDS gain references the files name, into `examples/flight_one_sca/data/`
(`get_one_sca.py DIR` puts them in DIR and links `data/` to it). `reduce` writes
`examples/flight_one_sca/output/` (or `--output-root DIR`): a multi-band source catalogue,
mosaics, the trace self-calibration, the 2-D and 1-D spectra of every catalogued source
above S/N 10, emission-line candidates, line-template redshifts and the product folder
(§5). With 8 workers it takes about 7 minutes and up to 14 GB of memory, and writes
7.9 GB. See [examples/flight_one_sca/README.md](../examples/flight_one_sca/README.md) for
what each step does and the expected results.

### Your own flight data

`configs/flight.yaml` is the overlay for real Roman WFI grism data (romancal L2
`*_cal.asdf`): copy it, or add a small overlay like `examples/flight_one_sca/one_sca.yaml`
with `input_roots` and `output_root`, and run it as above (paths in a config are
relative to the config file).

- **Traces.** `configs/flight.yaml` selects the in-flight model (`grism.trace.backend:
  gdps`); `grism.trace.model_path` takes a newer GDPS `optmodel` YAML, by default the one
  shipped with the package. The CRDS deliveries (https://roman-crds.stsci.edu/) are the
  authoritative model files. GDPS places each trace from the source's sky position and
  the exposure's pointing, which `prepare` copies from the L2 metadata into the prepared
  frames (re-run `prepare` with `--overwrite` on frames prepared by an older version).
  Keep `tracecal` on: per-exposure pointing offsets of up to ~3 px remain with any model
  (implementation.md §3.4). The sensitivity curves still come from roman_disperser
  (`fetch-refdata`). Please contact the developers if you would like to test and run
  the code with our internal optical model.
- **Gains.** L2 rates are converted from DN s⁻¹ to e⁻ s⁻¹ with the CRDS gain reference
  named in each file (`meta.ref_file.gain`). RomanXYZ reads it from a local CRDS tree
  (`asdf.crds_path`, default `$CRDS_PATH`) and does not download it. Fetch it once with
  the `crds` tools (or as `get_one_sca.py` does), or set `asdf.gain_e_per_dn`:

  ```bash
  export CRDS_PATH=$HOME/crds_cache CRDS_SERVER_URL=https://roman-crds.stsci.edu
  crds sync --files roman_wfi_gain_0059.asdf      # the files named in your data
  ```

- **Astrometry.** Set `imaging.astrometry.reference_catalog` to an ECSV/FITS table with
  `ra`, `dec` of Gaia stars over the field, or `imaging.astrometry.enabled: false` to keep
  the L2 WCS (the example does: there it agrees with Gaia DR3 to < 0.01″).
- **Full-spectrum template redshifts** (`post.tfit`, on in `configs/flight.yaml`) need
  the `post` environment; the example turns them off.

## 3. Simulated data

Every command below is run from the `RomanXYZ/` directory with `pixi run`. The
shipped configurations assume this layout (paths in a config are relative to the
config file):

```
workspace/
├── RomanXYZ/          this repository
├── roman_disperser/     only needed to regenerate the full-field simulation (3c)
├── test_data/           inputs (not in git)
└── work_*/              outputs, one directory per configuration
```

### a) One-minute example

```bash
pixi run fetch-simdata --sca 9
pixi run python examples/quickstart/run_quickstart.py
```

This simulates SCA 9 at two roll angles, with a grism exposure and an F158 direct
image at each. It then runs every imaging and grism step one at a time, printing what
each step wrote, and saves `examples/quickstart/output/quickstart_summary.png`. All
output stays in `examples/quickstart/output/`, which git ignores. See
[examples/quickstart/README.md](../examples/quickstart/README.md).

### b) Injection test (small, ~2 min to make)

Thirty-three point sources and exponential disks, each with a flat continuum and one
emission line of known wavelength and flux, dispersed with roman_disperser into six
dithered exposures of SCA 9. Both noisy and noiseless rate images are written.

```bash
pixi run python scripts/validation/make_injection_sim.py ../test_data/inject --sca 9 --n-exp 6
```

### c) roman_disperser full-field simulation (18 SCAs, two roll angles)

The image builder is a script in the roman_disperser repository, not part of the
installed package, so this step needs a checkout (`git clone
https://github.com/roman-grs-pit/roman_disperser.git ../roman_disperser`, then
`pixi install && pixi run fetch-refdata` there).

```bash
cd ../roman_disperser
pixi run python scripts/build_dispersed_image.py \
    --config ../RomanXYZ/scripts/validation/rdsim/config_pa000.yaml \
    --pointings ../RomanXYZ/scripts/validation/rdsim/pointings_pa000.ecsv
pixi run python scripts/build_dispersed_image.py \
    --config ../RomanXYZ/scripts/validation/rdsim/config_pa170.yaml \
    --pointings ../RomanXYZ/scripts/validation/rdsim/pointings_pa170.ecsv
cd ../RomanXYZ
pixi run python scripts/prepare_rdsim.py ../test_data/rdsim \
    ../test_data/rdsim/output/pointings_pa000_001.001.001.001.001.001 \
    ../test_data/rdsim/output/pointings_pa170_001.001.001.001.001.002
```

`prepare_rdsim.py` adds sky (0.6 e⁻ s⁻¹), Poisson and read noise (15 e⁻), fits a
TAN-SIP WCS to the model's undispersed positions and writes one truth catalog that is
used as the direct-image catalog. Each SCA takes about 2 minutes per roll on a CPU.

### d) Kinematic-lensing test (40 sheared rotating disks, two rolls; ~10 min)

```bash
pixi run python scripts/validation/make_kl_sim.py ../test_data/kl --n-gal 40
pixi run romanxyz reduce --config configs/kl.yaml
pixi run python scripts/validation/kl_fit.py ../work_kl/noisy/group_001_KL ../test_data/kl/truth.ecsv --out ../work_kl/fit
pixi run python scripts/validation/kl_fit_stamps.py ../work_kl/noisy/group_001_KL ../test_data/kl/truth.ecsv --out ../work_kl/fit_stamps
```

`configs/kl.yaml` turns on the kinematic stamps (`grism.stamps`), with the truth table as
the target list. To redo only that step:
`pixi run romanxyz run-grism-group --config configs/kl.yaml --manifest ../work_kl/noisy/group_manifests/group_001_KL.ecsv --step stamps --overwrite`.
`kl_fit.py` fits the per-exposure 2-D spectra and `kl_fit_stamps.py` fits the stamps.

### e) Wang et al. (2022) HLSS simulations (IRSA)

Grism and F158 direct images with truth tables, 0.4 GB per image:

```bash
B=https://irsa.ipac.caltech.edu/data/theory/Roman/Wang2022a/products
mkdir -p ../test_data/wang2022a && cd ../test_data/wang2022a
for roll in 0 5; do for s in $(seq 1 18); do
  d=FOV0/roll_${roll}/dither_0x_0y/SCA$s; mkdir -p $d
  for f in GRS_FOV0_roll${roll}_dx0_dy0_SCA${s}_slitless_final.fits \
           GRS_FOV0_roll${roll}_dx0_dy0_SCA${s}_direct_final.fits \
           MOT_SCA${s}_roll_${roll}_dither_0x_0y_cut_zcut.txt; do
    curl -sSf --retry 5 -C - -o $d/$f $B/$d/$f
  done
done; done
mkdir -p configuration
for f in $(seq -f "Roman.det%g.07242020.conf" 1 18) sens_0720_2020.fits; do
  curl -sSf --retry 5 -o configuration/$f $B/configuration/$f
done
cd ../../RomanXYZ
```

The header WCS of these files is a placeholder; RomanXYZ fits one to the truth
table (`simulation.wcs_from_truth: true`). Use the `axe_conf` trace backend with this
set (`configs/wang2022.yaml`): its traces were made with the aXe configuration, not
with the roman_disperser optical model.

## 4. Run

```bash
pixi run romanxyz reduce --config configs/inject.yaml --n-workers 8          # noisy injection set
pixi run romanxyz reduce --config configs/inject.yaml \
    --input-root ../test_data/inject/noiseless --output-root ../work_inject/noiseless
pixi run romanxyz reduce --config configs/rdsim.yaml --n-workers 24
pixi run romanxyz reduce --config configs/wang2022.yaml --n-workers 24
```

`reduce` scans the input roots, groups exposures by field, and runs the imaging steps
(`prepare`, `astrometry`, `catalog`) and the grism steps (`prepare`, `source-lists`,
`tracecal`, `contamination`, `extract2d`, `extract1d`, `line-search`, `plots`) for
each group. A step whose status table says it completed is skipped unless
`--overwrite` is given. When a configuration supplies `direct_catalog`, the imaging
steps are replaced by that catalog.

Post-processing (redshifts from line templates, with an optional photo-z prior):

```bash
pixi run romanxyz run-post-group --config configs/rdsim.yaml \
    --manifest ../work_rdsim/group_manifests/group_001_RDSIM.ecsv --step lineid
pixi run -e post romanxyz run-post-group --config configs/rdsim.yaml --config my_photz.yaml \
    --manifest ../work_rdsim/group_manifests/group_001_RDSIM.ecsv       # with post.photz.enabled + photz_catalog
```

`scripts/validation/make_rdsim_photometry.py` makes a synthetic F106/F129/F158/F184
photometry table for the roman_disperser simulation.

Single steps of one group:

```bash
pixi run romanxyz run-grism-group --config configs/rdsim.yaml \
    --manifest ../work_rdsim/group_manifests/group_001_RDSIM.ecsv --step extract1d --overwrite
```

Options: `--config` (repeatable; overlays are deep-merged onto `configs/default.yaml`),
`--input-root`, `--output-root`, `--n-workers`, `--groups`, `--scas` (restrict to some
SCAs for a quick test), `--overwrite`.

## 5. Outputs

```
work_rdsim/
├── manifest_all.ecsv, groups.ecsv, group_manifests/
└── group_001_RDSIM/
    ├── imaging/  prepared/, astrometry/, catalogs/direct_catalog.ecsv, status/
    └── grism/
        ├── prepared/      *_prep.fits (sky-subtracted), *_contam.fits (contamination model)
        ├── source_lists/  *_sources.ecsv: ID, x0, y0, coverage per exposure
        ├── tracecal/      trace_offsets.ecsv
        ├── extract2d/     spec_2d_<group>_GRISM_ID<id>_comb.fits (+ _exp.fits: per-exposure planes)
        ├── extract1d/     spec_1d_<group>_GRISM_ID<id>_comb.dat
        ├── line_search/   line_candidates.ecsv
        ├── stamps/        stamps_<group>_ID<id>.fits (kinematic stamps, when grism.stamps is enabled)
        ├── plots/         diagnostic PNGs
        └── status/        grism_status_<step>.ecsv
```

With the default `grism.extraction.storage: zarr`, `extract2d/` holds one Zarr store
(`spec2d.zarr`) and `extract1d/` one Parquet table (`spec1d.parquet`) per group instead of
per-source files; the product folder below exports the per-source files (`spectra/2d`,
`spectra/1d`), as does `romanxyz export-objects --group-dir <output_root>/<group>`.

Reading the products:

```python
from astropy.io import fits
from romanxyz.grism.extract1d import read_1d_spectrum

spec = read_1d_spectrum("spec_1d_group_001_RDSIM_GRISM_ID7841_comb.dat")
spec["wavelength_um"], spec["flux_opt"], spec["fluxerr_opt"]     # optimal extraction
spec["flux"], spec["fluxerr"]                                    # +-2 px boxcar

from romanxyz.grism.spec2d import open_2d                         # 2-D files of either format (fits.open: format 1)

with open_2d("spec_2d_group_001_RDSIM_GRISM_ID7841_comb.fits") as h:
    coadd = h["SPEC2D"].data            # (21 rows, n_wave) on the common grid
    err = h["WHT2D"].data ** -0.5
    n = h[0].header["N_COADD"]
    n_roll = h[0].header["N_ROLL"]
    roll0 = h["SPEC2D-ROLL0"].data      # coadd of the exposures at the first roll angle
    frame0 = h["SPEC2D-0"].data         # exposure 0 before coadding, native sampling
    pa0 = h["SPEC2D-0"].header["PA_DISP"]       # dispersion direction on the sky, deg E of N
    wave0 = h["WAVE-0"].data["wavelength"]
    dwave0 = h["WAVE-0"].data["wave_err_sys"]   # wavelength-zero-point uncertainty [um]
```

Kinematic stamps are read with the standalone `src/romanxyz/stamp_reader.py`; see
[stamps.md](stamps.md).

All fluxes are f_λ in 10⁻¹⁷ erg s⁻¹ cm⁻² Å⁻¹ and wavelengths are in µm. The full
product description is in [implementation.md §4](implementation.md#4-data-products).

### Product folder

Every `romanxyz reduce` ends by writing `<output_root>/products_v<major.minor>/<group>/`. It contains:
- mosaics (ASDF + PNG) and catalogs (spec catalog of direct S/N ≥ 10 sources, the robust emitters, line
  measurements, broad-line candidates, [OIII] + Hα pairs);
- every 2-D/1-D science product (hard links), stamps and line maps;
- VI pages and the trace self-calibration tables.

Rebuild it with `pixi run romanxyz make-products --config <config.yaml>`. Its `README.md` lists every file. The
robust emitters come from `run-post-group --step emitters` (`post.emitters` in `configs/default.yaml`).

## 6. Validate

```bash
pixi run python scripts/validation/validate_injection.py \
    ../work_inject/noisy/group_001_INJECT ../work_inject/noiseless/group_001_INJECT \
    ../test_data/inject/truth.ecsv --out ../work_inject/validation
pixi run python scripts/validation/validate_rdsim.py ../work_rdsim/group_001_RDSIM ../work_rdsim/validation.json
pixi run python scripts/validation/validate_trace.py --data ../test_data/wang2022a --backend axe_conf
```
