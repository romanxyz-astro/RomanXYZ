# Quick-start example: one SCA, two roll angles

A one-minute, end-to-end run of RomanXYZ on a small simulated data set.

```bash
pixi run fetch-simdata --sca 9                             # once: roman_disperser catalog + PSFs for SCA 9 (~400 MB)
pixi run python examples/quickstart/run_quickstart.py
```

## What it does

1. **Simulates** SCA 9 at two telescope roll angles (0° and 170°), using
   `scripts/validation/make_injection_sim.py`. Each roll has a grism exposure and an
   F158 direct image (301 s and 141 s). The scene has 33 point sources and exponential
   disks, each with a known Hα line. The grism frames are dispersed with the
   roman_disperser optical model and PSFs.
2. **Reduces** the data one step at a time and prints what each step wrote. These are
   the same calls `romanxyz reduce` makes:
   - **imaging:** `prepare` (sky) → `astrometry` (against the simulated star list) →
     `catalog` (SEP detection, merged over both rolls);
   - **grism:** `prepare` → `source-lists` → `tracecal` (skipped here) →
     `contamination` → `extract2d` → `extract1d` → `line-search` → `stamps` →
     `linemaps` → `plots`. `stamps` writes 51 × 51 native-pixel stamps at the emission lines of
     every clean line candidate, per exposure, for kinematic fits.
3. **Summarises:**
   - matches the catalog to the input sources and prints measured against true
     redshifts;
   - lists the extensions of one 2-D product and its kinematic line stamps;
   - writes `output/quickstart_summary.png`, which shows the direct and dispersed
     image of one source at both rolls, its 2-D spectrum at each product level
     (exposure, roll coadd, combined coadd), its 1-D spectrum, and the redshift
     comparison for all sources.

## Output (git-ignored)

```
examples/quickstart/output/
├── sim/        rate images (grism + direct, noisy), truth.ecsv, reference_stars.ecsv
├── work/       the reduction: same layout as any RomanXYZ run (docs/quickstart.md §5)
└── quickstart_summary.png
```

Delete `output/` to start from scratch. The simulation is reused if it is already
there. The run needs about 1 GB of disk.

## Settings

`quickstart.yaml` overlays `configs/default.yaml`:
- the trace and sensitivity come from the roman_disperser optical model, which the
  scene was made with;
- the contamination model uses order 1 only, because the scene has no order 0 or 2;
- trace self-calibration is off;
- the astrometric reference is the simulated star list.

Point `input_roots` at your own rate images to run the same chain on other data.
