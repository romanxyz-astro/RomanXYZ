# Validation scripts

Each script prints a summary and writes JSON/ECSV (and some figures) that are
quoted in [docs/validation.md](../../docs/validation.md).

| script | data | checks |
|---|---|---|
| `make_injection_sim.py` | writes `test_data/inject` | point sources and disks with known lines, 6 dithers, noisy + noiseless |
| `validate_injection.py` | injection reductions | wavelength zero point and centroid errors (per frame, coadd), 2-D/1-D noise pulls, COVX, flux recovery, position-error → wavelength law |
| `validate_rdsim.py` | roman_disperser reduction | redshift purity/completeness, line-flux completeness, flux calibration (boxcar vs optimal), coadd depth |
| `tracecal_injection.py` | roman_disperser reduction | trace self-calibration recovers per-SCA offsets injected into the model |
| `validate_trace.py` | Wang et al. 2022 images | bright-star trace centres and slopes vs a trace backend |
| `wang_star_vs_galaxy.py` | Wang et al. 2022 images | trace-offset distributions of stars vs galaxies |
| `validate_wang.py` | Wang et al. 2022 reduction | imaging completeness, star flux calibration |
| `validate_redshifts.py` | any reduction with truth | line-search redshifts vs truth, split by contamination |
| `make_kl_sim.py` | writes `test_data/kl` | sheared rotating disks (velocity-sliced Hα) at two roll angles, two dithers each, noisy + noiseless |
| `kl_fit.py` | KL reduction | joint forward-model fit of every exposure's 2-D spectrum: shear, v_max, geometry; `--mode forecast` gives Fisher errors at the truth |
| `rdsim/` | – | roman_disperser configuration and pointings for the two-roll simulation |

The injection test needs a third reduction of the noiseless set with the catalog
shifted by +0.5 px in y (`--shifted`):

```bash
pixi run python -c "
from astropy.table import Table
t = Table.read('../test_data/inject/direct_catalog.ecsv'); t['DEC'] += 0.5 * 0.11 / 3600; t['y'] += 0.5
t.write('../test_data/inject/direct_catalog_dy0.5.ecsv', overwrite=True)"
printf 'direct_catalog: direct_catalog_dy0.5.ecsv\n' > ../test_data/inject/shift.yaml
pixi run romanxyz reduce --config configs/inject.yaml --config ../test_data/inject/shift.yaml \
    --input-root ../test_data/inject/noiseless --output-root ../work_inject/noiseless_dy0.5
pixi run python scripts/validation/validate_injection.py ../work_inject/noisy/group_001_INJECT \
    ../work_inject/noiseless/group_001_INJECT ../test_data/inject/truth.ecsv \
    --shifted ../work_inject/noiseless_dy0.5/group_001_INJECT --out ../work_inject/validation
```
