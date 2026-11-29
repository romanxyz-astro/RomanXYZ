"""prune step: strip the per-exposure planes of a 2-D product (romanxyz.grism.extract2d.prune_exposure_planes)."""
import numpy as np
from astropy.io import fits

from romanxyz.grism.extract2d import prune_exposure_planes


def _product(path):
    hl = [fits.PrimaryHDU()]
    hl[0].header["NFRAMEHD"] = 2
    for i in range(2):
        for plane in ("SPEC2D", "WHT2D", "DQ2D", "WAVE"):
            hl.append(fits.ImageHDU(np.zeros((3, 4)), name=f"{plane}-{i}"))
    hl += [fits.ImageHDU(np.zeros((3, 4)), name=n) for n in ("SPEC2D", "WHT2D", "SPEC2D-ROLL0", "STATS", "DIRECT_F146",
                                                               "ALIGN_F146", "ALIGNROLL_F146")]
    fits.HDUList(hl).writeto(path)


def test_prune_keeps_coadds_and_wave0(tmp_path):
    p = tmp_path / "spec_2d_g_ID1_comb.fits"
    _product(p)
    n = prune_exposure_planes(p)
    with fits.open(p) as h:
        names = [x.name for x in h]
        assert h[0].header["PRUNED"] and h[0].header["NFRAMEHD"] == 0
    assert n == 8                                   # 2 x 4 exposure planes (WAVE-0 kept) + ALIGN_F146
    assert "WAVE-0" in names and "WAVE-1" not in names and "SPEC2D-0" not in names
    for keep in ("SPEC2D", "WHT2D", "SPEC2D-ROLL0", "STATS", "DIRECT_F146", "ALIGNROLL_F146"):
        assert keep in names
    assert prune_exposure_planes(p) == 0            # idempotent
