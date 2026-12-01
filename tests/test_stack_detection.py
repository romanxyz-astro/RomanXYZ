"""Stack detection (imaging/mosaic_phot.stack_detections): sources on the mosaic but not in the catalogue are added."""

import asdf
import numpy as np
from astropy.table import Table
from astropy.wcs import WCS

from romanxyz.imaging.mosaic_phot import stack_detections


def _mosaic(path, n=400):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crpix = [n / 2, n / 2]
    w.wcs.crval = [10.0, 0.0]
    w.wcs.cdelt = [-0.11 / 3600, 0.11 / 3600]
    rng = np.random.default_rng(0)
    img = rng.normal(0, 0.01, (n, n)).astype(np.float32)
    yy, xx = np.mgrid[:n, :n]
    for (x, y, amp) in ((100, 100, 5.0), (250, 300, 0.4), (320, 120, 0.4)):
        img += amp * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / 2.0 ** 2)
    hdr = dict(w.to_header())
    asdf.AsdfFile({"data": img, "nexp": np.full((n, n), 4, np.int16), "weight": np.ones((n, n), np.float32), "wcs": hdr}).write_to(path)
    return w


def test_stack_adds_only_uncatalogued_sources(tmp_path):
    p = tmp_path / "F158_mosaic.asdf"
    w = _mosaic(p)
    ra, dec = w.all_pix2world([100.0], [100.0], 0)
    cat = Table({"ID": [1], "RA": ra, "DEC": dec, "kron_flux": [100.0], "snr": [500.0], "a": [2.0], "b": [2.0], "theta": [0.0],
                 "flux_radius": [2.0], "repeat_confirmed": [True], "band": ["F158"], "mag_ab": [21.4]})
    out, n = stack_detections(cat, p, 26.4, {"threshold_sigma": 2.5, "npixels": 8}, {"detection_band": "F158", "stack_min_snr": 5.0})
    assert n == 2 and len(out) == 3
    new = out[out["stack"]]
    x, y = w.all_world2pix(new["RA"], new["DEC"], 0)
    assert sorted(zip(np.round(x).astype(int), np.round(y).astype(int))) == [(250, 300), (320, 120)]
    assert np.all(new["a"] == new["b"]) and np.all(new["repeat_confirmed"]) and list(out["ID"]) == [1, 2, 3]
