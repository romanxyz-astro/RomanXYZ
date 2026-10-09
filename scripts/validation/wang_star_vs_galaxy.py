"""Trace-offset distributions for bright stars vs bright galaxies in the Wang et al. 2022 grism images.

    pixi run python scripts/validation/wang_star_vs_galaxy.py ../test_data/wang2022a wang_star_vs_galaxy.json
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).parent))
from validate_trace import measure  # noqa: E402

from romanxyz.grism.trace import AxeConfTrace  # noqa: E402
from romanxyz.io import read_mot  # noqa: E402

data = Path(sys.argv[1])
tm = AxeConfTrace(data / "configuration")
res = {"stars": [], "galaxies": []}
for sca in range(1, 19):
    d = data / "FOV0/roll_0/dither_0x_0y" / f"SCA{sca}"
    g = fits.getdata(glob.glob(str(d / "*slitless_final.fits"))[0], "SCI").astype(np.float32) - 0.6
    m = read_mot(glob.glob(str(d / "MOT*.txt"))[0])
    for kind, sel in (("stars", (m["MODIMAGE"] == 1) & (m["MAG_F158W"] < 16.6)), ("galaxies", (m["MODIMAGE"] == 0) & (m["MAG_F158W"] < 19.5))):
        for s in m[sel & (m["x"] > 150) & (m["x"] < 3938) & (m["y"] > 750) & (m["y"] < 3700)]:
            r = measure(g, s["x"], s["y"])
            if r is None or abs(r[1]) > 0.04:
                continue
            dxs, dys, _ = tm.trace(sca, s["x"], s["y"])
            res[kind].append(float(r[0] - np.interp(0.0, dys, dxs)))
Path(sys.argv[2]).write_text(json.dumps(res))
for k, v in res.items():
    v = np.array(v)
    print(k, len(v), "median %+.2f" % np.median(v), "frac |off|<0.5 px: %.2f" % np.mean(np.abs(v) < 0.5))
