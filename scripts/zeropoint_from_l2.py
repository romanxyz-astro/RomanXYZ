"""AB zero point of a romancal / I-Sim L2 direct image in e-/s (RomanXYZ's units), from its photometry keywords.

    pixi run python scripts/zeropoint_from_l2.py <direct_l2.asdf> [more files ...]

ZP = -2.5 log10(conversion_megajanskys [MJy/sr per DN/s] x 1e6 x pixel_area [sr] / 3631 Jy / gain [e-/DN]).
The gain comes from the CRDS reference named in the file ($CRDS_PATH), as in the reduction.  Put the median in
imaging.source_detection.zeropoint_ab.  Checked: 26.315 for the CyVerse F106 test file.
"""

import sys

import numpy as np
import roman_datamodels as rdm

from romanxyz.io import asdf_gain

zps = []
for path in sys.argv[1:]:
    with rdm.open(path) as m:
        ph = m.meta.photometry
        gain = float(np.median(asdf_gain(m, None, None)))
        zp = -2.5 * np.log10(float(ph.conversion_megajanskys) * 1e6 * float(ph.pixel_area) / 3631.0 / gain)
        zps.append(zp)
        print(f"{path}: filter {m.meta.instrument.optical_element}  gain {gain:.3f}  ZP_AB(e-/s) {zp:.3f}")
if zps:
    print(f"median {np.median(zps):.3f}")
