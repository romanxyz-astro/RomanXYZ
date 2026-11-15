"""Rest wavelengths and the G150 line-spread function used by the post-processing scorers."""

from __future__ import annotations

import numpy as np

from ..grism.line_search import RESOLUTION_FWHM_A

#: Vacuum rest wavelengths (Angstrom); the SAPPHIRES list (science/linefit.py) plus Lyalpha.
REST_LINES = {
    "Lya": 1215.67,
    "OII3727": 3727.09, "OII3729": 3729.88, "NeIII3869": 3869.86, "Hd": 4102.89, "Hg": 4341.69, "OIII4363": 4364.44,
    "HeII4686": 4687.02, "Hb": 4862.69, "OIII4959": 4960.30, "OIII5007": 5008.24, "HeI5876": 5877.25, "OI6300": 6302.05,
    "NII6548": 6549.86, "Ha": 6564.61, "NII6583": 6585.27, "HeI6678": 6680.00, "SII6716": 6718.29, "SII6731": 6732.67,
    "HeI7065": 7067.14, "ArIII7136": 7137.76, "SIII9069": 9071.10, "SIII9531": 9533.20, "Pae": 9548.58, "Pad": 10052.12,
    "HeI10830": 10833.2, "Pag": 10941.1, "FeII12570": 12570.24, "Pab": 12821.6, "FeII16440": 16439.99, "Bre": 18179.09,
    "Paa": 18756.1, "Brd": 19450.87, "HeI20587": 20586.92, "H2_21218": 21218.29, "Brg": 21661.19, "Brb": 26258.66,
    "Pfd": 32969.88, "Pfg": 37405.52, "Bra": 40522.66, "Pfb": 46537.70,
}

#: Usable G150 range (um) for line identification: the sensitivity falls steeply outside.
USABLE_RANGE_UM = (0.97, 1.92)

#: Roman WFI imaging bands (um): pivot -/+ half the width containing 95 % of the
#: throughput (eazy-py FILTER.RES.latest 425-432, roman_*_sci02).
ROMAN_BANDS = {
    "F062": (0.6280, 0.2607), "F087": (0.8743, 0.2093), "F106": (1.0634, 0.2521), "F129": (1.2869, 0.3088),
    "F158": (1.5836, 0.3782), "F184": (1.8420, 0.3052), "F146": (1.4366, 1.0131), "F213": (2.1356, 0.3320),
}


#: G150 dispersion (A per detector pixel along the trace; ~10.9 at 1.2 um, near constant).
DISPERSION_A_PX = 10.9


def morph_fwhm_A(sigma_disp_px, psf_fwhm_px: float = 1.6, disp_A_px: float = DISPERSION_A_PX):
    """Line FWHM (A) that a source's extent along the dispersion adds to the line-spread function: the Gaussian
    sigma of its direct-image profile along the dispersion (pixels; :func:`romanxyz.grism.line_search.source_width`)
    as a FWHM with the PSF (``psf_fwhm_px``, already in the LSF) removed in quadrature.  0 for a point source; NaN
    in, 0 out."""

    s = np.asarray(sigma_disp_px, float)
    fw = 2.3548 * np.nan_to_num(s, nan=0.0)
    out = np.sqrt(np.clip(fw**2 - psf_fwhm_px**2, 0.0, None)) * disp_A_px
    return out if out.ndim else float(out)


def instrumental_sigma_A(wave_A, d_wave_A: float | None = None, spatial_fwhm_px: float | None = None, psf_fwhm_px: float = 1.6):
    """Gaussian sigma (A) of the G150 line-spread function: a constant ~21.7 A FWHM for a point source,
    plus the source's extent along the dispersion (``spatial_fwhm_px`` beyond the PSF, ``d_wave_A`` per pixel)."""

    fwhm = np.full(np.shape(wave_A), RESOLUTION_FWHM_A, float)
    if spatial_fwhm_px is not None and d_wave_A and np.isfinite(spatial_fwhm_px) and spatial_fwhm_px > psf_fwhm_px:
        fwhm = np.sqrt(fwhm**2 + ((spatial_fwhm_px**2 - psf_fwhm_px**2) ** 0.5 * d_wave_A) ** 2)
    return fwhm / 2.3548
