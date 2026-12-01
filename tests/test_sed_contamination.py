"""Multi-band photometric spectra for the contamination model (contamination.photometric_spectra)."""

import numpy as np
from astropy.table import Table

from romanxyz.grism.contamination import SED_BAND_PIVOT_UM, photometric_spectra, spectrum_factor


def test_colours_set_the_spectrum_and_missing_bands_stay_flat():
    bands = ("F106", "F129", "F158", "F184")
    lam = np.array([SED_BAND_PIVOT_UM[b] for b in bands])
    beta = 1.5                                            # f_nu ~ lambda^beta: a red source, 1.0 mag redder over the band
    m_det = 23.0
    mags = m_det - 2.5 * beta * np.log10(lam / 1.577)
    cat = Table({f"mag_{b.lower()}": [m, m, np.nan] for b, m in zip(bands, mags)})
    for b in bands:
        cat[f"snr_{b.lower()}"] = [200.0, 200.0, 200.0]
    cat["mag_f106"][1] = np.nan                          # three bands
    cat["mag_f129"][2] = mags[1]                         # only one band: no colour
    c, e = photometric_spectra(cat, np.full(3, m_det))
    for i in (0, 1):
        s = spectrum_factor(lam, c[i])
        assert np.allclose(s[1:], (lam[1:] / 1.577) ** beta, rtol=0.05)
        assert 0.05 <= e[i] < 0.1
    assert np.isnan(c[2]).all() and np.isnan(e[2])
    # F146 is never used, even if present
    cat["mag_f146"] = [10.0, 10.0, 10.0]
    c2, _ = photometric_spectra(cat, np.full(3, m_det), bands=bands + ("F146",))
    assert np.allclose(c2[:2], c[:2])
