"""Redshift identification by constrained line-template fitting (SAPPHIRES ``science/lineid.py``, scorer v2).

Ported from SAPPHIRES with the instrument-specific parts replaced: the G150
line-spread function, Roman's line set (Lyalpha at z > 6.8 is added; Paschen,
Brackett, [SIII], HeI10830 and [FeII] are already in the template) and the Roman
WFI bands for the Lyman-break term.  The scorer is unchanged:

* every template line that falls in the usable band is measured at its
  predicted position with the Gaussian matched filter that detected the peaks;
* the line fluxes are fitted by components whose internal ratios are fixed by
  atomic physics (Case B hydrogen with a tolerance for dust, the [OIII], [SIII],
  [NII] doublets) and children bounded relative to their parent line;
* ``G = chi2(no lines) - chi2(template)``, so ``0.5 G`` is a log likelihood ratio;
* log posterior = ``0.5 G + ln prior(anchor) + w ln p_phot(z) + ln P(break)``,
  normalised over the distinct redshift modes (``p_best``, ``p_second``).

:func:`identify_spectrum` is the driver (SAPPHIRES ``linefit.analyze_spectrum``,
detection and identification part) for a RomanXYZ 1-D spectrum.

The comments on the constants record how SAPPHIRES chose them on NIRCam data
(FRESCO, JADES, ASPIRE; bands F090W-F444W).  They have not yet been re-tuned on
Roman simulations or data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .lines import REST_LINES, ROMAN_BANDS, USABLE_RANGE_UM, instrumental_sigma_A

#: Case B H I intensities relative to Hbeta at T = 1e4 K, n_e = 1e2 cm^-3
#: (Storey & Hummer 1995, MNRAS 272, 41, evaluated with PyNeb 1.1.32).  Over
#: T = 5e3-2e4 K and n_e = 1e2-1e4 the ratios of lines that share one grism
#: band (wavelength ratio < 1.6) move by < 10%; what changes is the
#: Balmer-to-Paschen scale, which does not matter inside one band.
CASE_B = {
    "Ha": 2.863, "Hb": 1.000, "Hg": 0.468, "Hd": 0.259,
    "Paa": 0.339, "Pab": 0.163, "Pag": 0.0904, "Pad": 0.0555, "Pae": 0.0366,
    "Bra": 0.0802, "Brb": 0.0455, "Brg": 0.0278, "Brd": 0.0183, "Bre": 0.0127,
    "Pfb": 0.0162, "Pfg": 0.0107, "Pfd": 0.0074,
}

#: Bounded-ratio tolerance.  Each line of a component may sit anywhere in
#: ``[(1 - lo) a rho, (1 + hi) a rho]`` for the component amplitude ``a``, at
#: no cost; outside, the data pay chi2.  For hydrogen, 0.5/0.3 lets two lines
#: of one band differ from Case B by up to x2.6 (dust: A_V = 3 moves
#: Pagamma/Pabeta by ~20%, E(B-V) = 0.5 Halpha/Hbeta in F322W2 by x1.6;
#: temperature < 10%), yet a claimed Pagamma with no Pabeta still costs
#: (0.69 S/N)^2.  A hard box, not a Gaussian scatter: a Gaussian on the ratio
#: caps the cost of a completely missing line at 1/tol^2 whatever its S/N,
#: which let a 4 sigma feature called [ArIII] buy a 30 sigma Halpha that is
#: not there.  Doublets fixed by atomic physics get +-15% for calibration.
H_TOL = (0.5, 0.3)
DOUBLET_TOL = (0.15, 0.15)


@dataclass(frozen=True)
class Component:
    """A set of lines with (bounded) fixed internal ratios and one amplitude.

    ``parent``/``parent_line``/``hi`` bound the component's amplitude to
    ``hi`` times the model flux of ``parent_line`` (a line of component
    ``parent``).  Free components (no parent) can stand alone.
    """

    name: str
    lines: tuple
    parent: str | None = None
    parent_line: str | None = None
    hi: float = np.inf
    tol: tuple = DOUBLET_TOL


#: The template.  Ratios inside a component are fixed: [OIII] 2.98 and [NII]
#: 2.94 (Storey & Zeippen 2000), [SIII] 2.47 (both from the same upper level),
#: [SII] 6731/6716 = 0.75 (low density; the pair is weak and this only sets
#: how the two share a bounded flux).  Upper bounds are generous envelopes of
#: star-forming galaxies and AGN: [NII]6583/Halpha <= 1 (BPT AGN branch),
#: [SII]/Halpha <= 0.5, [OI]/Halpha <= 0.3, HeI5876/Hbeta <= 0.25 (He/H plus
#: collisional enhancement), HeI7065 and [ArIII]7136 <= 0.1-0.15 Halpha,
#: HeI10830/Pagamma <= 5 (metastable 2^3S, collisionally boosted; observed
#: 0.5-3), [FeII]/Pabeta <= 1 (shocks, AGN), H2 S(1)/Brgamma <= 3 (PDR/shocks),
#: HeII4686/Hbeta <= 0.5, [OIII]4363/5007 <= 0.15 (T_e < 4e4 K), [NeIII]/[OII]
#: <= 3 (seen at z > 6).  The H component carries all hydrogen lines.
COMPONENTS = (
    Component("H", tuple((k, v) for k, v in CASE_B.items()), tol=H_TOL),
    Component("OIII", (("OIII5007", 1.0), ("OIII4959", 1.0 / 2.98))),
    Component("OII", (("OII3728", 1.0),)),
    Component("SIII", (("SIII9531", 1.0), ("SIII9069", 1.0 / 2.47))),
    Component("NII", (("NII6583", 1.0), ("NII6548", 1.0 / 2.94)), "H", "Ha", 1.0),
    Component("SII", (("SII6716", 1.0), ("SII6731", 0.75)), "H", "Ha", 0.5 / 1.75),
    Component("OI", (("OI6300", 1.0),), "H", "Ha", 0.3),
    Component("HeI5876", (("HeI5876", 1.0),), "H", "Hb", 0.25),
    Component("HeI6678", (("HeI6678", 1.0),), "H", "Ha", 0.05),
    Component("HeI7065", (("HeI7065", 1.0),), "H", "Ha", 0.1),
    Component("ArIII", (("ArIII7136", 1.0),), "H", "Ha", 0.15),
    Component("HeII", (("HeII4686", 1.0),), "H", "Hb", 0.5),
    Component("HeI10830", (("HeI10830", 1.0),), "H", "Pag", 5.0),
    Component("FeII1257", (("FeII12570", 1.0),), "H", "Pab", 1.0),
    Component("FeII1644", (("FeII16440", 1.0),), "H", "Pab", 1.0),
    Component("H2", (("H2_21218", 1.0),), "H", "Brg", 3.0),
    Component("HeI2058", (("HeI20587", 1.0),), "H", "Brg", 1.0),
    Component("OIII4363", (("OIII4363", 1.0),), "OIII", "OIII5007", 0.15),
    Component("NeIII", (("NeIII3869", 1.0),), "OII", "OII3728", 3.0),
    # Roman: Lyalpha enters G150 at z > 6.8.  Resonant, so not tied to Case B.
    Component("Lya", (("Lya", 1.0),)),
)

#: [OII]3726+3729 is unresolved at grism resolution below z ~ 8 and only
#: partly resolved above, so the template measures it once, at the
#: flux-weighted centre of the low-density doublet (3729/3726 = 1.3); the
#: catalogue keeps naming it ``OII3727``.
TEMPLATE_REST = {"OII3728": (3727.09 + 1.3 * 3729.88) / 2.3}
LINE_ALIAS = {"OII3728": "OII3727"}

#: Prior weight of each line being the strongest line in the band (the hypothesis' anchor).
#: SAPPHIRES's NIRCam values, adjusted for G150 depth and volume: Halpha (0.45 < z < 1.9)
#: and [OIII] (1.0 < z < 2.8) emitters dominate Roman forecasts, [OII] (1.6 < z < 4.2) is
#: the brightest line only when [OIII] has left the band; Lyalpha emitters bright enough
#: for the HLSS (z > 6.8) are rare.  To be re-tuned on Roman simulations.
ANCHOR_PRIOR = {
    "Ha": 1.0, "OIII5007": 1.0, "Hb": 0.15, "Paa": 0.05, "Pab": 0.1, "OII3728": 0.2, "SIII9531": 0.05, "HeI10830": 0.05,
    "Hg": 0.05, "Pag": 0.03, "Bra": 0.02, "Brb": 0.02, "Brg": 0.02, "NeIII3869": 0.02, "OIII4959": 0.02, "Pfg": 0.01, "Pfb": 0.01,
    "Lya": 0.005,
}
#: Weight of any other line as anchor.
ANCHOR_PRIOR_DEFAULT = 0.01

#: A line credits the template only above this many sigma (a sparsity
#: prior: a line is either absent or there at a few sigma), so hypotheses
#: that put many weak lines in band cannot collect the positive half of the
#: noise.  A predicted line that is missing still costs in full.
LINE_THRESHOLD_SIGMA = 1.5

#: Cost (ln units) of a detected feature that the hypothesis does not explain.
#: Slitless spectra carry other sources' lines, so a feature the template
#: misses is absorbed by a nuisance line at this price instead of counting
#: against the hypothesis in full; otherwise any redshift whose template
#: lands a doublet member on an unrelated peak would win.  Explaining a peak
#: physically therefore gains exactly this much over leaving it to nuisance.
#: 7 ~ ln(number of resolution elements in a band, ~450) plus ~1 for the
#: free amplitude: the odds that an unrelated feature lands where the
#: template predicts one.  At 3 a redshift that put [OIII]4959 on a bright
#: line's 2 px shoulder beat the real doublet on the ASPIRE set.
NUISANCE_COST = 7.0

#: Predicted lines closer than this (Angstrom) to the end of the usable
#: range are not measured.  Between this and ``edge_A`` (the 0.05 um zone in
#: which detections are rejected as continuum-model residuals) a line is
#: measured but earns only the robust credit: the [OIII]4959 partner of a
#: z = 5.4 emitter sits there in F356W, and is real more often than not.
EDGE_INNER_A = 40.0

#: Unclaimed peaks within this many kernel FWHM of a claimed peak are part
#: of that feature (see :func:`score_redshifts`).
NEAR_PEAK_FWHM = 2.5

#: Hypotheses closer than this in ln(1+z) are one redshift mode.  Grism pixels
#: are ~2.5e-4 in ln(lambda); 6 px merges sub-pixel and [NII]-vs-Halpha seeds
#: of one feature but keeps HeI10830 vs Pagamma (1%) apart.
MODE_MERGE = 1.5e-3

#: Freedom (px) of each line's position around the template prediction.
LINE_SHIFT_PX = 0.75

#: Robust credit of lines no detected peak backs (:func:`robust_credit`):
#: Gaussian to 3 sigma, then growing like the log of a power-law tail of
#: index 2 (the empirical positive tail of the matched filter falls roughly
#: as S/N^-1.7 between 3 and 5 sigma).
ROBUST_S0 = 3.0
ROBUST_TAIL_INDEX = 2.0

#: Lines below this S/N are measured at the predicted position only.
SHIFT_MIN_SNR = 5.0

#: A line within this many kernel FWHM of a stronger line of the same
#: hypothesis earns no credit (it can still cost): extended sources give
#: lines broader than the kernel, often with a shoulder or second peak a few
#: pixels out, and lines that happen to sit there -- Paepsilon next to
#: [SIII]9531, [SIII] next to Paepsilon -- would otherwise be "detected".
CLOSE_PAIR_FWHM = 3.0

#: Extra cost (ln units) for leaving unexplained a feature brighter than the
#: hypothesis' own strongest line: the anchor is meant to be the source's
#: brightest line, and a hypothesis that hands the brightest feature in the
#: spectrum to a contaminant is a less likely configuration.
NUISANCE_BRIGHTER_COST = 3.0

#: Sub-pixel offsets (px) at which each seed is evaluated.
SEED_OFFSETS_PX = (-0.5, 0.0, 0.5)

#: A redshift whose best rival has posterior odds above 1:4 is ``ambiguous``.
AMBIGUOUS_P_BEST = 0.8

#: Mixture floor of the photometric p(z): even a confident photo-z keeps 5%
#: of its probability spread flat over 0 < z < 15, so one bad SED fit cannot
#: veto a spectroscopic identification.
PHOTZ_FLOOR = 0.05
PHOTZ_ZMAX = 15.0

#: Lyman-break term: a band lying >= this fraction blueward of Lyalpha(1+z) is
#: dark for z >= LYMAN_ZMIN (IGM transmission < ~20%).  Detections there cost
#: ``0.5 (S/N - LYMAN_SNR_FREE)^2``, capped at LYMAN_MAX_PENALTY because a
#: neighbour's light in a 0.15" aperture can fake a blue detection (a JADES
#: z = 7.14 [OIII] emitter has F090W at S/N 10 in our forced photometry; a
#: cap of 8 lost it, 4 does not, and the term still takes FRESCO Halpha
#: accuracy from 79% to 86% at w = 0).
LYMAN_BAND_FRACTION = 0.9
LYMAN_ZMIN = 4.5
LYMAN_SNR_FREE = 2.0
LYMAN_MAX_PENALTY = 4.0
LYA_A = 1215.67

#: Imaging band edges (um): pivot -/+ half the 95 % width.
def _band_edges():
    return {b: (p - w / 2, p + w / 2) for b, (p, w) in ROMAN_BANDS.items()}


def template_rest(name: str) -> float:
    return TEMPLATE_REST.get(name) or REST_LINES[name]


TEMPLATE_LINES = tuple(dict.fromkeys(ln for c in COMPONENTS for ln, _ in c.lines))

@dataclass
class PhotPrior:
    """Photometric information for one source, and how much to trust it.

    ``weight`` (w) tempers the photometric p(z): the term is
    ``w * ln[(1 - f) p(z) + f / 15]``.  On SAPPHIRES a few-band photo-z
    was biased low for line emitters, so w is chosen on spectroscopic truth
    (0.5 there), and 0 switches it off.
    ``use_break`` adds the one-sided Lyman-break term from the band fluxes,
    which can only argue against a *high* redshift and so cannot reproduce
    that bias.
    """

    zgrid: np.ndarray | None = None
    pz: np.ndarray | None = None
    bands: dict = field(default_factory=dict)  # band -> (flux, err) in any common unit
    weight: float = 0.0
    use_break: bool = False

    def label(self) -> str:
        parts = ["lines"]
        if self.weight > 0 and self.pz is not None:
            parts.append(f"photz(w={self.weight:g})")
        if self.use_break and self.bands:
            parts.append("lyman")
        return "+".join(parts)

    def log_pz(self, z: np.ndarray) -> np.ndarray:
        """Tempered log p(z), averaged over +/-0.05(1+z) (the photo-z's resolution)."""

        z = np.asarray(z, float)
        if self.weight <= 0 or self.pz is None or self.zgrid is None:
            return np.zeros_like(z)
        zg, p = np.asarray(self.zgrid, float), np.asarray(self.pz, float)
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(zg))])
        norm = cdf[-1] if cdf[-1] > 0 else 1.0
        half = 0.05 * (1 + z)
        mass = (np.interp(z + half, zg, cdf) - np.interp(z - half, zg, cdf)) / norm
        dens = mass / (2 * half)
        return self.weight * np.log((1 - PHOTZ_FLOOR) * dens + PHOTZ_FLOOR / PHOTZ_ZMAX)

    def log_break(self, z: np.ndarray) -> np.ndarray:
        """One-sided Lyman-break term: penalise z that would black out a detected band."""

        z = np.asarray(z, float)
        out = np.zeros_like(z)
        if not self.use_break or not self.bands:
            return out
        edges = _band_edges()
        lya_um = LYA_A * (1 + z) / 1e4
        for band, (f, e) in self.bands.items():
            if band not in edges or not (np.isfinite(f) and np.isfinite(e) and e > 0):
                continue
            snr = f / e
            if snr <= LYMAN_SNR_FREE:
                continue
            lo, hi = edges[band]
            frac = np.clip((lya_um - lo) / (hi - lo), 0, 1)
            dark = (frac >= LYMAN_BAND_FRACTION) & (z >= LYMAN_ZMIN)
            pen = min(0.5 * (snr - LYMAN_SNR_FREE) ** 2, LYMAN_MAX_PENALTY)
            out = np.where(dark, np.minimum(out, -pen), out)
        return out


def matched_filter_parts(flam, elam, good, sigma_px: float):
    """Numerator, denominator and good-pixel coverage of the Gaussian matched filter.

    ``num/den2`` at pixel i is the least-squares amplitude of a Gaussian of
    width ``sigma_px`` centred there and ``1/sqrt(den2)`` its error; the S/N
    of :func:`matched_filter_snr` is ``num/sqrt(den2)``.  ``cover``
    is the fraction of the kernel's weight on good pixels: where it is low
    the "line" would be measured on its wing.
    """

    from scipy.ndimage import convolve1d

    half = int(np.ceil(4 * sigma_px))
    x = np.arange(-half, half + 1)
    kernel = np.exp(-0.5 * (x / sigma_px) ** 2)
    w = np.where(good, 1.0 / elam**2, 0.0)
    f = np.where(good, flam, 0.0)
    num = convolve1d(f * w, kernel, mode="constant")
    den2 = convolve1d(w, kernel**2, mode="constant")
    cover = convolve1d(np.asarray(good, float), kernel**2, mode="constant") / np.sum(kernel**2)
    return num, den2, cover


def _prior(name: str) -> float:
    return ANCHOR_PRIOR.get(name, ANCHOR_PRIOR_DEFAULT)


def robust_credit(g):
    """Credit (chi2 units) of a line of chi2 gain ``g`` = (S/N)^2 that no detected peak backs.

    Gaussian up to ROBUST_S0 sigma, logarithmic beyond: the matched filter's
    noise is far from Gaussian in the tail (on the validation spectra a
    positive >= 4 sigma value turns up at ~1% of positions -- residuals,
    contaminants, other lines -- against 3e-5 for a Gaussian, and the
    negative tail is 30x Gaussian at 4 sigma), so a 4 sigma bump at a
    predicted position is worth about ln(100), not 8, in log likelihood.
    """

    t2 = LINE_THRESHOLD_SIGMA**2
    s = np.sqrt(np.clip(g, 0, None))
    s0 = ROBUST_S0
    with np.errstate(divide="ignore"):
        tail = s0**2 - t2 + 2 * ROBUST_TAIL_INDEX * np.log(np.maximum(s, s0) / s0)
    return np.where(s <= s0, np.maximum(g - t2, 0.0), tail)


def _template_gain(F, ivar, no_credit=None, robust=None):
    """Best template gain and model flux for every hypothesis row.

    ``F``/``ivar`` are (n_h, n_lines) line fluxes and inverse variances in
    :data:`TEMPLATE_LINES` order (ivar 0 = not measured); lines flagged in
    ``no_credit`` can cost chi2 but never earn it, lines flagged ``robust``
    (not at a detected peak) earn :func:`robust_credit`.  The hydrogen scale
    and each component amplitude are found by evaluating the piecewise
    quadratic box-chi2 at its breakpoints, which contain the optimum; for
    hydrogen the bounded children are optimised jointly with it, so a child
    can only be bright if the hydrogen it is tied to is there to pay for it.
    """

    n_h = F.shape[0]
    col = {n: i for i, n in enumerate(TEMPLATE_LINES)}
    t2 = LINE_THRESHOLD_SIGMA**2
    no_credit = np.zeros(F.shape, bool) if no_credit is None else no_credit.copy()
    robust = np.zeros(F.shape, bool) if robust is None else robust
    # A bounded line is only credited where what bounds it is in the band:
    # with no hydrogen line measured, the Case B scale is free and "[ArIII]
    # with HeI7065" would be a two-line identification nothing constrains.
    # Such lines are never a galaxy's strongest, so they cannot carry a
    # redshift on their own.
    measured = {c.name: (ivar[:, np.array([col[n] for n, _ in c.lines])] > 0).any(1) for c in COMPONENTS}
    for c in COMPONENTS:
        if c.parent is not None:
            idx = np.array([col[n] for n, _ in c.lines])
            no_credit[:, idx] |= ~measured[c.parent][:, None]
    comp_idx = {c.name: np.array([col[n] for n, _ in c.lines]) for c in COMPONENTS}
    comp_rho = {c.name: np.array([r for _, r in c.lines]) for c in COMPONENTS}
    rows = np.arange(n_h)

    def ls_amp(c):
        idx, rho = comp_idx[c.name], comp_rho[c.name]
        iv = ivar[:, idx]
        w = (iv * rho**2).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(w > 0, (iv * rho * F[:, idx]).sum(1) / np.maximum(w, 1e-300), 0.0)
            sa = np.where(w > 0, 1.0 / np.sqrt(np.maximum(w, 1e-300)), 0.0)
        return a, sa, w > 0

    def amp_candidates(c):
        """(n_h, K) amplitudes at which the box-chi2 of ``c`` can be optimal."""

        idx, rho = comp_idx[c.name], comp_rho[c.name]
        lo, hi = c.tol
        pos = np.where(ivar[:, idx] > 0, np.clip(F[:, idx], 0, None), 0.0)
        cands = [np.zeros(n_h), np.clip(ls_amp(c)[0], 0, None)]
        cands += list((pos / ((1 - lo) * rho)).T) + list((pos / ((1 + hi) * rho)).T)
        return np.stack(cands, 1)

    def box_gain(c, a):
        """chi2(no line) - chi2(model) - threshold at amplitudes ``a`` (n_h, K); 0 at a = 0."""

        idx, rho = comp_idx[c.name], comp_rho[c.name]
        lo, hi = c.tol
        Fi, iv = F[:, idx][:, None, :], ivar[:, idx][:, None, :]
        m = np.clip(Fi, (1 - lo) * a[..., None] * rho, (1 + hi) * a[..., None] * rho)
        gl = iv * (Fi**2 - (Fi - m) ** 2)
        nc = no_credit[:, idx][:, None, :]
        rb = robust[:, idx][:, None, :]
        credit = np.where(rb, robust_credit(gl), np.maximum(gl - t2, 0.0))
        gl = np.where(gl > 0, np.where(nc, 0.0, credit), gl)
        return np.where(a > 0, gl.sum(2), 0.0), m

    def best_child(c, amax):
        """Best (gain, amplitude) of a bounded child for every parent bound ``amax`` (n_h, K)."""

        cand = amp_candidates(c)
        best = np.zeros_like(amax)
        best_a = np.zeros_like(amax)
        for k in range(cand.shape[1]):
            ak = np.minimum(cand[:, k][:, None], amax)
            g, _ = box_gain(c, ak)
            better = g > best
            best = np.where(better, g, best)
            best_a = np.where(better, ak, best_a)
        return best, best_a

    def put(c, a, g):
        _, m = box_gain(c, a[:, None])
        model[:, comp_idx[c.name]] = np.where((g > 0)[:, None], m[:, 0, :], 0.0)

    model = np.zeros_like(F)
    by_name = {c.name: c for c in COMPONENTS}
    hc = by_name["H"]
    h_children = [c for c in COMPONENTS if c.parent == "H"]
    need = []
    for c in h_children:
        idx, rho = comp_idx[c.name], comp_rho[c.name]
        want = np.where(ivar[:, idx] > 0, np.clip(F[:, idx], 0, None) / rho, 0.0).max(1)
        need.append(want / (c.hi * CASE_B[c.parent_line]))
    need = np.array(need).T
    A = np.concatenate([amp_candidates(hc), need, need.max(1, keepdims=True)], 1)
    total, _ = box_gain(hc, A)
    child_a = []
    for c in h_children:
        g, ac = best_child(c, c.hi * CASE_B[c.parent_line] * A)
        total = total + g
        child_a.append(ac)
    kb = np.argmax(total, 1)
    gain = total[rows, kb].copy()
    a_h = A[rows, kb]
    put(hc, a_h, np.where(a_h > 0, 1.0, 0.0))
    for c, ac in zip(h_children, child_a):
        a_c = ac[rows, kb]
        g, _ = box_gain(c, a_c[:, None])
        put(c, a_c, g[:, 0])
    # A child of a free component is bounded by the parent's 2 sigma upper
    # value, not its best fit: a parent measured at 1 sigma must not forbid a
    # child at 5 sigma that physics allows (e.g. [NeIII] over a faint [OII]).
    for c in COMPONENTS:
        if c.parent is not None or c.name == "H":
            continue
        cand = amp_candidates(c)
        g, _ = box_gain(c, cand)
        k = np.argmax(g, 1)
        g_best = np.maximum(g[rows, k], 0.0)
        gain += g_best
        put(c, np.where(g_best > 0, cand[rows, k], 0.0), g_best)
        ls, sa, has = ls_amp(c)
        upper = np.clip(ls, 0, None) + 2 * sa
        for ch in COMPONENTS:
            if ch.parent != c.name:
                continue
            lead = dict(c.lines)[ch.parent_line]
            amax = np.where(has, ch.hi * lead * upper, np.inf)[:, None]
            gc, ac = best_child(ch, amax)
            gain += gc[:, 0]
            put(ch, ac[:, 0], gc[:, 0])
    return gain, model


def score_redshifts(wave_A, num, den2, cover, good, noise_scale: float, sigma_k_px: float, peaks_px,
                    edge_A: float = 500.0, phot: PhotPrior | None = None, z_max: float = 12.0, max_modes: int = 8,
                    close_sigma_px: float | None = None):
    """Every redshift mode the detected peaks allow, best first, with posteriors.

    ``peaks_px`` are (fractional) pixel positions of the detected features.
    Each is tried as every template line, at sub-pixel offsets, so every
    hypothesis has a *seed* peak, which its template must explain (claim);
    the other peaks are either claimed too or left to a nuisance line at
    :data:`NUISANCE_COST`.  Template lines within reach of the matched filter
    of an unclaimed peak are not measured: their flux would be that peak's,
    counted twice.  Within ``edge_A`` of either end of the usable range,
    where the continuum-model residual makes detections untrustworthy, a
    predicted line earns only the robust credit (:data:`EDGE_INNER_A`).

    Returns a list of dicts (``z``, ``anchor``, ``logpost``, ``gain``,
    ``nuisance_gain``, ``p``, ``ln_prior_line``, ``ln_photz``, ``ln_break``,
    ``model_snr`` and ``meas_snr`` per in-band line, ``n_lines``), normalised
    so the ``p`` of the returned modes sum to one; each also carries
    ``modes_all`` (every kept mode: ``z``, ``anchor``, ``ln_data``,
    ``ln_prior``, ``ln_photz``, ``ln_break``, ``n_lines``, ``explains``: bitmask of the peaks, in the order of
    ``peaks_px``, that the mode explains -- claimed, its seed, or within :data:`NEAR_PEAK_FWHM` of a claimed one).

    ``close_sigma_px``: the kernel sigma that sets the :data:`CLOSE_PAIR_FWHM` reach (default ``sigma_k_px``).  With
    a kernel broadened for the source's morphology the reach stays that of the line-spread function: the broad
    kernel already absorbs an extended line's shoulders, and a reach of 3 broadened FWHM would deny the [OIII]4959
    partner (13 px from 5007 at z = 1.8) any credit while a nuisance line still collects it in full.
    """

    wave_A = np.asarray(wave_A, float)
    n_pix = len(wave_A)
    d_wave = float(np.median(np.diff(wave_A)))
    lo = float(wave_A[good].min()) + EDGE_INNER_A
    hi = float(wave_A[good].max()) - EDGE_INNER_A
    lo_e = float(wave_A[good].min()) + edge_A
    hi_e = float(wave_A[good].max()) - edge_A
    peaks_px = np.atleast_1d(np.asarray(peaks_px, float))
    if peaks_px.size == 0 or hi <= lo:
        return []
    pix = np.arange(n_pix, dtype=float)
    names = TEMPLATE_LINES
    rest = np.array([template_rest(n) for n in names])
    offs = np.asarray(SEED_OFFSETS_PX)
    lam_seed = np.interp(peaks_px[:, None] + offs[None, :], pix, wave_A)  # (n_p, n_off)
    z_all = lam_seed[:, :, None] / rest[None, None, :] - 1.0
    seed_peak_all = np.broadcast_to(np.arange(len(peaks_px))[:, None, None], z_all.shape).ravel()
    z_all = z_all.ravel()
    ok = (z_all >= 0) & (z_all <= z_max)
    if not ok.any():
        return []
    z_seed, first = np.unique(np.round(z_all[ok], 6), return_index=True)
    seed_peak = seed_peak_all[ok][first]
    n_h = len(z_seed)

    obs = rest[None, :] * (1 + z_seed[:, None])  # (n_h, n_l)
    xpix = np.interp(obs, wave_A, pix)
    # each line is measured at the best of a few positions within
    # +-LINE_SHIFT_PX of its prediction: relative line positions are good to
    # a few tenths of a pixel (calibration, morphology), and at S/N 30 a 0.3 px
    # miss costs ~50 in chi2, more than any physical argument is worth
    shifts = np.linspace(-LINE_SHIFT_PX, LINE_SHIFT_PX, 5)
    xs = xpix[:, :, None] + shifts
    d2s = np.interp(xs, pix, den2)
    nms = np.interp(xs, pix, num)
    with np.errstate(divide="ignore", invalid="ignore"):
        sn_s = np.where(d2s > 0, nms / np.sqrt(d2s) / noise_scale, -np.inf)
    k = np.argmax(sn_s, 2)
    # weak lines stay at the prediction: the best of five positions would
    # turn noise into a ~0.5 sigma bias exactly where it decides between
    # hypotheses, and alignment only matters at high S/N
    k = np.where(np.take_along_axis(sn_s, k[..., None], 2)[..., 0] >= SHIFT_MIN_SNR, k, len(shifts) // 2)[..., None]
    d2 = np.take_along_axis(d2s, k, 2)[..., 0]
    nm = np.take_along_axis(nms, k, 2)[..., 0]
    meas = (obs >= lo) & (obs <= hi) & (np.interp(xpix, pix, cover) >= 0.6) & (d2 > 0)
    edge_zone = (obs < lo_e) | (obs > hi_e)
    sig_t = instrumental_sigma_A(np.where(meas, obs, wave_A[0])) / d_wave
    q = np.sqrt(sigma_k_px**2 + sig_t**2)  # amplitude -> flux (common factors dropped)
    with np.errstate(divide="ignore", invalid="ignore"):
        F = np.where(meas, nm / d2, 0.0) * q
        ivar = np.where(meas, d2 / (noise_scale * q) ** 2, 0.0)
    pk_snr = np.interp(peaks_px, pix, num) / np.sqrt(np.maximum(np.interp(peaks_px, pix, den2), 1e-300)) / noise_scale
    dx = xpix[:, :, None] - peaks_px[None, None, :]  # (n_h, n_l, n_p)
    # matched-filter response at a peak to a line dx away (line ~ kernel
    # width), the line allowed its LINE_SHIFT_PX towards the peak
    dxe = np.maximum(np.abs(dx) - LINE_SHIFT_PX, 0.0)
    resp = np.exp(-(dxe**2) / (4 * sigma_k_px**2))

    def claimed_by(model):
        with np.errstate(invalid="ignore"):
            msnr = np.where(meas, model * np.sqrt(ivar), 0.0)
        return (msnr[:, :, None] * resp).sum(1) >= 0.5 * pk_snr[None, :]  # (n_h, n_p)

    ssn0 = np.where(meas, nm / np.sqrt(np.where(d2 > 0, d2, np.inf)) / noise_scale, -np.inf)
    close = np.abs(xpix[:, :, None] - xpix[:, None, :]) <= CLOSE_PAIR_FWHM * 2.3548 * (close_sigma_px or sigma_k_px)
    no_credit = (close & (ssn0[:, None, :] > ssn0[:, :, None]) & meas[:, None, :]).any(2)
    at_peak = (np.abs(dx) <= 1.5 + LINE_SHIFT_PX).any(2)
    weak = ~at_peak | edge_zone
    gain, model = _template_gain(F, ivar, no_credit, weak)
    claimed = claimed_by(model)
    # second pass: lines in the matched-filter reach of a peak the template
    # does not claim are that peak's light, not evidence for this redshift
    reach = resp * pk_snr[None, None, :] >= 1.0  # the peak adds >= 1 sigma at the line
    blocked = (reach & ~claimed[:, None, :]).any(2)
    if blocked.any():
        redo = blocked.any(1)
        g2, m2 = _template_gain(F[redo], np.where(blocked[redo], 0.0, ivar[redo]), no_credit[redo], weak[redo])
        gain[redo], model[redo] = g2, m2
        ivar = np.where(blocked, 0.0, ivar)
        claimed = claimed_by(model)
    with np.errstate(invalid="ignore"):
        msnr = np.where(ivar > 0, model * np.sqrt(ivar), 0.0)
        ssnr = np.where(meas, F * np.sqrt(np.where(meas, d2 / (noise_scale * q) ** 2, 0.0)), np.nan)
    seed_ok = claimed[np.arange(n_h), seed_peak]
    unclaimed = ~claimed
    unclaimed[np.arange(n_h), seed_peak] = False
    # a peak this close to a claimed one is structure of that feature (an
    # extended source's line is broader than the kernel and can split), not
    # an independent line that a nuisance must explain
    sep = np.abs(peaks_px[:, None] - peaks_px[None, :]) <= NEAR_PEAK_FWHM * 2.3548 * sigma_k_px
    near_claimed = (claimed[:, None, :] & sep[None, :, :]).any(2)
    unclaimed &= ~near_claimed
    # the peaks each hypothesis explains (claimed, its seed, or structure of a claimed feature), as a bitmask over
    # ``peaks_px`` in the order given (post/zbest.py: a strong, clean, on-trace peak must be explained)
    explained = ~unclaimed
    explains = (explained[:, :62].astype(np.int64) << np.arange(min(len(peaks_px), 62), dtype=np.int64)).sum(1)
    nuis_gain = (np.maximum(pk_snr**2 - 2 * NUISANCE_COST, 0.0)[None, :] * unclaimed).sum(1)
    brighter = unclaimed & (pk_snr[None, :] > msnr.max(1)[:, None])
    nuis_gain -= 2 * NUISANCE_BRIGHTER_COST * brighter.sum(1)
    valid = seed_ok & (gain > 0) & (msnr > 0).any(1)
    if not valid.any():
        return []
    anchor_i = np.argmax(msnr, 1)
    anchors = np.array(names)[anchor_i]
    # A doublet's weak member is the strongest line in band only when its
    # partner has left the band ([OIII]4959 with 5007 beyond the red edge);
    # the hypothesis is then still "an [OIII] emitter" and gets that prior.
    prior_name = anchors.copy()
    col = {n: i for i, n in enumerate(names)}
    for c in COMPONENTS:
        lead = c.lines[0][0]
        for ln, _ in c.lines[1:]:
            if c.name != "H" and ln in col:
                sel = (anchors == ln) & ~meas[:, col[lead]]
                prior_name[sel] = lead
    ln_line = np.log([_prior(a) for a in prior_name])
    phot = phot or PhotPrior()
    ln_pz = phot.log_pz(z_seed)
    ln_brk = phot.log_break(z_seed)
    logpost = np.where(valid, 0.5 * (gain + nuis_gain) + ln_line + ln_pz + ln_brk, -np.inf)

    order = np.argsort(-logpost)
    kept = []
    lnz = np.log1p(z_seed)
    for i in order:
        if not np.isfinite(logpost[i]):
            break
        if any(abs(lnz[i] - lnz[j]) < MODE_MERGE for j in kept):
            continue
        kept.append(i)
        if len(kept) >= 4 * max_modes:
            break
    lp = logpost[kept]
    p = np.exp(lp - lp.max())
    p /= p.sum()
    # every kept mode with its log terms apart (SAPPHIRES ``modes_all``), so a new photo-z / size prior or a
    # recalibrated line prior can be applied later without refitting (post/zbest.py):
    # logpost = ln_data + ln_prior + ln_photz + ln_break
    with np.errstate(invalid="ignore"):
        nl = np.sum((msnr >= 3.0) & (np.nan_to_num(ssnr, nan=-1.0) >= 3.0) & meas, axis=1)
    modes_all = {
        "z": z_seed[kept].astype(float), "anchor": [str(LINE_ALIAS.get(anchors[i], anchors[i])) for i in kept],
        "ln_data": (0.5 * (gain[kept] + nuis_gain[kept])).astype(float), "ln_prior": ln_line[kept].astype(float),
        "ln_photz": np.asarray(ln_pz)[kept].astype(float), "ln_break": np.asarray(ln_brk)[kept].astype(float),
        "n_lines": nl[kept].astype(int), "explains": explains[kept].astype(np.int64),
    }
    out = []
    for j, i in enumerate(kept[:max_modes]):
        inb = np.where(meas[i])[0]
        out.append({
            "z": float(z_seed[i]), "anchor": LINE_ALIAS.get(anchors[i], anchors[i]), "logpost": float(logpost[i]),
            "gain": float(gain[i]), "nuisance_gain": float(nuis_gain[i]), "p": float(p[j]), "ln_prior_line": float(ln_line[i]),
            "ln_photz": float(ln_pz[i]), "ln_break": float(ln_brk[i]),
            "n_unclaimed": int(unclaimed[i].sum()),
            "model_snr": {LINE_ALIAS.get(names[k], names[k]): float(msnr[i, k]) for k in inb},
            "meas_snr": {LINE_ALIAS.get(names[k], names[k]): float(ssnr[i, k]) for k in inb},
            "n_lines": int(np.sum((msnr[i, inb] >= 3.0) & (ssnr[i, inb] >= 3.0))), "explains": int(explains[i]),
            "modes_all": modes_all,
        })
    return out


# --------------------------------------------------------------------------
# driver (SAPPHIRES linefit.analyze_spectrum, detection + identification)
# --------------------------------------------------------------------------

#: Detections closer than this to either end of the usable band are rejected (continuum-model residuals).
EDGE_REJECT_UM = 0.05


def matched_filter_snr(flam, elam, good, sigma_px: float):
    """S/N of a Gaussian line of width ``sigma_px`` centred on each pixel."""

    num, den2, _ = matched_filter_parts(flam, elam, good, sigma_px)
    with np.errstate(invalid="ignore", divide="ignore"):
        snr = np.where(den2 > 0, num / np.sqrt(den2), 0.0)
    snr[~good] = 0.0
    return snr


def _subpixel_peaks(snr: np.ndarray, pk: np.ndarray) -> np.ndarray:
    out = pk.astype(float).copy()
    for k, i in enumerate(pk):
        if 0 < i < len(snr) - 1:
            a, b, c = snr[i - 1], snr[i], snr[i + 1]
            den = a - 2 * b + c
            if den < 0:
                out[k] = i + float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    return out


def prepare_spectrum(wave_um, flam, elam, edge_trim_px: int = 10, err_clip: float = 2.5):
    """``(wave_A, flam, elam, good)``: usable G150 range, trimmed edges, error outliers masked."""

    wave_A = np.asarray(wave_um, float) * 1e4
    flam, elam = np.asarray(flam, float), np.asarray(elam, float)
    good = np.isfinite(flam) & np.isfinite(elam) & (elam > 0)
    good &= (wave_A >= USABLE_RANGE_UM[0] * 1e4) & (wave_A <= USABLE_RANGE_UM[1] * 1e4)
    if good.sum() < 50:
        return wave_A, flam, elam, good
    idx = np.where(good)[0]
    good[: max(idx[0] + edge_trim_px, 0)] = False
    good[idx[-1] - edge_trim_px + 1:] = False
    med = np.nanmedian(elam[good]) if good.any() else np.nan
    if np.isfinite(med) and med > 0:
        good &= elam < err_clip * med
    return wave_A, flam, elam, good


@dataclass
class LineIdResult:
    z: float = np.nan
    anchor: str = ""
    p_best: float = np.nan
    z_second: float = np.nan
    anchor_second: str = ""
    p_second: float = 0.0
    n_lines: int = 0
    gain: float = np.nan
    logpost: float = np.nan
    prior_terms: str = ""
    noise_scale: float = np.nan
    n_peaks: int = 0
    meas_snr: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)
    modes: list = field(default_factory=list)
    modes_all: dict = field(default_factory=dict)  # every kept mode, log terms apart (score_redshifts)
    peaks: list = field(default_factory=list)      # the seed peaks [(wave_A, snr)], strongest first (modes' ``explains`` bits)
    sigma_px: float = np.nan                       # matched-filter kernel sigma (pixels of the 1-D spectrum)

    @property
    def ambiguous(self) -> bool:
        return bool(np.isfinite(self.p_best) and self.p_best < AMBIGUOUS_P_BEST)


def identify_spectrum(wave_um, flam, elam, phot: PhotPrior | None = None, detect_snr: float = 4.0,
                      spatial_fwhm_px: float | None = None, max_peaks: int = 6,
                      morph_fwhm_A: float | None = None) -> LineIdResult:
    """Detect emission lines in a (continuum-subtracted) 1-D spectrum and identify the redshift.

    ``flam``/``elam`` in any common unit.  The matched filter's noise is
    calibrated on the data (correlated noise from resampling), peaks narrower
    than the line-spread function and peaks at the band edges are rejected, and
    the six strongest seed :func:`score_redshifts`.

    ``morph_fwhm_A``: the source's extent along the dispersion beyond the PSF, as a line FWHM in Angstrom
    (:func:`romanxyz.post.lines.morph_fwhm_A`); the matched filter's kernel is then the line-spread function and
    this added in quadrature (an extended source's lines are broader than the LSF: a point-source kernel splits
    them into several peaks and measures them on their cores).  None or 0: the point-source kernel.
    """

    out = LineIdResult()
    wave_A, flam, elam, good = prepare_spectrum(wave_um, flam, elam)
    if good.sum() < 150:
        out.flags.append("low_coverage")
        return out
    d_wave = float(np.median(np.diff(wave_A)))
    sig_A = float(np.median(instrumental_sigma_A(wave_A[good], d_wave, spatial_fwhm_px)))
    sig_lsf_px = sig_A / d_wave
    if morph_fwhm_A is not None and np.isfinite(morph_fwhm_A) and morph_fwhm_A > 0:
        sig_A = float(np.hypot(sig_A, morph_fwhm_A / 2.3548))
    sig_px = sig_A / d_wave
    out.sigma_px = sig_px
    snr = matched_filter_snr(flam, elam, good, sig_px)
    narrow = matched_filter_snr(flam, elam, good, 0.5)

    def _noise_scale(arr):
        v = arr[good & np.isfinite(arr)]
        if v.size < 100:
            return 1.0
        return float(max(1.4826 * np.median(np.abs(v - np.median(v))), 1.0))

    out.noise_scale = _noise_scale(snr)
    snr = snr / out.noise_scale
    narrow = narrow / _noise_scale(narrow)
    from scipy.signal import find_peaks

    pk, props = find_peaks(snr, height=detect_snr, distance=max(1, int(3 * sig_px)))
    pk_snr = props.get("peak_heights", snr[pk])
    out.n_peaks = int(len(pk))
    if len(pk) >= 12:
        out.flags.append("crowded_veto")
        return out
    keep = snr[pk] >= 0.6 * narrow[pk]                       # not a spike
    lo_um, hi_um = wave_A[good].min() / 1e4, wave_A[good].max() / 1e4
    keep &= (wave_A[pk] / 1e4 - lo_um > EDGE_REJECT_UM) & (hi_um - wave_A[pk] / 1e4 > EDGE_REJECT_UM)
    pk, pk_snr = pk[keep], pk_snr[keep]
    if len(pk) == 0:
        out.flags.append("no_lines")
        return out
    order = np.argsort(pk_snr)[::-1][:max_peaks]
    pk = pk[order]
    num, den2, cover = matched_filter_parts(flam, elam, good, sig_px)
    phot = phot or PhotPrior()
    pk_sub = _subpixel_peaks(snr, pk)
    out.peaks = [(float(np.interp(x, np.arange(len(wave_A)), wave_A)), float(snr[i])) for x, i in zip(pk_sub, pk)]
    modes = score_redshifts(wave_A, num, den2, cover, good, out.noise_scale, sig_px, pk_sub,
                            edge_A=EDGE_REJECT_UM * 1e4, phot=phot, close_sigma_px=sig_lsf_px)
    if not modes:
        out.flags.append("no_hypothesis")
        return out
    best = modes[0]
    out.z, out.anchor, out.p_best, out.n_lines = best["z"], best["anchor"], best["p"], best["n_lines"]
    out.gain, out.logpost, out.meas_snr = best["gain"], best["logpost"], best["meas_snr"]
    out.prior_terms = phot.label()
    if len(modes) > 1:
        out.z_second, out.anchor_second, out.p_second = modes[1]["z"], modes[1]["anchor"], modes[1]["p"]
    out.modes = modes
    out.modes_all = modes[0].get("modes_all", {})
    if out.ambiguous:
        out.flags.append("ambiguous")
    return out
