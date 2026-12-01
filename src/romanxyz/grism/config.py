"""Grism extraction configuration (port of SAPPHIRES ``WFSSExtractionConfig``)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any


@dataclass(frozen=True)
class GrismConfig:
    # Common wavelength grid for coadds (microns); ~native 10.8 A/px.
    wavelength_min_um: float = 0.95
    wavelength_max_um: float = 1.95
    wavelength_step_um: float = 0.001
    # 2-D cross-dispersion half-width (pixels; 10 px = 1.1").
    trace_aperture_pix: int = 10
    # 1-D boxcar half-width (pixels) and recentring search window.
    extract1d_aperture_pix: int = 2
    extract1d_recenter: bool = True
    extract1d_recenter_max_pix: float = 3.0
    extract1d_min_valid_pixels: int = 150
    # Optimal-extraction profile: direct (the direct image's; the 2-D data without one) | auto (2-D data where
    # bright, else the direct image) | data.
    extract1d_profile: str = "direct"
    min_frames: int = 1
    # Keep each exposure's 2-D cutout next to the coadd (needed for kinematic fits).
    save_frames: bool = True
    # 2-D product format: 2 = coadd file + per-exposure sidecar (romanxyz.grism.spec2d), 1 = one file
    product_format: int = 2
    sidecar_compression: str = "GZIP_2"      # lossless tile compression of the sidecar; "none" for fast full reads
    # Extended sources (direct-image half-light radius >= this, px; 0 = every source) keep everything: per-roll
    # coadds, all per-exposure planes, line stamps / maps (kinematics).  Compact sources keep the coadd and, per
    # exposure, only ``compact_frame_planes`` (+ WAVE-i) for the per-exposure line checks.
    extended_min_flux_radius: float = 1.8
    compact_frame_planes: tuple = ("LINE2D", "WHT2D", "DQ2D")
    # Exposures whose sky dispersion direction at the source (PA_DISP) agrees within this (deg) are one roll: the
    # -ROLL<r> coadds, ALIGNROLL_*, STATS roll_index and the roll check use these groups.
    roll_group_tol_deg: float = 2.0
    # extract2d: grism frames kept open per worker (LRU); bounds the worker's memory.
    frame_cache_frames: int = 24
    # Direct-to-grism astrometric uncertainty added to each source's centroid error (pixels).
    astrometry_sigma_pix: float = 0.0
    # 1-D extraction: boxcar is always written; optimal (Horne 1986) alongside it.
    optimal: bool = True
    # Source selection for extraction.
    source_min_snr: float = 10.0
    source_max_count: int = 0
    source_min_flux_radius: float = 0.0
    # Only sources the other detection-band exposures confirm (imaging/confirm.py: column repeat_confirmed).
    source_require_repeat: bool = True
    # A file of source IDs (one per line, or an ECSV with an ID column): extract exactly these, no other cut
    # (e.g. forced extraction of known external redshifts).
    source_ids_file: str = ""
    source_min_coverage: float = 0.3
    detector_npix: int = 4088
    edge_pix: int = 4
    # Flux unit of extracted spectra: f_lambda in units of 1e-17 erg/s/cm^2/A.
    flux_scale: float = 1e-17
    line_search: bool = True
    # Set by the workflow when restricted calibration assets are in use (products get RESTRICT = T).
    restricted: bool = False
    trace: dict = field(default_factory=dict)
    sensitivity: dict = field(default_factory=dict)
    # Do the exposures agree on the lines before they are coadded (grism/rollcheck.py)?
    roll_check: dict = field(default_factory=dict)

    @property
    def wavelength_range(self) -> tuple[float, float]:
        return (self.wavelength_min_um, self.wavelength_max_um)


def build_grism_config(user: dict[str, Any] | None = None) -> GrismConfig:
    user = dict(user or {})
    flat: dict[str, Any] = {}
    for section in ("extraction", "source_selection", "extract1d"):
        flat.update(user.pop(section, {}) or {})
    flat.update({k: v for k, v in user.items() if not isinstance(v, dict) or k in ("trace", "sensitivity", "roll_check")})
    aliases = {"aperture_pix": "extract1d_aperture_pix", "recenter": "extract1d_recenter",
               "recenter_max_pix": "extract1d_recenter_max_pix", "min_valid_pixels": "extract1d_min_valid_pixels", "profile": "extract1d_profile",
               "min_snr": "source_min_snr", "max_count": "source_max_count", "min_coverage": "source_min_coverage",
               "min_flux_radius": "source_min_flux_radius", "require_repeat": "source_require_repeat",
               "ids_file": "source_ids_file"}
    valid = set(GrismConfig.__dataclass_fields__)
    clean = {}
    for key, value in flat.items():
        name = aliases.get(key, key)
        if name in valid and value is not None:
            clean[name] = value
    return replace(GrismConfig(), **clean)
