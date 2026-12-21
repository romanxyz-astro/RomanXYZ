"""Rigid per-exposure trace constants for frames without calibrators of their own (tracecal.rigid_fill)."""

from __future__ import annotations

import numpy as np
import pytest

from romanxyz.grism.tracecal import exposure_of, rigid_fill


def test_rigid_fill_from_the_other_scas():
    rng = np.random.default_rng(4)
    exps = [f"r0108801001001011001_{k:04d}" for k in range(1, 9)]
    shift = {e: (rng.uniform(-12, 12), rng.uniform(-4, 4)) for e in exps}          # unguided pointing errors
    bias = {s: ((4.0, -1.0) if s == 15 else (0.0, 0.0)) for s in range(1, 19)}    # an SCA with constants of its own
    sols = {}
    for e in exps:
        for s in range(1, 19):
            f = f"{e}_wfi{s:02d}_grism_cal"
            if s in (14, 17) and e in exps[4:]:            # no calibrators on these SCAs in half of the exposures
                sols[f] = (s, 0.0, 0.0, 0, "none")
            elif s == 9 and e in exps[:4]:                  # SCA 9 only seen in the first half
                sols[f] = (s, 0.0, 0.0, 0, "none")
            else:
                sols[f] = (s, shift[e][0] + bias[s][0] + rng.normal(0, 0.1), shift[e][1] + bias[s][1] + rng.normal(0, 0.2), 20, "ok")
    assert exposure_of(f"{exps[0]}_wfi14_grism_cal") == exps[0]
    out = rigid_fill(sols, eligible=exps)
    for e in exps[4:]:
        for s in (14, 17):
            v = out[f"{e}_wfi{s:02d}_grism_cal"]
            assert v[4] == "rigid" and v[3] >= 15
            assert v[1] == pytest.approx(shift[e][0], abs=0.15) and v[2] == pytest.approx(shift[e][1], abs=0.3)
    for e in exps[:4]:                                      # an SCA seen in other exposures keeps its own term
        assert out[f"{e}_wfi09_grism_cal"][1] == pytest.approx(shift[e][0], abs=0.15)
    assert out[f"{exps[0]}_wfi01_grism_cal"] == sols[f"{exps[0]}_wfi01_grism_cal"]       # own constants untouched
    # only the eligible (unguided) exposures; too few other SCAs: nothing; SCAs outside scas_ok are ignored
    assert rigid_fill(sols, eligible=exps[:1])[f"{exps[5]}_wfi14_grism_cal"][4] == "none"
    assert rigid_fill(sols, eligible=exps, min_scas=40)[f"{exps[5]}_wfi14_grism_cal"][4] == "none"
    assert rigid_fill(sols, eligible=exps, scas_ok={1, 2, 3})[f"{exps[5]}_wfi14_grism_cal"][4] == "none"
    assert rigid_fill({}, None) == {}
