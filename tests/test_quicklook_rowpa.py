"""quicklook_candidates.rowpa_split: the ROWPA split between two roll directions comes from the data."""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("quicklook_candidates",
                                              Path(__file__).parents[1] / "scripts" / "quicklook_candidates.py")
qc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qc)


def test_rowpa_split_two_rolls_one_roll_and_override():
    two = [40.2, 41.0, 42.5, np.nan, 49.0, 49.4]
    assert qc.rowpa_split(two) == 0.5 * (42.5 + 49.0)          # midpoint of the largest gap; NaN ignored
    assert qc.rowpa_split([120.0, 120.6, 121.3]) == np.inf      # one roll (gaps < min_gap): all in the first column
    assert qc.rowpa_split([]) == np.inf and qc.rowpa_split([10.0]) == np.inf
    assert qc.rowpa_split([120.0, 121.3], min_gap=1.0) == 120.65
