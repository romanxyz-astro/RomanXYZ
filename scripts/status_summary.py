"""One-screen health check of a RomanXYZ group run: what to look at before trusting it.

    pixi run python scripts/status_summary.py <output_root>/<group>

Prints, with pass/check thresholds:
step statuses and errors; tracecal (gate status per SCA, same-star scatter raw and corrected);
the roll check (fraction of sources whose exposures disagree, median shift); line candidates
(clean fraction, band-edge leftovers).
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
from astropy.table import Table


def say(ok, text):
    print(("  ok    " if ok else "  CHECK ") + text)


run = Path(sys.argv[1])
print(f"== {run}")
n_grism = len(list((run / "grism" / "prepared").glob("*_prep.fits")))
n_direct = len(list((run / "imaging" / "prepared").glob("*.fits")))
say(n_grism > 0 and n_direct > 0, f"exposures in this group: {n_grism} grism, {n_direct} direct"
    + ("" if n_grism and n_direct else "  -- a group needs both; check grouping (grouping.mode) and the files' kind"))
for chain in ("imaging", "grism"):
    for f in sorted((run / chain / "status").glob("*.ecsv")):
        t = Table.read(f, format="ascii.ecsv")
        c = Counter(str(s) for s in t["status"])
        bad = {k: v for k, v in c.items() if k not in ("completed", "skipped_existing", "skipped")}
        say(not bad, f"{f.stem}: {dict(c)}")
        for r in t[[str(s) not in ("completed", "skipped_existing", "skipped") for s in t["status"]]][:3]:
            print(f"          {Path(str(r['input_file'])).name}: {str(r['notes'])[:400]}")

off = run / "grism" / "tracecal" / "trace_offsets.ecsv"
if off.exists():
    t = Table.read(off, format="ascii.ecsv")
    print("-- tracecal")
    n_cal, n_dx, n_dy = (t.meta.get(k) for k in ("n_calibrators", "n_measured_dx", "n_measured_dy"))
    if n_cal is not None:
        print(f"        calibrator stars: {n_cal} selected, {n_dx} measured across the dispersion, {n_dy} along it")
    if n_cal == 0:
        say(False, "NO STARS: no bright, compact, isolated source with S/N >= grism.tracecal.min_snr on the grism frames. "
            "Nothing is wrong with the model; this field cannot calibrate it. Lower grism.tracecal.min_snr (e.g. 20), "
            "or rely on a stellar/calibration field")
    elif n_cal and not n_dx:
        say(False, "STARS FOUND BUT NOT MEASURED: none of their traces is within grism.tracecal.search_x_pix (15 px) across "
            "the dispersion of where the model puts it. Look at grism/plots; the pre-flight model (or the direct-to-grism "
            "astrometry) may be far off. Raise search_x_pix, or rebuild the model (section 5)")
    elif n_dx and not n_dy:
        say(False, "TRACES FOUND BUT NO WAVELENGTH ZERO POINT: the along-dispersion fit hit the search edge "
            "(grism.tracecal.search_pix, 250 px). Raise search_pix, or rebuild the model (section 5)")
    if len(t) == 0:
        if n_cal is None:
            say(False, "no SCA had enough calibrator stars: no correction, default wavelength error")
    elif "status" in t.colnames:
        st = Counter(str(s) for s in t["status"])
        say("rejected" not in st, f"SCA gate: {dict(st)}" + (f"; rejected: {list(t['sca'][t['status'] == 'rejected'])}" if "rejected" in st else ""))
        lin = t[np.isin(t["status"], ["quadratic", "linear", "constant"])]
        if len(lin):
            say(np.nanmax(lin["dy_rms"]) < 8, f"corrected SCAs: dy residual rms {np.nanmin(lin['dy_rms']):.1f}-{np.nanmax(lin['dy_rms']):.1f} px "
                f"(want < 8); raw offsets {np.nanmin(lin['dy_sigma_raw']):.0f}-{np.nanmax(lin['dy_sigma_raw']):.0f} px")
        if len(lin):
            say(np.nanmax(lin["dx_rms"]) < 1.0, f"corrected SCAs: cross-dispersion star scatter dx_rms {np.nanmin(lin['dx_rms']):.2f}-"
                f"{np.nanmax(lin['dx_rms']):.2f} px (want < 1; the offsets themselves, up to {np.nanmax(np.abs(lin['dx_c0'])):.0f} px, "
                f"are the correction); then the centring test (products quality/centring_test.ecsv)")
        if t.meta.get("coarse_alignment"):
            print(f"        coarse alignment (data vs model translation): {', '.join(t.meta['coarse_alignment'])}")
        if t.meta.get("pair_n"):
            say(t.meta["pair_rms_corrected"] < 3, f"same stars in different exposures: dy rms {t.meta['pair_rms_raw']:.1f} px raw -> "
                f"{t.meta['pair_rms_corrected']:.1f} px corrected (N={t.meta['pair_n']}; want < 3)")
    else:
        say(False, "old-format table (no gate): re-run --step tracecal")

rc = run / "grism" / "extract2d" / "roll_check.ecsv"
if rc.exists():
    t = Table.read(rc, format="ascii.ecsv")
    st = Counter(str(s) for s in t["roll_check"])
    tested = sum(v for k, v in st.items() if k in ("ok", "shift", "missing", "offtrace"))
    flagged = sum(v for k, v in st.items() if k in ("shift", "missing", "offtrace"))
    sh = np.asarray(t["roll_shift_pix"], float)[np.isin(t["roll_check"], ["ok", "shift"])]
    print("-- roll check (do a source's exposures agree on its line?)")
    print(f"        {dict(st)}")
    if tested:
        say(st.get("shift", 0) / tested < 0.05, f"'shift' {st.get('shift', 0) / tested:.0%} of tested (want < 5 %; more = trace zero points disagree)")
        say(flagged / tested < 0.3, f"all flags {flagged / tested:.0%} of tested")
    if sh.size:
        say(np.median(sh) < 2.5, f"median |line shift| between exposures {np.median(sh):.1f} px (want < 2.5)")

lc = run / "grism" / "line_search" / "line_candidates.ecsv"
if lc.exists():
    from romanxyz.grism.line_search import best_per_source

    t = best_per_source(Table.read(lc, format="ascii.ecsv"))     # one row per source (rank 1)
    c = np.asarray(t["center_A"], float)
    edge = np.mean((c < 10000) | (c > 19000)) if len(t) else 0.0
    print("-- line candidates")
    print(f"        {len(t)} sources with a line (best candidate), {int(np.sum(t['clean']))} clean")
    say(edge < 0.03, f"within 500 A of 0.95/1.95 um: {edge:.1%} (want ~0 with the band-edge cut)")
    if "roll_check" in t.colnames:
        print(f"        clean candidates by roll check: {dict(Counter(str(s) for s in t['roll_check'][np.asarray(t['clean'], bool)]))}")
