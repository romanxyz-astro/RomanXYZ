"""One-screen health check of a RomanXYZ group run: what to look at before trusting it.

    pixi run python scripts/status_summary.py <output_root>/<group>

Prints, with the thresholds of the commissioning checklist (~/roman_grism/COMMISSIONING.md):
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
for chain in ("imaging", "grism"):
    for f in sorted((run / chain / "status").glob("*.ecsv")):
        t = Table.read(f, format="ascii.ecsv")
        c = Counter(str(s) for s in t["status"])
        bad = {k: v for k, v in c.items() if k not in ("completed", "skipped_existing")}
        say(not bad, f"{f.stem}: {dict(c)}")
        for r in t[[str(s) not in ("completed", "skipped_existing") for s in t["status"]]][:3]:
            print(f"          {r['input_file']}: {str(r['notes'])[:200]}")

off = run / "grism" / "tracecal" / "trace_offsets.ecsv"
if off.exists():
    t = Table.read(off, format="ascii.ecsv")
    print("-- tracecal")
    if "status" in t.colnames:
        st = Counter(str(s) for s in t["status"])
        say("rejected" not in st, f"SCA gate: {dict(st)}" + (f"; rejected: {list(t['sca'][t['status'] == 'rejected'])}" if "rejected" in st else ""))
        lin = t[np.isin(t["status"], ["linear", "constant"])]
        if len(lin):
            say(np.nanmax(lin["dy_rms"]) < 8, f"corrected SCAs: dy residual rms {np.nanmin(lin['dy_rms']):.1f}-{np.nanmax(lin['dy_rms']):.1f} px "
                f"(want < 8); raw offsets {np.nanmin(lin['dy_sigma_raw']):.0f}-{np.nanmax(lin['dy_sigma_raw']):.0f} px")
        say(np.nanmax(np.abs(t["dx_c0"])) < 1.0, f"cross-dispersion offsets |dx| <= {np.nanmax(np.abs(t['dx_c0'])):.2f} px (want < 1)")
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
    t = Table.read(lc, format="ascii.ecsv")
    c = np.asarray(t["center_A"], float)
    edge = np.mean((c < 10000) | (c > 19000)) if len(t) else 0.0
    print("-- line candidates")
    print(f"        {len(t)} candidates, {int(np.sum(t['clean']))} clean")
    say(edge < 0.03, f"within 500 A of 0.95/1.95 um: {edge:.1%} (want ~0 with the band-edge cut)")
    if "roll_check" in t.colnames:
        print(f"        clean candidates by roll check: {dict(Counter(str(s) for s in t['roll_check'][np.asarray(t['clean'], bool)]))}")
