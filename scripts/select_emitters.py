"""Robust emission-line galaxies: command line for :mod:`romanxyz.post.emitters` (the selection is documented there;
the pipeline step is ``romanxyz run-post-group --step emitters``).

    pixi run python scripts/select_emitters.py <output_root>/<group> [--snr 10] [--max-contam 0.2] [--exp-snr 3]
                                               [--out <group>/emitters_robust.ecsv]

``--star-table`` writes ``<group>/star_flags.ecsv`` (the star veto of every line-search source) and exits;
``--veto-only`` applies the star veto to an existing ``--out`` table; ``--strict-roll <table>`` adds ``strict_roll``.
The module's functions are re-exported here (``exposure_test``, ``exposure_snr``, ``EXP_SYS_FRAC``, ...) for scripts that
import this file; ``star_template`` is looked up here at run time, so a caller may replace it.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.table import Table

from romanxyz.post.emitters import *  # noqa: F401,F403 - re-exported for scripts that import select_emitters
from romanxyz.post.emitters import EMITTER_DEFAULTS, apply_star_veto, select_robust, star_flags_table, star_template  # noqa: F401


def _template(group, cat, **kw):
    return star_template(group, cat, **kw)       # this module's name, so a replaced star_template is used


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", type=Path)
    ap.add_argument("--snr", type=float, default=EMITTER_DEFAULTS["snr"])
    ap.add_argument("--max-contam", type=float, default=EMITTER_DEFAULTS["max_contam"])
    ap.add_argument("--exp-snr", type=float, default=EMITTER_DEFAULTS["exp_snr"])
    ap.add_argument("--max-each", type=int, default=EMITTER_DEFAULTS["max_each"], help="up to this many exposures: test each; more: two halves")
    ap.add_argument("--fwhm", type=float, nargs=2, default=EMITTER_DEFAULTS["fwhm"])
    ap.add_argument("--pair-snr", type=float, default=EMITTER_DEFAULTS["pair_snr"])
    ap.add_argument("--ignore-roll-check", action="store_true", help="products made before the PA_DISP roll grouping")
    ap.add_argument("--no-ontrace", action="store_true", help="do not require line_ontrace (the line on the source's trace)")
    ap.add_argument("--no-tilt", action="store_true", help="do not add the tilted-line flag columns")
    ap.add_argument("--strict-roll", type=Path, default=None,
                    help="add strict_roll = ID in this table (emitters selected with the per-roll check)")
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--keep-stars", action="store_true", help="keep sources the star veto flags (star_flag column)")
    ap.add_argument("--veto-only", action="store_true", help="apply the star veto to the existing --out table and exit")
    ap.add_argument("--star-table", action="store_true",
                    help="write <group>/star_flags.ecsv (star_veto of every line-search source, rank 1) and exit")
    ap.add_argument("--star-class", default="auto",
                    help="star/galaxy classification (auto: <group>/imaging/catalogs/star_class.ecsv if present; none: off; or a path)")
    ap.add_argument("--zbest", type=Path, default=None,
                    help="adopted redshifts (default <group>/post/redshifts_best.ecsv; romanxyz run-post-group --step zbest)")
    a = ap.parse_args()

    out = a.out or a.group / "emitters_robust.ecsv"
    if a.star_table:
        star_flags_table(a.group, a.out, star_class=a.star_class, template_fn=_template)
        return
    if a.veto_only:
        t = Table.read(out, format="ascii.ecsv")
        if "star_flag" in t.colnames:
            raise SystemExit(f"{out} already has star_flag")
        t = apply_star_veto(a.group, t, out, keep=a.keep_stars, star_class=a.star_class, template_fn=_template)
        t.write(out, format="ascii.ecsv", overwrite=True)
        print(f"{len(t)} robust emitters -> {out}")
        return
    cfg = {"snr": a.snr, "max_contam": a.max_contam, "exp_snr": a.exp_snr, "max_each": a.max_each, "fwhm": tuple(a.fwhm),
           "pair_snr": a.pair_snr, "ontrace": not a.no_ontrace, "ignore_roll_check": a.ignore_roll_check,
           "star_class": a.star_class, "keep_stars": a.keep_stars, "tilt": not a.no_tilt}
    t = select_robust(a.group, cfg, out, zbest=a.zbest, strict_roll=a.strict_roll, n_workers=a.n_workers, template_fn=_template)
    if "z_ls" in t.colnames:
        an = np.asarray(t["anchor"])
        print(f"  z = z_best: {int(np.sum(np.asarray(t['z_best_src']) == 'lineid'))} from the line ID, "
              f"{int(np.sum(t['z_conflict']))} differ from the line-search z by > 0.02(1+z); anchors at z_best: "
              + ", ".join(f"{k} {v}" for k, v in zip(*np.unique(an, return_counts=True)) if v >= 5))
    for r in t[:40]:
        print(f"  ID{r['ID']:6d} z {r['z']:.4f} {r['anchor']:>10s} {r['center_A']:7.0f} A S/N {r['snr']:5.1f} "
              f"([OIII]5008 {r['snr_oiii5008']:5.1f}, Halpha {r['snr_halpha']:5.1f}) contam {r['contam_frac']:.2f} "
              f"exp/halves S/N >= {r['min_exp_snr']:.1f} (n_exp {r['n_exp']}) mag {r['mag_ab']:.1f}")


if __name__ == "__main__":
    main()
