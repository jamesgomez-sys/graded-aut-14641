#!/usr/bin/env python3
"""Run every check script and print a summary.

    python run_all.py            # full run (the numbers reported in README.md)
    python run_all.py --quick    # reduced run, used by the continuous integration

Other options (--seed, --families, --quiet) are passed to every check; see
``python checks/check_01_presentation.py --help``.
"""

from __future__ import annotations

import importlib
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT, os.path.join(ROOT, "checks")]

CHECKS = [
    ("check_01_presentation", "Table 8, PBW basis, Hilbert series, Koszul dual"),
    ("check_02_blocks", "block conditions, Lemma 3.1, Table 1"),
    ("check_03_nakayama", "Nakayama automorphisms, Tables 2-4"),
    ("check_04_derivations", "degree-zero derivations, Appendix A (Table 9)"),
    ("check_05_groups", "graded automorphism groups, Tables 5-6, Section 10"),
    ("check_06_reflections", "traces, quasi-reflections, invariants, Sections 4-6"),
    ("check_07_ozone_identities", "identities in the proofs of Section 11"),
    ("check_08_ozone_groups", "ozone groups at sample PI parameters, Table 7"),
]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    t0 = time.time()
    rows = []
    for mod, what in CHECKS:
        m = importlib.import_module(mod)
        t = time.time()
        nfail = m.main(argv)
        rows.append((mod, what, nfail, time.time() - t))
    print("=" * 78)
    print(f"{'check':28s} {'failures':>8s} {'time (s)':>9s}  content")
    for mod, what, nfail, dt in rows:
        print(f"{mod:28s} {nfail:8d} {dt:9.1f}  {what}")
    total = sum(r[2] for r in rows)
    print(f"total failures: {total}   ({time.time() - t0:.0f} s)")
    return total


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
