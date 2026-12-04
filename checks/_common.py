"""Shared helpers for the check scripts."""

from __future__ import annotations

import argparse
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class Report:
    """Collects PASS/FAIL lines.  Every line names the statement of the paper
    that it checks."""

    def __init__(self, title: str, verbose: bool = True):
        self.title = title
        self.verbose = verbose
        self.passed = 0
        self.failed = []
        self.t0 = time.time()
        print("=" * 78)
        print(title)
        print("=" * 78, flush=True)

    def check(self, label: str, ok: bool, detail: str = ""):
        if ok:
            self.passed += 1
            if self.verbose:
                print(f"  PASS  {label}" + (f"  [{detail}]" if detail else ""), flush=True)
        else:
            self.failed.append(label)
            print(f"  FAIL  {label}" + (f"  [{detail}]" if detail else ""), flush=True)
        return ok

    def note(self, text: str):
        print(f"  ....  {text}", flush=True)

    def summary(self) -> int:
        dt = time.time() - self.t0
        print("-" * 78)
        print(f"{self.title}: {self.passed} passed, {len(self.failed)} failed "
              f"({dt:.1f} s)")
        for lab in self.failed:
            print(f"    failed: {lab}")
        print(flush=True)
        return len(self.failed)


def parse_args(description: str, argv=None):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--quick", action="store_true",
                    help="fewer random points / smaller boxes (used by CI)")
    ap.add_argument("--seed", type=int, default=20261203,
                    help="seed of the random parameter points")
    ap.add_argument("--families", default="",
                    help="comma-separated subset of families, e.g. 'S,Q,R'")
    ap.add_argument("--quiet", action="store_true", help="print only failures")
    return ap.parse_args(argv)


def selected_families(args, default=None):
    from zz14641.families import NAMES
    if args.families:
        return [s.strip().upper() for s in args.families.split(",") if s.strip()]
    return list(default or NAMES)


def rng_for(args, salt: str = "") -> random.Random:
    return random.Random(f"{args.seed}:{salt}")
