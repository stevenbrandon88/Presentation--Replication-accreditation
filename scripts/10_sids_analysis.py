#!/usr/bin/env python3
"""
10_sids_analysis.py — Small Island Developing States specific analysis
========================================================================

WHAT THIS TESTS:
  SIDS-specific validation — critical for the SRD instrument targeting
  Pacific and Caribbean SIDS. Shows the LSR effect holds specifically
  in the countries the framework is designed to help.

  Also computes:
    - SIDS vs non-SIDS comparison
    - Per-SIDS country breakdown
    - SIDS project count using full name matching

EXPECTED: SIDS should show OR > 1, confirming framework applicability.

Author: Steven Brandon | QUT / Griffith | steven.brandon@connect.qut.edu.au
"""

import math
import sys
import os
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader_00 import *


def run():
    rows = load_ieg_data()
    rows = [classify_row(r) for r in rows]
    strict = get_strict_qe_sample(rows)

    sids = [r for r in strict if r["is_sids"]]
    non_sids = [r for r in strict if not r["is_sids"]]

    print()
    print("=" * 70)
    print("TEST 10: SIDS-SPECIFIC ANALYSIS")
    print("=" * 70)

    print(f"\n--- SAMPLE ---")
    print(f"  SIDS projects (strict QE):      {len(sids):,}")
    print(f"  non-SIDS projects (strict QE):  {len(non_sids):,}")

    for label, sample in [("SIDS", sids), ("non-SIDS", non_sids)]:
        a = sum(1 for r in sample if r["qe_class"] == "symbiotic" and r["outcome_binary"] == 1)
        b = sum(1 for r in sample if r["qe_class"] == "symbiotic" and r["outcome_binary"] == 0)
        c = sum(1 for r in sample if r["qe_class"] == "extractive" and r["outcome_binary"] == 1)
        d = sum(1 for r in sample if r["qe_class"] == "extractive" and r["outcome_binary"] == 0)

        if (a + b) > 0 and (c + d) > 0:
            sym_rate = a / (a + b)
            ext_rate = c / (c + d)
            OR, ci_lo, ci_hi = odds_ratio(a, b, c, d)

            print(f"\n--- {label} (N = {len(sample):,}) ---")
            print(f"  Symbiotic (S/HS):   {a+b:,}  success: {sym_rate:.1%}")
            print(f"  Extractive (U/HU):  {c+d:,}  success: {ext_rate:.1%}")
            print(f"  Gap:                {(sym_rate - ext_rate)*100:.1f}pp")
            print(f"  OR:                 {OR:.1f} (95% CI: {ci_lo:.1f}–{ci_hi:.1f})")

    # Per-SIDS country breakdown
    by_country = defaultdict(lambda: {"a": 0, "b": 0, "c": 0, "d": 0, "total": 0})
    for r in sids:
        c = get_country(r)
        by_country[c]["total"] += 1
        if r["qe_class"] == "symbiotic":
            if r["outcome_binary"] == 1:
                by_country[c]["a"] += 1
            else:
                by_country[c]["b"] += 1
        else:
            if r["outcome_binary"] == 1:
                by_country[c]["c"] += 1
            else:
                by_country[c]["d"] += 1

    print(f"\n--- SIDS COUNTRY BREAKDOWN ---")
    print(f"  {'Country':35s} {'N':>5s} {'Sym':>5s} {'Ext':>5s} {'Sym%':>7s} {'Ext%':>7s} {'OR':>8s}")
    print(f"  {'─'*35} {'─'*5} {'─'*5} {'─'*5} {'─'*7} {'─'*7} {'─'*8}")

    for country, d in sorted(by_country.items(), key=lambda x: x[1]["total"], reverse=True):
        n_sym = d["a"] + d["b"]
        n_ext = d["c"] + d["d"]
        sym_r = d["a"] / n_sym * 100 if n_sym > 0 else 0
        ext_r = d["c"] / n_ext * 100 if n_ext > 0 else 0

        if n_sym > 0 and n_ext > 0 and d["b"] > 0 and d["c"] > 0:
            or_val = (d["a"] * d["d"]) / (d["b"] * d["c"])
            or_str = f"{or_val:.1f}"
        else:
            or_str = "—"

        print(f"  {country:35s} {d['total']:>5d} {n_sym:>5d} {n_ext:>5d} "
              f"{sym_r:>6.1f}% {ext_r:>6.1f}% {or_str:>8s}")

    # Also count SIDS in the full (non-strict) dataset for reference
    all_sids = [r for r in rows if r.get("is_sids")]
    print(f"\n  Total SIDS projects (all records): {len(all_sids):,}")
    print(f"  Total SIDS projects (strict QE):   {len(sids):,}")

    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    run()
