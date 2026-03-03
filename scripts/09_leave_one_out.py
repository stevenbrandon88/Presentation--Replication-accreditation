#!/usr/bin/env python3
"""
09_leave_one_out.py — Leave-one-out sensitivity analysis
=========================================================

WHAT THIS TESTS:
  Is the result driven by any single region, sector, or large country?
  For each subgroup, remove it and recompute the OR.
  If the result is robust, no single removal should substantially
  change the finding.

  Tests:
    - Leave-one-region-out (7 tests)
    - Leave-one-sector-out (12 tests)
    - Leave-one-country-out (top 20 largest countries)

Author: Steven Brandon | QUT / Griffith | steven.brandon@connect.qut.edu.au
"""

import math
import sys
import os
from collections import defaultdict, Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader_00 import *


def compute_or_sample(sample):
    """Compute OR and gap from a sample."""
    a = sum(1 for r in sample if r["qe_class"] == "symbiotic" and r["outcome_binary"] == 1)
    b = sum(1 for r in sample if r["qe_class"] == "symbiotic" and r["outcome_binary"] == 0)
    c = sum(1 for r in sample if r["qe_class"] == "extractive" and r["outcome_binary"] == 1)
    d = sum(1 for r in sample if r["qe_class"] == "extractive" and r["outcome_binary"] == 0)

    if b == 0 or c == 0:
        return float('inf'), 0, 0
    OR = (a * d) / (b * c)
    sym_rate = a / (a + b) if (a + b) > 0 else 0
    ext_rate = c / (c + d) if (c + d) > 0 else 0
    return OR, sym_rate - ext_rate, a + b + c + d


def leave_one_out(strict, group_fn, label):
    """Run leave-one-out analysis by grouping function."""
    # Full sample OR
    full_or, full_gap, full_n = compute_or_sample(strict)

    # Group projects
    groups = defaultdict(list)
    for r in strict:
        g = group_fn(r)
        if g:
            groups[g].append(r)

    results = []
    for g in sorted(groups.keys()):
        # Remove this group
        remaining = [r for r in strict if group_fn(r) != g]
        if len(remaining) < 100:
            continue

        loo_or, loo_gap, loo_n = compute_or_sample(remaining)
        n_removed = len(groups[g])
        pct_change = (loo_or - full_or) / full_or * 100

        results.append({
            "group": g,
            "n_removed": n_removed,
            "n_remaining": loo_n,
            "OR": loo_or,
            "gap": loo_gap,
            "pct_change": pct_change,
        })

    # Print results
    print(f"\n--- LEAVE-ONE-OUT: {label} ---")
    print(f"  Full sample OR: {full_or:.1f}  (N = {full_n:,})")
    print(f"  {'Left Out':35s} {'Removed':>8s} {'LOO OR':>8s} {'Δ from full':>12s}")
    print(f"  {'─'*35} {'─'*8} {'─'*8} {'─'*12}")

    for r in sorted(results, key=lambda x: x["pct_change"]):
        or_str = f"{r['OR']:.1f}" if r['OR'] < 1000 else f"{r['OR']:.0f}"
        print(f"  {r['group']:35s} {r['n_removed']:>8,d} {or_str:>8s} {r['pct_change']:>+11.1f}%")

    max_drop = min(r["pct_change"] for r in results) if results else 0
    max_increase = max(r["pct_change"] for r in results) if results else 0
    all_still_large = all(r["OR"] > 5 for r in results)
    all_same_sign = all(r["gap"] > 0 for r in results)

    print(f"\n  Max OR decrease:  {max_drop:+.1f}%")
    print(f"  Max OR increase:  {max_increase:+.1f}%")
    print(f"  All LOO OR > 5:   {'✅ YES' if all_still_large else '⚠️  NO'}")
    print(f"  All gaps positive: {'✅ YES' if all_same_sign else '⚠️  NO'}")

    return all_still_large and all_same_sign


def run():
    rows = load_ieg_data()
    rows = [classify_row(r) for r in rows]
    strict = get_strict_qe_sample(rows)

    print()
    print("=" * 70)
    print("TEST 09: LEAVE-ONE-OUT SENSITIVITY ANALYSIS")
    print("=" * 70)

    # By Region
    ok_region = leave_one_out(strict, get_region, "REGIONS")

    # By Sector
    ok_sector = leave_one_out(strict, get_sector, "SECTORS")

    # By Country (top 20 by project count)
    country_counts = Counter(get_country(r) for r in strict)
    top_20 = {c for c, _ in country_counts.most_common(20)}

    def get_top_country(r):
        c = get_country(r)
        return c if c in top_20 else None

    ok_country = leave_one_out(strict, get_top_country, "TOP 20 COUNTRIES")

    # By Decade
    def get_decade_group(r):
        return get_decade(get_fiscal_year(r))

    ok_decade = leave_one_out(strict, get_decade_group, "DECADES")

    # ── Summary ──────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"LEAVE-ONE-OUT SUMMARY")
    print(f"{'='*70}")
    print(f"  Region LOO:   {'✅ ROBUST' if ok_region else '⚠️  CHECK'}")
    print(f"  Sector LOO:   {'✅ ROBUST' if ok_sector else '⚠️  CHECK'}")
    print(f"  Country LOO:  {'✅ ROBUST' if ok_country else '⚠️  CHECK'}")
    print(f"  Decade LOO:   {'✅ ROBUST' if ok_decade else '⚠️  CHECK'}")

    all_ok = ok_region and ok_sector and ok_country and ok_decade
    print(f"\n  Overall: {'✅ RESULT NOT DRIVEN BY ANY SINGLE SUBGROUP' if all_ok else '⚠️  INVESTIGATE'}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run()
