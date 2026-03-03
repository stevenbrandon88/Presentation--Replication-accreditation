#!/usr/bin/env python3
"""
11_dataset_summary.py — Full dataset summary and overall success rate
======================================================================

WHAT THIS TESTS:
  Comprehensive data summary to verify dataset integrity:
    - Total records, countries, sectors, regions, year range
    - Overall success rate (rated denominator)
    - QE rating distribution
    - Outcome rating distribution
    - "Not Rated" counts and exclusion logic

EXPECTED (DS-A):
  Total: 12,328 | Countries: 187 | Overall success: 73.4% (rated)

Author: Steven Brandon | QUT / Griffith | steven.brandon@connect.qut.edu.au
"""

import sys
import os
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader_00 import *


def run():
    rows = load_ieg_data()
    rows = [classify_row(r) for r in rows]

    rated = get_rated_sample(rows)
    strict = get_strict_qe_sample(rows)
    full_qe = get_full_qe_sample(rows)

    countries = set(get_country(r) for r in rows if get_country(r))
    regions = set(get_region(r) for r in rows if get_region(r))
    sectors = set(get_sector(r) for r in rows if get_sector(r))
    fys = [get_fiscal_year(r) for r in rows if get_fiscal_year(r)]

    print()
    print("=" * 70)
    print("TEST 11: FULL DATASET SUMMARY")
    print("=" * 70)

    print(f"\n--- DATASET ---")
    print(f"  Total records:    {len(rows):,}")
    print(f"  Countries:        {len(countries)}")
    print(f"  Regions:          {len(regions)}")
    print(f"  Sectors:          {len(sectors)}")
    print(f"  FY range:         {min(fys)}–{max(fys)}")

    # QE distribution
    qe_dist = Counter(r.get("Quality at Entry", "").strip() for r in rows)
    print(f"\n--- QE RATING DISTRIBUTION ---")
    for rating in ["Highly Satisfactory", "Satisfactory", "Moderately Satisfactory",
                    "Moderately Unsatisfactory", "Unsatisfactory", "Highly Unsatisfactory",
                    "Not Rated", ""]:
        n = qe_dist.get(rating, 0)
        pct = n / len(rows) * 100
        label = rating if rating else "(blank)"
        print(f"  {label:30s}  {n:>6,d}  ({pct:5.1f}%)")

    # Outcome distribution
    out_dist = Counter(r.get("Outcome", "").strip() for r in rows)
    print(f"\n--- OUTCOME DISTRIBUTION ---")
    for rating in ["Highly Satisfactory", "Satisfactory", "Moderately Satisfactory",
                    "Moderately Unsatisfactory", "Unsatisfactory", "Highly Unsatisfactory",
                    "Not Rated", ""]:
        n = out_dist.get(rating, 0)
        pct = n / len(rows) * 100
        label = rating if rating else "(blank)"
        print(f"  {label:30s}  {n:>6,d}  ({pct:5.1f}%)")

    # Sample sizes
    print(f"\n--- ANALYSIS SAMPLES ---")
    print(f"  All records:              {len(rows):>7,d}")
    print(f"  Rated outcomes:           {len(rated):>7,d}  (exclude Outcome='Not Rated')")
    print(f"  Full QE + Outcome rated:  {len(full_qe):>7,d}  (both QE and Outcome rated)")
    print(f"  Strict QE sample:         {len(strict):>7,d}  (S/HS vs U/HU only, Outcome rated)")

    # Overall success rate
    n_success = sum(1 for r in rated if r["outcome_binary"] == 1)
    overall_rated = n_success / len(rated)
    overall_all = n_success / len(rows)

    print(f"\n--- OVERALL SUCCESS RATE ---")
    print(f"  Rated denominator:  {overall_rated:.1%}  ({n_success:,} / {len(rated):,})")
    print(f"  All denominator:    {overall_all:.1%}  ({n_success:,} / {len(rows):,})")
    print(f"  Standard (rated):   {overall_rated:.1%}")

    # Verification
    print(f"\n--- VERIFICATION ---")
    checks = [
        ("Total records", len(rows), 12328, 50),
        ("Countries", len(countries), 187, 5),
        ("Strict QE N", len(strict), 5662, 100),
        ("Overall success %", overall_rated * 100, 73.4, 1.0),
    ]
    for name, actual, expected, tol in checks:
        ok = abs(actual - expected) <= tol
        status = "✅ PASS" if ok else "⚠️  DIFF"
        print(f"  {name:25s}  actual={actual:8.1f}  expected={expected:8.1f}  {status}")

    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    run()
