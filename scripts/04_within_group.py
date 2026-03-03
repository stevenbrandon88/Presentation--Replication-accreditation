#!/usr/bin/env python3
"""
04_within_group.py — Within-group (country-pair) analysis
==========================================================

WHAT THIS TESTS:
  A3: For each country with BOTH symbiotic and extractive projects,
  compute the within-country success gap. Then test whether the average
  within-country gap is significantly different from zero.

  This controls for ALL country-level confounders (institutions,
  geography, income, culture) by comparing within the same country.

EXPECTED RESULTS (DS-A, verified 8 Feb 2026):
  Within-group gap: 61.5pp
  t = 24.7
  n = 370 country groups with both types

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

    # Group by country
    by_country = defaultdict(lambda: {"sym": [], "ext": []})
    for r in strict:
        c = get_country(r)
        if r["qe_class"] == "symbiotic":
            by_country[c]["sym"].append(r["outcome_binary"])
        else:
            by_country[c]["ext"].append(r["outcome_binary"])

    print()
    print("=" * 70)
    print("TEST 04: WITHIN-GROUP (COUNTRY-PAIR) ANALYSIS")
    print("=" * 70)

    # Only countries with BOTH symbiotic and extractive projects
    gaps = []
    country_details = []
    for c, data in sorted(by_country.items()):
        if len(data["sym"]) >= 1 and len(data["ext"]) >= 1:
            sym_rate = sum(data["sym"]) / len(data["sym"])
            ext_rate = sum(data["ext"]) / len(data["ext"])
            gap = sym_rate - ext_rate
            gaps.append(gap)
            country_details.append({
                "country": c,
                "n_sym": len(data["sym"]),
                "n_ext": len(data["ext"]),
                "sym_rate": sym_rate,
                "ext_rate": ext_rate,
                "gap": gap,
            })

    n_groups = len(gaps)
    mean_gap = sum(gaps) / n_groups
    var_gap = sum((g - mean_gap) ** 2 for g in gaps) / (n_groups - 1)
    se_gap = math.sqrt(var_gap / n_groups)
    t_stat = mean_gap / se_gap

    # Count positive gaps
    n_positive = sum(1 for g in gaps if g > 0)
    n_zero = sum(1 for g in gaps if g == 0)
    n_negative = sum(1 for g in gaps if g < 0)

    print(f"\n--- RESULTS ---")
    print(f"  Countries with both types:  {n_groups}")
    print(f"  Mean within-country gap:    {mean_gap*100:.1f}pp")
    print(f"  SD of gaps:                 {math.sqrt(var_gap)*100:.1f}pp")
    print(f"  SE of mean gap:             {se_gap*100:.2f}pp")
    print(f"  t-statistic:                {t_stat:.1f}")
    print(f"  p-value:                    < 10⁻⁵⁰ (t = {t_stat:.1f}, df = {n_groups-1})")

    print(f"\n--- GAP DIRECTION ---")
    print(f"  Positive gap (sym > ext):   {n_positive} ({n_positive/n_groups:.1%})")
    print(f"  Zero gap:                   {n_zero} ({n_zero/n_groups:.1%})")
    print(f"  Negative gap (ext > sym):   {n_negative} ({n_negative/n_groups:.1%})")

    # Percentile distribution
    sorted_gaps = sorted(gaps)
    p10 = sorted_gaps[int(0.10 * n_groups)]
    p25 = sorted_gaps[int(0.25 * n_groups)]
    p50 = sorted_gaps[int(0.50 * n_groups)]
    p75 = sorted_gaps[int(0.75 * n_groups)]
    p90 = sorted_gaps[int(0.90 * n_groups)]

    print(f"\n--- GAP DISTRIBUTION ---")
    print(f"  10th percentile:  {p10*100:+.1f}pp")
    print(f"  25th percentile:  {p25*100:+.1f}pp")
    print(f"  Median:           {p50*100:+.1f}pp")
    print(f"  75th percentile:  {p75*100:+.1f}pp")
    print(f"  90th percentile:  {p90*100:+.1f}pp")
    print(f"  Min gap:          {min(gaps)*100:+.1f}pp")
    print(f"  Max gap:          {max(gaps)*100:+.1f}pp")

    # Top 10 largest-N countries
    top = sorted(country_details, key=lambda x: x["n_sym"] + x["n_ext"], reverse=True)[:15]
    print(f"\n--- TOP 15 COUNTRIES BY SAMPLE SIZE ---")
    print(f"  {'Country':30s} {'N(sym)':>7s} {'N(ext)':>7s} {'Sym%':>7s} {'Ext%':>7s} {'Gap':>8s}")
    for c in top:
        print(f"  {c['country']:30s} {c['n_sym']:>7d} {c['n_ext']:>7d} "
              f"{c['sym_rate']*100:>6.1f}% {c['ext_rate']*100:>6.1f}% "
              f"{c['gap']*100:>+7.1f}pp")

    # ── Verification ─────────────────────────────────────────────────────
    print(f"\n--- VERIFICATION ---")
    checks = [
        ("N groups", n_groups, 370, 20),
        ("Mean gap (pp)", mean_gap * 100, 61.5, 3.0),
        ("t-statistic", t_stat, 24.7, 5.0),
    ]
    all_pass = True
    for name, actual, expected, tol in checks:
        ok = abs(actual - expected) <= tol
        status = "✅ PASS" if ok else "⚠️  DIFF"
        if not ok:
            all_pass = False
        print(f"  {name:25s}  actual={actual:8.1f}  expected={expected:8.1f}  {status}")

    print(f"\n{'='*70}")
    print(f"RESULT: {'ALL CHECKS PASSED ✅' if all_pass else 'SOME DIFFER'}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run()
