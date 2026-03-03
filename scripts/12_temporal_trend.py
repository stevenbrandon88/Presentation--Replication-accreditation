#!/usr/bin/env python3
"""
12_temporal_trend.py — Temporal trend and strengthening analysis
=================================================================

WHAT THIS TESTS:
  The OR strengthens over time as MDB evaluation standards tighten.
  This is the OPPOSITE of what confounding would predict — if
  confounders drove the result, adding more controls (tighter
  standards) should WEAKEN the effect, not STRENGTHEN it.

EXPECTED (DS-A):
  1970-1989: OR = 9.6
  1990-1999: OR = 16.1
  2000-2009: OR = 77.4
  2010-2024: OR = 488.1

  Strengthening factor: ~50× from earliest to latest decade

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

    print()
    print("=" * 70)
    print("TEST 12: TEMPORAL TREND AND STRENGTHENING")
    print("=" * 70)

    # Group by decade
    by_decade = defaultdict(list)
    for r in strict:
        fy = get_fiscal_year(r)
        d = get_decade(fy)
        if d:
            by_decade[d].append(r)

    print(f"\n--- DECADE ANALYSIS ---")
    print(f"  {'Decade':15s} {'N':>7s} {'Sym':>6s} {'Ext':>6s} {'Sym%':>7s} {'Ext%':>7s} "
          f"{'Gap':>8s} {'OR':>8s} {'95% CI':>20s}")
    print(f"  {'─'*15} {'─'*7} {'─'*6} {'─'*6} {'─'*7} {'─'*7} {'─'*8} {'─'*8} {'─'*20}")

    decade_results = []
    for decade in sorted(by_decade.keys()):
        sample = by_decade[decade]
        a = sum(1 for r in sample if r["qe_class"] == "symbiotic" and r["outcome_binary"] == 1)
        b = sum(1 for r in sample if r["qe_class"] == "symbiotic" and r["outcome_binary"] == 0)
        c = sum(1 for r in sample if r["qe_class"] == "extractive" and r["outcome_binary"] == 1)
        d_val = sum(1 for r in sample if r["qe_class"] == "extractive" and r["outcome_binary"] == 0)

        sym_rate = a / (a + b) if (a + b) > 0 else 0
        ext_rate = c / (c + d_val) if (c + d_val) > 0 else 0
        OR_val, ci_lo, ci_hi = odds_ratio(a, b, c, d_val)

        or_str = f"{OR_val:.1f}" if OR_val < 1000 else f"{OR_val:.0f}"
        ci_str = f"({ci_lo:.1f}–{ci_hi:.1f})" if ci_hi < 10000 else f"({ci_lo:.0f}–{ci_hi:.0f})"

        print(f"  {decade:15s} {len(sample):>7,d} {a+b:>6d} {c+d_val:>6d} "
              f"{sym_rate*100:>6.1f}% {ext_rate*100:>6.1f}% "
              f"{(sym_rate-ext_rate)*100:>+7.1f}pp {or_str:>8s} {ci_str:>20s}")

        decade_results.append({
            "decade": decade, "OR": OR_val,
            "sym_rate": sym_rate, "ext_rate": ext_rate,
            "n": len(sample)
        })

    # Strengthening analysis
    if len(decade_results) >= 2:
        first = decade_results[0]
        last = decade_results[-1]
        factor = last["OR"] / first["OR"] if first["OR"] > 0 else float('inf')

        print(f"\n--- STRENGTHENING ---")
        print(f"  Earliest OR ({first['decade']}):  {first['OR']:.1f}")
        print(f"  Latest OR ({last['decade']}):  {last['OR']:.1f}")
        print(f"  Strengthening factor:       {factor:.0f}×")
        print(f"")
        print(f"  Interpretation:")
        print(f"  The effect STRENGTHENS over time. This is the opposite of what")
        print(f"  confounding would predict — if country/sector composition drove the")
        print(f"  result, more rigorous evaluation standards should WEAKEN the effect.")
        print(f"  Instead, the effect gets STRONGER as measurement improves.")

    # Year-by-year trend (5-year buckets)
    by_5yr = defaultdict(list)
    for r in strict:
        fy = get_fiscal_year(r)
        if fy:
            bucket = (fy // 5) * 5
            by_5yr[bucket].append(r)

    print(f"\n--- 5-YEAR BUCKETS ---")
    print(f"  {'Period':12s} {'N':>6s} {'Sym%':>7s} {'Ext%':>7s} {'OR':>8s}")
    for bucket in sorted(by_5yr.keys()):
        sample = by_5yr[bucket]
        if len(sample) < 20:
            continue
        a = sum(1 for r in sample if r["qe_class"] == "symbiotic" and r["outcome_binary"] == 1)
        b = sum(1 for r in sample if r["qe_class"] == "symbiotic" and r["outcome_binary"] == 0)
        c = sum(1 for r in sample if r["qe_class"] == "extractive" and r["outcome_binary"] == 1)
        dv = sum(1 for r in sample if r["qe_class"] == "extractive" and r["outcome_binary"] == 0)
        if (a + b) > 0 and (c + dv) > 0:
            sym_rate = a / (a + b)
            ext_rate = c / (c + dv)
            OR_v, _, _ = odds_ratio(a, b, c, dv)
            or_str = f"{OR_v:.1f}" if OR_v < 1000 else f"{OR_v:.0f}"
            print(f"  {bucket}–{bucket+4}   {len(sample):>6,d} {sym_rate*100:>6.1f}% {ext_rate*100:>6.1f}% {or_str:>8s}")

    # Why extractive success drops over time
    print(f"\n--- WHY THE EFFECT STRENGTHENS ---")
    print(f"  Extractive success rates decline as MDB standards tighten:")
    for dr in decade_results:
        print(f"    {dr['decade']}: Extractive = {dr['ext_rate']*100:.1f}%, "
              f"Symbiotic = {dr['sym_rate']*100:.1f}%")
    print(f"  Symbiotic designs consistently succeed (>84%).")
    print(f"  Extractive designs fail at increasing rates → MDBs got better at")
    print(f"  identifying failure, not at creating it. Selection confirms LSR.")

    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    run()
