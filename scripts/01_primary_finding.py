#!/usr/bin/env python3
"""
01_primary_finding.py — Primary OR, success rates, confidence intervals
========================================================================

WHAT THIS TESTS:
  The core LSR claim: symbiotic designs (QE S/HS) succeed at dramatically
  higher rates than extractive designs (QE U/HU).

EXPECTED RESULTS (DS-A, verified 8 Feb 2026):
  N = 5,662 strict QE sample
  Symbiotic success:  91.1%  (3,737 / 4,102)
  Extractive success: 29.3%  (457 / 1,560)
  Gap:                61.8pp
  OR = 24.6 (95% CI: 21.1–28.6)
  p < 10⁻³⁰⁰

ALSO COMPUTES:
  Overall success rate (rated denominator)
  Risk difference, relative risk, number needed to treat

Author: Steven Brandon | QUT / Griffith | steven.brandon@connect.qut.edu.au
"""

import math
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader_00 import *


def run():
    rows = load_ieg_data()
    rows = [classify_row(r) for r in rows]

    strict = get_strict_qe_sample(rows)
    rated = get_rated_sample(rows)

    # ── 2×2 Table ────────────────────────────────────────────────────────
    sym = [r for r in strict if r["qe_class"] == "symbiotic"]
    ext = [r for r in strict if r["qe_class"] == "extractive"]

    a = sum(1 for r in sym if r["outcome_binary"] == 1)   # sym success
    b = sum(1 for r in sym if r["outcome_binary"] == 0)   # sym failure
    c = sum(1 for r in ext if r["outcome_binary"] == 1)   # ext success
    d = sum(1 for r in ext if r["outcome_binary"] == 0)   # ext failure

    sym_rate = a / (a + b)
    ext_rate = c / (c + d)
    gap = sym_rate - ext_rate

    OR, ci_lo, ci_hi = odds_ratio(a, b, c, d)
    log_or = math.log(OR)
    se_log_or = math.sqrt(1/a + 1/b + 1/c + 1/d)
    z = log_or / se_log_or

    # Relative risk
    RR = sym_rate / ext_rate if ext_rate > 0 else float('inf')

    # Number needed to treat
    NNT = 1 / gap if gap > 0 else float('inf')

    # Overall success rate
    overall_success = sum(1 for r in rated if r["outcome_binary"] == 1)
    overall_rate = overall_success / len(rated)

    # ── Output ───────────────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("TEST 01: PRIMARY FINDING — Symbiotic vs Extractive Success Rates")
    print("=" * 70)

    print(f"\n--- SAMPLE ---")
    print(f"Total records:         {len(rows):,}")
    print(f"Rated outcomes:        {len(rated):,}")
    print(f"Strict QE sample:      {len(strict):,}")
    print(f"  Symbiotic (S/HS):    {a+b:,}")
    print(f"  Extractive (U/HU):   {c+d:,}")

    print(f"\n--- 2×2 TABLE ---")
    print(f"{'':20s} {'Success':>10s} {'Failure':>10s} {'Total':>10s}")
    print(f"{'Symbiotic (S/HS)':20s} {a:>10,d} {b:>10,d} {a+b:>10,d}")
    print(f"{'Extractive (U/HU)':20s} {c:>10,d} {d:>10,d} {c+d:>10,d}")
    print(f"{'Total':20s} {a+c:>10,d} {b+d:>10,d} {a+b+c+d:>10,d}")

    print(f"\n--- SUCCESS RATES ---")
    print(f"Symbiotic success:     {sym_rate:.1%}  ({a:,} / {a+b:,})")
    print(f"Extractive success:    {ext_rate:.1%}  ({c:,} / {c+d:,})")
    print(f"Absolute gap:          {gap*100:.1f} percentage points")
    print(f"Overall success rate:  {overall_rate:.1%}  ({overall_success:,} / {len(rated):,})")

    print(f"\n--- EFFECT SIZE ---")
    print(f"Odds Ratio:            {OR:.1f}")
    print(f"95% CI:                ({ci_lo:.1f} – {ci_hi:.1f})")
    print(f"log(OR):               {log_or:.3f}")
    print(f"SE(log OR):            {se_log_or:.4f}")
    print(f"z-statistic:           {z:.1f}")
    print(f"p-value:               < 10⁻³⁰⁰  (z = {z:.1f})")
    print(f"Relative Risk:         {RR:.2f}")
    print(f"Number Needed Treat:   {NNT:.2f}")

    print(f"\n--- VERIFICATION ---")
    checks = [
        ("N strict QE", len(strict), 5662, 100),
        ("Symbiotic success %", sym_rate * 100, 91.1, 1.5),
        ("Extractive success %", ext_rate * 100, 29.3, 1.5),
        ("Gap (pp)", gap * 100, 61.8, 1.5),
        ("OR", OR, 24.6, 3.0),
    ]
    all_pass = True
    for name, actual, expected, tolerance in checks:
        ok = abs(actual - expected) <= tolerance
        status = "✅ PASS" if ok else "⚠️  DIFF"
        if not ok:
            all_pass = False
        print(f"  {name:25s}  actual={actual:8.1f}  expected={expected:8.1f}  {status}")

    print(f"\n{'='*70}")
    if all_pass:
        print("RESULT: ALL PRIMARY CHECKS PASSED ✅")
    else:
        print("RESULT: SOME VALUES DIFFER FROM EXPECTED (check dataset version)")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run()
