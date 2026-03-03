#!/usr/bin/env python3
"""
05_placebo_test.py — Placebo / Permutation test (falsification)
================================================================

WHAT THIS TESTS:
  B20: Randomly shuffle QE labels 1,000 times. Each time, compute the
  "treatment effect." If the real effect is genuine, none of the placebo
  effects should come close to the observed 61.8pp gap.

  This is a non-parametric test that makes zero distributional assumptions.

EXPECTED RESULTS (DS-A, verified 8 Feb 2026):
  Real gap:      61.8pp
  Max placebo:   ~3-4pp
  p-value:       0.000 (0 of 1,000 permutations ≥ real gap)

Author: Steven Brandon | QUT / Griffith | steven.brandon@connect.qut.edu.au
"""

import random
import math
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader_00 import *


def compute_gap(qe_labels, outcomes):
    """Compute success rate gap for given QE labels."""
    sym_success = sum(1 for q, o in zip(qe_labels, outcomes) if q == 1 and o == 1)
    sym_total = sum(1 for q in qe_labels if q == 1)
    ext_success = sum(1 for q, o in zip(qe_labels, outcomes) if q == 0 and o == 1)
    ext_total = sum(1 for q in qe_labels if q == 0)

    if sym_total == 0 or ext_total == 0:
        return 0
    return (sym_success / sym_total) - (ext_success / ext_total)


def run():
    rows = load_ieg_data()
    rows = [classify_row(r) for r in rows]
    strict = get_strict_qe_sample(rows)

    qe = [r["qe_binary"] for r in strict]
    outcomes = [r["outcome_binary"] for r in strict]

    print()
    print("=" * 70)
    print("TEST 05: PLACEBO / PERMUTATION TEST (1,000 iterations)")
    print("=" * 70)

    # Real gap
    real_gap = compute_gap(qe, outcomes)
    print(f"\n  Real observed gap:  {real_gap*100:.1f}pp")

    # Permutation test
    N_PERM = 1000
    random.seed(42)
    placebo_gaps = []

    for i in range(N_PERM):
        shuffled = list(qe)
        random.shuffle(shuffled)
        pg = compute_gap(shuffled, outcomes)
        placebo_gaps.append(pg)

    # Statistics
    n_exceed = sum(1 for pg in placebo_gaps if abs(pg) >= abs(real_gap))
    p_value = n_exceed / N_PERM
    mean_placebo = sum(placebo_gaps) / len(placebo_gaps)
    max_placebo = max(abs(pg) for pg in placebo_gaps)
    sd_placebo = math.sqrt(sum((pg - mean_placebo) ** 2 for pg in placebo_gaps) / (N_PERM - 1))

    # How many SDs is the real gap from the placebo distribution?
    z_score = (real_gap - mean_placebo) / sd_placebo if sd_placebo > 0 else float('inf')

    print(f"\n--- PLACEBO DISTRIBUTION ---")
    print(f"  Permutations:       {N_PERM:,}")
    print(f"  Mean placebo gap:   {mean_placebo*100:.3f}pp")
    print(f"  SD placebo gap:     {sd_placebo*100:.3f}pp")
    print(f"  Max |placebo gap|:  {max_placebo*100:.2f}pp")
    print(f"  Real gap:           {real_gap*100:.1f}pp")
    print(f"  z-score:            {z_score:.1f} SDs from placebo mean")

    print(f"\n--- RESULT ---")
    print(f"  Placebo ≥ real:     {n_exceed} / {N_PERM}")
    print(f"  p-value:            {p_value:.3f}")
    print(f"  Interpretation:     {'ROBUST — zero permutations match real effect' if n_exceed == 0 else f'p = {p_value:.3f}'}")

    # Percentiles of placebo distribution
    sorted_pg = sorted(placebo_gaps)
    print(f"\n--- PLACEBO DISTRIBUTION PERCENTILES ---")
    for pct in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
        idx = int(pct / 100 * N_PERM)
        print(f"  {pct:3d}th percentile:   {sorted_pg[idx]*100:+.2f}pp")

    print(f"\n  REAL EFFECT:         {real_gap*100:+.1f}pp  ← {z_score:.0f} SDs beyond 99th percentile")

    # ── Verification ─────────────────────────────────────────────────────
    print(f"\n--- VERIFICATION ---")
    print(f"  p-value = {p_value:.3f}  expected: 0.000  {'✅ PASS' if p_value == 0 else '⚠️  DIFF'}")
    print(f"  Real gap well outside placebo distribution: {'✅ YES' if z_score > 10 else '⚠️  CHECK'}")

    print(f"\n{'='*70}")
    print(f"RESULT: {'ROBUST ✅ — zero permutations reach observed effect' if n_exceed == 0 else 'CHECK RESULTS'}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run()
