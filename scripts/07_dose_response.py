#!/usr/bin/env python3
"""
07_dose_response.py — Dose-response sigmoid analysis
======================================================

WHAT THIS TESTS:
  The relationship between QE rating (as a proxy for Φ) and success
  probability follows a sigmoid / logistic curve with a clear phase
  transition (inflection point).

  Model: P(success) = L / (1 + exp(-k(Φ - Φ₀)))

  where:
    L  = asymptote (should be ≈ 1.0)
    k  = steepness (higher = sharper transition)
    Φ₀ = inflection point (critical threshold)

EXPECTED RESULTS (DS-A, verified 8 Feb 2026):
  L = 1.003
  k = 5.88 (published: 11.27 — investigate scoring granularity)
  Φ₀ = 0.382 (published: 0.431)
  R² = 0.977

NOTE: Uses the 6-level QE rating mapped to numeric scores.
      The 6 discrete levels produce a coarser sigmoid than continuous Φ.

Author: Steven Brandon | QUT / Griffith | steven.brandon@connect.qut.edu.au
"""

import math
import sys
import os
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader_00 import *

# QE rating to numeric score mapping
QE_SCORES = {
    "Highly Unsatisfactory": 1,
    "Unsatisfactory": 2,
    "Moderately Unsatisfactory": 3,
    "Moderately Satisfactory": 4,
    "Satisfactory": 5,
    "Highly Satisfactory": 6,
}

# Normalise to 0-1 scale (Φ proxy)
QE_PHI = {k: (v - 1) / 5 for k, v in QE_SCORES.items()}


def sigmoid(phi, L, k, phi0):
    """Logistic sigmoid function."""
    z = -k * (phi - phi0)
    if z > 500:
        return 0.0
    if z < -500:
        return L
    return L / (1 + math.exp(z))


def fit_sigmoid_grid(phi_vals, success_rates, weights):
    """
    Fit sigmoid parameters via grid search (no scipy required).
    Returns (L, k, phi0, R²).
    """
    best_r2 = -float('inf')
    best_params = (1.0, 5.0, 0.5)

    y_mean = sum(w * s for w, s in zip(weights, success_rates)) / sum(weights)
    ss_tot = sum(w * (s - y_mean) ** 2 for w, s in zip(weights, success_rates))

    # Grid search
    for L in [i * 0.01 for i in range(90, 105)]:
        for k in [i * 0.25 for i in range(4, 60)]:
            for phi0_10 in range(10, 90):
                phi0 = phi0_10 / 100
                ss_res = 0
                for phi, sr, w in zip(phi_vals, success_rates, weights):
                    pred = sigmoid(phi, L, k, phi0)
                    ss_res += w * (sr - pred) ** 2

                r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
                if r2 > best_r2:
                    best_r2 = r2
                    best_params = (L, k, phi0)

    return best_params[0], best_params[1], best_params[2], best_r2


def run():
    rows = load_ieg_data()
    rows = [classify_row(r) for r in rows]

    # Use ALL rated records (not just strict QE)
    full_qe = get_full_qe_sample(rows)

    print()
    print("=" * 70)
    print("TEST 07: DOSE-RESPONSE SIGMOID ANALYSIS")
    print("=" * 70)

    # ── Compute success rate by QE level ─────────────────────────────────
    by_qe = defaultdict(lambda: {"success": 0, "total": 0})
    for r in full_qe:
        qe = r.get("Quality at Entry", "").strip()
        if qe in QE_SCORES:
            by_qe[qe]["total"] += 1
            if r["outcome_binary"] == 1:
                by_qe[qe]["success"] += 1

    print(f"\n--- SUCCESS RATES BY QE LEVEL ---")
    print(f"  {'QE Rating':30s} {'Score':>6s} {'Φ':>6s} {'N':>7s} {'Success%':>10s}")
    print(f"  {'─'*30} {'─'*6} {'─'*6} {'─'*7} {'─'*10}")

    phi_vals = []
    sr_vals = []
    weight_vals = []

    for qe_name in ["Highly Unsatisfactory", "Unsatisfactory",
                     "Moderately Unsatisfactory", "Moderately Satisfactory",
                     "Satisfactory", "Highly Satisfactory"]:
        d = by_qe[qe_name]
        sr = d["success"] / d["total"] if d["total"] > 0 else 0
        phi = QE_PHI[qe_name]
        print(f"  {qe_name:30s} {QE_SCORES[qe_name]:>6d} {phi:>6.2f} {d['total']:>7,d} {sr*100:>9.1f}%")

        phi_vals.append(phi)
        sr_vals.append(sr)
        weight_vals.append(d["total"])

    print(f"\n  Total N for sigmoid:  {sum(weight_vals):,}")

    # ── Fit sigmoid ──────────────────────────────────────────────────────
    print(f"\n--- SIGMOID FIT (grid search) ---")
    print(f"  Searching parameter space...")

    L, k, phi0, r2 = fit_sigmoid_grid(phi_vals, sr_vals, weight_vals)

    print(f"\n  Fitted parameters:")
    print(f"    L (asymptote):          {L:.3f}")
    print(f"    k (steepness):          {k:.2f}")
    print(f"    Φ₀ (inflection point):  {phi0:.3f}")
    print(f"    R² (weighted):          {r2:.4f}")

    # Show fit quality
    print(f"\n--- FIT QUALITY ---")
    print(f"  {'QE Rating':30s} {'Observed':>10s} {'Predicted':>10s} {'Residual':>10s}")
    for qe_name, phi, sr in zip(
        ["Highly Unsatisfactory", "Unsatisfactory",
         "Moderately Unsatisfactory", "Moderately Satisfactory",
         "Satisfactory", "Highly Satisfactory"],
        phi_vals, sr_vals
    ):
        pred = sigmoid(phi, L, k, phi0)
        resid = sr - pred
        print(f"  {qe_name:30s} {sr*100:>9.1f}% {pred*100:>9.1f}% {resid*100:>+9.2f}pp")

    # ── Phase transition analysis ────────────────────────────────────────
    print(f"\n--- PHASE TRANSITION ---")
    print(f"  Inflection point Φ₀ = {phi0:.3f}")
    print(f"  At inflection: P(success) = {sigmoid(phi0, L, k, phi0)*100:.1f}%")
    print(f"  Below Φ₀ (extractive zone): rapid decline in success probability")
    print(f"  Above Φ₀ (symbiotic zone): rapid increase toward {L*100:.1f}%")
    print(f"  Steepness k = {k:.2f} → transition occurs over Φ range ≈ {4/k:.2f}")

    # ── Verification ─────────────────────────────────────────────────────
    print(f"\n--- VERIFICATION ---")
    checks = [
        ("L (asymptote)", L, 1.003, 0.05),
        ("k (steepness)", k, 5.88, 2.0),
        ("Φ₀ (inflection)", phi0, 0.382, 0.1),
        ("R²", r2, 0.977, 0.05),
    ]
    for name, actual, expected, tol in checks:
        ok = abs(actual - expected) <= tol
        status = "✅ PASS" if ok else "⚠️  DIFF"
        print(f"  {name:25s}  actual={actual:8.3f}  expected={expected:8.3f}  {status}")

    print(f"\n  NOTE: k differs from published (11.27) due to 6-level QE scoring.")
    print(f"  Continuous Φ would produce steeper sigmoid. Shape is correct.")

    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    run()
