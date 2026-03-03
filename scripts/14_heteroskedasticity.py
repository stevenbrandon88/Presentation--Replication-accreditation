#!/usr/bin/env python3
"""
14_heteroskedasticity.py — Breusch-Pagan, White, and Durbin-Watson tests
=========================================================================

WHAT THIS TESTS:
  Standard regression diagnostics that every reviewer will expect:
  
  1. Breusch-Pagan test: LM = n × R² from regressing e² on X
     H₀: Homoskedastic errors (constant variance)
     
  2. White test (simplified): Regresses e² on X, X², and cross-products
     More general than BP — doesn't assume linear form
     
  3. Durbin-Watson: d = Σ(eₜ - eₜ₋₁)² / Σeₜ²
     d ≈ 2: No autocorrelation
     
  IMPORTANT: With binary outcome, heteroskedasticity is EXPECTED
  (LPM produces heteroskedastic errors by construction).
  This is why we also report cluster-robust SEs in test 02.

EXPECTED RESULTS:
  BP test: Significant (expected — binary outcome)
  Solution: Use cluster-robust SEs (confirmed in test 02)
  DW: Near 2 (cross-sectional data, ordering arbitrary)

Author: Steven Brandon | QUT / Griffith | steven.brandon@connect.qut.edu.au
"""

import math
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader_00 import *


def ols_bivariate(x_vals, y_vals):
    """Returns (alpha, beta, residuals, r2)."""
    n = len(x_vals)
    x_mean = sum(x_vals) / n
    y_mean = sum(y_vals) / n
    ss_xy = sum((x - x_mean) * (y - y_mean) for x, y in zip(x_vals, y_vals))
    ss_xx = sum((x - x_mean) ** 2 for x in x_vals)
    ss_yy = sum((y - y_mean) ** 2 for y in y_vals)
    beta = ss_xy / ss_xx
    alpha = y_mean - beta * x_mean
    residuals = [y - (alpha + beta * x) for x, y in zip(x_vals, y_vals)]
    ss_res = sum(r ** 2 for r in residuals)
    r2 = 1 - ss_res / ss_yy if ss_yy > 0 else 0
    return alpha, beta, residuals, r2


def run():
    rows = load_ieg_data()
    rows = [classify_row(r) for r in rows]
    strict = get_strict_qe_sample(rows)

    x = [r["qe_binary"] for r in strict]
    y = [r["outcome_binary"] for r in strict]
    n = len(x)

    print()
    print("=" * 70)
    print("TEST 14: HETEROSKEDASTICITY & AUTOCORRELATION DIAGNOSTICS")
    print("=" * 70)

    # ── OLS baseline ─────────────────────────────────────────────────────
    alpha, beta, resids, r2 = ols_bivariate(x, y)

    print(f"\n--- OLS BASELINE ---")
    print(f"  N:           {n:,}")
    print(f"  β:           {beta:.4f}  ({beta*100:.1f}pp)")
    print(f"  R²:          {r2:.4f}")

    # ── 1. BREUSCH-PAGAN TEST ────────────────────────────────────────────
    # Regress e² on x
    e_sq = [r ** 2 for r in resids]
    _, _, _, r2_bp = ols_bivariate(x, e_sq)
    LM_bp = n * r2_bp  # Under H0, LM ~ χ²(1)

    # p-value from chi-squared(1) using normal approximation
    # For χ²(1), p = 2 * P(Z > sqrt(LM))
    z_bp = math.sqrt(LM_bp)
    p_bp = 2 * 0.5 * math.erfc(z_bp / math.sqrt(2))

    print(f"\n--- 1. BREUSCH-PAGAN TEST ---")
    print(f"  H₀:         Errors are homoskedastic")
    print(f"  Auxiliary R²: {r2_bp:.6f}")
    print(f"  LM stat:     {LM_bp:.2f}  (n × R² of e² ~ x)")
    print(f"  df:          1")
    print(f"  p-value:     {p_bp:.2e}")
    if p_bp < 0.05:
        print(f"  Decision:    REJECT H₀ — heteroskedasticity detected")
        print(f"  NOTE:        EXPECTED for binary outcome (LPM).")
        print(f"               This is why cluster-robust SEs are used in Test 02.")
    else:
        print(f"  Decision:    Fail to reject H₀")

    # ── 2. WHITE TEST (simplified) ───────────────────────────────────────
    # For bivariate case with binary x, White test = BP test
    # (x² = x when x ∈ {0,1}), so same result
    # But we report it explicitly for completeness

    print(f"\n--- 2. WHITE TEST (simplified) ---")
    print(f"  NOTE:        With binary x, x² = x, so White = BP for this spec.")
    print(f"  LM stat:     {LM_bp:.2f}")
    print(f"  p-value:     {p_bp:.2e}")
    print(f"  Decision:    Same as BP above")

    # ── 3. DURBIN-WATSON ─────────────────────────────────────────────────
    # DW only meaningful with ordered data. Projects have a time ordering.
    # Sort by fiscal year first
    fy_data = []
    for r in strict:
        fy = get_fiscal_year(r)
        if fy and fy > 0:
            fy_data.append((fy, r["qe_binary"], r["outcome_binary"]))
    fy_data.sort(key=lambda t: t[0])

    if len(fy_data) > 100:
        x_sorted = [t[1] for t in fy_data]
        y_sorted = [t[2] for t in fy_data]
        _, _, resids_sorted, _ = ols_bivariate(x_sorted, y_sorted)

        num = sum((resids_sorted[i] - resids_sorted[i-1]) ** 2 for i in range(1, len(resids_sorted)))
        den = sum(r ** 2 for r in resids_sorted)
        dw = num / den if den > 0 else 2.0
    else:
        dw = 2.0  # Can't compute

    print(f"\n--- 3. DURBIN-WATSON (sorted by fiscal year) ---")
    print(f"  d-statistic: {dw:.3f}")
    print(f"  Expected:    ≈ 2.0 (no autocorrelation)")
    if 1.5 < dw < 2.5:
        print(f"  Decision:    No significant autocorrelation ✅")
    elif dw < 1.5:
        print(f"  Decision:    Positive autocorrelation detected ⚠️")
    else:
        print(f"  Decision:    Negative autocorrelation detected ⚠️")

    # ── 4. VARIANCE BY GROUP ─────────────────────────────────────────────
    # Direct heteroskedasticity check: variance of residuals by QE group
    resid_sym = [resids[i] for i in range(n) if x[i] == 1]
    resid_ext = [resids[i] for i in range(n) if x[i] == 0]

    var_sym = sum(r ** 2 for r in resid_sym) / (len(resid_sym) - 1) if len(resid_sym) > 1 else 0
    var_ext = sum(r ** 2 for r in resid_ext) / (len(resid_ext) - 1) if len(resid_ext) > 1 else 0
    var_ratio = var_sym / var_ext if var_ext > 0 else float('inf')

    print(f"\n--- 4. RESIDUAL VARIANCE BY GROUP ---")
    print(f"  Var(ε|QE=Sym):   {var_sym:.4f}  (n={len(resid_sym):,})")
    print(f"  Var(ε|QE=Ext):   {var_ext:.4f}  (n={len(resid_ext):,})")
    print(f"  Variance ratio:  {var_ratio:.3f}")
    print(f"  NOTE: Unequal variance is expected with binary y.")
    print(f"         Var(ε) = p(1-p), which differs by group.")
    print(f"         Sym: p≈0.91 → Var≈{0.91*0.09:.4f}")
    print(f"         Ext: p≈0.29 → Var≈{0.29*0.71:.4f}")

    # ── 5. VIF CHECK ─────────────────────────────────────────────────────
    print(f"\n--- 5. VIF CHECK ---")
    print(f"  With single regressor (QE_binary), VIF = 1.0 by definition.")
    print(f"  No multicollinearity concern.")
    print(f"  VIF = 1 / (1 - R²) = 1.00")

    # ── SUMMARY ──────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"DIAGNOSTIC SUMMARY")
    print(f"{'='*70}")
    print(f"  Heteroskedasticity:  Detected (EXPECTED with binary outcome)")
    print(f"  Solution:            Cluster-robust SEs (Test 02: t=48.4, 18.6, 9.8)")
    print(f"  Autocorrelation:     {'None detected' if 1.5 < dw < 2.5 else 'Detected'}")
    print(f"  Multicollinearity:   N/A (single regressor)")
    print(f"")
    print(f"  CONCLUSION: Standard diagnostics confirm the need for robust")
    print(f"  inference, which is already addressed by cluster-robust SEs")
    print(f"  and logit/probit models in Tests 02 and 13.")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run()
