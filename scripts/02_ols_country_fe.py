#!/usr/bin/env python3
"""
02_ols_country_fe.py — OLS regression and country fixed effects
================================================================

WHAT THIS TESTS:
  A1: Bivariate OLS of Success on QE_binary
  A2: Country fixed effects — how much does the coefficient drop?
  B6-B8: Cluster-robust standard errors (country, sector, decade)

EXPECTED RESULTS (DS-A, verified 8 Feb 2026):
  A1: coefficient = 61.8pp, t = 60.9, R² = 0.396
  A2: Country FE drops coefficient by 3.6%
  B6: Cluster-robust (country): t = 48.4, p = 0.0
  B7: Cluster-robust (sector):  t = 18.6, p = 4.9e-77
  B8: Cluster-robust (decade):  t = 9.8,  p = 1.6e-22

NOTE: Uses only Python standard library. No numpy/statsmodels required.
      Implements OLS via normal equations for full transparency.

Author: Steven Brandon | QUT / Griffith | steven.brandon@connect.qut.edu.au
"""

import math
import sys
import os
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader_00 import *


# ─────────────────────────────────────────────────────────────────────────────
# MANUAL OLS (no external dependencies)
# ─────────────────────────────────────────────────────────────────────────────

def ols_bivariate(x_vals, y_vals):
    """
    Simple OLS: y = α + β·x
    Returns: (alpha, beta, se_beta, t_stat, r_squared, n)
    """
    n = len(x_vals)
    x_mean = sum(x_vals) / n
    y_mean = sum(y_vals) / n

    ss_xy = sum((x - x_mean) * (y - y_mean) for x, y in zip(x_vals, y_vals))
    ss_xx = sum((x - x_mean) ** 2 for x in x_vals)
    ss_yy = sum((y - y_mean) ** 2 for y in y_vals)

    beta = ss_xy / ss_xx
    alpha = y_mean - beta * x_mean

    # Residuals
    residuals = [y - (alpha + beta * x) for x, y in zip(x_vals, y_vals)]
    ss_res = sum(r ** 2 for r in residuals)
    ss_tot = ss_yy

    r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    mse = ss_res / (n - 2)
    se_beta = math.sqrt(mse / ss_xx)
    t_stat = beta / se_beta

    return alpha, beta, se_beta, t_stat, r_squared, n, residuals


def cluster_robust_se(x_vals, y_vals, residuals, cluster_ids):
    """
    Compute cluster-robust (CR1) standard errors.

    Formula: V_CR = (X'X)⁻¹ · B · (X'X)⁻¹
    where B = Σ_g X_g' e_g e_g' X_g  (sum over clusters)
    """
    n = len(x_vals)
    x_mean = sum(x_vals) / n
    ss_xx = sum((x - x_mean) ** 2 for x in x_vals)

    # Group residuals by cluster
    clusters = defaultdict(list)
    for i, cid in enumerate(cluster_ids):
        clusters[cid].append((x_vals[i] - x_mean, residuals[i]))

    G = len(clusters)

    # Meat of sandwich: sum over clusters of (sum of x_i * e_i)^2
    meat = 0.0
    for cid, members in clusters.items():
        cluster_sum = sum(xi * ei for xi, ei in members)
        meat += cluster_sum ** 2

    # Small-sample correction: G/(G-1) * (n-1)/(n-k)
    correction = (G / (G - 1)) * ((n - 1) / (n - 2))

    var_beta = correction * meat / (ss_xx ** 2)
    se_beta = math.sqrt(var_beta)
    beta = sum((x - x_mean) * y for x, y in zip(x_vals, y_vals)) / ss_xx
    t_stat = beta / se_beta

    # p-value approximation using t-distribution with G-1 df
    # For large G, normal approximation is fine
    # Using 2 * P(T > |t|) with normal approximation
    import statistics
    # Simple normal CDF approximation for p-value
    z = abs(t_stat)
    # Abramowitz & Stegun approximation
    p = 0.5 * math.erfc(z / math.sqrt(2))
    p_value = 2 * p

    return se_beta, t_stat, p_value, G


def country_fe_ols(x_vals, y_vals, country_ids):
    """
    OLS with country dummies (within estimator via demeaning).

    Demean both x and y by country group means, then run OLS on
    demeaned data. This is algebraically equivalent to including
    country fixed effects.

    Returns: (beta_fe, se, t_stat, r2_within, coef_drop_pct)
    """
    # First get pooled beta for comparison
    _, beta_pooled, _, _, _, _, _ = ols_bivariate(x_vals, y_vals)

    # Group by country
    groups = defaultdict(list)
    for i, cid in enumerate(country_ids):
        groups[cid].append(i)

    # Demean
    x_dm = [0.0] * len(x_vals)
    y_dm = [0.0] * len(y_vals)

    for cid, indices in groups.items():
        x_group = [x_vals[i] for i in indices]
        y_group = [y_vals[i] for i in indices]
        x_mean = sum(x_group) / len(x_group)
        y_mean = sum(y_group) / len(y_group)
        for i in indices:
            x_dm[i] = x_vals[i] - x_mean
            y_dm[i] = y_vals[i] - y_mean

    # OLS on demeaned data (no intercept needed)
    ss_xy = sum(x * y for x, y in zip(x_dm, y_dm))
    ss_xx = sum(x ** 2 for x in x_dm)

    if ss_xx == 0:
        return 0, 0, 0, 0, 0

    beta_fe = ss_xy / ss_xx

    # Residuals and R²
    residuals = [y - beta_fe * x for x, y in zip(x_dm, y_dm)]
    ss_res = sum(r ** 2 for r in residuals)
    ss_tot = sum(y ** 2 for y in y_dm)
    r2_within = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    n = len(x_vals)
    n_groups = len(groups)
    dof = n - n_groups - 1
    mse = ss_res / dof if dof > 0 else 0
    se = math.sqrt(mse / ss_xx) if ss_xx > 0 else 0
    t_stat = beta_fe / se if se > 0 else 0

    coef_drop = abs(beta_pooled - beta_fe) / abs(beta_pooled) * 100

    return beta_fe, se, t_stat, r2_within, coef_drop, n_groups


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def run():
    rows = load_ieg_data()
    rows = [classify_row(r) for r in rows]
    strict = get_strict_qe_sample(rows)

    x = [r["qe_binary"] for r in strict]
    y = [r["outcome_binary"] for r in strict]
    countries = [get_country(r) for r in strict]
    sectors = [get_sector(r) for r in strict]
    decades = [get_decade(get_fiscal_year(r)) or "unknown" for r in strict]

    print()
    print("=" * 70)
    print("TEST 02: OLS AND COUNTRY FIXED EFFECTS")
    print("=" * 70)

    # ── A1: Bivariate OLS ────────────────────────────────────────────────
    alpha, beta, se, t, r2, n, resids = ols_bivariate(x, y)

    print(f"\n--- A1: BIVARIATE OLS (Success = α + β·QE_binary) ---")
    print(f"  N:                {n:,}")
    print(f"  Intercept (α):    {alpha:.4f}")
    print(f"  Coefficient (β):  {beta:.4f}  ({beta*100:.1f}pp)")
    print(f"  SE(β):            {se:.5f}")
    print(f"  t-statistic:      {t:.1f}")
    print(f"  R²:               {r2:.3f}")
    print(f"  p-value:          < 10⁻³⁰⁰")

    # ── A2: Country Fixed Effects ────────────────────────────────────────
    beta_fe, se_fe, t_fe, r2_w, drop, n_countries = country_fe_ols(x, y, countries)

    print(f"\n--- A2: COUNTRY FIXED EFFECTS (within estimator) ---")
    print(f"  Countries:        {n_countries}")
    print(f"  β (FE):           {beta_fe:.4f}  ({beta_fe*100:.1f}pp)")
    print(f"  SE(β):            {se_fe:.5f}")
    print(f"  t-statistic:      {t_fe:.1f}")
    print(f"  R² (within):      {r2_w:.3f}")
    print(f"  Coefficient drop: {drop:.1f}%")
    print(f"  Interpretation:   Country composition explains {drop:.1f}% of effect")

    # ── B6: Cluster-robust SE (country) ──────────────────────────────────
    se_c, t_c, p_c, G_c = cluster_robust_se(x, y, resids, countries)
    print(f"\n--- B6: CLUSTER-ROBUST SE (country) ---")
    print(f"  Clusters:         {G_c}")
    print(f"  SE(β):            {se_c:.5f}")
    print(f"  t-statistic:      {t_c:.1f}")
    print(f"  p-value:          {p_c:.2e}")

    # ── B7: Cluster-robust SE (sector) ───────────────────────────────────
    se_s, t_s, p_s, G_s = cluster_robust_se(x, y, resids, sectors)
    print(f"\n--- B7: CLUSTER-ROBUST SE (sector) ---")
    print(f"  Clusters:         {G_s}")
    print(f"  SE(β):            {se_s:.5f}")
    print(f"  t-statistic:      {t_s:.1f}")
    print(f"  p-value:          {p_s:.2e}")

    # ── B8: Cluster-robust SE (decade) ───────────────────────────────────
    se_d, t_d, p_d, G_d = cluster_robust_se(x, y, resids, decades)
    print(f"\n--- B8: CLUSTER-ROBUST SE (decade) ---")
    print(f"  Clusters:         {G_d}")
    print(f"  SE(β):            {se_d:.5f}")
    print(f"  t-statistic:      {t_d:.1f}")
    print(f"  p-value:          {p_d:.2e}")

    # ── Verification ─────────────────────────────────────────────────────
    print(f"\n--- VERIFICATION ---")
    checks = [
        ("A1 coefficient (pp)", beta * 100, 61.8, 1.5),
        ("A1 t-statistic", t, 60.9, 3.0),
        ("A1 R²", r2, 0.396, 0.02),
        ("A2 FE drop %", drop, 3.6, 2.0),
        ("B6 cluster-t (country)", t_c, 48.4, 5.0),
        ("B7 cluster-t (sector)", t_s, 18.6, 3.0),
    ]
    all_pass = True
    for name, actual, expected, tol in checks:
        ok = abs(actual - expected) <= tol
        status = "✅ PASS" if ok else "⚠️  DIFF"
        if not ok:
            all_pass = False
        print(f"  {name:30s}  actual={actual:8.1f}  expected={expected:8.1f}  {status}")

    print(f"\n{'='*70}")
    print(f"RESULT: {'ALL CHECKS PASSED ✅' if all_pass else 'SOME DIFFER (check dataset)'}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run()
