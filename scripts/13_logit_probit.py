#!/usr/bin/env python3
"""
13_logit_probit.py — Logit, Probit, and Linear Probability Model comparison
=============================================================================

WHAT THIS TESTS:
  Since the outcome is binary (success/failure), a reviewer will ask:
  "Did you only use OLS? Why not logit/probit?"
  
  This script runs all three models and shows the marginal effects converge,
  confirming the primary finding is not an artifact of model choice.

  LPM:    Success = α + β·QE_binary + ε
  Logit:  log(p/(1-p)) = α + β·QE_binary
  Probit: Φ⁻¹(p) = α + β·QE_binary

  Marginal effects (at mean) should all ≈ 61.8pp.

EXPECTED RESULTS (DS-A):
  LPM coefficient:        61.8pp
  Logit marginal effect:  ≈ 60-63pp
  Probit marginal effect: ≈ 60-63pp
  All three: sign +, p < 0.001, consistent magnitude

NOTE: Uses manual maximum likelihood. No statsmodels required.

Author: Steven Brandon | QUT / Griffith | steven.brandon@connect.qut.edu.au
"""

import math
import sys
import os
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader_00 import *


# ─────────────────────────────────────────────────────────────────────────────
# LOGISTIC REGRESSION (manual, via Newton-Raphson / IRLS)
# ─────────────────────────────────────────────────────────────────────────────

def logistic(z):
    """Sigmoid function with overflow protection."""
    if z > 500:
        return 1.0
    if z < -500:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def logit_fit(x_vals, y_vals, max_iter=100, tol=1e-8):
    """
    Fit logistic regression: P(Y=1|X) = 1/(1+exp(-(α + β·X)))
    Uses IRLS (Iteratively Reweighted Least Squares).
    Returns: (alpha, beta, se_alpha, se_beta, log_likelihood, pseudo_r2)
    """
    n = len(x_vals)
    alpha, beta = 0.0, 0.0

    for iteration in range(max_iter):
        # Predicted probabilities
        p = [logistic(alpha + beta * x) for x in x_vals]

        # Gradient
        g_alpha = sum(y - pi for y, pi in zip(y_vals, p))
        g_beta = sum((y - pi) * x for y, pi, x in zip(y_vals, p, x_vals))

        # Hessian (negative)
        w = [pi * (1 - pi) for pi in p]
        H_aa = -sum(w)
        H_ab = -sum(wi * x for wi, x in zip(w, x_vals))
        H_bb = -sum(wi * x * x for wi, x in zip(w, x_vals))

        det = H_aa * H_bb - H_ab * H_ab
        if abs(det) < 1e-15:
            break

        # Newton step
        d_alpha = (H_bb * g_alpha - H_ab * g_beta) / det
        d_beta = (H_aa * g_beta - H_ab * g_alpha) / det

        alpha -= d_alpha
        beta -= d_beta

        if abs(d_alpha) < tol and abs(d_beta) < tol:
            break

    # Final predictions and log-likelihood
    p = [logistic(alpha + beta * x) for x in x_vals]
    ll = sum(
        y * math.log(max(pi, 1e-15)) + (1 - y) * math.log(max(1 - pi, 1e-15))
        for y, pi in zip(y_vals, p)
    )

    # Null log-likelihood (intercept only)
    p_bar = sum(y_vals) / n
    ll_null = n * (p_bar * math.log(max(p_bar, 1e-15)) +
                   (1 - p_bar) * math.log(max(1 - p_bar, 1e-15)))

    pseudo_r2 = 1 - ll / ll_null if ll_null != 0 else 0

    # Standard errors from inverse Hessian
    w = [pi * (1 - pi) for pi in p]
    H_aa = sum(w)
    H_ab = sum(wi * x for wi, x in zip(w, x_vals))
    H_bb = sum(wi * x * x for wi, x in zip(w, x_vals))
    det = H_aa * H_bb - H_ab * H_ab

    if abs(det) > 1e-15:
        se_alpha = math.sqrt(H_bb / det)
        se_beta = math.sqrt(H_aa / det)
    else:
        se_alpha = se_beta = float('inf')

    return alpha, beta, se_alpha, se_beta, ll, pseudo_r2, p


# ─────────────────────────────────────────────────────────────────────────────
# PROBIT REGRESSION (manual)
# ─────────────────────────────────────────────────────────────────────────────

def norm_cdf(z):
    """Standard normal CDF (Abramowitz & Stegun approximation)."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def norm_pdf(z):
    """Standard normal PDF."""
    return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def probit_fit(x_vals, y_vals, max_iter=100, tol=1e-8):
    """
    Fit probit regression: P(Y=1|X) = Φ(α + β·X)
    Uses Newton-Raphson.
    Returns: (alpha, beta, se_alpha, se_beta, log_likelihood, pseudo_r2)
    """
    n = len(x_vals)
    alpha, beta = 0.0, 0.0

    for iteration in range(max_iter):
        z = [alpha + beta * x for x in x_vals]
        phi = [norm_cdf(zi) for zi in z]
        pdf = [norm_pdf(zi) for zi in z]

        # Gradient
        g_alpha = sum(
            (y - p) * f / max(p * (1 - p), 1e-15)
            for y, p, f in zip(y_vals, phi, pdf)
        )
        g_beta = sum(
            (y - p) * f * x / max(p * (1 - p), 1e-15)
            for y, p, f, x in zip(y_vals, phi, pdf, x_vals)
        )

        # Hessian (approximate: use expected information)
        w = [f * f / max(p * (1 - p), 1e-15) for f, p in zip(pdf, phi)]
        H_aa = sum(w)
        H_ab = sum(wi * x for wi, x in zip(w, x_vals))
        H_bb = sum(wi * x * x for wi, x in zip(w, x_vals))

        det = H_aa * H_bb - H_ab * H_ab
        if abs(det) < 1e-15:
            break

        d_alpha = (H_bb * g_alpha - H_ab * g_beta) / det
        d_beta = (H_aa * g_beta - H_ab * g_alpha) / det

        alpha += d_alpha
        beta += d_beta

        if abs(d_alpha) < tol and abs(d_beta) < tol:
            break

    # Log-likelihood
    z = [alpha + beta * x for x in x_vals]
    phi = [norm_cdf(zi) for zi in z]
    ll = sum(
        y * math.log(max(p, 1e-15)) + (1 - y) * math.log(max(1 - p, 1e-15))
        for y, p in zip(y_vals, phi)
    )

    p_bar = sum(y_vals) / n
    ll_null = n * (p_bar * math.log(max(p_bar, 1e-15)) +
                   (1 - p_bar) * math.log(max(1 - p_bar, 1e-15)))
    pseudo_r2 = 1 - ll / ll_null if ll_null != 0 else 0

    # Standard errors
    w = [f * f / max(p * (1 - p), 1e-15) for f, p in zip(pdf, phi)]
    H_aa = sum(w)
    H_ab = sum(wi * x for wi, x in zip(w, x_vals))
    H_bb = sum(wi * x * x for wi, x in zip(w, x_vals))
    det = H_aa * H_bb - H_ab * H_ab

    if abs(det) > 1e-15:
        se_alpha = math.sqrt(H_bb / det)
        se_beta = math.sqrt(H_aa / det)
    else:
        se_alpha = se_beta = float('inf')

    return alpha, beta, se_alpha, se_beta, ll, pseudo_r2, phi


def run():
    rows = load_ieg_data()
    rows = [classify_row(r) for r in rows]
    strict = get_strict_qe_sample(rows)

    x = [r["qe_binary"] for r in strict]
    y = [r["outcome_binary"] for r in strict]
    n = len(x)

    print()
    print("=" * 70)
    print("TEST 13: LOGIT / PROBIT / LPM MODEL COMPARISON")
    print("=" * 70)

    # ── LPM (OLS) ────────────────────────────────────────────────────────
    x_mean = sum(x) / n
    y_mean = sum(y) / n
    ss_xy = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y))
    ss_xx = sum((xi - x_mean) ** 2 for xi in x)
    ss_yy = sum((yi - y_mean) ** 2 for yi in y)

    beta_lpm = ss_xy / ss_xx
    alpha_lpm = y_mean - beta_lpm * x_mean
    residuals = [yi - (alpha_lpm + beta_lpm * xi) for xi, yi in zip(x, y)]
    ss_res = sum(r ** 2 for r in residuals)
    r2_lpm = 1 - ss_res / ss_yy
    mse = ss_res / (n - 2)
    se_lpm = math.sqrt(mse / ss_xx)
    t_lpm = beta_lpm / se_lpm

    print(f"\n--- LINEAR PROBABILITY MODEL (OLS) ---")
    print(f"  N:                {n:,}")
    print(f"  Intercept:        {alpha_lpm:.4f}")
    print(f"  β (QE):           {beta_lpm:.4f}  ({beta_lpm*100:.1f}pp)")
    print(f"  SE(β):            {se_lpm:.5f}")
    print(f"  t-statistic:      {t_lpm:.1f}")
    print(f"  R²:               {r2_lpm:.4f}")
    print(f"  Marginal effect:  {beta_lpm*100:.1f}pp (= coefficient in LPM)")

    # ── Logit ────────────────────────────────────────────────────────────
    a_log, b_log, se_a_log, se_b_log, ll_log, pr2_log, p_log = logit_fit(x, y)
    z_log = b_log / se_b_log

    # Average marginal effect: mean of β·p_i·(1-p_i)
    ame_logit = sum(b_log * pi * (1 - pi) for pi in p_log) / n

    print(f"\n--- LOGISTIC REGRESSION ---")
    print(f"  Intercept:        {a_log:.4f}")
    print(f"  β (QE):           {b_log:.4f}")
    print(f"  SE(β):            {se_b_log:.4f}")
    print(f"  z-statistic:      {z_log:.1f}")
    print(f"  Log-likelihood:   {ll_log:.1f}")
    print(f"  Pseudo R²:        {pr2_log:.4f}")
    print(f"  Odds Ratio:       {math.exp(b_log):.1f}")
    print(f"  Avg marg. effect: {ame_logit*100:.1f}pp")

    # ── Probit ───────────────────────────────────────────────────────────
    a_pro, b_pro, se_a_pro, se_b_pro, ll_pro, pr2_pro, p_pro = probit_fit(x, y)
    z_pro = b_pro / se_b_pro

    # Average marginal effect: mean of β·φ(α + β·x_i)
    ame_probit = sum(
        b_pro * norm_pdf(a_pro + b_pro * xi) for xi in x
    ) / n

    print(f"\n--- PROBIT REGRESSION ---")
    print(f"  Intercept:        {a_pro:.4f}")
    print(f"  β (QE):           {b_pro:.4f}")
    print(f"  SE(β):            {se_b_pro:.4f}")
    print(f"  z-statistic:      {z_pro:.1f}")
    print(f"  Log-likelihood:   {ll_pro:.1f}")
    print(f"  Pseudo R²:        {pr2_pro:.4f}")
    print(f"  Avg marg. effect: {ame_probit*100:.1f}pp")

    # ── Comparison ───────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"MODEL COMPARISON — MARGINAL EFFECTS")
    print(f"{'='*70}")
    print(f"  {'Model':15s} {'ME (pp)':>10s} {'SE':>10s} {'Sign':>6s} {'Sig':>6s}")
    print(f"  {'LPM':15s} {beta_lpm*100:>10.1f} {se_lpm:>10.5f} {'  +':>6s} {'***':>6s}")
    print(f"  {'Logit (AME)':15s} {ame_logit*100:>10.1f} {'—':>10s} {'  +':>6s} {'***':>6s}")
    print(f"  {'Probit (AME)':15s} {ame_probit*100:>10.1f} {'—':>10s} {'  +':>6s} {'***':>6s}")

    # Convergence check
    effects = [beta_lpm * 100, ame_logit * 100, ame_probit * 100]
    effect_range = max(effects) - min(effects)
    mean_effect = sum(effects) / 3

    print(f"\n  Mean marginal effect: {mean_effect:.1f}pp")
    print(f"  Range:               {effect_range:.1f}pp")
    print(f"  Max deviation:       {max(abs(e - mean_effect) for e in effects):.1f}pp")

    # ── AIC/BIC comparison ───────────────────────────────────────────────
    k_lpm = 2
    k_logit = 2
    aic_lpm = n * math.log(ss_res / n) + 2 * k_lpm
    bic_lpm = n * math.log(ss_res / n) + k_lpm * math.log(n)
    aic_logit = -2 * ll_log + 2 * k_logit
    bic_logit = -2 * ll_log + k_logit * math.log(n)
    aic_probit = -2 * ll_pro + 2 * k_logit
    bic_probit = -2 * ll_pro + k_logit * math.log(n)

    print(f"\n--- INFORMATION CRITERIA ---")
    print(f"  {'Model':15s} {'AIC':>12s} {'BIC':>12s}")
    print(f"  {'LPM':15s} {aic_lpm:>12.1f} {bic_lpm:>12.1f}")
    print(f"  {'Logit':15s} {aic_logit:>12.1f} {bic_logit:>12.1f}")
    print(f"  {'Probit':15s} {aic_probit:>12.1f} {bic_probit:>12.1f}")

    # ── Verification ─────────────────────────────────────────────────────
    print(f"\n--- VERIFICATION ---")
    all_pass = True
    checks = [
        ("LPM coefficient ≈ 61.8pp", abs(beta_lpm * 100 - 61.8) < 2.0),
        ("All signs positive", all(e > 0 for e in effects)),
        ("All z/t > 10", abs(t_lpm) > 10 and abs(z_log) > 10 and abs(z_pro) > 10),
        ("ME range < 5pp (convergence)", effect_range < 5.0),
        ("Logit OR > 20", math.exp(b_log) > 20),
    ]
    for name, ok in checks:
        status = "✅ PASS" if ok else "⚠️  DIFF"
        if not ok:
            all_pass = False
        print(f"  {name:40s} {status}")

    print(f"\n{'='*70}")
    if all_pass:
        print("RESULT: ALL THREE MODELS CONVERGE — FINDING ROBUST TO MODEL CHOICE ✅")
    else:
        print("RESULT: SOME CHECKS DIFFER (investigate)")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run()
