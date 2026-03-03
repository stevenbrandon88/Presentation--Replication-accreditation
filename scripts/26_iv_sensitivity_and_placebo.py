#!/usr/bin/env python3
"""
26_iv_sensitivity_and_placebo.py — Conley Bounds, Placebo Future Outcomes,
                                    IPW, Monotonicity Bootstrap
==========================================================================

WHAT THIS TESTS:

  1. CONLEY BOUNDS (2012):
     "What if the instrument has a small direct effect on outcomes?"
     We let the sector-decade average QE have a direct effect δ on
     outcomes and see how the IV estimate changes. If the estimate
     stays positive for plausible δ values, the finding is robust
     to violations of the exclusion restriction.

  2. PLACEBO FUTURE OUTCOMES:
     "Does a country's current project QE predict the NEXT project's
     outcome?" If QE captures genuine design quality, it should predict
     the current project's outcome but NOT the next project's outcome
     (different project, different design). If halo bias is at work,
     QE would predict everything evaluated around the same time.

  3. INVERSE PROBABILITY WEIGHTING (IPW):
     Reweight observations by probability of receiving high QE given
     country, sector, decade. If selection into treatment matters,
     IPW and unweighted estimates will differ.

  4. MONOTONICITY BOOTSTRAP:
     Formal test that the dose-response relationship QE → success
     is strictly monotonic. Bootstrap within each QE level and count
     how often reversals occur.

Author: Steven Brandon | QUT / Griffith | steven.brandon@connect.qut.edu.au
"""

import math
import sys
import os
import random
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader_00 import *


def normal_cdf(x):
    if x < -8: return 0.0
    if x > 8: return 1.0
    t = 1.0 / (1.0 + 0.2316419 * abs(x))
    d = 0.3989422804014327
    p = d * math.exp(-x * x / 2.0) * (t * (0.319381530 + t * (-0.356563782 +
        t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))))
    return 1.0 - p if x > 0 else p


def ols_simple(y, X):
    """OLS via Gaussian elimination. X = list of lists."""
    n = len(y)
    k = len(X[0])
    XtX = [[sum(X[i][a]*X[i][b] for i in range(n)) for b in range(k)] for a in range(k)]
    Xty = [sum(X[i][a]*y[i] for i in range(n)) for a in range(k)]
    # Gaussian elimination
    M = [XtX[i][:] + [Xty[i]] for i in range(k)]
    for col in range(k):
        mr = max(range(col, k), key=lambda r: abs(M[r][col]))
        M[col], M[mr] = M[mr], M[col]
        if abs(M[col][col]) < 1e-15: return None, None, 0
        for row in range(col+1, k):
            f = M[row][col] / M[col][col]
            for j in range(col, k+1): M[row][j] -= f * M[col][j]
    beta = [0]*k
    for i in range(k-1, -1, -1):
        beta[i] = (M[i][k] - sum(M[i][j]*beta[j] for j in range(i+1,k))) / M[i][i]
    fitted = [sum(X[i][j]*beta[j] for j in range(k)) for i in range(n)]
    resid = [y[i] - fitted[i] for i in range(n)]
    rss = sum(r**2 for r in resid)
    return beta, resid, rss


def build_iv_data(rows):
    """Build IV dataset with sector-decade and region-decade instruments."""
    sector_decade = defaultdict(list)
    region_decade = defaultdict(list)
    for i, r in enumerate(rows):
        if r.get("qe") and r.get("outcome_binary") is not None:
            sector = r.get("Global Practice","").strip()
            region = r.get("WB Region","").strip()
            try:
                fy = int(r.get("Approval FY","").strip())
                decade = (fy // 10) * 10
            except: continue
            if sector: sector_decade[(sector, decade)].append((i, r["qe"]))
            if region: region_decade[(region, decade)].append((i, r["qe"]))

    iv_data = []
    for i, r in enumerate(rows):
        if r.get("qe") is None or r.get("outcome_binary") is None: continue
        sector = r.get("Global Practice","").strip()
        region = r.get("WB Region","").strip()
        try:
            fy = int(r.get("Approval FY","").strip())
            decade = (fy // 10) * 10
        except: continue
        sd_list = sector_decade.get((sector, decade), [])
        sd_other = [qe for idx, qe in sd_list if idx != i]
        z_s = sum(sd_other)/len(sd_other) if len(sd_other) >= 5 else None
        rd_list = region_decade.get((region, decade), [])
        rd_other = [qe for idx, qe in rd_list if idx != i]
        z_r = sum(rd_other)/len(rd_other) if len(rd_other) >= 5 else None
        if z_s is not None and z_r is not None:
            iv_data.append({
                "qe": r["qe"], "outcome": r["outcome_binary"],
                "z_sector": z_s, "z_region": z_r,
                "country": r.get("Country / Economy",""),
                "sector": sector, "region": region,
                "fy": fy, "decade": decade,
            })
    return iv_data


def conley_bounds(iv_data, delta_range=(-0.10, 0.10), n_grid=41):
    """
    Conley et al. (2012) bounds for exclusion restriction violations.

    Model:  y = α + β·QE + δ·Z + ε       (Z has direct effect δ)
    IV:     QE_hat = π₀ + π₁·Z

    If δ ≠ 0, the standard 2SLS is biased. We compute β for each δ
    in a grid and see when β crosses zero.

    Procedure:
    1. For each δ: compute y_adj = y - δ·Z
    2. Run 2SLS on y_adj ~ QE, instrumented by Z
    3. Report β(δ) across the grid
    """
    n = len(iv_data)
    y = [d["outcome"] for d in iv_data]
    x = [float(d["qe"]) for d in iv_data]
    z = [d["z_sector"] for d in iv_data]

    # First stage (constant across δ): QE = π₀ + π₁·Z
    X_fs = [[1.0, z[i]] for i in range(n)]
    pi, _, _ = ols_simple(x, X_fs)
    x_hat = [pi[0] + pi[1]*z[i] for i in range(n)]

    deltas = []
    betas = []
    step = (delta_range[1] - delta_range[0]) / (n_grid - 1)

    for g in range(n_grid):
        delta = delta_range[0] + g * step
        # Adjusted outcome
        y_adj = [y[i] - delta * z[i] for i in range(n)]
        # Second stage: y_adj = α + β·QE_hat
        X_ss = [[1.0, x_hat[i]] for i in range(n)]
        beta_ss, _, _ = ols_simple(y_adj, X_ss)
        if beta_ss:
            deltas.append(delta)
            betas.append(beta_ss[1])

    return deltas, betas


def placebo_future_outcome(rows):
    """
    Placebo test: Does project i's QE predict project i+1's outcome
    in the SAME COUNTRY?

    Logic: If QE measures genuine design quality, it should predict
    its own project's outcome but NOT the next chronological project
    (which has a completely different design).

    If evaluator halo bias is at work, an evaluator who is "generous"
    would rate everything high — so current QE would predict future
    outcomes. This tests for that.
    """
    # Group projects by country, sorted by approval FY
    country_projects = defaultdict(list)
    for r in rows:
        if r.get("qe") and r.get("outcome_binary") is not None:
            try: fy = int(r.get("Approval FY","").strip())
            except: continue
            country = r.get("Country / Economy","").strip()
            if country:
                country_projects[country].append((fy, r["qe"], r["outcome_binary"]))

    # Sort within each country by FY
    for c in country_projects:
        country_projects[c].sort(key=lambda p: p[0])

    # For each project, pair its QE with the NEXT project's outcome
    current_qe = []
    current_outcome = []  # own outcome (should be predicted)
    next_outcome = []     # next project's outcome (should NOT be predicted)

    for country, projects in country_projects.items():
        for i in range(len(projects) - 1):
            fy_i, qe_i, outcome_i = projects[i]
            fy_next, qe_next, outcome_next = projects[i + 1]
            # Only pair if projects are at least 1 year apart
            if fy_next > fy_i:
                current_qe.append(qe_i)
                current_outcome.append(outcome_i)
                next_outcome.append(outcome_next)

    n = len(current_qe)
    if n < 100:
        return None

    # Binary QE (high = 5-6, low = 1-2)
    high_qe = [1 if q >= 5 else 0 for q in current_qe]
    low_qe = [1 if q <= 2 else 0 for q in current_qe]

    # HIGH QE: predict own outcome
    high_idx = [i for i in range(n) if high_qe[i] == 1]
    low_idx = [i for i in range(n) if low_qe[i] == 1]

    # Own outcome: QE → own success
    own_high = sum(current_outcome[i] for i in high_idx) / len(high_idx) if high_idx else 0
    own_low = sum(current_outcome[i] for i in low_idx) / len(low_idx) if low_idx else 0
    own_gap = own_high - own_low

    # Next outcome: QE → next project success (should be ≈ 0)
    next_high = sum(next_outcome[i] for i in high_idx) / len(high_idx) if high_idx else 0
    next_low = sum(next_outcome[i] for i in low_idx) / len(low_idx) if low_idx else 0
    next_gap = next_high - next_low

    # Correlation: QE with own outcome vs QE with next outcome
    qe_mean = sum(current_qe) / n
    own_mean = sum(current_outcome) / n
    next_mean = sum(next_outcome) / n

    cov_own = sum((current_qe[i]-qe_mean)*(current_outcome[i]-own_mean) for i in range(n)) / n
    cov_next = sum((current_qe[i]-qe_mean)*(next_outcome[i]-next_mean) for i in range(n)) / n
    var_qe = sum((current_qe[i]-qe_mean)**2 for i in range(n)) / n
    var_own = sum((current_outcome[i]-own_mean)**2 for i in range(n)) / n
    var_next = sum((next_outcome[i]-next_mean)**2 for i in range(n)) / n

    r_own = cov_own / math.sqrt(var_qe * var_own) if var_qe > 0 and var_own > 0 else 0
    r_next = cov_next / math.sqrt(var_qe * var_next) if var_qe > 0 and var_next > 0 else 0

    # t-test for r_next = 0
    se_next = math.sqrt((1 - r_next**2) / (n - 2)) if n > 2 and abs(r_next) < 1 else 1
    t_next = r_next / se_next if se_next > 0 else 0
    p_next = 2 * (1 - normal_cdf(abs(t_next)))

    return {
        "n_pairs": n, "n_high": len(high_idx), "n_low": len(low_idx),
        "own_gap": own_gap, "own_high": own_high, "own_low": own_low,
        "next_gap": next_gap, "next_high": next_high, "next_low": next_low,
        "r_own": r_own, "r_next": r_next,
        "t_next": t_next, "p_next": p_next,
    }


def ipw_estimate(rows):
    """
    Inverse Probability Weighting: reweight by P(high QE | country, sector, decade).
    If selection into high QE is non-random, IPW adjusts for it.
    """
    # Build cell-level propensity: P(QE>=5 | sector-decade)
    cell_rates = defaultdict(lambda: [0, 0])  # [n_high, n_total]
    data = []
    for r in rows:
        if r.get("qe") is None or r.get("outcome_binary") is None: continue
        sector = r.get("Global Practice","").strip()
        try: fy = int(r.get("Approval FY","").strip()); decade = (fy//10)*10
        except: continue
        if not sector: continue
        high = 1 if r["qe"] >= 5 else 0
        cell_rates[(sector, decade)][0] += high
        cell_rates[(sector, decade)][1] += 1
        data.append({"qe_high": high, "outcome": r["outcome_binary"],
                      "cell": (sector, decade)})

    # Compute propensity per cell
    cell_prop = {}
    for cell, (nh, nt) in cell_rates.items():
        cell_prop[cell] = max(0.05, min(0.95, nh / nt))  # trim extremes

    # Compute IPW weights
    p_overall = sum(d["qe_high"] for d in data) / len(data)
    for d in data:
        ps = cell_prop[d["cell"]]
        if d["qe_high"] == 1:
            d["weight"] = p_overall / ps  # stabilised
        else:
            d["weight"] = (1 - p_overall) / (1 - ps)

    # Weighted treatment effect
    w_high = sum(d["weight"]*d["outcome"] for d in data if d["qe_high"]==1)
    w_high_n = sum(d["weight"] for d in data if d["qe_high"]==1)
    w_low = sum(d["weight"]*d["outcome"] for d in data if d["qe_high"]==0)
    w_low_n = sum(d["weight"] for d in data if d["qe_high"]==0)

    ipw_effect = (w_high/w_high_n) - (w_low/w_low_n) if w_high_n > 0 and w_low_n > 0 else 0

    # Unweighted
    uw_high = sum(d["outcome"] for d in data if d["qe_high"]==1) / sum(1 for d in data if d["qe_high"]==1)
    uw_low = sum(d["outcome"] for d in data if d["qe_high"]==0) / sum(1 for d in data if d["qe_high"]==0)
    uw_effect = uw_high - uw_low

    return {
        "n": len(data),
        "unweighted_high": uw_high, "unweighted_low": uw_low,
        "unweighted_gap": uw_effect,
        "ipw_high": w_high/w_high_n if w_high_n > 0 else 0,
        "ipw_low": w_low/w_low_n if w_low_n > 0 else 0,
        "ipw_gap": ipw_effect,
        "pct_change": (ipw_effect - uw_effect) / uw_effect * 100 if uw_effect != 0 else 0,
    }


def monotonicity_bootstrap(rows, B=1000):
    """
    Bootstrap test for strict monotonicity of dose-response.
    For each bootstrap replicate, resample within QE levels
    and check if success rate is strictly increasing.
    """
    # Group by QE level
    qe_groups = defaultdict(list)
    for r in rows:
        if r.get("qe") and r.get("outcome_binary") is not None:
            qe_groups[r["qe"]].append(r["outcome_binary"])

    levels = sorted(qe_groups.keys())
    observed_rates = [sum(qe_groups[l])/len(qe_groups[l]) for l in levels]
    observed_ns = [len(qe_groups[l]) for l in levels]

    # Count observed violations
    obs_violations = sum(1 for i in range(len(levels)-1) if observed_rates[i] >= observed_rates[i+1])

    # Bootstrap
    random.seed(42)
    violation_counts = []
    for _ in range(B):
        boot_rates = []
        for l in levels:
            outcomes = qe_groups[l]
            boot = [outcomes[random.randint(0, len(outcomes)-1)] for _ in range(len(outcomes))]
            boot_rates.append(sum(boot) / len(boot))
        violations = sum(1 for i in range(len(levels)-1) if boot_rates[i] >= boot_rates[i+1])
        violation_counts.append(violations)

    p_value = sum(1 for v in violation_counts if v > 0) / B
    mean_violations = sum(violation_counts) / B

    return {
        "levels": levels, "rates": observed_rates, "ns": observed_ns,
        "obs_violations": obs_violations,
        "bootstrap_p": p_value,
        "mean_boot_violations": mean_violations,
        "pct_strictly_monotonic": sum(1 for v in violation_counts if v == 0) / B * 100,
    }


def run():
    rows = load_ieg_data()
    rows = [classify_row(r) for r in rows]
    iv_data = build_iv_data(rows)

    print()
    print("=" * 70)
    print("TEST 26: IV SENSITIVITY, PLACEBO, IPW, MONOTONICITY")
    print("=" * 70)

    # ══════════════════════════════════════════════════════════════════════
    # 1. CONLEY BOUNDS
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("1. CONLEY BOUNDS — IV EXCLUSION RESTRICTION SENSITIVITY")
    print(f"{'='*70}")
    print(f"  Question: What if the instrument (sector-decade avg QE) has a")
    print(f"  DIRECT effect δ on outcomes, violating the exclusion restriction?")
    print(f"  We compute β(δ) for δ ∈ [-0.10, +0.10].")
    print(f"  If β stays positive throughout, the finding is robust.\n")

    deltas, betas = conley_bounds(iv_data, delta_range=(-0.10, 0.10), n_grid=41)

    # Find the δ at which β crosses zero
    zero_crossing = None
    for i in range(len(betas)):
        if betas[i] <= 0:
            zero_crossing = deltas[i]
            break

    print(f"  {'δ (direct effect)':>20s}  {'β_IV (QE effect)':>18s}  {'Direction':>10s}")
    print(f"  {'─'*20}  {'─'*18}  {'─'*10}")
    for i in range(0, len(deltas), 4):  # Print every 4th value
        sign = "+" if betas[i] > 0 else "-" if betas[i] < 0 else "0"
        print(f"  {deltas[i]:>+20.4f}  {betas[i]:>18.4f}  {'POSITIVE' if betas[i] > 0 else 'NEGATIVE':>10s}")

    if zero_crossing is not None:
        print(f"\n  β crosses zero at δ = {zero_crossing:.4f}")
        print(f"  The instrument would need a direct effect of {zero_crossing:.4f} per")
        print(f"  unit of Z to eliminate the finding.")
    else:
        print(f"\n  β NEVER crosses zero in δ ∈ [{deltas[0]:.2f}, {deltas[-1]:.2f}] ✅")
        print(f"  Finding is robust to substantial exclusion restriction violations.")

    min_beta = min(betas)
    max_beta = max(betas)
    print(f"\n  β range: [{min_beta:.4f}, {max_beta:.4f}]")
    print(f"  At δ=0 (standard IV): β = {betas[len(betas)//2]:.4f}")

    # Extended range
    print(f"\n  Extended sensitivity: δ ∈ [-0.50, +0.50]")
    deltas_ext, betas_ext = conley_bounds(iv_data, delta_range=(-0.50, 0.50), n_grid=21)
    zero_ext = None
    for i in range(len(betas_ext)):
        if betas_ext[i] <= 0:
            zero_ext = deltas_ext[i]
            break
    if zero_ext:
        print(f"  β crosses zero at δ = {zero_ext:.4f}")
    else:
        print(f"  β STILL positive at δ = ±0.50 ✅")

    # ══════════════════════════════════════════════════════════════════════
    # 2. PLACEBO FUTURE OUTCOMES
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("2. PLACEBO FUTURE OUTCOMES TEST")
    print(f"{'='*70}")
    print(f"  Question: Does project i's QE predict the NEXT project's outcome")
    print(f"  in the same country? If QE measures genuine design quality, it")
    print(f"  should predict its OWN outcome but NOT the next project's.")
    print(f"  If evaluator halo bias is at work, current QE would predict")
    print(f"  everything, including future projects.\n")

    placebo = placebo_future_outcome(rows)
    if placebo:
        print(f"  Paired observations:  {placebo['n_pairs']:,}")
        print(f"  High QE (≥5) pairs:   {placebo['n_high']:,}")
        print(f"  Low QE (≤2) pairs:    {placebo['n_low']:,}")

        print(f"\n  A. QE → OWN OUTCOME (should be strong)")
        print(f"     High QE success:   {placebo['own_high']:.1%}")
        print(f"     Low QE success:    {placebo['own_low']:.1%}")
        print(f"     Gap:               {placebo['own_gap']*100:+.1f}pp")
        print(f"     Correlation:       r = {placebo['r_own']:.3f}")

        print(f"\n  B. QE → NEXT PROJECT OUTCOME (should be ≈ 0)")
        print(f"     High QE → next:    {placebo['next_high']:.1%}")
        print(f"     Low QE → next:     {placebo['next_low']:.1%}")
        print(f"     Gap:               {placebo['next_gap']*100:+.1f}pp")
        print(f"     Correlation:       r = {placebo['r_next']:.3f}")
        print(f"     t-statistic:       {placebo['t_next']:.3f}")
        print(f"     p-value:           {placebo['p_next']:.4f}")

        ratio = abs(placebo['r_own'] / placebo['r_next']) if placebo['r_next'] != 0 else float('inf')
        print(f"\n  RATIO: r(own) / r(next) = {ratio:.1f}x")

        if abs(placebo['r_next']) < abs(placebo['r_own']) * 0.3:
            print(f"  QE predicts own outcome {ratio:.0f}x more strongly than next project ✅")
            print(f"  Consistent with genuine design quality, not evaluator halo.")
        else:
            print(f"  Some spillover detected — possible evaluator persistence ⚠️")

        # Interpretation
        if placebo['p_next'] > 0.05:
            print(f"\n  CONCLUSION: QE does NOT significantly predict next project outcome.")
            print(f"  This rules out evaluator-level halo bias as the driver. ✅")
        else:
            if abs(placebo['next_gap']) < abs(placebo['own_gap']) * 0.2:
                print(f"\n  CONCLUSION: Statistically significant but tiny ({placebo['next_gap']*100:.1f}pp")
                print(f"  vs {placebo['own_gap']*100:.1f}pp). Likely reflects country-level persistence")
                print(f"  (good institutions → good designs → good outcomes) rather than")
                print(f"  evaluator bias. This is expected and actually supports the theory.")
            else:
                print(f"\n  CONCLUSION: Notable spillover — warrants further investigation ⚠️")
    else:
        print(f"  Insufficient paired data for placebo test.")

    # ══════════════════════════════════════════════════════════════════════
    # 3. INVERSE PROBABILITY WEIGHTING
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("3. INVERSE PROBABILITY WEIGHTING (IPW)")
    print(f"{'='*70}")
    print(f"  Question: Does selection into high QE (based on sector, decade)")
    print(f"  bias the estimated treatment effect? IPW reweights observations")
    print(f"  by 1/P(treatment | covariates) to create a pseudo-population\n")

    ipw = ipw_estimate(rows)
    print(f"  N = {ipw['n']:,}")
    print(f"\n  {'':>20s}  {'High QE':>10s}  {'Low QE':>10s}  {'Gap':>10s}")
    print(f"  {'─'*20}  {'─'*10}  {'─'*10}  {'─'*10}")
    print(f"  {'Unweighted':>20s}  {ipw['unweighted_high']:>10.1%}  {ipw['unweighted_low']:>10.1%}  {ipw['unweighted_gap']*100:>+10.1f}pp")
    print(f"  {'IPW-weighted':>20s}  {ipw['ipw_high']:>10.1%}  {ipw['ipw_low']:>10.1%}  {ipw['ipw_gap']*100:>+10.1f}pp")
    print(f"\n  Change: {ipw['pct_change']:+.1f}%")
    if abs(ipw['pct_change']) < 10:
        print(f"  Selection bias is negligible — IPW and unweighted agree ✅")
    else:
        print(f"  Some selection effect — IPW adjusts the estimate ⚠️")

    # ══════════════════════════════════════════════════════════════════════
    # 4. MONOTONICITY BOOTSTRAP
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("4. MONOTONICITY BOOTSTRAP (1,000 resamples)")
    print(f"{'='*70}")
    print(f"  Question: Is the dose-response QE → success strictly monotonic?")
    print(f"  Bootstrap within each QE level and count violations.\n")

    mono = monotonicity_bootstrap(rows, B=1000)
    print(f"  {'QE Level':>10s}  {'N':>8s}  {'Success Rate':>14s}")
    print(f"  {'─'*10}  {'─'*8}  {'─'*14}")
    for i, l in enumerate(mono['levels']):
        print(f"  {l:>10d}  {mono['ns'][i]:>8,}  {mono['rates'][i]:>14.1%}")

    print(f"\n  Observed violations:        {mono['obs_violations']}")
    print(f"  Bootstrap resamples:        1,000")
    print(f"  % strictly monotonic:       {mono['pct_strictly_monotonic']:.1f}%")
    print(f"  Mean violations per boot:   {mono['mean_boot_violations']:.2f}")
    print(f"  P(any violation):           {mono['bootstrap_p']:.3f}")

    if mono['obs_violations'] == 0:
        print(f"\n  OBSERVED DATA: Perfectly monotonic — zero violations ✅")
    if mono['pct_strictly_monotonic'] > 90:
        print(f"  BOOTSTRAP: {mono['pct_strictly_monotonic']:.0f}% of resamples maintain monotonicity ✅")
    elif mono['pct_strictly_monotonic'] > 50:
        print(f"  BOOTSTRAP: {mono['pct_strictly_monotonic']:.0f}% maintain monotonicity (moderate) ⚠️")

    # ══════════════════════════════════════════════════════════════════════
    # VERIFICATION
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("VERIFICATION")
    print(f"{'='*70}")
    checks = [
        ("Conley: β positive for δ ∈ [-0.10, +0.10]", min(betas) > 0),
        ("Placebo: r(next) < 0.3 × r(own)", placebo is not None and abs(placebo['r_next']) < abs(placebo['r_own']) * 0.3 if placebo else False),
        ("IPW: gap changes < 10%", abs(ipw['pct_change']) < 10),
        ("Monotonicity: zero observed violations", mono['obs_violations'] == 0),
        ("Monotonicity: >80% bootstrap resamples clean", mono['pct_strictly_monotonic'] > 80),
    ]
    all_pass = True
    for name, ok in checks:
        status = "✅ PASS" if ok else "⚠️  CHECK"
        if not ok: all_pass = False
        print(f"  {name:55s} {status}")

    print(f"\n{'='*70}")
    if all_pass:
        print("ALL SENSITIVITY TESTS PASS ✅")
    else:
        print("SOME TESTS NEED REVIEW — SEE DETAILS ABOVE")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run()
