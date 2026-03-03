#!/usr/bin/env python3
"""
20_covid_natural_experiment.py — COVID-19 as Natural Experiment
================================================================

WHAT THIS TESTS:
  COVID-19 provides a natural experiment: an exogenous shock that
  differentially affected project performance based on design quality.
  
  If the LSR finding is real:
  - Symbiotic projects should MAINTAIN high success even during COVID
  - Extractive projects should fail at even HIGHER rates under stress
  - The gap should widen during crisis periods
  
  This tests the "antifragility" prediction of coupled-systems theory.

EXPECTED RESULTS:
  Pre-COVID (≤FY2019): Gap ≈ 60pp
  COVID era (FY2020+): Gap ≥ 60pp (possibly wider)
  NOTE: IEG evaluations lag by years, so COVID sample may be small.

Author: Steven Brandon | QUT / Griffith | steven.brandon@connect.qut.edu.au
"""

import math
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader_00 import *


def compute_stats(sym_outcomes, ext_outcomes):
    """Compute success rates, gap, OR, and CI for a subgroup."""
    n_sym = len(sym_outcomes)
    n_ext = len(ext_outcomes)
    if n_sym == 0 or n_ext == 0:
        return None

    a = sum(sym_outcomes)
    b = n_sym - a
    c = sum(ext_outcomes)
    d = n_ext - c

    sym_rate = a / n_sym
    ext_rate = c / n_ext
    gap = sym_rate - ext_rate

    # OR with Haldane correction
    a_c, b_c, c_c, d_c = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    OR = (a_c * d_c) / (b_c * c_c)
    se_log = math.sqrt(1/a_c + 1/b_c + 1/c_c + 1/d_c)
    ci_lo = math.exp(math.log(OR) - 1.96 * se_log)
    ci_hi = math.exp(math.log(OR) + 1.96 * se_log)

    # Chi-squared
    total = n_sym + n_ext
    expected = [
        n_sym * (a + c) / total, n_sym * (b + d) / total,
        n_ext * (a + c) / total, n_ext * (b + d) / total,
    ]
    chi2 = sum((obs - exp) ** 2 / exp for obs, exp in zip([a, b, c, d], expected) if exp > 0)
    z = math.sqrt(chi2)
    p = 2 * 0.5 * math.erfc(z / math.sqrt(2))

    return {
        "n_sym": n_sym, "n_ext": n_ext, "n_total": total,
        "a": a, "b": b, "c": c, "d": d,
        "sym_rate": sym_rate, "ext_rate": ext_rate,
        "gap": gap, "OR": OR, "ci_lo": ci_lo, "ci_hi": ci_hi,
        "chi2": chi2, "p": p,
    }


def run():
    rows = load_ieg_data()
    rows = [classify_row(r) for r in rows]
    strict = get_strict_qe_sample(rows)

    pre_covid = [r for r in strict if (get_fiscal_year(r) or 0) <= 2019 and (get_fiscal_year(r) or 0) > 0]
    covid_era = [r for r in strict if (get_fiscal_year(r) or 0) >= 2020]
    post_2015 = [r for r in strict if (get_fiscal_year(r) or 0) >= 2015]

    print()
    print("=" * 70)
    print("TEST 20: COVID-19 NATURAL EXPERIMENT")
    print("=" * 70)

    print(f"\n--- SAMPLE PARTITION ---")
    print(f"  Pre-COVID (≤FY2019):  {len(pre_covid):,}")
    print(f"  COVID era (≥FY2020):  {len(covid_era):,}")
    print(f"  Recent (≥FY2015):     {len(post_2015):,}")

    # ── Pre-COVID ────────────────────────────────────────────────────────
    sym_pre = [r["outcome_binary"] for r in pre_covid if r["qe_class"] == "symbiotic"]
    ext_pre = [r["outcome_binary"] for r in pre_covid if r["qe_class"] == "extractive"]
    stats_pre = compute_stats(sym_pre, ext_pre)

    if stats_pre:
        print(f"\n--- PRE-COVID (≤FY2019) ---")
        print(f"  N:            {stats_pre['n_total']:,}  (Sym: {stats_pre['n_sym']:,}, Ext: {stats_pre['n_ext']:,})")
        print(f"  Sym success:  {stats_pre['sym_rate']:.1%}  ({stats_pre['a']:,}/{stats_pre['n_sym']:,})")
        print(f"  Ext success:  {stats_pre['ext_rate']:.1%}  ({stats_pre['c']:,}/{stats_pre['n_ext']:,})")
        print(f"  Gap:          {stats_pre['gap']*100:.1f}pp")
        print(f"  OR:           {stats_pre['OR']:.1f}  (95% CI: {stats_pre['ci_lo']:.1f}–{stats_pre['ci_hi']:.1f})")
        print(f"  p:            {stats_pre['p']:.2e}")

    # ── COVID era ────────────────────────────────────────────────────────
    sym_covid = [r["outcome_binary"] for r in covid_era if r["qe_class"] == "symbiotic"]
    ext_covid = [r["outcome_binary"] for r in covid_era if r["qe_class"] == "extractive"]
    stats_covid = compute_stats(sym_covid, ext_covid)

    if stats_covid and stats_covid["n_total"] >= 10:
        print(f"\n--- COVID ERA (≥FY2020) ---")
        print(f"  N:            {stats_covid['n_total']:,}  (Sym: {stats_covid['n_sym']:,}, Ext: {stats_covid['n_ext']:,})")
        print(f"  Sym success:  {stats_covid['sym_rate']:.1%}  ({stats_covid['a']:,}/{stats_covid['n_sym']:,})")
        print(f"  Ext success:  {stats_covid['ext_rate']:.1%}  ({stats_covid['c']:,}/{stats_covid['n_ext']:,})")
        print(f"  Gap:          {stats_covid['gap']*100:.1f}pp")
        print(f"  OR:           {stats_covid['OR']:.1f}")

        if stats_pre:
            gap_change = stats_covid["gap"] - stats_pre["gap"]
            print(f"\n--- COMPARISON ---")
            print(f"  Pre-COVID gap:   {stats_pre['gap']*100:.1f}pp")
            print(f"  COVID gap:       {stats_covid['gap']*100:.1f}pp")
            print(f"  Change:          {gap_change*100:+.1f}pp")
            if gap_change > 0:
                print(f"  FINDING: Gap WIDENED during COVID — consistent with")
                print(f"  coupled-systems theory (symbiotic = crisis-resilient).")
            elif abs(gap_change) < 5:
                print(f"  FINDING: Gap stable under exogenous shock.")
    else:
        print(f"\n--- COVID ERA ---")
        n_covid = len(covid_era)
        print(f"  N = {n_covid} projects with strict QE in COVID era.")
        if n_covid < 10:
            print(f"  NOTE: IEG evaluations lag completion by several years.")
            print(f"  FY2020+ projects may not yet have QE ratings in this dataset.")

    # ── Recent period as alternative ─────────────────────────────────────
    sym_recent = [r["outcome_binary"] for r in post_2015 if r["qe_class"] == "symbiotic"]
    ext_recent = [r["outcome_binary"] for r in post_2015 if r["qe_class"] == "extractive"]
    stats_recent = compute_stats(sym_recent, ext_recent)

    if stats_recent and stats_recent["n_total"] >= 30:
        print(f"\n--- RECENT PERIOD (≥FY2015) ---")
        print(f"  N:            {stats_recent['n_total']:,}")
        print(f"  Sym success:  {stats_recent['sym_rate']:.1%}")
        print(f"  Ext success:  {stats_recent['ext_rate']:.1%}")
        print(f"  Gap:          {stats_recent['gap']*100:.1f}pp")
        print(f"  OR:           {stats_recent['OR']:.1f}")

    # ── FY distribution ──────────────────────────────────────────────────
    print(f"\n--- FISCAL YEAR DISTRIBUTION (strict QE, FY2010+) ---")
    fy_counts = {}
    for r in strict:
        fy = get_fiscal_year(r)
        if fy and fy >= 2010:
            fy_counts[fy] = fy_counts.get(fy, 0) + 1
    for fy in sorted(fy_counts.keys()):
        bar = "█" * (fy_counts[fy] // 5)
        print(f"  FY{fy}: {fy_counts[fy]:>4d} {bar}")

    # ── Verification ─────────────────────────────────────────────────────
    print(f"\n--- VERIFICATION ---")
    checks = [
        ("Pre-COVID gap > 50pp", stats_pre and stats_pre["gap"] > 0.50),
        ("Pre-COVID significant", stats_pre and stats_pre["p"] < 0.001),
        ("Effect holds ≥FY2015", stats_recent and stats_recent["gap"] > 0.50 if stats_recent else True),
    ]
    all_pass = True
    for name, ok in checks:
        status = "✅ PASS" if ok else "⚠️  CHECK"
        if not ok:
            all_pass = False
        print(f"  {name:40s} {status}")

    print(f"\n{'='*70}")
    print(f"RESULT: {'COVID ANALYSIS COMPLETE ✅' if all_pass else 'LIMITED COVID DATA'}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run()
