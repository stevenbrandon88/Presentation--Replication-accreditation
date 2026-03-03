#!/usr/bin/env python3
"""
99_run_all.py — Master Test Runner for LSR Validation Suite
=============================================================

Runs all individual econometric tests in sequence and produces
a summary report. Each test is self-contained and can be run
independently.

USAGE:
  python 99_run_all.py              # Run all tests
  python 99_run_all.py 01 03 08     # Run specific tests only
  python 99_run_all.py --list       # List available tests

REQUIREMENTS:
  - Python 3.8+
  - IEG dataset in same directory or parent
  - No external dependencies (numpy/scipy optional)

Author: Steven Brandon | QUT / Griffith | steven.brandon@connect.qut.edu.au
"""

import sys
import os
import time
import importlib

# ── Test registry ────────────────────────────────────────────────────────
TESTS = {
    "01": ("01_primary_finding",         "Primary OR, success rates, confidence intervals"),
    "02": ("02_ols_country_fe",          "OLS regression, country FE, cluster-robust SEs"),
    "03": ("03_oster_delta",             "Oster (2019) δ omitted variable bias test"),
    "04": ("04_within_group",            "Within-group (country-pair) analysis"),
    "05": ("05_placebo_test",            "Placebo / permutation falsification test"),
    "06": ("06_universality",            "Subgroup analysis (sectors, regions, decades, FCS)"),
    "07": ("07_dose_response",           "Dose-response sigmoid relationship"),
    "08": ("08_e_value",                 "E-value sensitivity analysis (VanderWeele & Ding)"),
    "09": ("09_leave_one_out",           "Leave-one-out country sensitivity"),
    "10": ("10_sids_analysis",           "Small Island Developing States analysis"),
    "11": ("11_dataset_summary",         "Full dataset summary and descriptive statistics"),
    "12": ("12_temporal_trend",          "Temporal trend and strengthening analysis"),
    "13": ("13_logit_probit",            "Logit / Probit / LPM model comparison"),
    "14": ("14_heteroskedasticity",      "Breusch-Pagan, White, Durbin-Watson diagnostics"),
    "15": ("15_rosenbaum_bounds",        "Rosenbaum bounds selection bias sensitivity"),
    "16": ("16_roc_auc_cross_validation","ROC-AUC and k-fold cross-validation"),
    "17": ("17_bayes_factor",            "Bayes Factor, posterior probability, multiple testing"),
    "18": ("18_specification_curve",     "Specification curve and multiverse analysis"),
    "19": ("19_ramsey_reset",            "Ramsey RESET, link test, Chow test"),
    "20": ("20_covid_natural_experiment","COVID-19 natural experiment"),
    "21": ("21_fcs_coupled_systems",     "FCS coupled-systems deep dive"),
    "22": ("22_residual_diagnostics",    "Residual diagnostics and model fit"),
    "23": ("23_influence_diagnostics",   "Influence / leverage diagnostics"),
    "24": ("24_advanced_specification",  "Advanced specification robustness"),
    "25": ("25_iv_estimation",           "Instrumental variable estimation"),
    "26": ("26_iv_sensitivity_and_placebo", "IV sensitivity and placebo tests"),
}


def list_tests():
    print("\n" + "=" * 70)
    print("LSR VALIDATION SUITE — AVAILABLE TESTS")
    print("=" * 70)
    print()
    for num in sorted(TESTS.keys()):
        module, desc = TESTS[num]
        print(f"  {num}  {module:40s}  {desc}")
    print()
    print(f"Total: {len(TESTS)} individual tests")
    print(f"\nUsage:")
    print(f"  python 99_run_all.py              # Run all")
    print(f"  python 99_run_all.py 01 03 08     # Run specific tests")
    print(f"  python 99_run_all.py --list       # This listing")
    print()


def run_test(num, module_name):
    """Import and run a single test module."""
    try:
        if module_name in sys.modules:
            mod = importlib.reload(sys.modules[module_name])
        else:
            mod = importlib.import_module(module_name)
        mod.run()
        return True
    except FileNotFoundError as e:
        print(f"\n{'='*70}")
        print(f"TEST {num}: SKIPPED — Dataset not found")
        print(f"  {e}")
        print(f"{'='*70}\n")
        return False
    except Exception as e:
        print(f"\n{'='*70}")
        print(f"TEST {num}: ERROR")
        print(f"  {type(e).__name__}: {e}")
        print(f"{'='*70}\n")
        return False


def main():
    if "--list" in sys.argv or "-l" in sys.argv:
        list_tests()
        return

    # Determine which tests to run
    if len(sys.argv) > 1:
        test_nums = [arg.zfill(2) for arg in sys.argv[1:] if arg.isdigit() or arg.zfill(2) in TESTS]
        if not test_nums:
            list_tests()
            return
    else:
        test_nums = sorted(TESTS.keys())

    # Ensure we're in the right directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, script_dir)
    os.chdir(script_dir)

    # Header
    print("\n" + "#" * 70)
    print("#" + " " * 68 + "#")
    print("#   LSR VALIDATION SUITE — COMPLETE ECONOMETRIC TEST BATTERY" + " " * 9 + "#")
    print("#" + " " * 68 + "#")
    print("#   Law of Symbiotic Resilience" + " " * 38 + "#")
    print("#   Steven Brandon | QUT / Griffith University" + " " * 23 + "#")
    print("#   SSRN Author ID: 7801909" + " " * 41 + "#")
    print("#" + " " * 68 + "#")
    print("#" * 70)

    start_time = time.time()
    results = {}

    for num in test_nums:
        if num not in TESTS:
            print(f"\n  WARNING: Test {num} not found. Skipping.")
            continue

        module_name, desc = TESTS[num]
        test_start = time.time()
        success = run_test(num, module_name)
        elapsed = time.time() - test_start
        results[num] = {"success": success, "time": elapsed, "desc": desc}

    # Summary
    total_time = time.time() - start_time
    n_run = len(results)
    n_pass = sum(1 for r in results.values() if r["success"])
    n_fail = n_run - n_pass

    print("\n" + "#" * 70)
    print("SUITE SUMMARY")
    print("#" * 70)
    print(f"\n  Tests run:     {n_run}")
    print(f"  Completed:     {n_pass}")
    print(f"  Errors:        {n_fail}")
    print(f"  Total time:    {total_time:.1f}s")

    print(f"\n  {'Test':>4s}  {'Status':>8s}  {'Time':>7s}  {'Description'}")
    print(f"  {'─'*4}  {'─'*8}  {'─'*7}  {'─'*45}")
    for num in sorted(results.keys()):
        r = results[num]
        status = "✅ OK" if r["success"] else "❌ ERR"
        print(f"  {num:>4s}  {status:>8s}  {r['time']:>6.1f}s  {r['desc']}")

    print(f"\n{'#'*70}\n")


if __name__ == "__main__":
    main()
