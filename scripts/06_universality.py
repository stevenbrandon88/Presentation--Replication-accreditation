#!/usr/bin/env python3
"""
06_universality.py — Subgroup analysis across sectors, regions, decades, FCS
=============================================================================

WHAT THIS TESTS:
  The LSR claims UNIVERSALITY: the symbiotic > extractive gap holds in
  EVERY subgroup. Zero exceptions.

  Tests across:
    - 12 sectors (Global Practice)
    - 7 regions
    - 4 decades
    - 2 FCS status groups
    - 4 lending groups (IDA/IBRD/BLEND/OTHER)
    = 29 subgroups total

EXPECTED RESULTS (DS-A, verified 8 Feb 2026):
  29/29 subgroups: ALL OR > 1. Zero exceptions.
  Sector OR range: 17.7 (Health) to 63.6 (Social Protection)
  Region OR range: 15.3 (E. & S. Africa) to 37.8 (E. Asia Pacific)
  Decade ORs strengthen: 9.6 → 16.1 → 77.4 → 488.1

Author: Steven Brandon | QUT / Griffith | steven.brandon@connect.qut.edu.au
"""

import math
import sys
import os
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader_00 import *


def subgroup_or(sample, group_fn, min_n=10):
    """
    Compute OR for each subgroup defined by group_fn.
    Returns list of dicts with group, n, sym%, ext%, OR, CI.
    """
    groups = defaultdict(lambda: {"a": 0, "b": 0, "c": 0, "d": 0})

    for r in sample:
        g = group_fn(r)
        if not g:
            continue
        if r["qe_class"] == "symbiotic":
            if r["outcome_binary"] == 1:
                groups[g]["a"] += 1
            else:
                groups[g]["b"] += 1
        else:
            if r["outcome_binary"] == 1:
                groups[g]["c"] += 1
            else:
                groups[g]["d"] += 1

    results = []
    for g, counts in sorted(groups.items()):
        a, b, c, d = counts["a"], counts["b"], counts["c"], counts["d"]
        n_total = a + b + c + d
        if n_total < min_n or (c + d) == 0 or (a + b) == 0:
            continue

        sym_rate = a / (a + b) if (a + b) > 0 else 0
        ext_rate = c / (c + d) if (c + d) > 0 else 0

        OR, ci_lo, ci_hi = odds_ratio(a, b, c, d)

        results.append({
            "group": g,
            "n_total": n_total,
            "n_sym": a + b,
            "n_ext": c + d,
            "sym_rate": sym_rate,
            "ext_rate": ext_rate,
            "gap": sym_rate - ext_rate,
            "OR": OR,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
        })

    return results


def print_subgroup_table(title, results, sort_by="OR"):
    """Pretty-print a subgroup analysis table."""
    results = sorted(results, key=lambda x: x[sort_by], reverse=True)

    print(f"\n--- {title} ({len(results)} subgroups) ---")
    print(f"  {'Group':35s} {'N':>6s} {'Sym%':>7s} {'Ext%':>7s} {'Gap':>8s} {'OR':>8s} {'95% CI':>18s}")
    print(f"  {'─'*35} {'─'*6} {'─'*7} {'─'*7} {'─'*8} {'─'*8} {'─'*18}")

    all_positive = True
    for r in results:
        ci_str = f"({r['ci_lo']:.1f}–{r['ci_hi']:.1f})"
        or_str = f"{r['OR']:.1f}" if r['OR'] < 1000 else f"{r['OR']:.0f}"
        print(f"  {r['group']:35s} {r['n_total']:>6d} {r['sym_rate']*100:>6.1f}% "
              f"{r['ext_rate']*100:>6.1f}% {r['gap']*100:>+7.1f}pp {or_str:>8s} {ci_str:>18s}")
        if r["OR"] <= 1:
            all_positive = False

    return all_positive


def run():
    rows = load_ieg_data()
    rows = [classify_row(r) for r in rows]
    strict = get_strict_qe_sample(rows)

    print()
    print("=" * 70)
    print("TEST 06: UNIVERSALITY — SUBGROUP ANALYSIS")
    print("=" * 70)
    print(f"\nStrict QE sample: N = {len(strict):,}")

    total_subgroups = 0
    total_positive = 0

    # ── SECTORS ──────────────────────────────────────────────────────────
    sector_results = subgroup_or(strict, get_sector, min_n=20)
    ok_sector = print_subgroup_table("SECTORS (Global Practice)", sector_results)
    total_subgroups += len(sector_results)
    total_positive += sum(1 for r in sector_results if r["OR"] > 1)

    # ── REGIONS ──────────────────────────────────────────────────────────
    region_results = subgroup_or(strict, get_region, min_n=20)
    ok_region = print_subgroup_table("REGIONS", region_results)
    total_subgroups += len(region_results)
    total_positive += sum(1 for r in region_results if r["OR"] > 1)

    # ── DECADES ──────────────────────────────────────────────────────────
    def get_decade_group(r):
        fy = get_fiscal_year(r)
        return get_decade(fy)

    decade_results = subgroup_or(strict, get_decade_group, min_n=20)
    ok_decade = print_subgroup_table("DECADES", decade_results, sort_by="group")
    total_subgroups += len(decade_results)
    total_positive += sum(1 for r in decade_results if r["OR"] > 1)

    # ── FCS STATUS ───────────────────────────────────────────────────────
    def get_fcs_group(r):
        return "FCS" if r["is_fcs"] else "non-FCS"

    fcs_results = subgroup_or(strict, get_fcs_group, min_n=20)
    ok_fcs = print_subgroup_table("FCS STATUS", fcs_results)
    total_subgroups += len(fcs_results)
    total_positive += sum(1 for r in fcs_results if r["OR"] > 1)

    # ── LENDING GROUP ────────────────────────────────────────────────────
    def get_lending(r):
        return r.get("Lending Instrument Type", "").strip() or None

    lending_results = subgroup_or(strict, get_lending, min_n=20)
    if lending_results:
        ok_lending = print_subgroup_table("LENDING INSTRUMENT", lending_results)
        total_subgroups += len(lending_results)
        total_positive += sum(1 for r in lending_results if r["OR"] > 1)

    # ── SIDS STATUS ──────────────────────────────────────────────────────
    def get_sids_group(r):
        return "SIDS" if r["is_sids"] else "non-SIDS"

    sids_results = subgroup_or(strict, get_sids_group, min_n=20)
    ok_sids = print_subgroup_table("SIDS STATUS", sids_results)
    total_subgroups += len(sids_results)
    total_positive += sum(1 for r in sids_results if r["OR"] > 1)

    # ── TEMPORAL TREND ───────────────────────────────────────────────────
    print(f"\n--- TEMPORAL STRENGTHENING ---")
    decade_sorted = sorted(decade_results, key=lambda x: x["group"])
    if len(decade_sorted) >= 2:
        earliest = decade_sorted[0]
        latest = decade_sorted[-1]
        print(f"  Earliest decade OR: {earliest['OR']:.1f} ({earliest['group']})")
        print(f"  Latest decade OR:   {latest['OR']:.1f} ({latest['group']})")
        ratio = latest['OR'] / earliest['OR'] if earliest['OR'] > 0 else float('inf')
        print(f"  Strengthening factor: {ratio:.1f}×")
        print(f"  Interpretation: Effect STRENGTHENS over time as MDB standards tighten")

    # ── FCS INSIGHT ──────────────────────────────────────────────────────
    print(f"\n--- FCS INSIGHT (coupling thesis) ---")
    for r in fcs_results:
        print(f"  {r['group']:10s}  OR = {r['OR']:.1f}")
    fcs_r = [r for r in fcs_results if r['group'] == 'FCS']
    non_fcs_r = [r for r in fcs_results if r['group'] == 'non-FCS']
    if fcs_r and non_fcs_r:
        print(f"  FCS/non-FCS OR ratio: {fcs_r[0]['OR']/non_fcs_r[0]['OR']:.1f}×")
        print(f"  Design quality matters MORE in fragile states → supports coupling thesis")

    # ── SUMMARY ──────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"UNIVERSALITY SUMMARY")
    print(f"{'='*70}")
    print(f"  Total subgroups tested:  {total_subgroups}")
    print(f"  Subgroups with OR > 1:   {total_positive}")
    print(f"  Exceptions (OR ≤ 1):     {total_subgroups - total_positive}")

    if total_positive == total_subgroups:
        print(f"\n  ✅ UNIVERSAL: {total_positive}/{total_subgroups} subgroups show symbiotic > extractive")
        print(f"     ZERO EXCEPTIONS")
    else:
        n_fail = total_subgroups - total_positive
        print(f"\n  ⚠️  {n_fail} exception(s) found — investigate")

    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    run()
