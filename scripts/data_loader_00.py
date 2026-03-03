#!/usr/bin/env python3
"""
00_data_loader.py — Shared data loading and classification for all LSR tests
=============================================================================

All individual test scripts import from this module. It handles:
  1. Loading the IEG CSV
  2. Classifying Quality at Entry (QE) into Symbiotic / Extractive
  3. Classifying Outcome into Success / Failure
  4. Building the strict QE analysis sample
  5. Building the full rated sample

Author: Steven Brandon
Institution: QUT / Griffith University
Contact: steven.brandon@connect.qut.edu.au
SSRN: 7801909
"""

import csv
import os
import sys
import math
from collections import defaultdict

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

DATA_FILE = "ieg_world_bank_project_performance_ratings_01172026.csv"

# IEG rating classifications
SYMBIOTIC_QE = {"Satisfactory", "Highly Satisfactory"}          # S / HS
EXTRACTIVE_QE = {"Unsatisfactory", "Highly Unsatisfactory"}      # U / HU
MODERATE_QE = {"Moderately Satisfactory", "Moderately Unsatisfactory"}

SUCCESS_OUTCOMES = {"Moderately Satisfactory", "Satisfactory", "Highly Satisfactory"}
FAILURE_OUTCOMES = {"Moderately Unsatisfactory", "Unsatisfactory", "Highly Unsatisfactory"}

# SIDS matching — both short and formal WB names
SIDS_NAMES = {
    "Antigua and Barbuda", "Bahamas", "Bahamas, The", "Barbados", "Belize",
    "Cabo Verde", "Republic of Cabo Verde", "Comoros", "Union of the Comoros",
    "Cook Islands", "Cuba", "Dominica", "Dominican Republic",
    "Fiji", "Grenada", "Guinea-Bissau", "Republic of Guinea-Bissau",
    "Guyana", "Co-operative Republic of Guyana",
    "Haiti", "Republic of Haiti",
    "Jamaica", "Kiribati",
    "Maldives", "Republic of Maldives",
    "Marshall Islands", "Republic of the Marshall Islands",
    "Mauritius", "Republic of Mauritius",
    "Micronesia, Federated States of", "Federated States of Micronesia",
    "Nauru", "Niue", "Palau", "Republic of Palau",
    "Papua New Guinea", "The Independent State of Papua New Guinea",
    "Samoa", "Sao Tome and Principe",
    "Democratic Republic of São Tomé and Príncipe",
    "Singapore", "Republic of Singapore",
    "Solomon Islands", "St. Kitts and Nevis", "Saint Kitts and Nevis",
    "St. Lucia", "Saint Lucia",
    "St. Vincent and the Grenadines", "Saint Vincent and the Grenadines",
    "Suriname", "Republic of Suriname",
    "Timor-Leste", "Democratic Republic of Timor-Leste",
    "Tonga", "Kingdom of Tonga",
    "Trinidad and Tobago", "Republic of Trinidad and Tobago",
    "Tuvalu", "Vanuatu", "Republic of Vanuatu",
    "Seychelles", "Republic of Seychelles",
}

# FCS countries (World Bank FY2024 Harmonized List — core set)
FCS_COUNTRIES = {
    "Afghanistan", "Burkina Faso", "Burundi", "Cameroon", "Central African Republic",
    "Chad", "Comoros", "Congo, Dem. Rep.", "Congo, Rep.", "Eritrea", "Ethiopia",
    "Guinea-Bissau", "Haiti", "Iraq", "Kosovo", "Lebanon", "Libya",
    "Madagascar", "Mali", "Mozambique", "Myanmar", "Niger", "Nigeria",
    "Papua New Guinea", "Solomon Islands", "Somalia", "South Sudan", "Sudan",
    "Syrian Arab Republic", "Timor-Leste", "Togo", "Ukraine",
    "West Bank and Gaza", "Yemen, Rep.", "Zimbabwe",
    # Historical FCS additions for older projects
    "Bosnia and Herzegovina", "Sierra Leone", "Liberia",
}


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADER
# ─────────────────────────────────────────────────────────────────────────────

def find_data_file():
    """Search for the IEG data file in common locations."""
    search_paths = [
        DATA_FILE,
        os.path.join("..", DATA_FILE),
        os.path.join("data", DATA_FILE),
        os.path.join("..", "data", DATA_FILE),
    ]
    for p in search_paths:
        if os.path.exists(p):
            return p
    # Also check if passed as argument
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        return sys.argv[1]
    return None


def load_ieg_data(filepath=None):
    """
    Load and parse the IEG CSV.

    Returns a list of dicts, one per row, with original column names preserved.
    """
    if filepath is None:
        filepath = find_data_file()
    if filepath is None:
        print(f"ERROR: Cannot find {DATA_FILE}")
        print("Place the IEG CSV in the same directory or pass the path as argument.")
        sys.exit(1)

    rows = []
    with open(filepath, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    print(f"Loaded {len(rows):,} records from {os.path.basename(filepath)}")
    return rows


def classify_row(row):
    """
    Add derived classification fields to a row dict.

    Fields added:
      qe_class     : 'symbiotic' | 'extractive' | 'moderate' | 'unrated'
      outcome_class: 'success' | 'failure' | 'unrated'
      outcome_binary: 1 | 0 | None
      qe_binary    : 1 (symbiotic) | 0 (extractive) | None
    """
    qe = row.get("Quality at Entry", "").strip()
    outcome = row.get("Outcome", "").strip()

    # Store numeric ratings (1-6 scale)
    _RATING_NUM = {
        "Highly Unsatisfactory": 1, "Unsatisfactory": 2,
        "Moderately Unsatisfactory": 3, "Moderately Satisfactory": 4,
        "Satisfactory": 5, "Highly Satisfactory": 6,
    }
    row["qe"] = _RATING_NUM.get(qe)
    row["qs"] = _RATING_NUM.get(row.get("Quality of Supervision", "").strip())
    row["outcome_num"] = _RATING_NUM.get(outcome)

    # QE classification
    if qe in SYMBIOTIC_QE:
        row["qe_class"] = "symbiotic"
        row["qe_binary"] = 1
    elif qe in EXTRACTIVE_QE:
        row["qe_class"] = "extractive"
        row["qe_binary"] = 0
    elif qe in MODERATE_QE:
        row["qe_class"] = "moderate"
        row["qe_binary"] = None
    else:
        row["qe_class"] = "unrated"
        row["qe_binary"] = None

    # Outcome classification
    if outcome in SUCCESS_OUTCOMES:
        row["outcome_class"] = "success"
        row["outcome_binary"] = 1
    elif outcome in FAILURE_OUTCOMES:
        row["outcome_class"] = "failure"
        row["outcome_binary"] = 0
    else:
        row["outcome_class"] = "unrated"
        row["outcome_binary"] = None

    # SIDS flag
    country = (row.get("Country / Economy", "") or row.get("Country", "")).strip()
    row["is_sids"] = country in SIDS_NAMES

    # FCS flag — check both our list and the WB's own FCS column
    fcs_col = row.get("Country / Economy FCS Status", "").strip()
    row["is_fcs"] = country in FCS_COUNTRIES or fcs_col == "FCS"

    return row


def get_strict_qe_sample(rows):
    """
    Return the strict QE comparison sample:
      - QE ∈ {S, HS, U, HU}  (exclude Moderate and Not Rated)
      - Outcome ∈ {MS, S, HS, MU, U, HU}  (exclude Not Rated)

    This is the primary n=5,662 sample.
    """
    return [r for r in rows
            if r["qe_class"] in ("symbiotic", "extractive")
            and r["outcome_class"] in ("success", "failure")]


def get_rated_sample(rows):
    """
    Return all records with rated Outcome (exclude Outcome = Not Rated).
    Used for overall success rate denominator.
    """
    return [r for r in rows if r["outcome_class"] in ("success", "failure")]


def get_full_qe_sample(rows):
    """
    Return all records with BOTH QE rated AND Outcome rated.
    Includes Moderate QE categories.
    """
    return [r for r in rows
            if r["qe_class"] != "unrated"
            and r["outcome_class"] != "unrated"]


# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def odds_ratio(a, b, c, d):
    """
    Compute OR and 95% CI from 2×2 table.
    a = symbiotic success, b = symbiotic failure
    c = extractive success, d = extractive failure
    """
    if b == 0 or c == 0:
        return float('inf'), float('inf'), float('inf')
    OR = (a * d) / (b * c)
    log_or = math.log(OR)
    se = math.sqrt(1/a + 1/b + 1/c + 1/d)
    ci_lower = math.exp(log_or - 1.96 * se)
    ci_upper = math.exp(log_or + 1.96 * se)
    return OR, ci_lower, ci_upper


def success_rate(sample, class_filter=None):
    """Compute success rate for a (sub)sample."""
    if class_filter:
        sample = [r for r in sample if r["qe_class"] == class_filter]
    if not sample:
        return 0.0, 0
    n_success = sum(1 for r in sample if r["outcome_binary"] == 1)
    return n_success / len(sample), len(sample)


def get_country(row):
    return (row.get("Country / Economy", "") or row.get("Country", "")).strip()


def get_region(row):
    return (row.get("WB Region", "") or row.get("Region", "")).strip()


def get_sector(row):
    return row.get("Global Practice", "").strip() or row.get("Sector Board", "").strip()


def get_fiscal_year(row):
    """Parse approval fiscal year as integer."""
    fy = row.get("Approval FY", "").strip()
    try:
        return int(fy)
    except (ValueError, TypeError):
        return None


def get_decade(fy):
    """Map fiscal year to decade bucket."""
    if fy is None:
        return None
    if fy < 1990:
        return "1970-1989"
    elif fy < 2000:
        return "1990-1999"
    elif fy < 2010:
        return "2000-2009"
    else:
        return "2010-2024"


# ─────────────────────────────────────────────────────────────────────────────
# MAIN — run standalone to verify data loading
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    rows = load_ieg_data()
    rows = [classify_row(r) for r in rows]

    strict = get_strict_qe_sample(rows)
    rated = get_rated_sample(rows)

    n_sym = sum(1 for r in strict if r["qe_class"] == "symbiotic")
    n_ext = sum(1 for r in strict if r["qe_class"] == "extractive")

    print(f"\n{'='*60}")
    print(f"DATA SUMMARY")
    print(f"{'='*60}")
    print(f"Total records:        {len(rows):,}")
    print(f"Rated outcomes:       {len(rated):,}")
    print(f"Strict QE sample:     {len(strict):,}")
    print(f"  Symbiotic (S/HS):   {n_sym:,}")
    print(f"  Extractive (U/HU):  {n_ext:,}")

    sym_rate, _ = success_rate(strict, "symbiotic")
    ext_rate, _ = success_rate(strict, "extractive")
    print(f"\nSymbiotic success:    {sym_rate:.1%}")
    print(f"Extractive success:   {ext_rate:.1%}")
    print(f"Gap:                  {(sym_rate - ext_rate)*100:.1f}pp")
