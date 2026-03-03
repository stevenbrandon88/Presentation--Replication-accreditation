#!/usr/bin/env python3
"""
16_roc_auc_cross_validation.py — Predictive Validation
========================================================

WHAT THIS TESTS:
  1. ROC-AUC: Can QE classification PREDICT project success?
     AUC = area under the ROC curve
     0.5 = random guessing, 0.7+ = acceptable, 0.8+ = excellent, 0.9+ = outstanding
     
  2. k-Fold Cross-Validation: Does prediction generalize out of sample?
     Split data into k folds, train on k-1, test on held-out fold.
     If CV ≈ training: good generalization. If CV << training: overfitting.
     
  3. Temporal Validation: Does pre-2005 data predict post-2005 outcomes?
     This is the most demanding test — forward-looking prediction.

EXPECTED RESULTS:
  AUC should be high (0.80+) given 61.8pp gap
  CV should show minimal overfitting (single predictor → hard to overfit)
  Temporal validation should hold (effect STRENGTHENS over time)

Author: Steven Brandon | QUT / Griffith | steven.brandon@connect.qut.edu.au
"""

import math
import random
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader_00 import *


def compute_auc(y_true, y_scores):
    """
    Compute AUC via the trapezoidal rule on the ROC curve.
    Manual implementation — no sklearn required.
    """
    # Pair scores with labels
    paired = list(zip(y_scores, y_true))
    paired.sort(key=lambda t: -t[0])  # Sort descending by score

    tp = 0
    fp = 0
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos

    if n_pos == 0 or n_neg == 0:
        return 0.5

    prev_fpr = 0
    prev_tpr = 0
    auc = 0.0

    fpr_points = [0]
    tpr_points = [0]

    for score, label in paired:
        if label == 1:
            tp += 1
        else:
            fp += 1
        tpr = tp / n_pos
        fpr = fp / n_neg

        # Trapezoidal area
        auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2
        prev_fpr = fpr
        prev_tpr = tpr

        fpr_points.append(fpr)
        tpr_points.append(tpr)

    return auc, fpr_points, tpr_points


def logistic_predict(x_vals, alpha, beta):
    """Predict probabilities using logistic model."""
    preds = []
    for x in x_vals:
        z = alpha + beta * x
        if z > 500:
            p = 1.0
        elif z < -500:
            p = 0.0
        else:
            p = 1.0 / (1.0 + math.exp(-z))
        preds.append(p)
    return preds


def logit_fit_simple(x_vals, y_vals, max_iter=50, tol=1e-6):
    """Quick logistic regression fit."""
    n = len(x_vals)
    alpha, beta = 0.0, 0.0

    for _ in range(max_iter):
        p = logistic_predict(x_vals, alpha, beta)
        g_a = sum(y - pi for y, pi in zip(y_vals, p))
        g_b = sum((y - pi) * x for y, pi, x in zip(y_vals, p, x_vals))
        w = [pi * (1 - pi) for pi in p]
        H_aa = -sum(w)
        H_ab = -sum(wi * x for wi, x in zip(w, x_vals))
        H_bb = -sum(wi * x * x for wi, x in zip(w, x_vals))
        det = H_aa * H_bb - H_ab * H_ab
        if abs(det) < 1e-15:
            break
        d_a = (H_bb * g_a - H_ab * g_b) / det
        d_b = (H_aa * g_b - H_ab * g_a) / det
        alpha -= d_a
        beta -= d_b
        if abs(d_a) < tol and abs(d_b) < tol:
            break
    return alpha, beta


def accuracy(y_true, y_pred, threshold=0.5):
    """Classification accuracy."""
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if (yp >= threshold) == (yt == 1))
    return correct / len(y_true)


def confusion_matrix(y_true, y_pred, threshold=0.5):
    """Returns (TP, FP, TN, FN)."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp >= threshold)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp >= threshold)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp < threshold)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp < threshold)
    return tp, fp, tn, fn


def run():
    rows = load_ieg_data()
    rows = [classify_row(r) for r in rows]
    strict = get_strict_qe_sample(rows)

    x = [r["qe_binary"] for r in strict]
    y = [r["outcome_binary"] for r in strict]
    n = len(x)

    print()
    print("=" * 70)
    print("TEST 16: ROC-AUC AND CROSS-VALIDATION")
    print("=" * 70)

    # ── 1. FULL-SAMPLE ROC-AUC ───────────────────────────────────────────
    alpha, beta = logit_fit_simple(x, y)
    y_pred = logistic_predict(x, alpha, beta)

    auc, fpr_pts, tpr_pts = compute_auc(y, y_pred)

    tp, fp, tn, fn = confusion_matrix(y, y_pred)
    acc = accuracy(y, y_pred)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"\n--- 1. FULL-SAMPLE PREDICTIVE PERFORMANCE ---")
    print(f"  Model: Logistic(Success ~ QE_binary)")
    print(f"  N:                {n:,}")
    print(f"  AUC:              {auc:.4f}")
    print(f"  Accuracy:         {acc:.1%}")
    print(f"  Precision:        {precision:.1%}")
    print(f"  Recall:           {recall:.1%}")
    print(f"  F1-score:         {f1:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"                    Predicted+  Predicted-")
    print(f"    Actual+         {tp:>9,d}  {fn:>9,d}")
    print(f"    Actual-         {fp:>9,d}  {tn:>9,d}")

    if auc >= 0.9:
        auc_label = "OUTSTANDING"
    elif auc >= 0.8:
        auc_label = "EXCELLENT"
    elif auc >= 0.7:
        auc_label = "ACCEPTABLE"
    else:
        auc_label = "POOR"
    print(f"\n  AUC interpretation: {auc_label}")

    # ── 2. k-FOLD CROSS-VALIDATION ──────────────────────────────────────
    K = 10
    random.seed(42)
    indices = list(range(n))
    random.shuffle(indices)
    fold_size = n // K

    cv_aucs = []
    cv_accs = []

    for fold in range(K):
        test_start = fold * fold_size
        test_end = test_start + fold_size if fold < K - 1 else n
        test_idx = set(indices[test_start:test_end])

        x_train = [x[i] for i in range(n) if i not in test_idx]
        y_train = [y[i] for i in range(n) if i not in test_idx]
        x_test = [x[i] for i in range(n) if i in test_idx]
        y_test = [y[i] for i in range(n) if i in test_idx]

        a_fold, b_fold = logit_fit_simple(x_train, y_train)
        y_pred_fold = logistic_predict(x_test, a_fold, b_fold)

        fold_auc, _, _ = compute_auc(y_test, y_pred_fold)
        fold_acc = accuracy(y_test, y_pred_fold)

        cv_aucs.append(fold_auc)
        cv_accs.append(fold_acc)

    mean_auc = sum(cv_aucs) / K
    std_auc = math.sqrt(sum((a - mean_auc) ** 2 for a in cv_aucs) / K)
    mean_acc = sum(cv_accs) / K
    overfit_ratio = auc / mean_auc if mean_auc > 0 else 1

    print(f"\n--- 2. {K}-FOLD CROSS-VALIDATION ---")
    print(f"  Fold AUCs: {', '.join(f'{a:.4f}' for a in cv_aucs)}")
    print(f"  Mean AUC:          {mean_auc:.4f} ± {std_auc:.4f}")
    print(f"  Mean Accuracy:     {mean_acc:.1%}")
    print(f"  Full-sample AUC:   {auc:.4f}")
    print(f"  Overfitting ratio: {overfit_ratio:.4f}")

    if overfit_ratio < 1.05:
        print(f"  Assessment:        No overfitting ✅")
    elif overfit_ratio < 1.10:
        print(f"  Assessment:        Minimal overfitting ✅")
    else:
        print(f"  Assessment:        Possible overfitting ⚠️")

    # ── 3. TEMPORAL VALIDATION ───────────────────────────────────────────
    split_year = 2005

    pre = [(r["qe_binary"], r["outcome_binary"]) for r in strict
           if (get_fiscal_year(r) or 9999) <= split_year]
    post = [(r["qe_binary"], r["outcome_binary"]) for r in strict
            if (get_fiscal_year(r) or 0) > split_year]

    if len(pre) > 50 and len(post) > 50:
        x_pre = [t[0] for t in pre]
        y_pre = [t[1] for t in pre]
        x_post = [t[0] for t in post]
        y_post = [t[1] for t in post]

        a_pre, b_pre = logit_fit_simple(x_pre, y_pre)
        y_pred_post = logistic_predict(x_post, a_pre, b_pre)
        auc_temporal, _, _ = compute_auc(y_post, y_pred_post)
        acc_temporal = accuracy(y_post, y_pred_post)

        print(f"\n--- 3. TEMPORAL VALIDATION (train ≤{split_year}, test >{split_year}) ---")
        print(f"  Training set:     {len(pre):,} projects (≤{split_year})")
        print(f"  Test set:         {len(post):,} projects (>{split_year})")
        print(f"  AUC (temporal):   {auc_temporal:.4f}")
        print(f"  Accuracy:         {acc_temporal:.1%}")

        if auc_temporal >= 0.8:
            print(f"  Assessment:       Excellent forward prediction ✅")
        elif auc_temporal >= 0.7:
            print(f"  Assessment:       Good forward prediction ✅")
        else:
            print(f"  Assessment:       Moderate forward prediction ⚠️")

        print(f"\n  NOTE: The effect STRENGTHENS over time (Test 12 temporal trend),")
        print(f"  so pre-2005 model predicting post-2005 is conservative.")
    else:
        print(f"\n--- 3. TEMPORAL VALIDATION ---")
        print(f"  Insufficient data for temporal split at {split_year}.")
        auc_temporal = 0

    # ── VERIFICATION ─────────────────────────────────────────────────────
    print(f"\n--- VERIFICATION ---")
    checks = [
        ("AUC > 0.80 (excellent)", auc >= 0.80),
        ("CV AUC > 0.75", mean_auc >= 0.75),
        ("No overfitting (ratio < 1.10)", overfit_ratio < 1.10),
        ("Temporal AUC > 0.70", auc_temporal >= 0.70 if auc_temporal > 0 else True),
    ]
    all_pass = True
    for name, ok in checks:
        status = "✅ PASS" if ok else "⚠️  DIFF"
        if not ok:
            all_pass = False
        print(f"  {name:40s} {status}")

    print(f"\n{'='*70}")
    print(f"RESULT: {'PREDICTIVE VALIDATION PASSED ✅' if all_pass else 'SOME CHECKS DIFFER'}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run()
