"""
05_evaluation_report.py
=======================
Classification of High Court Judgements – NLP & Computational Linguistics
VIT University | M.Tech CSE (Data Science)

Script 5: Detailed evaluation of trained models.
  - Full classification reports
  - Confusion matrix analysis
  - Error analysis (misclassified samples)
  - Feature importance (top discriminative n-grams for best model)
  - Summary CSV of all results
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, f1_score)

# ── Configuration ─────────────────────────────────────────────────────────────
RESULTS_PKL = "models_results.pkl"
DATASET_CSV = "dataset_processed.csv"
FIGURES_DIR = "figures"
OUTPUT_CSV  = "results_summary.csv"
plt.rcParams.update({'font.size': 11, 'figure.dpi': 150})


# ── Load ──────────────────────────────────────────────────────────────────────

def load_artefacts():
    with open(RESULTS_PKL, 'rb') as f:
        results = pickle.load(f)
    y_test = np.load("y_test.npy")
    X_test = np.load("X_test.npy", allow_pickle=True)
    df     = pd.read_csv(DATASET_CSV)
    return results, y_test, X_test, df


# ── Detailed classification reports ──────────────────────────────────────────

def print_all_reports(results, y_test):
    print("=" * 70)
    print("DETAILED CLASSIFICATION REPORTS")
    print("=" * 70)
    for name, r in results.items():
        print(f"\n{'─'*60}")
        print(f"Model: {name}")
        print('─' * 60)
        print(classification_report(
            y_test, r['y_pred'],
            target_names=['WORKER', 'EMPLOYER']))


# ── Save summary CSV ──────────────────────────────────────────────────────────

def save_summary_csv(results):
    rows = []
    for name, r in results.items():
        rows.append({
            'Model':      name,
            'Accuracy':   r['Accuracy'],
            'Precision':  r['Precision'],
            'Recall':     r['Recall'],
            'F1-Score':   r['F1-Score'],
            'CV F1 Mean': r['CV F1 Mean'],
            'CV F1 Std':  r['CV F1 Std'],
            'ROC-AUC':    r['ROC-AUC'],
        })
    df_res = pd.DataFrame(rows)
    df_res.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved results summary to: {OUTPUT_CSV}")
    return df_res


# ── Error analysis ────────────────────────────────────────────────────────────

def error_analysis(results, y_test, X_test, df, best_model='Linear SVM'):
    """Identify and characterise misclassified samples for the best model."""
    y_pred = results[best_model]['y_pred']
    errors = np.where(y_pred != y_test)[0]
    print(f"\nError Analysis – {best_model}")
    print(f"  Total test samples : {len(y_test)}")
    print(f"  Misclassified      : {len(errors)}")
    print(f"  Error rate         : {len(errors)/len(y_test)*100:.1f}%")

    # Breakdown by true class
    err_true = y_test[errors]
    print(f"\n  Errors where true = WORKER  (predicted EMPLOYER): "
          f"{(err_true == 0).sum()}")
    print(f"  Errors where true = EMPLOYER (predicted WORKER):  "
          f"{(err_true == 1).sum()}")


# ── Top discriminative n-grams ────────────────────────────────────────────────

def top_ngrams_best_model(results, best='Logistic Regression', top_n=20):
    """
    For Logistic Regression, extract top positive/negative coefficients
    to identify the most discriminative n-grams per class.
    """
    pipe      = results[best]['pipe']
    tfidf     = pipe.named_steps['tfidf']
    clf       = pipe.named_steps['clf']
    features  = np.array(tfidf.get_feature_names_out())
    coef      = clf.coef_.flatten()   # positive → EMPLOYER

    top_pos_idx = coef.argsort()[-top_n:][::-1]   # EMPLOYER
    top_neg_idx = coef.argsort()[:top_n]           # WORKER

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, idx, title, cmap in [
            (axes[0], top_neg_idx, 'Top Features for WORKER',   'Blues'),
            (axes[1], top_pos_idx, 'Top Features for EMPLOYER', 'RdPu')]:
        words  = features[idx]
        scores = np.abs(coef[idx])
        colors = plt.get_cmap(cmap)(np.linspace(0.4, 0.9, top_n))
        ax.barh(range(top_n), scores[::-1], color=colors[::-1], edgecolor='white')
        ax.set_yticks(range(top_n)); ax.set_yticklabels(words[::-1], fontsize=10)
        ax.set_xlabel('|Coefficient|')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
    plt.suptitle(f'Discriminative Features – {best}', fontsize=13,
                 fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/fig11_discriminative_features.png",
                bbox_inches='tight')
    plt.close()
    print("  Saved fig11_discriminative_features.png")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("High Court Judgement Classification – Evaluation Report")
    print("=" * 60)

    results, y_test, X_test, df = load_artefacts()

    print_all_reports(results, y_test)
    df_res = save_summary_csv(results)
    error_analysis(results, y_test, X_test, df)

    print("\nGenerating discriminative feature plot...")
    top_ngrams_best_model(results, best='Logistic Regression')

    print("\nEvaluation complete.")