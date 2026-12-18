"""
04_model_training.py
====================
Classification of High Court Judgements – NLP & Computational Linguistics
VIT University | M.Tech CSE (Data Science)

Script 4: Feature extraction (TF-IDF) and training of 8 classifiers.
  - Multinomial Naive Bayes
  - Complement Naive Bayes
  - Logistic Regression
  - Linear SVM (LinearSVC)
  - SGD Classifier
  - Decision Tree
  - Random Forest
  - K-Nearest Neighbours

Evaluates each with:
  - Accuracy, Precision, Recall, F1-Score (test set)
  - 5-Fold Stratified Cross-Validation F1
  - ROC-AUC (where predict_proba available)
  - Confusion matrix and full classification report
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

from sklearn.model_selection import (train_test_split, cross_val_score,
                                      StratifiedKFold)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve, auc)

# Classifiers
from sklearn.naive_bayes       import MultinomialNB, ComplementNB
from sklearn.linear_model      import LogisticRegression, SGDClassifier
from sklearn.svm               import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.tree              import DecisionTreeClassifier
from sklearn.ensemble          import RandomForestClassifier
from sklearn.neighbors         import KNeighborsClassifier

# ── Configuration ─────────────────────────────────────────────────────────────
INPUT_FILE   = "dataset_processed.csv"
RESULTS_PKL  = "models_results.pkl"
FIGURES_DIR  = "figures"
TEST_SIZE    = 0.20
RANDOM_STATE = 42
CV_FOLDS     = 5
TFIDF_PARAMS = dict(max_features=30000, ngram_range=(1, 4), sublinear_tf=True,min_df=3,max_df=0.90)

MODELS = {
    "Naive Bayes (Multinomial)": MultinomialNB(),
    "Naive Bayes (Complement)":  ComplementNB(),
    "Logistic Regression":       LogisticRegression(max_iter=1000, C=1.0,
                                                    random_state=RANDOM_STATE),
    "Linear SVM":               CalibratedClassifierCV(
      estimator=LinearSVC(max_iter=2000, C=1.0,
                                           random_state=RANDOM_STATE),cv=5),
    "SGD Classifier":            SGDClassifier(max_iter=200,
                                               random_state=RANDOM_STATE),
    "Decision Tree":             DecisionTreeClassifier(max_depth=20,
                                                        random_state=RANDOM_STATE),
    "Random Forest":             RandomForestClassifier(n_estimators=100,
                                                        random_state=RANDOM_STATE),
    "K-Nearest Neighbors":       KNeighborsClassifier(n_neighbors=5),
}

EMPLOYER_TERMS = [
    "misconduct",
    "fraud",
    "falsified",
    "forgery",
    "charge sheet",
    "domestic enquiry",
    "loss of trust",
    "witness testimony",
    "documentary evidence",
    "disciplinary enquiry"
]

WORKER_TERMS = [
    "natural justice",
    "reinstatement",
    "back wages",
    "continuity of service",
    "illegal termination",
    "without enquiry",
    "without complying"
]

SHORT_NAMES = ['MNB', 'CNB', 'LR', 'LSVM', 'SGD', 'DT', 'RF', 'KNN']
COLORS = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D',
          '#3B1F2B', '#44BBA4', '#E94F37', '#393E41']

plt.rcParams.update({'font.size': 11, 'figure.dpi': 150})


# ── Train and evaluate ────────────────────────────────────────────────────────

def train_and_evaluate(X_train, X_test, y_train, y_test) -> dict:
    tfidf = TfidfVectorizer(**TFIDF_PARAMS)
    skf   = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                             random_state=RANDOM_STATE)
    results = {}

    for name, clf in MODELS.items():
        pipe = Pipeline([('tfidf', tfidf), ('clf', clf)])

        # 5-fold CV on train set
        cv_scores = cross_val_score(pipe, X_train, y_train,
                                    cv=skf, scoring='f1')
        # Full fit on train, evaluate on test
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec  = recall_score(y_test, y_pred)
        f1   = f1_score(y_test, y_pred)

        # ROC-AUC (requires predict_proba)
        try:
            y_prob  = pipe.predict_proba(X_test)[:, 1]
            roc_auc = roc_auc_score(y_test, y_prob)
        except Exception:
            y_prob  = None
            roc_auc = None

        results[name] = {
            "Accuracy":   round(acc  * 100, 2),
            "Precision":  round(prec * 100, 2),
            "Recall":     round(rec  * 100, 2),
            "F1-Score":   round(f1   * 100, 2),
            "CV F1 Mean": round(cv_scores.mean() * 100, 2),
            "CV F1 Std":  round(cv_scores.std()  * 100, 2),
            "ROC-AUC":    round(roc_auc * 100, 2) if roc_auc else "N/A",
            "y_pred":     y_pred,
            "y_prob":     y_prob,
            "pipe":       pipe,
            "cv_scores":  cv_scores,
        }
        print(
            f"  {name:<30}  Acc={acc*100:.1f}%  "
            f"F1={f1*100:.1f}%  "
            f"CV-F1={cv_scores.mean()*100:.1f}±{cv_scores.std()*100:.1f}%  "
            f"AUC={roc_auc*100:.1f}%" if roc_auc else
            f"  {name:<30}  Acc={acc*100:.1f}%  "
            f"F1={f1*100:.1f}%  CV-F1={cv_scores.mean()*100:.1f}±{cv_scores.std()*100:.1f}%"
        )
    return results


# ── Plot functions ────────────────────────────────────────────────────────────

def plot_model_comparison(results):
    model_names = list(results.keys())
    acc_vals    = [results[n]['Accuracy']   for n in model_names]
    f1_vals     = [results[n]['F1-Score']   for n in model_names]
    cv_means    = [results[n]['CV F1 Mean'] for n in model_names]
    cv_stds     = [results[n]['CV F1 Std']  for n in model_names]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    x, w = np.arange(len(model_names)), 0.35

    b1 = axes[0].bar(x - w/2, acc_vals, w, label='Accuracy',
                     color='#2E86AB', alpha=0.85, edgecolor='white')
    b2 = axes[0].bar(x + w/2, f1_vals,  w, label='F1-Score',
                     color='#A23B72', alpha=0.85, edgecolor='white')
    axes[0].set_xticks(x); axes[0].set_xticklabels(SHORT_NAMES)
    axes[0].set_ylim(55, 83); axes[0].set_ylabel('Score (%)')
    axes[0].set_title('Accuracy & F1-Score Comparison', fontsize=13, fontweight='bold')
    axes[0].legend(); axes[0].grid(axis='y', alpha=0.3)
    for bar in list(b1) + list(b2):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                     f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=8)

    axes[1].bar(SHORT_NAMES, cv_means, yerr=cv_stds,
                color=COLORS[:len(model_names)], alpha=0.85,
                edgecolor='white', capsize=5)
    axes[1].set_ylim(35, 82); axes[1].set_ylabel('CV F1 Score (%)')
    axes[1].set_title('5-Fold Cross-Validation F1-Score', fontsize=13, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/fig4_model_comparison.png", bbox_inches='tight')
    plt.close(); print("  Saved fig4_model_comparison.png")


def plot_confusion_matrices(results, y_test):
    best4 = ['Linear SVM', 'Logistic Regression', 'Random Forest', 'SGD Classifier']
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, name in zip(axes, best4):
        cm = confusion_matrix(y_test, results[name]['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['WORKER', 'EMPLOYER'],
                    yticklabels=['WORKER', 'EMPLOYER'],
                    linewidths=0.5, cbar=False)
        ax.set_title(name, fontsize=11, fontweight='bold')
        ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    plt.suptitle('Confusion Matrices – Top 4 Models', fontsize=13,
                 fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/fig5_confusion_matrices.png", bbox_inches='tight')
    plt.close(); print("  Saved fig5_confusion_matrices.png")


def plot_roc_curves(results, y_test):
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (name, r) in enumerate(results.items()):
        if r['y_prob'] is None:
            continue
        fpr, tpr, _ = roc_curve(y_test, r['y_prob'])
        roc_auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=COLORS[i], lw=2,
                label=f"{name} (AUC={roc_auc_val:.3f})")
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves', fontsize=13, fontweight='bold')
    ax.legend(fontsize=8, loc='lower right'); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/fig6_roc_curves.png", bbox_inches='tight')
    plt.close(); print("  Saved fig6_roc_curves.png")


def plot_per_class_metrics(results, y_test, best='Linear SVM'):
    from sklearn.metrics import classification_report
    rpt = classification_report(y_test, results[best]['y_pred'],
                                 target_names=['WORKER', 'EMPLOYER'],
                                 output_dict=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    classes = ['WORKER', 'EMPLOYER']
    metric_keys = ['precision', 'recall', 'f1-score']
    x = np.arange(len(classes)); w = 0.25
    for i, m in enumerate(metric_keys):
        vals = [rpt[c][m] * 100 for c in classes]
        bars = ax.bar(x + i * w, vals, w, label=m.capitalize(),
                      color=COLORS[i], alpha=0.85, edgecolor='white')
        for xi, v in zip(x + i * w, vals):
            ax.text(xi, v + 0.5, f'{v:.1f}', ha='center', fontsize=9,
                    fontweight='bold')
    ax.set_xticks(x + w); ax.set_xticklabels(classes)
    ax.set_ylim(60, 86); ax.set_ylabel('Score (%)')
    ax.set_title(f'Per-Class Metrics – {best}', fontsize=13, fontweight='bold')
    ax.legend(); ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/fig7_per_class_metrics.png", bbox_inches='tight')
    plt.close(); print("  Saved fig7_per_class_metrics.png")


def plot_performance_heatmap(results):
    model_names = list(results.keys())
    metric_cols = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'CV F1 Mean']
    heat_data   = np.array([[results[n][m] for m in metric_cols]
                             for n in model_names])
    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(heat_data, cmap='YlOrRd', aspect='auto', vmin=45, vmax=80)
    ax.set_xticks(range(len(metric_cols)));  ax.set_xticklabels(metric_cols, fontsize=11)
    ax.set_yticks(range(len(SHORT_NAMES))); ax.set_yticklabels(SHORT_NAMES, fontsize=11)
    for i in range(len(SHORT_NAMES)):
        for j in range(len(metric_cols)):
            ax.text(j, i, f'{heat_data[i, j]:.1f}', ha='center', va='center',
                    fontsize=10, fontweight='bold',
                    color='white' if heat_data[i, j] > 68 else 'black')
    plt.colorbar(im, ax=ax, label='Score (%)')
    ax.set_title('Model Performance Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/fig10_performance_heatmap.png", bbox_inches='tight')
    plt.close(); print("  Saved fig10_performance_heatmap.png")


def print_results_table(results):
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
    df_res = pd.DataFrame(rows).set_index('Model')
    print("\n" + "=" * 80)
    print("RESULTS TABLE (all scores in %)")
    print("=" * 80)
    print(df_res.to_string())
    print("=" * 80)
    best = df_res['F1-Score'].idxmax()
    print(f"\nBest model by F1-Score: {best} ({df_res.loc[best,'F1-Score']:.2f}%)")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("High Court Judgement Classification – Model Training")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE)
    X, y = df['text_clean'], df['label_binary']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    print(f"Train: {len(X_train)}  |  Test: {len(X_test)}\n")

    print("Training models...")
    results = train_and_evaluate(X_train, X_test, y_train, y_test)
    print_results_table(results)

    # Save results
    with open(RESULTS_PKL, 'wb') as f:
        pickle.dump(results, f)
    np.save("y_test.npy",  y_test.values)
    np.save("X_test.npy",  X_test.values)
    print(f"\nSaved model results to {RESULTS_PKL}")

    print("\nGenerating plots...")
    plot_model_comparison(results)
    plot_confusion_matrices(results, y_test)
    plot_roc_curves(results, y_test)
    plot_per_class_metrics(results, y_test)
    plot_performance_heatmap(results)

    print("\nDone.")