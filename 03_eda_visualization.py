"""
03_eda_visualization.py
=======================
Classification of High Court Judgements – NLP & Computational Linguistics
VIT University | M.Tech CSE (Data Science)

Script 3: Exploratory Data Analysis (EDA) and Visualizations.
Generates all figures used in the project report.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud
import warnings
warnings.filterwarnings('ignore')

# ── Configuration ─────────────────────────────────────────────────────────────
INPUT_FILE  = "dataset_processed.csv"
FIGURES_DIR = "figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

COLORS = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D',
          '#3B1F2B', '#44BBA4', '#E94F37', '#393E41']

plt.rcParams.update({'font.size': 11, 'figure.dpi': 150})


# ── Helper ────────────────────────────────────────────────────────────────────

def save(fig, name):
    path = os.path.join(FIGURES_DIR, name)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path}")


# ── Figure functions ──────────────────────────────────────────────────────────

def fig_class_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Overall counts
    counts = df['label'].value_counts()
    axes[0].bar(counts.index, counts.values,
                color=['#2E86AB', '#A23B72'], width=0.5, edgecolor='white')
    for i, (lbl, v) in enumerate(counts.items()):
        axes[0].text(i, v + 5, str(v), ha='center', fontweight='bold', fontsize=12)
    axes[0].set_title('Overall Class Distribution', fontsize=13, fontweight='bold')
    axes[0].set_ylabel('Number of Judgements')
    axes[0].set_ylim(0, 800)
    axes[0].grid(axis='y', alpha=0.3)

    # State-wise
    state_counts = df.groupby(['state', 'label']).size().unstack(fill_value=0)
    state_counts.plot(kind='barh', ax=axes[1],
                      color=['#2E86AB', '#A23B72'], edgecolor='white', width=0.7)
    axes[1].set_title('State-wise Label Distribution', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Count')
    axes[1].legend(loc='lower right', fontsize=9)
    axes[1].grid(axis='x', alpha=0.3)
    plt.tight_layout()
    save(fig, 'fig1_class_distribution.png')


def fig_year_distribution(df):
    fig, ax = plt.subplots(figsize=(14, 5))
    yearly = (df[df['year'] != 'Unknown']
              .groupby(['year', 'label']).size().unstack(fill_value=0))
    yearly.plot(kind='bar', ax=ax, color=['#2E86AB', '#A23B72'],
                edgecolor='white', width=0.8)
    ax.set_title('Year-wise Distribution by Label', fontsize=13, fontweight='bold')
    ax.set_xlabel('Year'); ax.set_ylabel('Count')
    ax.legend(); ax.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    save(fig, 'fig2_year_distribution.png')


def fig_wordcount(df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for lbl, col in [('WORKER', '#2E86AB'), ('EMPLOYER', '#A23B72')]:
        wc = df[df['label'] == lbl]['word_count']
        axes[0].hist(wc, bins=40, alpha=0.7, label=lbl, color=col, edgecolor='white')
    axes[0].set_title('Word Count Distribution', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Word Count'); axes[0].set_ylabel('Frequency')
    axes[0].legend(); axes[0].grid(alpha=0.3)

    bp_data = [df[df['label'] == l]['word_count'].values
               for l in ['WORKER', 'EMPLOYER']]
    bp = axes[1].boxplot(bp_data, patch_artist=True,
                         labels=['WORKER', 'EMPLOYER'],
                         medianprops=dict(color='white', linewidth=2))
    for patch, color in zip(bp['boxes'], ['#2E86AB', '#A23B72']):
        patch.set_facecolor(color); patch.set_alpha(0.8)
    axes[1].set_title('Word Count Boxplot', fontsize=13, fontweight='bold')
    axes[1].set_ylabel('Word Count'); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    save(fig, 'fig3_wordcount.png')


def fig_wordclouds(df):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, lbl, cmap in [
            (axes[0], 'WORKER',   'Blues'),
            (axes[1], 'EMPLOYER', 'RdPu')]:
        text = ' '.join(df[df['label'] == lbl]['text_clean'].dropna())
        wc = WordCloud(width=700, height=400, background_color='white',
                       colormap=cmap, max_words=120, collocations=False).generate(text)
        ax.imshow(wc, interpolation='bilinear'); ax.axis('off')
        ax.set_title(f'Word Cloud – {lbl}', fontsize=13, fontweight='bold')
    plt.tight_layout()
    save(fig, 'fig8_wordclouds.png')


def fig_tfidf_features(df):
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_all = tfidf.fit_transform(df['text_clean'])
    feature_names = np.array(tfidf.get_feature_names_out())

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, lbl_val, lbl_name, cmap in [
            (axes[0], 0, 'WORKER',   'Blues'),
            (axes[1], 1, 'EMPLOYER', 'RdPu')]:
        mask = (df['label_binary'].values == lbl_val)
        mean_scores = np.asarray(X_all[mask].mean(axis=0)).flatten()
        top20_idx   = mean_scores.argsort()[-20:][::-1]
        words  = feature_names[top20_idx]
        scores = mean_scores[top20_idx]
        colors = plt.get_cmap(cmap)(np.linspace(0.4, 0.9, 20))
        ax.barh(range(20), scores[::-1], color=colors[::-1], edgecolor='white')
        ax.set_yticks(range(20)); ax.set_yticklabels(words[::-1], fontsize=10)
        ax.set_xlabel('Mean TF-IDF Score')
        ax.set_title(f'Top 20 TF-IDF Features – {lbl_name}',
                     fontsize=12, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    save(fig, 'fig9_tfidf_features.png')


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("High Court Judgement Classification – EDA & Visualisation")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} records.\n")

    print("Generating figures...")
    fig_class_distribution(df)
    fig_year_distribution(df)
    fig_wordcount(df)
    fig_wordclouds(df)
    fig_tfidf_features(df)

    print(f"\nAll EDA figures saved to ./{FIGURES_DIR}/")
    print("Done.")