"""
02_preprocessing.py
===================
Classification of High Court Judgements – NLP & Computational Linguistics
VIT University | M.Tech CSE (Data Science)

Script 2: Text preprocessing pipeline.
  - Lowercasing
  - Punctuation & digit removal
  - Stopword removal (English + legal-domain stopwords)
  - Short-token filtering
  - Produces dataset_processed.csv ready for feature extraction & modelling
"""

import re
import pandas as pd
import nltk

nltk.download('stopwords', quiet=True)
nltk.download('punkt',     quiet=True)
from nltk.corpus import stopwords

# ── Configuration ─────────────────────────────────────────────────────────────
INPUT_FILE  = "dataset_clean.csv"
OUTPUT_FILE = "dataset_processed.csv"

# Legal-domain stopwords to add on top of NLTK's English list
LEGAL_STOPWORDS = {
    'said', 'shall', 'may', 'would', 'also', 'one', 'upon', 'order',
    'court', 'hon', 'ble', 'respondent', 'petitioner', 'writ', 'petition',
    'versus', 'case', 'wherein', 'herein', 'therefore', 'thus', 'hence',
    'lordship', 'learned', 'counsel', 'advocate', 'bench', 'division',
    'appeal', 'appellant', 'judgment', 'judgement', 'proceedings',
    'aforesaid', 'thereof', 'therein', 'thereto', 'hereby', 'whereby',
    'per', 'para', 'page', 'date', 'ref', 'w.p.', 'cwp', 'civil',
    'high', 'vs', 'vs.', 'anr', 'ors', 'ltd', 'pvt', 'co',
    'employee',
'employees',
'workman',
'workmen',
'worker',
'workers',

'rajiv',
'narain',
'raina',
'gupta',
'gill',

'department',
'corporation',
'company',

'state',
'union',

'claimant',
'appellants',
'appellant',
'forest',
'board',
'haryana',
'punjab',
'sri',
'present',
'persons',
'original',
}

# ── Preprocessing function ────────────────────────────────────────────────────

def build_stopwords() -> set:
    stops = set(stopwords.words('english'))
    stops.update(LEGAL_STOPWORDS)
    return stops


def preprocess_text(text: str, stop_words: set, min_token_len: int = 3) -> str:
    """
    Full preprocessing pipeline for a single judgement text.

    Steps
    -----
    1. Lowercase
    2. Remove all non-alphabetic characters (keep spaces)
    3. Tokenise by whitespace
    4. Remove stopwords and short tokens
    5. Return cleaned string
    """
    # 1. Lowercase
    text = str(text).lower()

    # 2. Remove non-alpha characters
    text = re.sub(r'[^a-z\s]', ' ', text)

    # 3. Collapse multiple whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # 4. Tokenise and filter
    tokens = [
        token for token in text.split()
        if token not in stop_words and len(token) >= min_token_len
    ]

    return ' '.join(tokens)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("High Court Judgement Classification – Preprocessing")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE)
    print(f"Loaded {len(df)} records from {INPUT_FILE}")

    stop_words = build_stopwords()
    print(f"Total stopwords: {len(stop_words)}")

    print("Preprocessing text...")
    df['text_clean']   = df['text'].apply(lambda t: preprocess_text(t, stop_words))
    df['word_count']   = df['text_clean'].apply(lambda t: len(t.split()))
    df['label_binary'] = (df['label'] == 'EMPLOYER').astype(int)
    # 0 = WORKER | 1 = EMPLOYER

    # ── Summary statistics ────────────────────────────────────────────────────
    print("\nWord count statistics (after preprocessing):")
    print(df['word_count'].describe().round(1).to_string())

    print("\nLabel distribution:")
    print(df['label'].value_counts().to_string())

    print("\nState-wise label breakdown:")
    print(df.groupby('state')['label'].value_counts()
            .unstack(fill_value=0).to_string())

    # ── Save ──────────────────────────────────────────────────────────────────
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved preprocessed dataset to: {OUTPUT_FILE}")
    print("Done.")