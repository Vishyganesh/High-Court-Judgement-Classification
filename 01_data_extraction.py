"""
01_data_extraction.py
=====================
Classification of High Court Judgements – NLP & Computational Linguistics
VIT University | M.Tech CSE (Data Science)

Script 1: Extracts text from all PDF judgements in LEGAL_CRYSTAL_DATA,
parses labels (WORKER / EMPLOYER) and years from filenames,
and saves a raw CSV dataset.
"""

import os
import re
import fitz          # PyMuPDF
import pandas as pd
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_DIR   = "LEGAL_CRYSTAL_DATA"      # Root folder of the RAR-extracted dataset
OUTPUT_RAW = "dataset_full.csv"        # Output: raw dataset with all records
OUTPUT_LABELLED = "dataset_clean.csv"  # Output: labelled + non-empty records only

# ── Helper functions ──────────────────────────────────────────────────────────

def extract_label(filename: str) -> str:
    """
    Parse judgement outcome label from filename.
    Returns 'EMPLOYER', 'WORKER', or 'UNKNOWN'.
    """
    fn = filename.upper()
    if "PRO EMPLOYER" in fn or "PRO EMPOYER" in fn:   # typo variants in dataset
        return "EMPLOYER"
    elif "PRO WORKER" in fn or "PROO WORKER" in fn:
        return "WORKER"
    return "UNKNOWN"


def extract_year(filename: str) -> str:
    """Extract 4-digit year from filename."""
    match = re.search(r'\b(19|20)\d{2}\b', filename)
    return match.group() if match else "Unknown"


def extract_text_from_pdf(filepath: str) -> str:
    """
    Extract plain text from a PDF using PyMuPDF (fitz).
    Returns an empty string on failure.
    """
    try:
        doc = fitz.open(filepath)
        pages_text = [page.get_text() for page in doc]
        doc.close()
        return "\n".join(pages_text).strip()
    except Exception as e:
        print(f"  [WARN] Could not read {filepath}: {e}")
        return ""


# ── Main extraction loop ──────────────────────────────────────────────────────

def build_dataset(data_dir: str) -> pd.DataFrame:
    records = []
    state_folders = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d))
    ])
    print(f"Found {len(state_folders)} state folders: {state_folders}\n")

    for state in state_folders:
        state_path = os.path.join(data_dir, state)
        pdf_files  = [f for f in sorted(os.listdir(state_path))
                      if f.lower().endswith(".pdf")]
        print(f"  [{state}] Processing {len(pdf_files)} PDFs...")

        for fname in pdf_files:
            fpath = os.path.join(state_path, fname)
            label = extract_label(fname)
            year  = extract_year(fname)
            text  = extract_text_from_pdf(fpath)

            records.append({
                "state":       state,
                "filename":    fname,
                "year":        year,
                "label":       label,
                "text":        text,
                "text_length": len(text),
                "page_count":  len(fitz.open(fpath)) if text else 0
            })

    return pd.DataFrame(records)


if __name__ == "__main__":
    print("=" * 60)
    print("High Court Judgement Classification – Data Extraction")
    print("=" * 60)

    df = build_dataset(DATA_DIR)

    print(f"\nTotal PDFs scanned : {len(df)}")
    print(f"Label distribution :\n{df['label'].value_counts().to_string()}")
    print(f"Empty text files   : {(df['text_length'] == 0).sum()}")

    # Save full (including UNKNOWN and empty)
    df.to_csv(OUTPUT_RAW, index=False)
    print(f"\nSaved raw dataset to: {OUTPUT_RAW}")

    # Save clean subset
    df_clean = df[(df["label"] != "UNKNOWN") & (df["text_length"] > 200)].copy()
    df_clean.reset_index(drop=True, inplace=True)
    df_clean.to_csv(OUTPUT_LABELLED, index=False)
    print(f"Saved clean dataset to: {OUTPUT_LABELLED}  ({len(df_clean)} records)")
    print("\nDone.")