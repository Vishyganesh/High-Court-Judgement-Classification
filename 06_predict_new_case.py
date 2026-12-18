import pickle
import re
import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity


# =====================================================
# CONFIG
# =====================================================

MODEL_FILE = "models_results.pkl"
DATASET_FILE = "dataset_processed.csv"

TOP_SIMILAR = 5
MIN_CASE_LENGTH = 50


# =====================================================
# LOAD
# =====================================================

print("\nLoading Legal Dashboard...\n")

with open(MODEL_FILE, "rb") as f:
    results = pickle.load(f)

df = pd.read_csv(DATASET_FILE)

df["text_clean"] = (
    df["text_clean"]
    .fillna("")
)

print("Dataset loaded")
print("Models loaded")


# =====================================================
# AUTO MODEL SELECTION
# =====================================================

def choose_best_model(results):

    model = max(
        results.items(),
        key=lambda x:
        x[1]["F1-Score"]
    )[0]

    return model


BEST_MODEL = choose_best_model(results)

pipe = results[BEST_MODEL]["pipe"]

tfidf = pipe.named_steps["tfidf"]

print("\nSelected Best Model:")
print(BEST_MODEL)

print(
    "F1 Score:",
    results[BEST_MODEL]["F1-Score"]
)

print("\nReady.\n")


# =====================================================
# SUMMARY
# =====================================================

def summarize_case(text):

    paras = [
        p.strip()
        for p in text.split("\n")
        if len(p.strip()) > 50
    ]

    return paras[:4]


# =====================================================
# SIGNALS
# =====================================================

SIGNALS = {

    "termination":
    [
        "terminated",
        "dismissed",
        "removed",
        "fired"
    ],

    "salary":
    [
        "salary",
        "wages",
        "compensation",
        "payment"
    ],

    "misconduct":
    [
        "misconduct",
        "violation",
        "disciplinary"
    ],

    "contract":
    [
        "contract",
        "agreement"
    ],

    "benefits":
    [
        "leave",
        "benefits",
        "reinstatement"
    ],

    "fraud":
    [
        "fraud",
        "deceive",
        "cheat"
    ],

    "evidence":
    [
        "record",
        "proof",
        "evidence"
    ]
}


def extract_factors(text):

    lower = text.lower()

    found = []

    for category, words in SIGNALS.items():

        hits = []

        for w in words:

            if w in lower:
                hits.append(w)

        if hits:

            found.append(
                (
                    category,
                    hits
                )
            )

    return found


# =====================================================
# TERMS
# =====================================================

def extract_terms(text):

    words = re.findall(
        r"\b[a-zA-Z]{5,}\b",
        text.lower()
    )

    freq = {}

    for w in words:

        freq[w] = (
            freq.get(w, 0)
            + 1
        )

    terms = sorted(
        freq.items(),
        key=lambda x:
        x[1],
        reverse=True
    )

    return [
        x[0]
        for x in terms[:20]
    ]


# =====================================================
# IMPORTANT PARAGRAPHS
# =====================================================

def extract_paragraphs(text):

    paras = [
        p.strip()
        for p in text.split("\n")
        if len(p.strip()) > 80
    ]

    paras = sorted(
        paras,
        key=len,
        reverse=True
    )

    return paras[:3]


# =====================================================
# SIMILAR CASES
# =====================================================

def find_similar_cases(text):

    corpus = tfidf.transform(
        df["text_clean"]
    )

    query = tfidf.transform(
        [text]
    )

    scores = cosine_similarity(
        query,
        corpus
    )[0]

    idx = np.argsort(
        scores
    )[-TOP_SIMILAR:][::-1]

    out = []

    for i in idx:

        row = df.iloc[i]

        preview = str(
            row["text"]
        )[:250]

        out.append({

            "state":
            row["state"],

            "year":
            row["year"],

            "label":
            row["label"],

            "similarity":
            round(
                scores[i]*100,
                2
            ),

            "preview":
            preview
        })

    return out


# =====================================================
# CONFIDENCE
# =====================================================

def predict_case(text):

    pred = pipe.predict(
        [text]
    )[0]

    label = (
        "PRO_EMPLOYER"
        if pred == 1
        else "PRO_WORKER"
    )

    confidence = "Estimated"

    try:

        if hasattr(
            pipe,
            "predict_proba"
        ):

            p = pipe.predict_proba(
                [text]
            )[0]

            confidence = (
                f"{max(p)*100:.1f}%"
            )

        elif hasattr(
            pipe,
            "decision_function"
        ):

            score = (
                abs(
                    pipe.decision_function(
                        [text]
                    )[0]
                )
            )

            score = (
                score
                /
                (
                    score
                    +
                    1
                )
            )

            confidence = (
                f"{score*100:.1f}%"
            )

    except:

        pass

    return (
        label,
        confidence
    )


# =====================================================
# ANALYSIS
# =====================================================

def explain(outcome, signals):

    if outcome == "PRO_WORKER":

        favoured = (
            "Worker appears more likely "
            "to receive relief."
        )

    else:

        favoured = (
            "Employer position appears "
            "historically stronger."
        )

    reasons = []

    for s in signals:

        reasons.append(
            s[0]
        )

    return favoured, reasons


# =====================================================
# INPUT
# =====================================================

print("="*80)
print("LEGAL CASE ANALYSIS DASHBOARD")
print("="*80)

print("""
Paste complete case.

Press ENTER twice.
""")

lines=[]

while True:

    x=input()

    if x=="":

        break

    lines.append(x)

case="\n".join(lines)

if len(case)<MIN_CASE_LENGTH:

    print(
        "\nCase too short."
    )

    exit()


# =====================================================
# RUN
# =====================================================

summary = summarize_case(case)

signals = extract_factors(case)

terms = extract_terms(case)

paragraphs = extract_paragraphs(case)

similar = find_similar_cases(case)

outcome, confidence = predict_case(case)

favoured, reasons = explain(
    outcome,
    signals
)


# =====================================================
# REPORT
# =====================================================

print("\n")
print("="*80)

print("CASE SUMMARY")

for s in summary:

    print("\n•", s)


print("\n")
print("="*80)

print("PREDICTED OUTCOME")

print(
f"""
Likely Favoured Side:
{outcome}

Confidence:
{confidence}
"""
)


print("="*80)

print("LIKELY NEED OF RELIEF")

print(favoured)


print("\n")
print("="*80)

print("KEY FACTORS")

if signals:

    for s in signals:

        print(
            f"""
{s[0]}
→ {", ".join(s[1])}
"""
        )

else:

    print("No strong indicators")


print("\n")
print("="*80)

print("IMPORTANT TERMS")

print(
", ".join(
terms
)
)


print("\n")
print("="*80)

print("TOP REASONS")

for r in reasons:

    print("-", r)


print("\n")
print("="*80)

print("IMPORTANT PARAGRAPHS")

for i,p in enumerate(paragraphs):

    print(
f"""
[{i+1}]
{p[:700]}
"""
    )


print("\n")
print("="*80)

print("TOP 5 MOST SIMILAR CASES")

for i,s in enumerate(similar):

    print(
f"""
Case {i+1}

State:
{s["state"]}

Year:
{s["year"]}

Outcome:
{s["label"]}

Similarity:
{s["similarity"]}%

Preview:
{s["preview"]}
"""
    )


print("\n")
print("="*80)

print("FULL CASE ANALYSIS")

print(
"""
This dashboard predicts which side
the case language most resembles
among historical judgements.

Use this as analytical support,
not factual determination.
"""
)

print("="*80)