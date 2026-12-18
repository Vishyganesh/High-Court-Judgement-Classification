from flask import Flask, request, render_template_string
import pickle
import pandas as pd
import numpy as np
import re

from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

MODEL="models_results.pkl"
DATA="dataset_processed.csv"

with open(MODEL,"rb") as f:
    results=pickle.load(f)

df=pd.read_csv(DATA)

best=max(
results.items(),
key=lambda x:x[1]["F1-Score"]
)[0]

pipe=results[best]["pipe"]

tfidf=pipe.named_steps["tfidf"]

df["text_clean"]=df["text_clean"].fillna("")


def summary(text):

    parts=[
    p.strip()
    for p in text.split(".")
    if len(p.strip())>30
    ]

    return parts[:4]


def confidence(text):

    try:

        if hasattr(
        pipe,
        "predict_proba"
        ):

            p=pipe.predict_proba(
            [text]
            )[0]

            return round(
            max(p)*100,
            2
            )

        if hasattr(
        pipe,
        "decision_function"
        ):

            s=abs(
            pipe.decision_function(
            [text]
            )[0]
            )

            return round(
            (
            s/
            (
            s+1
            )
            )*100,
            2
            )

    except:

        pass

    return "Estimated"


def predict(text):

    pred=pipe.predict(
    [text]
    )[0]

    return (
    "PRO_EMPLOYER"
    if pred
    else
    "PRO_WORKER"
    )


def factors(text):

    keys={

    "Termination":
    [
    "terminated",
    "dismissed"
    ],

    "Salary":
    [
    "salary",
    "wages",
    "compensation"
    ],

    "Contract":
    [
    "contract",
    "agreement"
    ],

    "Evidence":
    [
    "evidence",
    "record",
    "proof"
    ],

    "Misconduct":
    [
    "misconduct",
    "violation"
    ]
    }

    out=[]

    lower=text.lower()

    for k,v in keys.items():

        hits=[]

        for w in v:

            if w in lower:

                hits.append(w)

        if hits:

            out.append(
            f"{k}: {', '.join(hits)}"
            )

    return out


def terms(text):

    words=re.findall(
    r"\b[a-zA-Z]{5,}\b",
    text.lower()
    )

    freq={}

    for w in words:

        freq[w]=freq.get(
        w,
        0
        )+1

    vals=sorted(
    freq.items(),
    key=lambda x:x[1],
    reverse=True
    )

    return [
    x[0]
    for x in vals[:20]
    ]


def paragraphs(text):

    p=[
    x.strip()
    for x in text.split(".")
    if len(x)>100
    ]

    return p[:3]


def similar(text):

    q=tfidf.transform(
    [text]
    )

    c=tfidf.transform(
    df["text_clean"]
    )

    sim=cosine_similarity(
    q,
    c
    )[0]

    idx=np.argsort(
    sim
    )[-5:][::-1]

    rows=[]

    for i in idx:

        r=df.iloc[i]

        rows.append({

        "state":
        r["state"],

        "year":
        r["year"],

        "label":
        r["label"],

        "sim":
        round(
        sim[i]*100,
        1
        )
        })

    return rows


HTML="""

<html>

<head>

<title>
Legal Dashboard
</title>

<style>

body{
font-family:Arial;
background:#f5f5f5;
padding:40;
}

.card{

background:white;

padding:25;

margin:20;

border-radius:10;

box-shadow:
0 0 10px
#ddd;

}

textarea{

width:100%;

height:220;

}

table{

width:100%;

}

th{

background:#eee;

}

td,th{

padding:10;

}

</style>

</head>

<body>

<h1>
Legal Case Analysis Dashboard
</h1>

<form method=post>

<textarea
name=case>
{{case}}
</textarea>

<br><br>

<button>
Analyze
</button>

</form>

{% if outcome %}

<div class=card>

<h2>
Case Summary
</h2>

<ul>

{% for s in summary %}

<li>
{{s}}
</li>

{% endfor %}

</ul>

</div>

<div class=card>

<h2>
Predicted Outcome
</h2>

<p>

<b>

{{outcome}}

</b>

</p>

<p>

Confidence:
{{conf}}

</p>

<p>

{% if outcome=="PRO_WORKER" %}

Worker appears more likely to receive relief.

{% else %}

Employer appears historically favoured.

{% endif %}

</p>

</div>


<div class=card>

<h2>
Key Factors
</h2>

<ul>

{% for x in factors %}

<li>
{{x}}
</li>

{% endfor %}

</ul>

</div>


<div class=card>

<h2>
Important Terms
</h2>

{{terms}}

</div>


<div class=card>

<h2>
Important Paragraphs
</h2>

<ul>

{% for p in paragraphs %}

<li>

{{p}}

</li>

{% endfor %}

</ul>

</div>


<div class=card>

<h2>
Top Similar Historical Cases
</h2>

<table>

<tr>

<th>
State
</th>

<th>
Year
</th>

<th>
Outcome
</th>

<th>
Similarity
</th>

</tr>

{% for r in similar %}

<tr>

<td>
{{r.state}}
</td>

<td>
{{r.year}}
</td>

<td>
{{r.label}}
</td>

<td>
{{r.sim}}%
</td>

</tr>

{% endfor %}

</table>

</div>


<div class=card>

<h2>
Final Analysis
</h2>

Prediction generated using the highest-performing trained NLP model.

</div>

{% endif %}

</body>

</html>

"""


@app.route(
"/",
methods=[
"GET",
"POST"
]
)

def home():

    case=""

    out=None

    conf=None

    summ=[]

    fac=[]

    t=[]

    para=[]

    sim=[]

    if request.method=="POST":

        case=request.form["case"]

        out=predict(case)

        conf=confidence(case)

        summ=summary(case)

        fac=factors(case)

        t=", ".join(
        terms(case)
        )

        para=paragraphs(case)

        sim=similar(case)

    return render_template_string(

    HTML,

    case=case,

    outcome=out,

    conf=conf,

    summary=summ,

    factors=fac,

    terms=t,

    paragraphs=para,

    similar=sim

    )


app.run()

