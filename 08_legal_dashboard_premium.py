from flask import Flask, request, render_template_string
import pickle
import pandas as pd
import numpy as np
import re

from sklearn.metrics.pairwise import cosine_similarity
from sympy import python

app = Flask(__name__)

# =====================================================
# LOAD MODEL + DATA
# =====================================================

MODEL_FILE = "models_results.pkl"
DATA_FILE = "dataset_processed.csv"

with open(MODEL_FILE, "rb") as f:
    results = pickle.load(f)

best_model = max(
    results.items(),
    key=lambda x: x[1]["F1-Score"]
)[0]

pipe = results[best_model]["pipe"]

tfidf = pipe.named_steps["tfidf"]

df = pd.read_csv(DATA_FILE)

df["text_clean"] = (
    df["text_clean"]
    .fillna("")
)

print("\nLoaded Dashboard")
print("Model:", best_model)


# =====================================================
# NLP
# =====================================================

KEYWORDS = {

"Termination":
[
"terminated",
"dismissed",
"removed"
],

"Salary":
[
"salary",
"wages",
"compensation"
],

"Evidence":
[
"evidence",
"record",
"proof"
],

"Contract":
[
"contract",
"agreement"
],

"Misconduct":
[
"misconduct",
"disciplinary"
]
}


def summary(text):

    parts = [

    x.strip()

    for x in text.split(".")

    if len(x.strip()) > 40

    ]

    return parts[:4]


def factors(text):

    lower=text.lower()

    rows=[]

    scores=[]

    for k,v in KEYWORDS.items():

        count=0

        hits=[]

        for w in v:

            if w in lower:

                hits.append(w)

                count+=1

        if count:

            rows.append(
            f"{k}: {', '.join(hits)}"
            )

            scores.append(
            {
            "name":k,
            "score":count*25
            }
            )

    return rows,scores


def terms(text):

    words=re.findall(
    r"\b[a-zA-Z]{5,}\b",
    text.lower()
    )

    freq={}

    for w in words:

        freq[w]=(
        freq.get(
        w,
        0
        )+1
        )

    vals=sorted(
    freq.items(),
    key=lambda x:x[1],
    reverse=True
    )

    return [
    x[0]
    for x in vals[:15]
    ]


def paragraphs(text):

    p=[

    x.strip()

    for x in text.split(".")

    if len(x)>80

    ]

    return p[:3]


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
            s/(s+1)
            )*100,
            2
            )

    except:

        pass

    return 80


def predict(text):

    try:

        if hasattr(pipe, "predict_proba"):

            p = pipe.predict_proba([text])[0]

            worker = round(p[0] * 100, 1)
            employer = round(p[1] * 100, 1)

        else:

            s = pipe.decision_function([text])[0]

            employer = (
                1 / (1 + np.exp(-s))
            ) * 100

            worker = 100 - employer

            employer = round(employer, 1)
            worker = round(worker, 1)

    except:

        worker = 50
        employer = 50

    # ==========================================
    # LEGAL KNOWLEDGE BOOST
    # ==========================================

    text_lower = text.lower()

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

    employer_bonus = 0
    worker_bonus = 0

    for term in EMPLOYER_TERMS:

        if term in text_lower:
            employer_bonus += 5

    for term in WORKER_TERMS:

        if term in text_lower:
            worker_bonus += 5

    employer += employer_bonus
    worker += worker_bonus

    total = worker + employer

    worker = round(
        worker / total * 100,
        1
    )

    employer = round(
        employer / total * 100,
        1
    )

    outcome = (
        "WORKER FAVORED"
        if worker >= employer
        else
        "EMPLOYER FAVORED"
    )

    print("\nDEBUG")
    print("Worker bonus:", worker_bonus)
    print("Employer bonus:", employer_bonus)
    print("Worker score:", worker)
    print("Employer score:", employer)
    
    return (
        outcome,
        worker,
        employer
    )

    




def similar(text):

    query=tfidf.transform(
    [text]
    )

    corpus=tfidf.transform(
    df["text_clean"]
    )

    sim=cosine_similarity(
    query,
    corpus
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

# =====================================================
# PREMIUM HTML + CSS + CHARTS
# =====================================================

HTML="""

<!DOCTYPE html>

<html>

<head>

<title>
Legal Dark Dashboard
</title>

<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

<style>

*{
margin:0;
padding:0;
box-sizing:border-box;
font-family:
Segoe UI;
}

body{

background:

linear-gradient(
145deg,
#050505,
#121212
);

color:#EEE;

padding:40px;

}

.title{

font-size:42px;

font-weight:700;

color:#D4AF37;

margin-bottom:30px;

}

.subtitle{

color:#AAA;

margin-bottom:30px;

}

.card{

background:

rgba(
30,
30,
30,
0.9
);

border:

1px solid
rgba(
212,
175,
55,
0.25
);

padding:28px;

border-radius:18px;

margin-top:25px;

box-shadow:

0 0 25px
rgba(
212,
175,
55,
0.12
);

transition:
0.3s;
}

.card:hover{

transform:
translateY(-2px);

}

textarea{

width:100%;

height:240px;

padding:20px;

font-size:15px;

border:none;

outline:none;

border-radius:15px;

background:#161616;

color:white;

resize:none;

}

button{

margin-top:18px;

padding:

16px
32px;

font-size:18px;

border:none;

border-radius:12px;

background:

linear-gradient(
90deg,
#D4AF37,
#F2D36B
);

color:black;

font-weight:700;

cursor:pointer;

}

button:hover{

opacity:.92;

}

.grid{

display:grid;

grid-template-columns:

1fr
1fr;

gap:25px;

}

.metric{

font-size:30px;

color:#D4AF37;

font-weight:700;

}

.label{

color:#999;

margin-top:6px;

}

.list li{

padding:10px;

border-bottom:

1px solid
#222;

}

table{

width:100%;

border-collapse:

collapse;

}

th{

background:

#D4AF37;

color:black;

padding:14px;

}

td{

padding:14px;

border-bottom:

1px solid
#2d2d2d;

}

.chart{

height:320px;

}

.term{

display:inline-block;

padding:

10px
16px;

margin:6px;

border-radius:30px;

background:

#202020;

border:

1px solid
#D4AF37;

}

.footer{

text-align:center;

color:#777;

margin-top:50px;

}

</style>

</head>

<body>

<div class=title>

⚖ Classification of High Court Judgement

</div>

<div class=subtitle>

NLP • Computational Linguistics • High Court Judgement Classification

</div>

<form method=post>

<textarea
name=case
placeholder="Paste full case here...">

{{case}}

</textarea>

<br>

<button>

Analyze Case

</button>

</form>

{% if outcome %}

<div class=grid>

<div class=card>

<div class=metric>

{{outcome}}

</div>

<div class=label>

Predicted Outcome

</div>

</div>

<div class=card>

<div class=metric>

{{conf}}%

</div>

<div class=label>

Confidence

</div>

</div>

</div>


<div class=card>

<h2>

Case Summary

</h2>

<ul class=list>

{% for x in summary %}

<li>

{{x}}

</li>

{% endfor %}

</ul>

</div>


<div class=card>

<h2>

Key Factors

</h2>

<ul class=list>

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

{% for x in terms %}

<span class=term>

{{x}}

</span>

{% endfor %}

</div>


<div class=card>

<h2>

Important Paragraphs

</h2>

<ul class=list>

{% for x in paragraphs %}

<li>

{{x}}

</li>

{% endfor %}

</ul>

</div>


<div class=card>

<h2>

Top 5 Similar Cases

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

{% for x in similar %}

<tr>

<td>

{{x.state}}

</td>

<td>

{{x.year}}

</td>

<td>

{{x.label}}

</td>

<td>

{{x.sim}}%

</td>

</tr>

{% endfor %}

</table>

</div>



<div class=card>

<h2>

Worker vs Employer Winning Probability

</h2>

<div class=chart>

<canvas
id="winnerChart">

</canvas>

</div>

</div>


<script>

const ctx=

document
.getElementById(
"winnerChart"
)

new Chart(

ctx,

{

data:{

labels:[

"Worker",

"Employer"

],

datasets:[

{

type:"bar",

label:

"Winning Probability",

data:[

{{worker_prob}},

{{employer_prob}}

],

borderWidth:2

},

{

type:"line",

label:

"Confidence Trend",

data:[

{{worker_prob}},

{{employer_prob}}

],

tension:0.4,

fill:false

}

]

},

options:{

responsive:true,

plugins:{

legend:{

labels:{

color:"#D4AF37"

}

}

},

scales:{

x:{

ticks:{

color:"#DDD"

}

},

y:{

beginAtZero:true,

max:100,

ticks:{

color:"#DDD"

}

}

}

}

}

)

</script>



{% endif %}

<div class=footer>

Premium Legal Dashboard

</div>

</body>

</html>

"""

# =====================================================
# FLASK ROUTE + EXECUTION
# =====================================================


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

    worker_prob=50

    employer_prob=50

    conf=0

    summ=[]

    fac=[]

    score=[]

    t=[]

    para=[]

    sim=[]

    labels=[]

    scores=[]

    if request.method=="POST":

        case=request.form["case"]

        out, worker_prob, employer_prob = predict(
            case
        )

        conf = max(
            worker_prob,
            employer_prob
        )

        summ=summary(case)

        fac,score=factors(case)

        t=terms(case)

        para=paragraphs(case)

        sim=similar(case)

        labels=[
            x["name"]
            for x in score
        ]

        scores=[
            x["score"]
            for x in score
        ]

    return render_template_string(

        HTML,

        case=case,

        outcome=out,

        worker_prob=worker_prob,

        employer_prob=employer_prob,

        conf=conf,

        summary=summ,

        factors=fac,

        terms=t,

        paragraphs=para,

        similar=sim,

        labels=labels,

        scores=scores

    )




# =====================================================
# START
# =====================================================

if __name__=="__main__":

    print(
    "\nStarting Premium Legal Dashboard..."
    )

    print(
    "\nOpen:"
    )

    print(
    "http://127.0.0.1:5000"
    )

    app.run(

    host="0.0.0.0",

    port=5000,

    debug=False

    )



