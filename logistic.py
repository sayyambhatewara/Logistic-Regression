import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logistic.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# IMPORTANT: these number codes must match the encoding used in your training
# notebook. They assume sklearn's LabelEncoder (alphabetical order).
EDUCATION = [(0, "Graduate"), (1, "High school"), (2, "No formal education"), (3, "Postgraduate")]
INCOME = [(1, "Low"), (2, "Lower middle"), (3, "Middle"), (4, "Upper middle"), (0, "High")]
EMPLOYMENT = [(0, "Employed"), (1, "Retired"), (2, "Student"), (3, "Unemployed")]
FAMILY = [(0, "No"), (1, "Yes")]
STAGE = [(1, "No diabetes"), (2, "Pre-diabetes"), (0, "Gestational"), (3, "Type 1"), (4, "Type 2")]

# name, label, then either a list of choices or (min, max, default)
SECTIONS = [
    ("About you", [
        ("age", "Age (years)", (1, 120, 45)),
        ("education_level", "Education", EDUCATION),
        ("income_level", "Income level", INCOME),
        ("employment_status", "Employment", EMPLOYMENT),
        ("physical_activity_minutes_per_week", "Activity (minutes per week)", (0, 3000, 120)),
        ("family_history_diabetes", "Family history of diabetes", FAMILY),
    ]),
    ("Body and blood pressure", [
        ("bmi", "BMI", (10, 70, 25)),
        ("waist_to_hip_ratio", "Waist to hip ratio", (0.4, 1.8, 0.85)),
        ("systolic_bp", "Systolic BP (mmHg)", (60, 250, 120)),
        ("diastolic_bp", "Diastolic BP (mmHg)", (30, 160, 80)),
    ]),
    ("Blood test results", [
        ("cholesterol_total", "Total cholesterol (mg/dL)", (80, 400, 185)),
        ("hdl_cholesterol", "HDL (mg/dL)", (10, 150, 52)),
        ("ldl_cholesterol", "LDL (mg/dL)", (20, 300, 105)),
        ("triglycerides", "Triglycerides (mg/dL)", (30, 800, 130)),
        ("glucose_fasting", "Fasting glucose (mg/dL)", (50, 400, 100)),
        ("glucose_postprandial", "Glucose after meal (mg/dL)", (60, 500, 140)),
        ("insulin_level", "Insulin (µU/mL)", (0, 300, 9)),
        ("hba1c", "HbA1c (%)", (3, 20, 5.6)),
    ]),
    ("Earlier assessment", [
        ("diabetes_risk_score", "Diabetes risk score", (0, 100, 30)),
        ("diabetes_stage", "Diabetes stage", STAGE),
    ]),
]
FIELDS = [field for _, fields in SECTIONS for field in fields]

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Diabetes prediction</title>
<link href="https://fonts.googleapis.com/css2?family=Figtree:wght@400;600;800&display=swap" rel="stylesheet">
<style>
:root{--ink:#10343b;--teal:#0f766e;--mint:#e8f4f1;--line:#c5ddd8;--coral:#c2413b;--green:#17784a}
*{box-sizing:border-box}
body{margin:0;background:var(--mint);color:var(--ink);font-family:Figtree,system-ui,sans-serif;line-height:1.5}
header{background:var(--ink);color:#fff;padding:40px 20px 90px}
.wrap{max-width:920px;margin:auto}
h1{margin:0;font-size:clamp(1.9rem,5vw,3rem);font-weight:800;line-height:1.1}
header p{margin:12px 0 0;color:#a9d6cd;max-width:56ch}
main{margin:-60px auto 40px;padding:0 16px;max-width:952px}
.panel{background:#fff;border-radius:16px;padding:8px 28px 28px;box-shadow:0 12px 32px #10343b1f}
fieldset{border:0;border-bottom:1px solid var(--line);margin:0;padding:22px 0}
legend{float:left;width:100%;font-size:1.2rem;font-weight:800;margin-bottom:14px;color:var(--teal)}
.grid{clear:both;display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:16px}
label{display:block;font-weight:600;font-size:.92rem}
input,select{width:100%;margin-top:5px;padding:11px 12px;font:inherit;color:var(--ink);border:1.5px solid var(--line);border-radius:8px;background:#fbfefd}
input:focus,select:focus,button:focus-visible{outline:3px solid #2dd4bf;outline-offset:1px}
button{margin-top:24px;width:100%;padding:15px;border:0;border-radius:10px;background:var(--teal);color:#fff;font:800 1.05rem Figtree,sans-serif;cursor:pointer}
button:hover{background:#0b5d57}
.result{margin:20px 0 4px;padding:20px 24px;border-radius:12px;color:#fff;background:var(--green)}
.result.high{background:var(--coral)}
.result h2{margin:0;font-size:1.5rem}
.result p{margin:4px 0 0}
.bar{height:10px;border-radius:5px;background:#ffffff55;margin-top:12px;overflow:hidden}
.bar span{display:block;height:100%;background:#fff}
footer{text-align:center;font-size:.85rem;padding:0 16px 30px}
</style>
</head>
<body>
<header><div class="wrap">
  <h1>Diabetes prediction</h1>
  <p>Enter your health details and test results to see what the model predicts.</p>
</div></header>
<main><div class="panel">
  {% if error %}<div class="result high" id="result"><p>{{ error }}</p></div>{% endif %}
  {% if probability is not none %}
  <div class="result {{ 'high' if positive else '' }}" id="result" role="status">
    <h2>{{ 'Diabetes likely' if positive else 'Diabetes unlikely' }}</h2>
    <p>Model probability: {{ probability }}%</p>
    <div class="bar"><span style="width:{{ probability }}%"></span></div>
  </div>
  {% endif %}
  <form method="post" action="/#result">
    {% for title, fields in sections %}
    <fieldset>
      <legend>{{ title }}</legend>
      <div class="grid">
      {% for name, text, spec in fields %}
        <label>{{ text }}
        {% if spec is sequence and spec[0] is sequence %}
          <select name="{{ name }}">
          {% for code, choice in spec %}
            <option value="{{ code }}" {% if values.get(name) == code|string %}selected{% endif %}>{{ choice }}</option>
          {% endfor %}
          </select>
        {% else %}
          <input type="number" step="any" required name="{{ name }}" min="{{ spec[0] }}" max="{{ spec[1] }}" value="{{ values.get(name, spec[2]) }}">
        {% endif %}
        </label>
      {% endfor %}
      </div>
    </fieldset>
    {% endfor %}
    <button type="submit">Predict</button>
  </form>
</div></main>
<footer>For learning purposes only. This is not a medical diagnosis; please consult a doctor.</footer>
</body>
</html>
"""


def read_form(form):
    row = {}
    for name, text, spec in FIELDS:
        try:
            value = float(form[name])
        except (KeyError, ValueError):
            raise ValueError(f"Enter a number for {text}.")
        if isinstance(spec, list):
            if value not in [code for code, _ in spec]:
                raise ValueError(f"Choose an option for {text}.")
        elif not spec[0] <= value <= spec[1]:
            raise ValueError(f"{text} must be between {spec[0]} and {spec[1]}.")
        row[name] = value
    return pd.DataFrame([row], columns=model.feature_names_in_)


@app.route("/", methods=["GET", "POST"])
def home():
    probability, positive, error = None, False, None
    if request.method == "POST":
        try:
            data = read_form(request.form)
            positive = bool(model.predict(data)[0] == 1)
            probability = round(float(model.predict_proba(data)[0][1]) * 100, 1)
        except ValueError as exc:
            error = str(exc)
    return render_template_string(PAGE, sections=SECTIONS, values=request.form,
                                  probability=probability, positive=positive, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))