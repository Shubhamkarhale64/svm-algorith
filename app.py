import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "svm.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Column order the model was trained on
FEATURES = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed",
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
    "Loan_Amount_Term", "Credit_History", "Property_Area",
]

# Dropdown options: (label, numeric value the model expects).
# If your training notebook encoded a category differently, change the value here.
CHOICES = {
    "Gender": [("Male", 1), ("Female", 0)],
    "Married": [("Yes", 1), ("No", 0)],
    "Dependents": [("0", 0), ("1", 1), ("2", 2), ("3+", 3)],
    "Education": [("Graduate", 1), ("Not Graduate", 0)],
    "Self_Employed": [("No", 0), ("Yes", 1)],
    "Credit_History": [("Good (meets guidelines)", 1), ("Poor / no history", 0)],
    "Property_Area": [("Rural", 0), ("Semiurban", 1), ("Urban", 2)],
}

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan Approval Predictor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    --bg1:#0f172a; --bg2:#0e7490; --bg3:#10b981;
    --card:rgba(255,255,255,.97); --ink:#1f2937; --muted:#6b7280;
    --primary:#0891b2; --primary-d:#0e7490;
    --good:#047857; --good-bg:#d1fae5; --bad:#b91c1c; --bad-bg:#fee2e2;
  }
  * { box-sizing:border-box; }
  body {
    margin:0; min-height:100vh; font-family:"Poppins",system-ui,sans-serif; color:var(--ink);
    display:flex; align-items:center; justify-content:center; padding:24px 16px;
    background:linear-gradient(135deg,var(--bg1),var(--bg2) 55%,var(--bg3)); background-attachment:fixed;
  }
  .card { width:100%; max-width:720px; background:var(--card); border-radius:24px; padding:36px 32px;
    box-shadow:0 25px 60px rgba(0,0,0,.35); animation:rise .6s ease both; }
  @keyframes rise { from{opacity:0;transform:translateY(24px)} to{opacity:1;transform:none} }
  .badge { width:64px;height:64px;border-radius:18px;margin:0 auto 14px;display:grid;place-items:center;
    font-size:30px;background:linear-gradient(135deg,var(--primary),var(--bg3));
    box-shadow:0 10px 24px rgba(8,145,178,.45); }
  h1 { margin:0; text-align:center; font-size:1.6rem; }
  .sub { text-align:center; color:var(--muted); font-size:.9rem; margin:6px 0 24px; }
  .section { font-size:.72rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase;
    color:var(--primary-d); margin:22px 0 10px; padding-bottom:6px; border-bottom:2px solid #e0f2fe; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:14px 16px; }
  @media (max-width:560px) { .grid{grid-template-columns:1fr} .card{padding:28px 20px} }
  label { display:block; font-weight:500; font-size:.82rem; margin-bottom:5px; }
  input, select { width:100%; padding:12px 14px; font:inherit; font-size:.92rem; border:2px solid #e5e7eb;
    border-radius:12px; background:#f9fafb; transition:.2s; }
  input:focus, select:focus { outline:none; border-color:var(--primary); background:#fff;
    box-shadow:0 0 0 4px rgba(8,145,178,.15); }
  button { width:100%; padding:14px; border:0; border-radius:12px; cursor:pointer; margin-top:26px;
    font:inherit; font-weight:600; font-size:1rem; color:#fff;
    background:linear-gradient(135deg,var(--primary),var(--primary-d));
    box-shadow:0 8px 20px rgba(14,116,144,.4); transition:transform .15s,box-shadow .15s; }
  button:hover { transform:translateY(-2px); box-shadow:0 12px 26px rgba(14,116,144,.5); }
  .result { margin-top:22px; padding:20px; border-radius:16px; text-align:center; animation:rise .4s ease both; }
  .result.good { background:var(--good-bg); color:var(--good); }
  .result.bad { background:var(--bad-bg); color:var(--bad); }
  .result.err { background:#fef3c7; color:#92400e; }
  .emoji { font-size:2.2rem; } .title { font-weight:700; font-size:1.2rem; margin-top:4px; }
  .note { font-size:.82rem; margin-top:4px; opacity:.85; }
  footer { text-align:center; color:var(--muted); font-size:.75rem; margin-top:22px; }
</style>
</head>
<body>
<main class="card">
  <div class="badge">🏦</div>
  <h1>Loan Approval Predictor</h1>
  <p class="sub">Fill in the applicant details to check the likely loan decision.</p>

  <form method="post" action="/">
    <div class="section">Personal details</div>
    <div class="grid">
      {% for name, label in [("Gender","Gender"),("Married","Married"),("Dependents","Dependents"),
                             ("Education","Education"),("Self_Employed","Self employed"),
                             ("Property_Area","Property area")] %}
      <div>
        <label for="{{ name }}">{{ label }}</label>
        <select id="{{ name }}" name="{{ name }}" required>
          {% for text, val in choices[name] %}
            <option value="{{ val }}" {{ 'selected' if values.get(name) == val|string }}>{{ text }}</option>
          {% endfor %}
        </select>
      </div>
      {% endfor %}
    </div>

    <div class="section">Financial details</div>
    <div class="grid">
      <div>
        <label for="ApplicantIncome">Applicant income</label>
        <input id="ApplicantIncome" name="ApplicantIncome" type="number" min="0" step="any"
               placeholder="e.g. 5000" value="{{ values.get('ApplicantIncome','') }}" required>
      </div>
      <div>
        <label for="CoapplicantIncome">Co-applicant income</label>
        <input id="CoapplicantIncome" name="CoapplicantIncome" type="number" min="0" step="any"
               placeholder="e.g. 0" value="{{ values.get('CoapplicantIncome','') }}" required>
      </div>
      <div>
        <label for="LoanAmount">Loan amount</label>
        <input id="LoanAmount" name="LoanAmount" type="number" min="0" step="any"
               placeholder="e.g. 130" value="{{ values.get('LoanAmount','') }}" required>
      </div>
      <div>
        <label for="Loan_Amount_Term">Loan term (months)</label>
        <input id="Loan_Amount_Term" name="Loan_Amount_Term" type="number" min="1" step="any"
               placeholder="e.g. 360" value="{{ values.get('Loan_Amount_Term','') }}" required>
      </div>
      <div style="grid-column:1/-1">
        <label for="Credit_History">Credit history</label>
        <select id="Credit_History" name="Credit_History" required>
          {% for text, val in choices["Credit_History"] %}
            <option value="{{ val }}" {{ 'selected' if values.get('Credit_History') == val|string }}>{{ text }}</option>
          {% endfor %}
        </select>
      </div>
    </div>

    <button type="submit">Check eligibility</button>
  </form>

  {% if error %}
    <div class="result err"><div class="emoji">⚠️</div><div class="title">{{ error }}</div></div>
  {% elif result %}
    <div class="result {{ result.tone }}">
      <div class="emoji">{{ result.emoji }}</div>
      <div class="title">{{ result.title }}</div>
      <div class="note">This is a model estimate, not a final lending decision.</div>
    </div>
  {% endif %}

  <footer>Powered by Support Vector Machine · Flask</footer>
</main>
</body>
</html>
"""


def parse_inputs(source):
    row = {}
    for name in FEATURES:
        raw = source.get(name)
        if raw is None or str(raw).strip() == "":
            raise ValueError(f"Please provide a value for {name.replace('_', ' ')}.")
        try:
            row[name] = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{name.replace('_', ' ')} must be a number.")
        if name in CHOICES and row[name] not in {v for _, v in CHOICES[name]}:
            raise ValueError(f"Invalid choice for {name.replace('_', ' ')}.")
        if row[name] < 0:
            raise ValueError(f"{name.replace('_', ' ')} cannot be negative.")
    return row


def predict(row: dict) -> dict:
    X = pd.DataFrame([[row[c] for c in FEATURES]], columns=FEATURES)
    label = str(model.predict(X)[0])
    approved = label == "Y"
    return {
        "prediction": label,
        "approved": approved,
        "title": "Loan likely to be APPROVED" if approved else "Loan likely to be REJECTED",
        "emoji": "✅" if approved else "❌",
        "tone": "good" if approved else "bad",
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result = error = None
    values = {}
    if request.method == "POST":
        values = {k: request.form.get(k, "") for k in FEATURES}
        try:
            result = predict(parse_inputs(request.form))
        except ValueError as e:
            error = str(e)
    return render_template_string(PAGE, choices=CHOICES, values=values, result=result, error=error)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        return jsonify(predict(parse_inputs(request.get_json(silent=True) or {})))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
