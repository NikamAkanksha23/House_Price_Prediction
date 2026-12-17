"""
House Price Predictor - Flask app serving linear.pkl (scikit-learn LinearRegression).
Run locally:  python app.py
Run on Render: gunicorn app:app
"""
import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

# ---------------------------------------------------------------- Load model
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "linear.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Feature order must match training exactly
FEATURES = [
    "Square_Footage",
    "Num_Bedrooms",
    "Num_Bathrooms",
    "Year_Built",
    "Lot_Size",
    "Garage_Size",
    "Neighborhood_Quality",
]

# ---------------------------------------------------------------- HTML page
PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>House Price Predictor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    --primary: #6366f1; --primary-dark: #4f46e5; --accent: #06b6d4;
    --text: #1e293b; --muted: #64748b; --border: #e2e8f0; --bg-card: #ffffff;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Poppins', system-ui, sans-serif; color: var(--text);
    min-height: 100vh; padding: 32px 16px;
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #06b6d4 100%);
    display: flex; justify-content: center; align-items: flex-start;
  }
  .container { width: 100%; max-width: 860px; }
  header { text-align: center; color: #fff; margin-bottom: 28px; }
  header .logo { font-size: 3rem; }
  header h1 { font-size: 2.2rem; font-weight: 700; margin-top: 4px; }
  header p { font-weight: 300; opacity: .9; margin-top: 6px; }
  .card {
    background: var(--bg-card); border-radius: 22px; padding: 34px;
    box-shadow: 0 25px 60px rgba(0,0,0,.25);
  }
  .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; }
  .field label { display: block; font-size: .85rem; font-weight: 500; margin-bottom: 6px; }
  .field .hint { font-weight: 400; color: var(--muted); font-size: .75rem; }
  .field input {
    width: 100%; padding: 12px 14px; font: inherit; font-size: .95rem;
    border: 2px solid var(--border); border-radius: 12px; outline: none;
    transition: border-color .2s, box-shadow .2s; background: #f8fafc;
  }
  .field input:focus {
    border-color: var(--primary); background: #fff;
    box-shadow: 0 0 0 4px rgba(99,102,241,.15);
  }
  .field.full { grid-column: 1 / -1; }
  button {
    width: 100%; margin-top: 26px; padding: 15px; border: none; cursor: pointer;
    font: inherit; font-size: 1.05rem; font-weight: 600; color: #fff;
    border-radius: 14px; background: linear-gradient(90deg, var(--primary), var(--accent));
    transition: transform .15s, box-shadow .2s;
  }
  button:hover { transform: translateY(-2px); box-shadow: 0 10px 25px rgba(99,102,241,.45); }
  button:disabled { opacity: .7; cursor: wait; transform: none; }
  .result {
    display: none; margin-top: 28px; text-align: center; padding: 26px;
    border-radius: 16px; background: linear-gradient(135deg, #eef2ff, #ecfeff);
    border: 2px dashed var(--primary); animation: pop .4s ease;
  }
  .result.error { background: #fef2f2; border-color: #ef4444; color: #b91c1c; }
  .result .label { color: var(--muted); font-size: .9rem; }
  .result .price { font-size: 2.6rem; font-weight: 700; color: var(--primary-dark); margin-top: 4px; }
  @keyframes pop { from { opacity: 0; transform: scale(.95); } to { opacity: 1; transform: scale(1); } }
  footer { text-align: center; color: rgba(255,255,255,.85); font-size: .8rem; margin-top: 22px; }
  @media (max-width: 640px) { .grid { grid-template-columns: 1fr; } .card { padding: 22px; } }
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="logo">🏠</div>
    <h1>House Price Predictor</h1>
    <p>Enter the property details to get an instant price estimate</p>
  </header>

  <div class="card">
    <form id="form">
      <div class="grid">
        <div class="field">
          <label>Square Footage <span class="hint">(sq ft)</span></label>
          <input type="number" name="Square_Footage" value="2000" min="100" step="any" required>
        </div>
        <div class="field">
          <label>Bedrooms</label>
          <input type="number" name="Num_Bedrooms" value="3" min="0" step="1" required>
        </div>
        <div class="field">
          <label>Bathrooms</label>
          <input type="number" name="Num_Bathrooms" value="2" min="0" step="1" required>
        </div>
        <div class="field">
          <label>Year Built</label>
          <input type="number" name="Year_Built" value="2005" min="1800" max="2100" step="1" required>
        </div>
        <div class="field">
          <label>Lot Size</label>
          <input type="number" name="Lot_Size" value="2.5" min="0" step="any" required>
        </div>
        <div class="field">
          <label>Garage Size <span class="hint">(cars)</span></label>
          <input type="number" name="Garage_Size" value="1" min="0" step="1" required>
        </div>
        <div class="field full">
          <label>Neighborhood Quality <span class="hint">(rating)</span></label>
          <input type="number" name="Neighborhood_Quality" value="7" min="0" step="any" required>
        </div>
      </div>
      <button type="submit" id="btn">Predict Price</button>
    </form>

    <div class="result" id="result">
      <div class="label" id="label">Estimated Price</div>
      <div class="price" id="price"></div>
    </div>
  </div>

  <footer>Powered by a Linear Regression model · Built with Flask</footer>
</div>

<script>
  const form = document.getElementById('form');
  const btn = document.getElementById('btn');
  const box = document.getElementById('result');
  const price = document.getElementById('price');
  const label = document.getElementById('label');

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    btn.disabled = true; btn.textContent = 'Predicting...';
    const data = Object.fromEntries(new FormData(form).entries());
    try {
      const res = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data)
      });
      const out = await res.json();
      box.style.display = 'block';
      if (res.ok) {
        box.classList.remove('error');
        label.textContent = 'Estimated Price';
        price.textContent = out.formatted_price;
      } else {
        box.classList.add('error');
        label.textContent = 'Error';
        price.style.fontSize = '1.1rem';
        price.textContent = out.error || 'Something went wrong';
      }
    } catch (err) {
      box.style.display = 'block'; box.classList.add('error');
      label.textContent = 'Error'; price.textContent = 'Could not reach the server.';
    }
    btn.disabled = false; btn.textContent = 'Predict Price';
  });
</script>
</body>
</html>
"""


# ---------------------------------------------------------------- Routes
@app.route("/")
def home():
    return render_template_string(PAGE)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(silent=True) or request.form.to_dict()
        values = {name: float(payload[name]) for name in FEATURES}
    except KeyError as e:
        return jsonify(error=f"Missing field: {e.args[0]}"), 400
    except (TypeError, ValueError):
        return jsonify(error="All fields must be valid numbers."), 400

    df = pd.DataFrame([values], columns=FEATURES)
    prediction = float(model.predict(df)[0])
    return jsonify(
        prediction=prediction,
        formatted_price=f"${prediction:,.2f}",
    )


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
