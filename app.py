"""
House Price Predictor - Flask app serving linear.pkl (scikit-learn LinearRegression).
Run locally:   python app.py
Run on Render: gunicorn app:app
Optional env var CURRENCY_SYMBOL (default "$") changes the currency symbol shown.
"""
import os
import pickle

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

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
CURRENCY = os.environ.get("CURRENCY_SYMBOL", "$")

PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>House Price Predictor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
:root{--bg:#0b1020;--card:rgba(255,255,255,.06);--text:#e8ecf8;--muted:#94a3b8;--border:rgba(255,255,255,.12);--p:#818cf8;--a:#22d3ee;--field:rgba(255,255,255,.07)}
[data-theme=light]{--bg:#eef2ff;--card:rgba(255,255,255,.8);--text:#1e293b;--muted:#64748b;--border:rgba(99,102,241,.2);--p:#6366f1;--a:#0891b2;--field:rgba(99,102,241,.08)}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:Inter,system-ui,sans-serif;background:var(--bg);color:var(--text);min-height:100vh;padding:24px 16px 40px;position:relative;overflow-x:hidden;transition:background .3s}
.blob{position:fixed;border-radius:50%;filter:blur(90px);opacity:.45;z-index:0;animation:float 14s ease-in-out infinite}
.b1{width:420px;height:420px;background:#6366f1;top:-120px;left:-100px}
.b2{width:380px;height:380px;background:#06b6d4;bottom:-120px;right:-80px;animation-delay:-6s}
.b3{width:260px;height:260px;background:#ec4899;top:40%;left:55%;opacity:.25;animation-delay:-3s}
@keyframes float{50%{transform:translate(40px,30px) scale(1.1)}}
.wrap{position:relative;z-index:1;max-width:1040px;margin:0 auto}
header{display:flex;justify-content:space-between;align-items:center;margin-bottom:22px;gap:12px}
.brand{display:flex;align-items:center;gap:12px}
.logo{width:46px;height:46px;border-radius:14px;display:grid;place-items:center;font-size:24px;background:linear-gradient(135deg,var(--p),var(--a));box-shadow:0 8px 24px rgba(99,102,241,.4)}
h1{font-size:1.45rem;font-weight:800;letter-spacing:-.02em}
.sub{color:var(--muted);font-size:.85rem}
.icon-btn{border:1px solid var(--border);background:var(--card);color:var(--text);width:42px;height:42px;border-radius:12px;font-size:18px;cursor:pointer;backdrop-filter:blur(12px);transition:transform .15s}
.icon-btn:hover{transform:scale(1.08)}
.layout{display:grid;grid-template-columns:1.15fr 1fr;gap:20px;align-items:start}
.card{background:var(--card);border:1px solid var(--border);border-radius:22px;padding:24px;backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);box-shadow:0 20px 50px rgba(0,0,0,.18)}
.card h2{font-size:.78rem;text-transform:uppercase;letter-spacing:.09em;color:var(--muted);font-weight:600;margin-bottom:14px}
.presets{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:6px}
.chip{border:1px solid var(--border);background:var(--field);color:var(--text);padding:8px 14px;border-radius:999px;font:inherit;font-size:.82rem;font-weight:500;cursor:pointer;transition:all .15s}
.chip:hover{border-color:var(--p);transform:translateY(-1px)}
.group{margin-top:22px}
.field{margin-bottom:16px}
.frow{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;font-size:.9rem;font-weight:500}
.frow span small{color:var(--muted);font-weight:400;margin-left:4px}
.num{width:88px;text-align:right;padding:6px 10px;border-radius:10px;border:1px solid var(--border);background:var(--field);color:var(--text);font:inherit;font-size:.9rem;font-weight:600;outline:none}
.num:focus{border-color:var(--p);box-shadow:0 0 0 3px rgba(129,140,248,.25)}
input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:6px;border-radius:99px;outline:none;background:linear-gradient(90deg,var(--p) var(--fill,50%),var(--field) var(--fill,50%))}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:20px;height:20px;border-radius:50%;background:#fff;border:3px solid var(--p);cursor:pointer;box-shadow:0 2px 8px rgba(0,0,0,.3)}
input[type=range]::-moz-range-thumb{width:16px;height:16px;border-radius:50%;background:#fff;border:3px solid var(--p);cursor:pointer}
.actions{display:flex;gap:10px;margin-top:8px}
.btn{flex:1;padding:13px;border-radius:14px;border:1px solid var(--border);background:var(--field);color:var(--text);font:inherit;font-weight:600;cursor:pointer;transition:all .15s}
.btn:hover{transform:translateY(-2px)}
.btn.main{border:none;color:#fff;background:linear-gradient(90deg,var(--p),var(--a));box-shadow:0 10px 24px rgba(99,102,241,.35)}
.side{display:flex;flex-direction:column;gap:20px;position:sticky;top:16px}
.hero{text-align:center;background:linear-gradient(145deg,rgba(99,102,241,.28),rgba(6,182,212,.18)),var(--card)}
.price{font-size:2.9rem;font-weight:800;letter-spacing:-.03em;margin:6px 0;background:linear-gradient(90deg,var(--p),var(--a));-webkit-background-clip:text;background-clip:text;color:transparent;word-break:break-all}
.live{display:inline-flex;align-items:center;gap:6px;font-size:.75rem;color:var(--muted)}
.dot{width:8px;height:8px;border-radius:50%;background:#22c55e;animation:pulse 1.6s infinite}
@keyframes pulse{50%{opacity:.3}}
.stats{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:16px}
.stat{background:var(--field);border-radius:14px;padding:12px}
.stat b{display:block;font-size:1.05rem}
.stat span{font-size:.72rem;color:var(--muted)}
.bar{margin-bottom:11px}
.brow{display:flex;justify-content:space-between;font-size:.8rem;margin-bottom:4px}
.brow em{font-style:normal;color:var(--muted)}
.track{height:8px;border-radius:99px;background:var(--field);overflow:hidden}
.fillbar{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--p),var(--a));transition:width .5s ease}
.note{font-size:.74rem;color:var(--muted);margin-top:8px}
.hist{list-style:none}
.hist li{display:flex;justify-content:space-between;gap:8px;padding:10px 12px;border-radius:12px;background:var(--field);margin-bottom:8px;font-size:.82rem;cursor:pointer;transition:transform .15s}
.hist li:hover{transform:translateX(3px)}
.hist .hp{font-weight:700}
.hist .hm{color:var(--muted);font-size:.74rem}
.empty{color:var(--muted);font-size:.82rem}
.link{background:none;border:none;color:var(--p);font:inherit;font-size:.75rem;cursor:pointer;float:right}
.toast{position:fixed;left:50%;bottom:24px;transform:translate(-50%,80px);background:#111827;color:#fff;padding:10px 18px;border-radius:12px;font-size:.85rem;transition:transform .3s;z-index:9}
.toast.show{transform:translate(-50%,0)}
.err{color:#f87171;font-size:.85rem}
footer{text-align:center;color:var(--muted);font-size:.78rem;margin-top:26px}
@media(max-width:860px){.layout{grid-template-columns:1fr}.side{position:static}.price{font-size:2.3rem}}
</style>
</head>
<body>
<div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>
<div class="wrap">
<header>
  <div class="brand"><div class="logo">🏠</div><div><h1>House Price Predictor</h1><div class="sub">Instant estimates from a linear regression model</div></div></div>
  <button class="icon-btn" id="theme" aria-label="Toggle theme">🌙</button>
</header>
<div class="layout">
  <div class="card">
    <h2>Quick presets</h2>
    <div class="presets" id="presets"></div>
    <div id="groups"></div>
    <div class="actions" style="margin-top:20px">
      <button class="btn" id="reset">Reset</button>
      <button class="btn main" id="save">Save prediction</button>
    </div>
  </div>
  <div class="side">
    <div class="card hero">
      <div class="live"><span class="dot"></span>Live estimate</div>
      <div class="price" id="price">--</div>
      <div class="err" id="err"></div>
      <div class="stats">
        <div class="stat"><b id="psf">--</b><span>Price per sq ft</span></div>
        <div class="stat"><b id="age">--</b><span>Property age</span></div>
      </div>
      <div class="actions"><button class="btn" id="copy">Copy price</button></div>
    </div>
    <div class="card">
      <h2>What drives the price</h2>
      <div id="bars"></div>
      <div class="note" id="base"></div>
    </div>
    <div class="card">
      <button class="link" id="clear">Clear</button>
      <h2>Saved predictions</h2>
      <ul class="hist" id="hist"></ul>
    </div>
  </div>
</div>
<footer>Powered by Linear Regression · Built with Flask</footer>
</div>
<div class="toast" id="toast"></div>
<script>
const CUR = {{ currency|tojson }};
//<<PREDICT>>
async function predict(d){
  const r = await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)});
  const o = await r.json();
  if(!r.ok) throw new Error(o.error || 'Request failed');
  return o;
}
//<</PREDICT>>
const F = [
 {k:'Square_Footage',l:'Square footage',u:'sq ft',min:500,max:6000,s:50,d:2000,g:0},
 {k:'Num_Bedrooms',l:'Bedrooms',u:'',min:1,max:8,s:1,d:3,g:0},
 {k:'Num_Bathrooms',l:'Bathrooms',u:'',min:1,max:6,s:1,d:2,g:0},
 {k:'Year_Built',l:'Year built',u:'',min:1900,max:2025,s:1,d:2005,g:1},
 {k:'Lot_Size',l:'Lot size',u:'',min:0.1,max:10,s:0.1,d:2.5,g:1},
 {k:'Garage_Size',l:'Garage size',u:'cars',min:0,max:4,s:1,d:1,g:2},
 {k:'Neighborhood_Quality',l:'Neighborhood quality',u:'/ 10',min:1,max:10,s:1,d:7,g:2}
];
const GROUPS = ['Size & rooms','Land & age','Extras'];
const PRESETS = {
 'Starter home':[1100,2,1,1985,0.5,0,5],
 'Family home':[2400,4,3,2008,2.5,2,7],
 'Luxury estate':[4800,6,5,2020,6,4,10]
};
const $ = id => document.getElementById(id);
const fmt = n => CUR + Math.round(n).toLocaleString('en-US');
const inputs = {};
let token = 0, timer, last = null, shown = 0;

function store(k, v){ try{ if(v===undefined) return localStorage.getItem(k); localStorage.setItem(k, v); }catch(e){ return null; } }
function toast(t){ const el=$('toast'); el.textContent=t; el.classList.add('show'); setTimeout(()=>el.classList.remove('show'),1800); }
function paint(r){ const p=(r.value-r.min)/(r.max-r.min)*100; r.style.setProperty('--fill', Math.max(0,Math.min(100,p))+'%'); }

GROUPS.forEach((name, gi) => {
  const g = document.createElement('div'); g.className='group';
  const h = document.createElement('h2'); h.textContent = name; g.appendChild(h);
  F.filter(f => f.g === gi).forEach(f => {
    const w = document.createElement('div'); w.className='field';
    const row = document.createElement('div'); row.className='frow';
    const lab = document.createElement('span'); lab.textContent = f.l;
    if(f.u){ const sm=document.createElement('small'); sm.textContent=f.u; lab.appendChild(sm); }
    const num = document.createElement('input'); num.type='number'; num.className='num'; num.step=f.s; num.value=f.d;
    const rng = document.createElement('input'); rng.type='range'; rng.min=f.min; rng.max=f.max; rng.step=f.s; rng.value=f.d;
    rng.addEventListener('input', () => { num.value = rng.value; paint(rng); schedule(); });
    num.addEventListener('input', () => { rng.value = num.value; paint(rng); schedule(); });
    row.append(lab, num); w.append(row, rng); g.appendChild(w);
    inputs[f.k] = {num, rng, f}; paint(rng);
  });
  $('groups').appendChild(g);
});

function values(){ const d={}; F.forEach(f => d[f.k] = parseFloat(inputs[f.k].num.value)); return d; }
function setValues(arr){ F.forEach((f,i) => { const x=inputs[f.k]; x.num.value=arr[i]; x.rng.value=arr[i]; paint(x.rng); }); schedule(); }

Object.entries(PRESETS).forEach(([n,a]) => {
  const b=document.createElement('button'); b.className='chip'; b.textContent=n; b.onclick=()=>setValues(a); $('presets').appendChild(b);
});

function schedule(){ clearTimeout(timer); timer = setTimeout(run, 180); }

async function run(){
  const d = values(); const my = ++token;
  if(Object.values(d).some(Number.isNaN)){ $('err').textContent='Fill in every field with a number.'; return; }
  try{
    const o = await predict(d);
    if(my !== token) return;
    $('err').textContent=''; last = {d, o}; render();
  }catch(e){ $('err').textContent = e.message; }
}

function render(){
  const {d,o} = last;
  const from = shown, to = o.prediction, t0 = performance.now();
  (function tick(t){
    const k = Math.min(1,(t-t0)/450), e = 1-Math.pow(1-k,3);
    $('price').textContent = fmt(from+(to-from)*e);
    if(k<1) requestAnimationFrame(tick);
  })(t0);
  shown = to;
  $('psf').textContent = d.Square_Footage > 0 ? CUR + (to/d.Square_Footage).toFixed(0) : '--';
  $('age').textContent = Math.max(0, new Date().getFullYear() - d.Year_Built) + ' yrs';
  const items = F.map(f => ({l:f.l, v:o.contributions[f.k]}));
  const mx = Math.max(...items.map(i => Math.abs(i.v)), 1);
  $('bars').innerHTML = '';
  items.forEach(i => {
    const b=document.createElement('div'); b.className='bar';
    const r=document.createElement('div'); r.className='brow';
    const a=document.createElement('span'); a.textContent=i.l;
    const c=document.createElement('em'); c.textContent=(i.v<0?'-':'+')+fmt(Math.abs(i.v));
    r.append(a,c);
    const tr=document.createElement('div'); tr.className='track';
    const fl=document.createElement('div'); fl.className='fillbar'; fl.style.width='0%';
    tr.appendChild(fl); b.append(r,tr); $('bars').appendChild(b);
    requestAnimationFrame(() => fl.style.width = (Math.abs(i.v)/mx*100)+'%');
  });
  $('base').textContent = 'Model baseline (intercept): ' + (o.intercept<0?'-':'') + fmt(Math.abs(o.intercept));
}

function history(){ try{ return JSON.parse(store('hist') || '[]'); }catch(e){ return []; } }
function drawHistory(){
  const h = history(), ul = $('hist'); ul.innerHTML='';
  if(!h.length){ const li=document.createElement('div'); li.className='empty'; li.textContent='Nothing saved yet. Adjust the sliders and save a prediction.'; ul.appendChild(li); return; }
  h.forEach(x => {
    const li=document.createElement('li');
    const l=document.createElement('div'); const p=document.createElement('div'); p.className='hp'; p.textContent=fmt(x.price);
    const m=document.createElement('div'); m.className='hm'; m.textContent=`${x.a[0]} sq ft · ${x.a[1]} bed · ${x.a[2]} bath · ${x.a[3]}`;
    l.append(p,m); const tm=document.createElement('span'); tm.className='hm'; tm.textContent=x.t;
    li.append(l,tm); li.onclick=()=>setValues(x.a); ul.appendChild(li);
  });
}
$('save').onclick = () => {
  if(!last) return;
  const h = history();
  h.unshift({price:last.o.prediction, a:F.map(f=>last.d[f.k]), t:new Date().toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'})});
  store('hist', JSON.stringify(h.slice(0,5))); drawHistory(); toast('Prediction saved');
};
$('clear').onclick = () => { store('hist','[]'); drawHistory(); };
$('reset').onclick = () => setValues(F.map(f=>f.d));
$('copy').onclick = async () => {
  try{ await navigator.clipboard.writeText($('price').textContent); toast('Price copied'); }
  catch(e){ toast('Copy is not available here'); }
};
function theme(t){ document.documentElement.setAttribute('data-theme',t); $('theme').textContent = t==='dark' ? '☀️' : '🌙'; store('theme',t); }
$('theme').onclick = () => theme(document.documentElement.getAttribute('data-theme')==='dark' ? 'light' : 'dark');
theme(store('theme') || (window.matchMedia && matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'));
drawHistory(); run();
</script>
</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(PAGE, currency=CURRENCY)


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
    # Per-feature contribution = coefficient x value (for the "what drives the price" chart)
    contributions = {n: float(c * values[n]) for n, c in zip(FEATURES, model.coef_)}
    return jsonify(
        prediction=prediction,
        intercept=float(model.intercept_),
        contributions=contributions,
    )


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
