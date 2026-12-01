"""
RoofRisk (CV-03) — Aerial roof-condition & hail-damage assessment for insurers.
Facet-level change evidence, designed for claims audit.

Single-file Streamlit demo. Fully self-contained:
  * Seeded synthetic pre/post aerial orthophotos are generated in-app (no downloads, no API keys).
  * A live pipeline simulation auto-plays on first load:
      Ingest -> Ortho+Register -> Facet segmentation -> Change detection -> Severity -> Evidence.
  * Real image math: histogram matching, pixel change heat-maps, tarp colour evidence,
    per-facet change scores, live F1 / FPR / rank-correlation / ECE against synthetic ground truth.
  * Human-in-the-loop review with audit trail + undo, portfolio exposure map,
    and a downloadable PDF claim packet (reportlab).

Windows + VS Code quick start:
    python -m venv .venv
    .venv\\Scripts\\activate
    pip install -r requirements.txt
    streamlit run app.py

All imagery is synthetic (generated in-app, CC0). Decision-support demo only —
not a coverage determination. Latencies for model stages are simulated for the demo.
"""
from __future__ import annotations

import base64
import hashlib
import html as html_mod
import io
import json
import math
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from streamlit.components.v1 import html as st_html

try:
    from streamlit.errors import StreamlitAPIException
except Exception:
    class StreamlitAPIException(Exception):
        pass

# ---------------------------------------------------------------- optional deps (graceful)
try:
    import plotly.graph_objects as go
    PLOTLY_OK = True
except Exception:
    PLOTLY_OK = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as mpl_fm
    MPL_OK = True
except Exception:
    MPL_OK = False

try:
    from reportlab.lib import colors as rl_colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import (Image as RLImage, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)
    PDF_OK = True
except Exception:
    PDF_OK = False

# ---------------------------------------------------------------- palette / constants
BG      = "#070c16"; SURF = "#0d1524"; SURF2 = "#111c30"; LINE = "#223252"
TEXT    = "#e8eef8"; MUT  = "#8fa3bf"
CYAN    = "#29d3e8"; BLUE = "#3f8cff"; GREEN = "#35d49a"
AMBER   = "#ffc53d"; ORANGE = "#ff9f43"; RED = "#ff5470"; MAGENTA = "#e14fd2"

SEV_NAMES = ["NONE", "MINOR", "MODERATE", "SEVERE"]
SEV_SHORT = ["OK", "MIN", "MOD", "SEV"]
SEV_HEX   = [GREEN, AMBER, ORANGE, RED]
SEV_RGB   = [(53, 212, 154), (255, 197, 61), (255, 159, 67), (255, 84, 112)]
CLASS_B   = [0.10, 0.30, 0.52]          # fixed severity boundaries on change score
GSD_M     = 0.075                        # 7.5 cm / px

STORMS: List[Dict[str, Any]] = [
    dict(cat="CAT-26-041", name="North Texas Hail Outbreak", place="Denton County, TX",
         city="Denton", state="TX", date="Apr 14, 2026", pre="2026-04-12 10:42 CDT",
         post="2026-04-16 09:17 CDT", hail='1.75"', wind="62 mph", seed=41,
         lat=33.2148, lon=-97.1331,
         pool=[3, 3, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0]),
    dict(cat="CAT-26-052", name="Front Range Supercell", place="Jefferson County, CO",
         city="Lakewood", state="CO", date="May 08, 2026", pre="2026-05-05 11:05 MDT",
         post="2026-05-10 08:44 MDT", hail='2.25"', wind="74 mph", seed=52,
         lat=39.7047, lon=-105.0814,
         pool=[3, 3, 3, 3, 2, 2, 2, 1, 1, 1, 0, 0, 0, 0]),
    dict(cat="CAT-26-063", name="Green Country Squall", place="Tulsa County, OK",
         city="Tulsa", state="OK", date="May 21, 2026", pre="2026-05-18 09:58 CDT",
         post="2026-05-23 10:21 CDT", hail='1.25"', wind="55 mph", seed=63,
         lat=36.1540, lon=-95.9928,
         pool=[3, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]),
]

STREETS = ["Bluestem Dr", "Foxglove Ln", "Prairie Sky Ct", "Mesquite Bend",
           "Saddle Creek Dr", "Quail Run", "Hollow Oak Way", "Windmere Ave",
           "Copperfield Ln", "Larkspur Ct", "Redbud Trail", "Stonegate Dr"]

MATERIALS = [("asphalt 3-tab", (109, 103, 95)), ("architectural shingle", (93, 86, 78)),
             ("composite slate", (74, 79, 88)), ("weathered cedar", (122, 98, 72)),
             ("terracotta tile", (138, 90, 64))]

STAGES = [
    ("INGEST",     BLUE),
    ("ORTHO+REG",  CYAN),
    ("FACETS",     GREEN),
    ("CHANGE",     AMBER),
    ("SEVERITY",   ORANGE),
    ("EVIDENCE",   MAGENTA),
]

MODELS = {
    "facet-seg": "v0.9.2 · Mask2Former-R50 (sim)",
    "change-det": "v0.8.1 · ChangeFormer-B siamese (sim)",
    "severity": "v0.7.4 · ordinal ConvNeXt-T (sim)",
    "coreg": "LoFTR refinement · RMSE 0.42 px (sim)",
}

LICENCE_REGISTER = [
    ("Demo imagery (this app)", "Synthetic, generated in-app", "CC0"),
    ("xBD (methodology reference only)", "not bundled", "CC BY-NC-SA 4.0"),
    ("SpaceNet (methodology reference only)", "not bundled", "CC BY-SA 4.0"),
    ("FEMA post-disaster imagery (reference)", "not bundled", "US Public Domain"),
    ("Open Aerial Map (reference)", "not bundled", "CC BY 4.0"),
]

SCENE_W, SCENE_H = 1680, 1120

# heat LUT: transparent -> deep blue -> cyan -> amber -> red
def _build_heat_lut() -> np.ndarray:
    stops = [(0.00, (10, 20, 40, 0)), (0.12, (18, 58, 107, 0)),
             (0.24, (41, 211, 232, 120)), (0.50, (255, 197, 61, 175)),
             (0.78, (255, 84, 112, 220)), (1.00, (255, 60, 90, 240))]
    xs = np.array([s[0] for s in stops]); ys = np.array([s[1] for s in stops], float)
    t = np.linspace(0, 1, 256)
    lut = np.stack([np.interp(t, xs, ys[:, c]) for c in range(4)], axis=1)
    return lut.clip(0, 255).astype(np.uint8)

HEAT_LUT = _build_heat_lut()

# ---------------------------------------------------------------- page + CSS
st.set_page_config(page_title="RoofRisk · CV-03 — Facet-Level Change Evidence",
                   page_icon="🛰️", layout="wide", initial_sidebar_state="expanded")

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root{
  --bg:#070c16; --surf:#0d1524; --surf2:#111c30; --line:#223252;
  --text:#e8eef8; --mut:#8fa3bf; --cyan:#29d3e8; --blue:#3f8cff;
  --green:#35d49a; --amber:#ffc53d; --orange:#ff9f43; --red:#ff5470; --mag:#e14fd2;
  --disp:'Space Grotesk','Segoe UI',system-ui,sans-serif;
  --mono:'IBM Plex Mono','Cascadia Code',Consolas,Menlo,monospace;
}
html,body,[class*="css"]{font-family:var(--disp);}
[data-testid="stApp"]{
  background:
   url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='140' height='140'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='2'/><feColorMatrix type='saturate' values='0'/></filter><rect width='140' height='140' filter='url(%23n)' opacity='0.045'/></svg>"),
   radial-gradient(1100px 620px at 88% -12%, rgba(63,140,255,.16), transparent 60%),
   radial-gradient(900px 540px at -12% 112%, rgba(225,79,210,.11), transparent 60%),
   radial-gradient(760px 420px at 50% -4%, rgba(41,211,232,.09), transparent 55%),
   #070c16;
  color:var(--text);
}
[data-testid="stAppViewContainer"]{
  background-image:
   linear-gradient(rgba(140,170,220,.045) 1px, transparent 1px),
   linear-gradient(90deg, rgba(140,170,220,.045) 1px, transparent 1px);
  background-size:44px 44px;
}
[data-testid="stAppViewBlockContainer"]{padding-top:.9rem;max-width:1460px;}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stDecoration"],#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stStatusWidget"]{display:none;visibility:hidden;}
h1,h2,h3,h4{color:var(--text);font-family:var(--disp);letter-spacing:-.01em;}
p,li,span,div{color:inherit;}
[data-testid="stMarkdownContainer"] p{color:#d6e1f2;}
[data-testid="stCaptionContainer"], .stCaption{color:var(--mut)!important;}
label p{color:#c6d4e8!important;font-size:.82rem!important;font-weight:600!important;}
hr{border-color:var(--line);}

/* scrollbars — artifact palette */
*{scrollbar-width:thin;scrollbar-color:#1b4a5e #0a1120;}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:#0a1120;border-radius:8px;}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#155e75,#1b4a5e);border-radius:8px;border:2px solid #0a1120;}
::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#29d3e8,#155e75);}

/* sidebar */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0b1322,#0a0f1c);border-right:1px solid var(--line);min-width:318px;max-width:340px;}
[data-testid="stSidebar"] *{color:var(--text);}
[data-testid="stSidebarCollapsedControl"]{color:var(--cyan);}
[data-testid="stSidebarUserContent"]{padding-top:.6rem;}

/* widgets */
[data-baseweb="slider"] > div > div{background:linear-gradient(90deg,#155e75,#29d3e8)!important;border-radius:5px;}
[data-baseweb="slider"] div[role="slider"]{background:#e8eef8;border:3px solid #29d3e8;box-shadow:0 0 12px rgba(41,211,232,.55);}
[data-testid="stTickBar"]{color:var(--mut);font-family:var(--mono);font-size:10px;}
label[data-baseweb="checkbox"] > div:first-of-type{background:#233450!important;border-radius:20px;}
label[data-baseweb="checkbox"]:has(input:checked) > div:first-of-type{background:#0e7490!important;}
label[data-baseweb="checkbox"] > div:first-of-type > div{background:#e8eef8!important;}
div[data-baseweb="select"] > div{background:#0f1a2e;border-color:#24365a;color:#e8eef8;border-radius:10px;}
div[data-baseweb="select"] svg{fill:#8fa3bf;}
div[data-baseweb="popover"] ul{background:#0f1a2e;border:1px solid #24365a;}
div[data-baseweb="popover"] li{color:#d6e1f2;}
div[data-baseweb="popover"] li:hover{background:#16233c;}
div[data-baseweb="popover"] li[aria-selected="true"]{background:#123049;color:#29d3e8;}
div[data-baseweb="input"]{background:#0f1a2e;border-color:#24365a;border-radius:10px;}
div[data-baseweb="input"] input{color:#e8eef8;}
div[data-baseweb="input"] input::placeholder{color:#5f7392;}
span[data-baseweb="tag"]{background:#123049;color:#7ee7f5;border:1px solid #155e75;}
span[data-baseweb="tag"] svg{fill:#7ee7f5;}
[data-baseweb="tab-list"]{gap:6px;border-bottom:1px solid #1c2a44;}
[data-baseweb="tab"]{color:#8fa3bf;font-weight:600;letter-spacing:.02em;background:transparent;border-radius:10px 10px 0 0;padding:10px 16px;font-family:var(--disp);}
[data-baseweb="tab"][aria-selected="true"]{color:#29d3e8;background:#0f1a2e;}
[data-baseweb="tab-highlight"]{background:#29d3e8;height:2px;}
[data-baseweb="tab-border"]{background:#1c2a44;}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:12px;background:var(--surf);}
[data-testid="stExpander"] summary{color:#c6d4e8;}
[data-testid="stExpander"] summary svg{fill:#8fa3bf;}
[data-testid="stAlert"]{background:#0f1a2e;border:1px solid #24365a;color:#cfe0f4;border-radius:12px;}
[data-testid="stToast"]{background:#0f1a2e;color:#e8eef8;border:1px solid #155e75;}
[data-testid="stImage"] img{border-radius:12px;border:1px solid var(--line);}
[data-testid="stProgress"] div[role="progressbar"]{background:#16233c;}
[data-testid="stProgress"] div[role="progressbar"] > div{background:linear-gradient(90deg,#29d3e8,#3f8cff)!important;}
[data-testid="stBaseButton-secondary"], .stButton>button, .stDownloadButton>button{
  background:#101a2e;border:1px solid #2a3d63;color:#dbe6f5;border-radius:10px;
  font-weight:600;font-family:var(--disp);transition:all .18s ease;}
[data-testid="stBaseButton-secondary"]:hover, .stButton>button:hover, .stDownloadButton>button:hover{
  border-color:#29d3e8;color:#7ee7f5;box-shadow:0 0 14px rgba(41,211,232,.28);transform:translateY(-1px);}
[data-testid="stBaseButton-primary"], .stButton>button[kind="primary"]{
  background:linear-gradient(120deg,#29d3e8,#3f8cff)!important;border:none!important;color:#04121a!important;
  font-weight:700!important;border-radius:10px;box-shadow:0 4px 18px rgba(41,150,220,.35);}
[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.12);transform:translateY(-1px);}
button:disabled{opacity:.4!important;}

/* ------- custom components ------- */
.rr-head{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;
  padding:14px 18px;margin-bottom:14px;border:1px solid var(--line);border-radius:16px;
  background:linear-gradient(120deg,rgba(17,28,48,.92),rgba(10,16,30,.88));
  box-shadow:0 10px 40px rgba(0,0,0,.35);position:sticky;top:6px;z-index:40;backdrop-filter:blur(8px);}
.rr-brand{display:flex;align-items:center;gap:13px;}
.rr-word{font-weight:700;font-size:1.45rem;letter-spacing:.06em;color:var(--text);line-height:1;}
.rr-word b{color:var(--cyan);}
.rr-sub{font-family:var(--mono);font-size:.62rem;letter-spacing:.22em;color:var(--mut);margin-top:4px;}
.rr-headright{display:flex;align-items:center;gap:10px;flex-wrap:wrap;}
.rr-chip{display:inline-flex;align-items:center;gap:6px;font-family:var(--mono);font-size:.66rem;
  letter-spacing:.06em;color:#cfe0f4;background:#0f1a2e;border:1px solid #24365a;border-radius:999px;padding:5px 11px;}
.rr-chip.live{border-color:#155e75;color:#7ee7f5;}
.rr-dot{width:7px;height:7px;border-radius:50%;background:var(--cyan);animation:rrPulse 1.6s ease-in-out infinite;}
.rr-radar{width:30px;height:30px;border-radius:50%;border:1px solid #155e75;position:relative;overflow:hidden;flex:none;
  background:radial-gradient(circle,#0a1a2c 30%,#071018 70%);}
.rr-radar::before{content:'';position:absolute;inset:0;border-radius:50%;
  background:conic-gradient(from 0deg,rgba(41,211,232,0) 0deg,rgba(41,211,232,.65) 42deg,transparent 62deg);
  animation:rrSpin 3.2s linear infinite;}
.rr-radar::after{content:'';position:absolute;left:50%;top:50%;width:4px;height:4px;margin:-2px;border-radius:50%;background:var(--cyan);}
.rr-sec{font-family:var(--mono);font-size:.62rem;letter-spacing:.26em;color:var(--mut);
  margin:18px 0 8px;display:flex;align-items:center;gap:8px;}
.rr-sec::after{content:'';flex:1;height:1px;background:linear-gradient(90deg,var(--line),transparent);}
.rr-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(158px,1fr));gap:10px;margin:6px 0 14px;}
.rr-kpi{border:1px solid var(--line);border-radius:14px;padding:12px 14px;background:linear-gradient(160deg,#101a2e,#0b1322);
  position:relative;overflow:hidden;}
.rr-kpi::before{content:'';position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--kc,#29d3e8);}
.rr-kpi .l{font-family:var(--mono);font-size:.6rem;letter-spacing:.18em;color:var(--mut);}
.rr-kpi .v{font-size:1.5rem;font-weight:700;color:var(--text);line-height:1.15;margin-top:3px;}
.rr-kpi .s{font-family:var(--mono);font-size:.62rem;color:var(--mut);margin-top:3px;}
.rr-kpi img{margin-top:5px;width:100%;height:26px;object-fit:cover;border:none!important;border-radius:4px!important;}
.rr-steps{display:flex;align-items:stretch;gap:0;border:1px solid var(--line);border-radius:14px;
  background:var(--surf);padding:10px 14px;flex-wrap:wrap;}
.rr-step{display:flex;align-items:center;gap:9px;padding:4px 10px;flex:1;min-width:120px;}
.rr-step .n{width:26px;height:26px;border-radius:8px;display:flex;align-items:center;justify-content:center;
  font-family:var(--mono);font-size:.68rem;font-weight:600;border:1px solid #2a3d63;color:var(--mut);flex:none;}
.rr-step .t{font-family:var(--mono);font-size:.64rem;letter-spacing:.1em;color:var(--mut);}
.rr-step .ms{font-family:var(--mono);font-size:.58rem;color:#5f7392;}
.rr-step.done .n{border-color:var(--sc);color:var(--sc);background:rgba(41,211,232,.06);}
.rr-step.done .t{color:#cfe0f4;}
.rr-step.active .n{border-color:var(--amber);color:var(--amber);animation:rrPulse 1s ease-in-out infinite;}
.rr-step.active .t{color:var(--amber);}
.rr-log{font-family:var(--mono);font-size:.68rem;line-height:1.75;background:#080e1a;border:1px solid var(--line);
  border-radius:12px;padding:10px 14px;max-height:230px;overflow-y:auto;color:#b9c8de;}
.rr-log .tag{font-weight:600;letter-spacing:.05em;}
.rr-note{border:1px solid #24365a;border-left:3px solid var(--nc,#29d3e8);border-radius:10px;
  background:#0e1728;padding:10px 13px;font-size:.8rem;color:#cfe0f4;margin:8px 0;}
.rr-card{border:1px solid var(--line);border-radius:14px;background:var(--surf);padding:14px 16px;}
.rr-sev{display:inline-flex;align-items:center;gap:5px;font-family:var(--mono);font-size:.62rem;font-weight:600;
  letter-spacing:.08em;padding:3px 9px;border-radius:999px;border:1px solid;}
.rr-bar{height:6px;border-radius:4px;background:#16233c;overflow:hidden;min-width:56px;}
.rr-bar>div{height:100%;border-radius:4px;}
.rr-tablewrap{overflow-x:auto;border:1px solid var(--line);border-radius:12px;background:var(--surf);}
table.rr-table{width:100%;border-collapse:collapse;font-size:.78rem;}
.rr-table th{font-family:var(--mono);font-size:.58rem;letter-spacing:.16em;color:var(--mut);text-align:left;
  padding:9px 12px;border-bottom:1px solid var(--line);background:#0b1322;white-space:nowrap;}
.rr-table td{padding:8px 12px;border-bottom:1px solid #16233c;color:#d6e1f2;vertical-align:middle;white-space:nowrap;}
.rr-table tr:last-child td{border-bottom:none;}
.rr-table tr:hover td{background:#101c31;}
.rr-table tr.dim td{opacity:.45;}
.rr-addr{border:1px solid transparent;border-radius:12px;padding:8px 12px;background:#0d1728;}
.rr-addr.sel{border-color:#155e75;background:#0e1e30;box-shadow:0 0 12px rgba(41,211,232,.15);}
.rr-addr .a{font-weight:600;font-size:.86rem;color:var(--text);}
.rr-addr .m{font-family:var(--mono);font-size:.6rem;color:var(--mut);margin-top:2px;letter-spacing:.04em;}
.rr-meta{display:grid;grid-template-columns:1fr 1fr;gap:6px 14px;font-family:var(--mono);font-size:.66rem;color:#b9c8de;margin:8px 0;}
.rr-meta b{color:var(--mut);font-weight:500;letter-spacing:.08em;}
.rr-foot{font-family:var(--mono);font-size:.6rem;letter-spacing:.08em;color:#5f7392;text-align:center;margin:26px 0 8px;line-height:1.9;}
.rr-anim{animation:rrFade .65s cubic-bezier(.2,.7,.3,1) both;}
@keyframes rrFade{from{opacity:0;transform:translateY(14px);}to{opacity:1;transform:none;}}
@keyframes rrPulse{0%,100%{opacity:1;}50%{opacity:.35;}}
@keyframes rrSpin{to{transform:rotate(360deg);}}
@media (max-width:780px){
  [data-testid="stHorizontalBlock"]{flex-wrap:wrap!important;gap:.55rem!important;}
  [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{flex:1 1 100%!important;min-width:100%!important;}
  .rr-head{position:static;}
  .rr-word{font-size:1.15rem;}
}
@media (prefers-reduced-motion: reduce){
  .rr-anim,.rr-dot,.rr-radar::before,.rr-step.active .n{animation:none!important;}
}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

# ---------------------------------------------------------------- small utils
def ss(key: str, default: Any) -> Any:
    """Session-state getter with default (non-widget keys only)."""
    if key not in st.session_state:
        st.session_state[key] = default
    return st.session_state[key]

def esc(s: Any) -> str:
    return html_mod.escape(str(s))

def money(v: float) -> str:
    if v >= 1e6: return f"${v/1e6:.2f}M"
    if v >= 1e3: return f"${v/1e3:.0f}K"
    return f"${v:.0f}"

def rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties handled) for Spearman."""
    x = np.asarray(x, float); order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), float); sx = x[order]; i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]: j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r

def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3: return 0.0
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() < 1e-9 or rb.std() < 1e-9: return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])

def b64jpeg(arr: np.ndarray, q: int = 85) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, "JPEG", quality=q)
    return base64.b64encode(buf.getvalue()).decode()

def gauss_blur_f(a: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur for 2-D float arrays.

    Replaces PIL mode-'F' filtering, which Pillow's GaussianBlur does not support
    (raises 'image has wrong mode'). Pure NumPy, deterministic, reflect-padded.
    """
    a = np.asarray(a, dtype=np.float32)
    if sigma <= 0:
        return a.copy()
    r = max(1, int(round(sigma * 3)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    k /= k.sum()
    pad = np.pad(a, ((r, r), (0, 0)), mode="reflect")
    tmp = np.zeros_like(a, dtype=np.float32)
    for i, w in enumerate(k):
        tmp += w * pad[i:i + a.shape[0], :]
    pad = np.pad(tmp, ((0, 0), (r, r)), mode="reflect")
    out = np.zeros_like(a, dtype=np.float32)
    for i, w in enumerate(k):
        out += w * pad[:, i:i + a.shape[1]]
    return out

def blur_alpha_rgba(img: Image.Image, sigma: float) -> Image.Image:
    """Soft shadow blur via L-mode alpha (universally supported by Pillow)."""
    a = img.getchannel("A").filter(ImageFilter.GaussianBlur(sigma))
    out = Image.new("RGBA", img.size, (0, 0, 0, 0))
    out.putalpha(a)
    return out

@st.cache_resource(show_spinner=False)
def get_font(size: int) -> ImageFont.FreeTypeFont:
    cands: List[str] = []
    if MPL_OK:
        try: cands.append(mpl_fm.findfont("DejaVu Sans"))
        except Exception: pass
    cands += ["DejaVuSans.ttf", "arial.ttf", "Arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    for p in cands:
        try: return ImageFont.truetype(p, size)
        except Exception: continue
    return ImageFont.load_default()

def noise_field(w: int, h: int, cell: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.random((max(2, h // cell), max(2, w // cell)))
    img = Image.fromarray((a * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return np.asarray(img, float) / 255.0

def dashed_rect(d: ImageDraw.ImageDraw, box: Tuple[float, float, float, float],
                color: Tuple[int, int, int, int], width: int = 2, dash: int = 7) -> None:
    x0, y0, x1, y1 = box
    for (ax, ay, bx, by) in [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]:
        ln = math.hypot(bx - ax, by - ay); n = max(1, int(ln // dash))
        for i in range(0, n, 2):
            t0, t1 = i / n, min(1.0, (i + 1) / n)
            d.line([(ax + (bx - ax) * t0, ay + (by - ay) * t0),
                    (ax + (bx - ax) * t1, ay + (by - ay) * t1)], fill=color, width=width)

def blob_pts(cx: float, cy: float, r: float, rng: np.random.Generator, n: int = 11) -> List[Tuple[float, float]]:
    pts = []
    for k in range(n):
        ang = 2 * math.pi * k / n
        rr = r * (0.62 + float(rng.random()) * 0.65)
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    return pts

def poly_mask_bbox(poly: List[Tuple[float, float]]) -> Tuple[Tuple[int, int, int, int], Image.Image, List[Tuple[float, float]]]:
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    x0, y0 = int(math.floor(min(xs))), int(math.floor(min(ys)))
    x1, y1 = int(math.ceil(max(xs))) + 1, int(math.ceil(max(ys))) + 1
    m = Image.new("L", (x1 - x0, y1 - y0), 0)
    ImageDraw.Draw(m).polygon([(px - x0, py - y0) for px, py in poly], fill=255)
    return (x0, y0, x1, y1), m, [(px - x0, py - y0) for px, py in poly]

# ---------------------------------------------------------------- data model
@dataclass
class Facet:
    fid: str
    poly: List[Tuple[float, float]]
    orient: str
    material: str
    age_yr: int
    area_px: float
    area_m2: float
    truth_frac: float = 0.0
    truth_class: int = 0
    tarp_truth: bool = False
    score: float = 0.0
    conf: float = 0.9
    tarp_det: bool = False
    impacts: int = 0

@dataclass
class Prop:
    pid: str
    address: str
    claim: str
    cx: float
    cy: float
    house: Tuple[int, int, int, int]
    bbox: Tuple[int, int, int, int]
    drive: Tuple[int, int, int, int]
    lat: float
    lon: float
    insured: int
    lighting: str
    device: str
    zone: str
    repeats: int
    latency: float
    facets: List[Facet] = field(default_factory=list)
    truth_frac: float = 0.0
    truth_class: int = 0

# ---------------------------------------------------------------- scene synthesis
def _draw_car(d: ImageDraw.ImageDraw, x: float, y: float, vert: bool, col: Tuple[int, int, int]) -> None:
    w, h = (13, 27) if vert else (27, 13)
    d.rounded_rectangle([x, y, x + w, y + h], radius=4, fill=col + (255,))
    if vert: d.rectangle([x + 2, y + 5, x + w - 2, y + 10], fill=(20, 24, 32, 255))
    else:    d.rectangle([x + 5, y + 2, x + 10, y + h - 2], fill=(20, 24, 32, 255))

def _draw_tree_canopy(img: Image.Image, x: float, y: float, r: float, rng: np.random.Generator) -> None:
    d = ImageDraw.Draw(img, "RGBA")
    for k, col in enumerate([(42, 76, 34), (54, 96, 42), (66, 112, 50)]):
        rr = r * (1 - k * 0.22); ox, oy = -k * r * 0.12, -k * r * 0.14
        d.ellipse([x - rr + ox, y - rr + oy, x + rr + ox, y + rr + oy], fill=col + (255,))
    for _ in range(6):
        px, py = x + float(rng.uniform(-r, r)) * .6, y + float(rng.uniform(-r, r)) * .6
        d.point((px, py), fill=(90, 140, 66, 255))

def _roof_facets(x: float, y: float, w: float, h: float, rng: np.random.Generator
                 ) -> List[Tuple[List[Tuple[float, float]], str]]:
    """Return (polygon, orientation) facets for a gable or hip roof."""
    out: List[Tuple[List[Tuple[float, float]], str]] = []
    hip = rng.random() < 0.55
    horiz = w >= h if hip else (rng.random() < 0.5)
    if not hip:
        if horiz:
            out.append(([(x, y), (x + w, y), (x + w, y + h / 2), (x, y + h / 2)], "N"))
            out.append(([(x, y + h / 2), (x + w, y + h / 2), (x + w, y + h), (x, y + h)], "S"))
        else:
            out.append(([(x, y), (x + w / 2, y), (x + w / 2, y + h), (x, y + h)], "W"))
            out.append(([(x + w / 2, y), (x + w, y), (x + w, y + h), (x + w / 2, y + h)], "E"))
    else:
        if horiz:
            r0 = (x + w * 0.3, y + h / 2); r1 = (x + w * 0.7, y + h / 2)
            out.append(([(x, y), (x + w, y), r1, r0], "N"))
            out.append(([(x, y + h), (x + w, y + h), r1, r0], "S"))
            out.append(([(x, y), (x, y + h), r0], "W"))
            out.append(([(x + w, y), (x + w, y + h), r1], "E"))
        else:
            r0 = (x + w / 2, y + h * 0.3); r1 = (x + w / 2, y + h * 0.7)
            out.append(([(x, y), (x + w, y), r1, r0], "W"))
            out.append(([(x, y + h), (x + w, y + h), r1, r0], "E"))
            out.append(([(x, y), (x, y + h), r0], "N"))
            out.append(([(x + w, y), (x + w, y + h), r1], "S"))
    return out

SHADE = {"N": 1.07, "S": 0.85, "W": 1.13, "E": 0.80}

def _render_facet(img: Image.Image, poly: List[Tuple[float, float]], base: Tuple[int, int, int],
                  orient: str, age: int, rng: np.random.Generator) -> None:
    box, mask, local = poly_mask_bbox(poly)
    x0, y0, x1, y1 = box
    sh = SHADE[orient]
    col = tuple(int(min(255, c * sh)) for c in base)
    region = np.asarray(img.crop(box)).astype(np.int16).copy()
    m = np.asarray(mask) > 0
    grain = rng.normal(0, 3.0 + age * 0.45, region.shape[:2])
    for c in range(3):
        ch = region[..., c]; ch[m] = np.clip(col[c] + grain[m], 0, 255); region[..., c] = ch
    patch = Image.fromarray(region.astype(np.uint8))
    dp = ImageDraw.Draw(patch, "RGBA")
    for yy in range(0, y1 - y0, 6):                       # shingle courses
        dp.line([(0, yy), (x1 - x0, yy)], fill=(0, 0, 0, 22), width=1)
    dp.line(local + [local[0]], fill=(24, 21, 18, 170), width=2)
    if rng.random() < 0.7:                                # vent
        cx = float(np.mean([p[0] for p in local])); cy = float(np.mean([p[1] for p in local]))
        dp.rectangle([cx - 3, cy - 3, cx + 3, cy + 3], fill=(40, 40, 46, 255))
    patch.putalpha(mask)
    img.paste(patch, (x0, y0), patch)

def _apply_damage(post: Image.Image, f: Facet, cls: int, frac: float,
                  rng: np.random.Generator, force_tarp: bool = False) -> None:
    if cls <= 0 or frac <= 0.005: return
    box, mask, local = poly_mask_bbox(f.poly)
    x0, y0, x1, y1 = box
    layer = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    xs = [p[0] for p in local]; ys = [p[1] for p in local]
    lx0, ly0, lx1, ly1 = min(xs), min(ys), max(xs), max(ys)
    # granule-loss wash
    d.polygon(local, fill=(216, 198, 158, int(min(200, frac * 70))))
    # hail impact speckle
    n = int(frac * f.area_px / 13) + cls * 5
    for _ in range(n):
        px = float(rng.uniform(lx0, lx1)); py = float(rng.uniform(ly0, ly1))
        r = float(rng.uniform(1.3, 2.6))
        d.ellipse([px - r - 1, py - r - 1, px + r + 1, py + r + 1], fill=(205, 195, 175, 80))
        d.ellipse([px - r, py - r, px + r, py + r], fill=(35, 30, 26, 230))
    # shingle-loss patches / exposed deck
    if cls >= 2:
        k = cls
        pr = math.sqrt(max(20.0, f.area_px * frac * 0.5 / (k * math.pi)))
        for _ in range(k):
            cx = float(rng.uniform(lx0 + pr * .4, lx1 - pr * .4))
            cy = float(rng.uniform(ly0 + pr * .4, ly1 - pr * .4))
            pts = blob_pts(cx, cy, pr, rng)
            fill = (216, 198, 158, 255) if cls == 3 else (185, 160, 119, 255)
            d.polygon(pts, fill=fill, outline=(90, 74, 55, 255))
            for s in range(3):
                yy = cy - pr * .5 + s * pr * .5
                d.line([(cx - pr * .6, yy), (cx + pr * .6, yy)], fill=(160, 140, 105, 160), width=1)
    # emergency blue tarp
    if cls == 3 and (rng.random() < 0.6 or force_tarp):
        f.tarp_truth = True
        tw = (lx1 - lx0) * 0.62; th = (ly1 - ly0) * 0.6
        cx = (lx0 + lx1) / 2; cy = (ly0 + ly1) / 2
        ang = float(rng.uniform(-0.12, 0.12))
        pts = []
        for sx, sy in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            px, py = sx * tw / 2, sy * th / 2
            pts.append((cx + px * math.cos(ang) - py * math.sin(ang),
                        cy + px * math.sin(ang) + py * math.cos(ang)))
        d.polygon(pts, fill=(46, 111, 224, 255), outline=(25, 70, 160, 255))
        for s in range(1, 4):
            t = s / 4
            d.line([(pts[0][0] + (pts[1][0] - pts[0][0]) * t, pts[0][1] + (pts[1][1] - pts[0][1]) * t),
                    (pts[3][0] + (pts[2][0] - pts[3][0]) * t, pts[3][1] + (pts[2][1] - pts[3][1]) * t)],
                   fill=(110, 160, 240, 200), width=1)
        for px, py in pts:
            d.ellipse([px - 2.5, py - 2.5, px + 2.5, py + 2.5], fill=(225, 228, 232, 255))
    layer.putalpha(ImageChops.multiply(layer.getchannel("A"), mask))
    crop = post.crop(box).convert("RGBA")
    post.paste(Image.alpha_composite(crop, layer).convert("RGB"), (x0, y0))

@st.cache_resource(show_spinner=False)
def build_scene(storm_idx: int, seed: int) -> Dict[str, Any]:
    """Generate the seeded synthetic neighbourhood, damage, change heat-map and ground truth.
    Returned dict is treated as READ-ONLY (corrections live in session state)."""
    t0 = time.perf_counter()
    storm = STORMS[storm_idx]
    rng = np.random.default_rng(seed)
    W, H = SCENE_W, SCENE_H

    # --- terrain
    n1 = noise_field(W, H, 90, rng); n2 = noise_field(W, H, 22, rng)
    lawn_a = np.array([74, 112, 56]); lawn_b = np.array([104, 122, 66])
    terr = lawn_a[None, None, :] * (1 - n1[..., None]) + lawn_b[None, None, :] * n1[..., None]
    terr += (n2[..., None] - 0.5) * 16
    img = Image.fromarray(terr.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img, "RGBA")

    # --- roads
    roads_h = [380, 760]; roads_v = [560, 1180]
    for y in roads_h:
        d.rectangle([0, y - 34, W, y + 34], fill=(56, 62, 71, 255))
        d.rectangle([0, y - 38, W, y - 34], fill=(139, 144, 153, 255))
        d.rectangle([0, y + 34, W, y + 38], fill=(139, 144, 153, 255))
        for x in range(20, W, 46): d.line([(x, y), (x + 24, y)], fill=(201, 180, 88, 200), width=3)
    for x in roads_v:
        d.rectangle([x - 30, 0, x + 30, H], fill=(56, 62, 71, 255))
        d.rectangle([x - 34, 0, x - 30, H], fill=(139, 144, 153, 255))
        d.rectangle([x + 30, 0, x + 34, H], fill=(139, 144, 153, 255))
        for y in range(20, H, 46): d.line([(x, y), (x, y + 24)], fill=(201, 180, 88, 200), width=3)

    # --- house layout
    blocks = []
    for (by0, by1) in [(70, 330), (450, 700), (830, 1050)]:
        for (bx0, bx1) in [(70, 510), (630, 1130), (1250, 1610)]:
            blocks.append((bx0, by0, bx1, by1))
    counts = [2, 2, 1, 2, 1, 2, 1, 2, 1]
    houses: List[Tuple[int, int, int, int]] = []
    for (bx0, by0, bx1, by1), cnt in zip(blocks, counts):
        for k in range(cnt):
            hw = int(rng.integers(118, 168)); hh = int(rng.integers(88, 126))
            if cnt == 2:
                hx = bx0 + 14 + k * ((bx1 - bx0) // 2)
                hx = int(min(hx, bx1 - hw - 10))
            else:
                hx = int((bx0 + bx1) / 2 - hw / 2 + rng.integers(-24, 24))
            hy = int((by0 + by1) / 2 - hh / 2 + rng.integers(-22, 22))
            houses.append((hx, hy, hw, hh))
    houses = houses[:14]

    # driveways to nearest horizontal road
    drives = []
    for (hx, hy, hw, hh) in houses:
        dx = hx + hw - 26
        road_y = min(roads_h, key=lambda ry: abs((hy + hh / 2) - ry))
        if road_y > hy: dy0, dy1 = hy + hh, road_y - 34
        else:           dy0, dy1 = road_y + 34, hy
        drives.append((dx, dy0, 16, max(6, dy1 - dy0)))
        d.rectangle([dx, dy0, dx + 16, dy1], fill=(154, 160, 168, 255))

    # pools
    for pi in [2, 9]:
        hx, hy, hw, hh = houses[pi % len(houses)]
        px, py = hx - 46, hy + hh + 12
        if 0 < px < W - 60 and 0 < py < H - 40:
            d.rounded_rectangle([px, py, px + 40, py + 24], radius=8, fill=(226, 230, 234, 255))
            d.rounded_rectangle([px + 3, py + 3, px + 37, py + 21], radius=6, fill=(47, 168, 201, 255))

    # tree placement (canopies drawn after houses; shadows composited underneath)
    trees: List[Tuple[float, float, float]] = []
    for _ in range(52):
        tx, ty = float(rng.uniform(30, W - 30)), float(rng.uniform(30, H - 30))
        if any(abs(ty - ry) < 48 for ry in roads_h) or any(abs(tx - rx) < 44 for rx in roads_v): continue
        if any(hx - 16 < tx < hx + hw + 16 and hy - 16 < ty < hy + hh + 16 for hx, hy, hw, hh in houses): continue
        trees.append((tx, ty, float(rng.uniform(10, 21))))

    # shadows layer (houses + trees), blurred via safe L-mode alpha pass
    shadows = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ds = ImageDraw.Draw(shadows)
    for (hx, hy, hw, hh) in houses:
        ds.polygon([(hx + 13, hy + 15), (hx + hw + 13, hy + 15),
                    (hx + hw + 13, hy + hh + 15), (hx + 13, hy + hh + 15)], fill=(0, 0, 0, 72))
    for (tx, ty, r) in trees:
        ds.ellipse([tx - r + 9, ty - r + 11, tx + r + 9, ty + r + 11], fill=(0, 0, 0, 62))
    img = Image.alpha_composite(img.convert("RGBA"), blur_alpha_rgba(shadows, 2.5)).convert("RGB")
    d = ImageDraw.Draw(img, "RGBA")

    # roofs + facet records
    used_addr = set(); props: List[Prop] = []
    cls_pool = list(storm["pool"]); random.Random(seed).shuffle(cls_pool)
    for i, (hx, hy, hw, hh) in enumerate(houses):
        mat, base = MATERIALS[int(rng.integers(0, len(MATERIALS)))]
        age = int(rng.integers(4, 28))
        facets: List[Facet] = []
        for j, (poly, orient) in enumerate(_roof_facets(hx, hy, hw, hh, rng)):
            box, mask, _ = poly_mask_bbox(poly)
            area_px = float(np.asarray(mask).sum() / 255.0)
            facets.append(Facet(fid=f"F{j+1}", poly=poly, orient=orient, material=mat,
                                age_yr=age, area_px=area_px, area_m2=round(area_px * GSD_M ** 2, 1)))
            _render_facet(img, poly, base, orient, age, rng)
        d.rectangle([hx - 1, hy - 1, hx + hw + 1, hy + hh + 1], outline=(28, 25, 22, 190), width=1)
        num = int(rng.integers(100, 9999))
        street = STREETS[(i + seed) % len(STREETS)]
        addr = f"{num} {street}, {storm['city']}, {storm['state']}"
        while addr in used_addr:
            num = int(rng.integers(100, 9999)); addr = f"{num} {street}, {storm['city']}, {storm['state']}"
        used_addr.add(addr)
        cx, cy = hx + hw / 2, hy + hh / 2
        zone = ("N" if cy < H / 2 else "S") + ("W" if cx < W / 2 else "E")
        pad = 62
        bx0, by0, bx1, by1 = hx - pad, hy - pad, hx + hw + pad, hy + hh + pad
        bw, bh = bx1 - bx0, by1 - by0
        if bw / bh > 1.5:
            nh = bw / 1.5; cyb = (by0 + by1) / 2; by0, by1 = cyb - nh / 2, cyb + nh / 2
        else:
            nw = bh * 1.5; cxb = (bx0 + bx1) / 2; bx0, bx1 = cxb - nw / 2, cxb + nw / 2
        bw, bh = bx1 - bx0, by1 - by0
        bx0 = max(0, min(W - bw, bx0)); by0 = max(0, min(H - bh, by0))
        bx1, by1 = bx0 + bw, by0 + bh
        props.append(Prop(
            pid=f"P{i+1:02d}", address=addr, claim=f"CLM-26-{4100 + i*7 + seed % 97}",
            cx=cx, cy=cy, house=(hx, hy, hw, hh),
            bbox=(int(bx0), int(by0), int(bx1), int(by1)), drive=drives[i],
            lat=round(storm["lat"] + (cy / H - .5) * 0.018, 5),
            lon=round(storm["lon"] + (cx / W - .5) * 0.024, 5),
            insured=int(rng.integers(280, 650)) * 1000,
            lighting="overcast" if rng.random() < 0.4 else "clear",
            device="fixed-wing" if rng.random() < 0.5 else "UAV-95",
            zone=zone, repeats=0, latency=round(1.35 + float(rng.random()) * 0.85, 2),
            facets=facets))

    # tree canopies + cars
    for (tx, ty, r) in trees:
        _draw_tree_canopy(img, tx, ty, r, rng)
    d = ImageDraw.Draw(img, "RGBA")
    car_cols = [(200, 204, 212), (58, 74, 99), (122, 47, 53), (32, 36, 44)]
    for i in [0, 3, 6, 10, 12]:
        dx, dy, dw, dh = drives[i % len(drives)]
        _draw_car(d, dx + 1, dy + max(2, dh - 32), True, car_cols[i % 4])
    for k, ry in enumerate(roads_h):
        _draw_car(d, 240 + k * 520, ry + 12, False, car_cols[(k + 1) % 4])

    # --- damage assignment (ground truth)
    for i, p in enumerate(props):
        cls = cls_pool[i % len(cls_pool)]
        windward = [f for f in p.facets if f.orient in ("W", "N")] or p.facets
        primary = windward[int(rng.integers(0, len(windward)))]
        targets = [(primary, cls)]
        if cls >= 2 and len(p.facets) > 1:
            others = [f for f in p.facets if f is not primary]
            targets.append((others[int(rng.integers(0, len(others)))], cls - 1))
        for f, c in targets:
            frac = {0: float(rng.uniform(0, 0.012)), 1: float(rng.uniform(0.04, 0.10)),
                    2: float(rng.uniform(0.14, 0.26)), 3: float(rng.uniform(0.32, 0.50))}[c]
            f.truth_class = c; f.truth_frac = frac
        p.truth_class = max(f.truth_class for f in p.facets)
        p.truth_frac = max(f.truth_frac for f in p.facets)

    # --- post-event image
    post = img.copy()
    any_tarp = False
    for p in props:
        for f in p.facets:
            force = (p.truth_class == 3 and not any_tarp and f.truth_class == 3)
            _apply_damage(post, f, f.truth_class, f.truth_frac, rng, force_tarp=force)
            if f.tarp_truth: any_tarp = True
            if f.truth_class >= 1:
                f.impacts = int(f.truth_frac * f.area_px / 13 * float(rng.uniform(0.85, 1.15))) + f.truth_class * 5
        if p.truth_class == 3:                      # debris on lawn
            hx, hy, hw, hh = p.house
            dp = ImageDraw.Draw(post, "RGBA")
            for _ in range(22):
                px = hx + float(rng.uniform(-34, hw + 34)); py = hy + float(rng.uniform(-30, hh + 34))
                if hx < px < hx + hw and hy < py < hy + hh: continue
                dp.ellipse([px, py, px + 2.4, py + 2.4], fill=(120, 108, 90, 220))
    # nuisance change: extra vehicle post-event (gated out by facet mask)
    dx, dy, dw, dh = drives[min(5, len(drives) - 1)]
    _draw_car(ImageDraw.Draw(post, "RGBA"), dx + 1, dy + 4, True, (150, 60, 60))

    # --- illumination: warm pre, cool overcast post
    pre_arr = np.asarray(img, float) * np.array([1.045, 1.01, 0.95])[None, None, :]
    pre = pre_arr.clip(0, 255).astype(np.uint8)
    post_cool = (np.asarray(post, float) * np.array([0.86, 0.885, 0.945])[None, None, :] + 4).clip(0, 255)

    # --- histogram match post -> pre per channel, then genuine change math
    matched = np.empty_like(post_cool)
    for c in range(3):
        mr, sr = pre_arr[..., c].mean(), max(1e-3, pre_arr[..., c].std())
        mp, sp = post_cool[..., c].mean(), max(1e-3, post_cool[..., c].std())
        matched[..., c] = (post_cool[..., c] - mp) * (sr / sp) + mr
    matched = matched.clip(0, 255)
    diff = np.abs(matched - pre_arr).mean(axis=2).astype(np.float32)
    raw = gauss_blur_f(diff, 3.5)                     # NumPy blur — no PIL mode constraints
    heat = np.clip((raw - 3.0) / 38.0, 0, 1).astype(np.float32)

    # --- per-facet predictions from actual pixels
    m8 = matched.astype(np.uint8)
    for p in props:
        for f in p.facets:
            box, mask, _ = poly_mask_bbox(f.poly)
            x0, y0, x1, y1 = box
            m = np.asarray(mask) > 0
            s_raw = float(raw[y0:y1, x0:x1][m].mean()) if m.any() else 0.0
            f.score = float(np.clip((s_raw - 2.0) / 40.0 + rng.normal(0, 0.022), 0, 1))
            crop = m8[y0:y1, x0:x1].astype(np.int16)
            blue = (crop[..., 2] > crop[..., 0] + 25) & (crop[..., 2] > crop[..., 1] + 12) & (crop[..., 2] > 85)
            f.tarp_det = bool((blue & m).sum() / max(1.0, m.sum()) > 0.04)
            margin = min(abs(f.score - b) for b in CLASS_B)
            f.conf = float(np.clip(0.56 + 2.6 * margin + rng.normal(0, 0.05), 0.52, 0.985))
            if f.tarp_det: f.conf = max(f.conf, 0.93)
    # guarantee a human-review queue
    allf = [f for p in props for f in p.facets]
    low = [f for f in allf if f.conf < 0.70]
    if len(low) < 2:
        for f in sorted(allf, key=lambda z: min(abs(z.score - b) for b in CLASS_B))[:2]:
            f.conf = 0.58
    # fraud pattern seed
    mids = [p for p in props if p.truth_class == 2] or props
    mids[seed % len(mids)].repeats = 3

    post_disp = post_cool.clip(0, 255).astype(np.uint8)
    small = np.asarray(Image.fromarray(post_disp).resize((1200, 800), Image.LANCZOS))
    meta = dict(gens_ms=(time.perf_counter() - t0) * 1000,
                facets=len(allf), tarps=sum(f.tarp_truth for f in allf),
                parcels=len(props))
    return dict(pre=pre, post=post_disp, heat=heat, props=props, meta=meta,
                post_small_b64=b64jpeg(small, 72), storm_idx=storm_idx, seed=seed)

# ---------------------------------------------------------------- predictions / metrics
def base_cls(f: Facet) -> int:
    if f.tarp_det: return 3
    if f.score >= CLASS_B[2]: return 3
    if f.score >= CLASS_B[1]: return 2
    if f.score >= CLASS_B[0]: return 1
    return 0

def eff_views(scene: Dict[str, Any], tau: float, ov: Dict[str, Dict[str, Any]]
              ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Effective (human-corrected) facet views + property rollups."""
    views: Dict[str, Dict[str, Any]] = {}
    rolls: Dict[str, Dict[str, Any]] = {}
    for p in scene["props"]:
        pos_classes: List[int] = []; review = acc = corr = 0
        for f in p.facets:
            key = f"{p.pid}:{f.fid}"
            o = ov.get(key)
            cls = int(o["cls"]) if o else base_cls(f)
            conf = float(o["conf"]) if o else f.conf
            status = o["status"] if o else ("review" if f.conf < 0.70 else "auto")
            if o and status == "corrected":
                positive = cls >= 1
            else:
                positive = (cls >= 1 and f.score >= tau) or f.tarp_det
            dim = (not positive) and cls >= 1 and not (o and status == "corrected")
            views[key] = dict(key=key, pid=p.pid, fid=f.fid, f=f, cls=cls, conf=conf,
                              status=status, positive=positive, dim=dim,
                              score=f.score, tarp=f.tarp_det, truth=f.truth_class)
            if positive: pos_classes.append(cls)
            review += status == "review"; acc += status == "accepted"; corr += status == "corrected"
        pred = max(pos_classes) if pos_classes else 0
        rolls[p.pid] = dict(pred=pred, flagged=pred >= 1,
                            estimate=int(p.insured * [0, .03, .11, .28][pred]),
                            review=review, accepted=acc, corrected=corr,
                            score=max(f.score for f in p.facets),
                            conf=max(p.facets, key=lambda z: z.score).conf)
    return views, rolls

def compute_metrics(scene: Dict[str, Any], views: Dict[str, Dict[str, Any]],
                    rolls: Dict[str, Dict[str, Any]], tau: float) -> Dict[str, Any]:
    tp = fp = fn = tn = 0
    confs: List[float] = []; correct: List[int] = []
    cm = np.zeros((4, 4), int)
    slice_acc: Dict[str, Dict[str, List[int]]] = {}
    pmap = {p.pid: p for p in scene["props"]}
    for v in views.values():
        truth_pos = v["truth"] >= 1; pred_pos = v["positive"]
        tp += truth_pos and pred_pos; fp += (not truth_pos) and pred_pos
        fn += truth_pos and (not pred_pos); tn += (not truth_pos) and (not pred_pos)
        confs.append(v["conf"]); correct.append(int(v["cls"] == v["truth"]))
        cm[v["cls"], v["truth"]] += 1
        p = pmap[v["pid"]]
        for stype, sval in [("lighting", p.lighting), ("device", p.device), ("zone", p.zone)]:
            k = f"{stype}:{sval}"
            slice_acc.setdefault(k, {"tp": [], "fp": [], "fn": []})
            slice_acc[k]["tp"].append(int(truth_pos and pred_pos))
            slice_acc[k]["fp"].append(int((not truth_pos) and pred_pos))
            slice_acc[k]["fn"].append(int(truth_pos and not pred_pos))
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    fpr = fp / max(1, fp + tn)
    ps = np.array([rolls[p.pid]["score"] for p in scene["props"]])
    pt = np.array([p.truth_frac for p in scene["props"]])
    rho = spearman(ps, pt)
    confs = np.array(confs); correct = np.array(correct)
    bins = np.linspace(0.5, 1.0, 11); ece = 0.0; rel_c, rel_a, rel_n = [], [], []
    for i in range(10):
        m = (confs >= bins[i]) & (confs < bins[i + 1] + (1e-9 if i == 9 else 0))
        n = int(m.sum()); rel_c.append((bins[i] + bins[i + 1]) / 2)
        a = float(correct[m].mean()) if n else 0.0
        rel_a.append(a); rel_n.append(n)
        ece += (n / max(1, len(confs))) * abs(a - rel_c[-1])
    slices = []
    for k, dd in sorted(slice_acc.items()):
        s_tp, s_fp, s_fn = sum(dd["tp"]), sum(dd["fp"]), sum(dd["fn"])
        sp = s_tp / max(1, s_tp + s_fp); sr = s_tp / max(1, s_tp + s_fn)
        sf1 = 2 * sp * sr / max(1e-9, sp + sr)
        slices.append(dict(slice=k, n=len(dd["tp"]), f1=sf1, ok=sf1 >= 0.80))
    lats = np.array([p.latency for p in scene["props"]])
    flagged = [p for p in scene["props"] if rolls[p.pid]["flagged"]]
    return dict(f1=f1, prec=prec, rec=rec, fpr=fpr, rho=rho, ece=ece, cm=cm,
                rel_c=rel_c, rel_a=rel_a, rel_n=rel_n, slices=slices,
                tp=tp, fp=fp, fn=fn, tn=tn,
                triage_med=float(np.median(lats)), triage_p95=float(np.percentile(lats, 95)),
                exposure=sum(rolls[p.pid]["estimate"] for p in flagged),
                flagged_n=len(flagged), facet_n=len(views),
                review=[v for v in views.values() if v["status"] == "review"],
                al_count=sum(1 for v in views.values() if v["status"] == "corrected"))

def sweep_curves(scene: Dict[str, Any], ov: Dict[str, Dict[str, Any]]
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    taus = np.linspace(0.02, 0.60, 45)
    scores, bclses, truths, tarps, force_pos, force_neg = [], [], [], [], [], []
    for p in scene["props"]:
        for f in p.facets:
            o = ov.get(f"{p.pid}:{f.fid}")
            scores.append(f.score); bclses.append(base_cls(f)); truths.append(f.truth_class >= 1)
            tarps.append(f.tarp_det)
            force_pos.append(bool(o and o["status"] == "corrected" and o["cls"] >= 1))
            force_neg.append(bool(o and o["status"] == "corrected" and o["cls"] == 0))
    s = np.array(scores); bc = np.array(bclses); tr = np.array(truths)
    tp_ = np.array(tarps); fp_ = np.array(force_pos); fn_ = np.array(force_neg)
    f1s, precs, recs = [], [], []
    for t in taus:
        pred = (((s >= t) & (bc >= 1)) | tp_ | fp_) & ~fn_
        tp = int((pred & tr).sum()); fp = int((pred & ~tr).sum()); fn = int((~pred & tr).sum())
        pr = tp / max(1, tp + fp); rc = tp / max(1, tp + fn)
        f1s.append(2 * pr * rc / max(1e-9, pr + rc)); precs.append(pr); recs.append(rc)
    return taus, np.array(f1s), np.array(precs), np.array(recs)

# ---------------------------------------------------------------- tile rendering
def render_tiles(scene: Dict[str, Any], p: Prop, views: Dict[str, Dict[str, Any]],
                 qw: int, show_mask: bool, show_outline: bool, show_heat: bool,
                 show_box: bool, show_label: bool, heat_int: float, mask_op: float,
                 tau: float) -> Dict[str, np.ndarray]:
    qh = qw * 2 // 3
    x0, y0, x1, y1 = p.bbox
    pre = np.asarray(Image.fromarray(scene["pre"][y0:y1, x0:x1]).resize((qw, qh), Image.LANCZOS))
    post = np.asarray(Image.fromarray(scene["post"][y0:y1, x0:x1]).resize((qw, qh), Image.LANCZOS))
    hc = scene["heat"][y0:y1, x0:x1]
    h = np.asarray(Image.fromarray((hc * 255).astype(np.uint8)).resize((qw, qh), Image.LANCZOS), float) / 255.0
    sx, sy = qw / (x1 - x0), qh / (y1 - y0)
    font = get_font(max(11, qw // 64)); fonts = get_font(max(9, qw // 84))

    heat_rgba = HEAT_LUT[(h * 255).clip(0, 255).astype(np.uint8)].copy()
    heat_rgba[..., 3] = (heat_rgba[..., 3].astype(float) * heat_int).clip(0, 255).astype(np.uint8)
    base = Image.fromarray(post).convert("RGBA")
    if show_heat:
        base = Image.alpha_composite(base, Image.fromarray(heat_rgba))
    layer = Image.new("RGBA", (qw, qh), (0, 0, 0, 0))
    dl = ImageDraw.Draw(layer)
    for f in p.facets:
        v = views[f"{p.pid}:{f.fid}"]
        pts = [((px - x0) * sx, (py - y0) * sy) for px, py in f.poly]
        rgb = SEV_RGB[v["cls"]]
        if show_mask:
            a = int(mask_op * (0.55 if v["cls"] == 0 else 1.15))
            dl.polygon(pts, fill=rgb + (a,))
        if show_outline:
            dl.line(pts + [pts[0]], fill=rgb + (235,), width=max(2, qw // 480))
        if show_box and v["positive"]:
            xs = [q[0] for q in pts]; ys = [q[1] for q in pts]
            bb = (min(xs) - 5, min(ys) - 5, max(xs) + 5, max(ys) + 5)
            dashed_rect(dl, bb, (41, 211, 232, 230), width=2, dash=8)
            tag = f"Δ {f.score:.2f}"
            tb = dl.textbbox((0, 0), tag, font=fonts)
            tx, ty = bb[0], max(0, bb[1] - (tb[3] - tb[1]) - 9)
            dl.rounded_rectangle([tx, ty, tx + tb[2] - tb[0] + 10, ty + tb[3] - tb[1] + 7],
                                 radius=4, fill=(7, 12, 22, 225), outline=(41, 211, 232, 230))
            dl.text((tx + 5, ty + 3), tag, font=fonts, fill=(126, 231, 245, 255))
        if show_label:
            cx = float(np.mean([q[0] for q in pts])); cy = float(np.mean([q[1] for q in pts]))
            txt = f"{f.fid}·{SEV_SHORT[v['cls']]}"
            tb = dl.textbbox((0, 0), txt, font=font)
            tw, th = tb[2] - tb[0] + 12, tb[3] - tb[1] + 8
            lx = min(max(2, cx - tw / 2), qw - tw - 2); ly = min(max(2, cy - th / 2), qh - th - 2)
            dl.rounded_rectangle([lx, ly, lx + tw, ly + th], radius=6,
                                 fill=(7, 12, 22, 215), outline=rgb + (255,))
            dl.text((lx + 6, ly + 3), txt, font=font, fill=(232, 238, 248, 255))
    post_ov = np.asarray(Image.alpha_composite(base, layer).convert("RGB"))
    dim = (np.asarray(base.convert("RGB"), float) * 0.5).astype(np.uint8)
    heat_full = HEAT_LUT[(h * 255).clip(0, 255).astype(np.uint8)].copy()
    heat_vis = np.asarray(Image.alpha_composite(Image.fromarray(dim).convert("RGBA"),
                                                Image.fromarray(heat_full)).convert("RGB"))
    return dict(pre=pre, post=post, post_ov=post_ov, heat=heat_vis)

# ---------------------------------------------------------------- comparison component
_CMP_CSS = """
*{box-sizing:border-box;margin:0;}
body{background:transparent;font-family:'Space Grotesk','Segoe UI',system-ui,sans-serif;}
#wrap{padding:2px;user-select:none;}
#stage{position:relative;width:100%;max-width:1100px;margin:0 auto;aspect-ratio:3/2;border-radius:14px;
 overflow:hidden;border:1px solid #223252;box-shadow:0 14px 44px rgba(0,0,0,.5);cursor:ew-resize;
 touch-action:none;outline:none;background:#0a1120;}
#stage:focus-visible{border-color:#29d3e8;}
#stage img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;display:block;pointer-events:none;}
#clip{position:absolute;inset:0;width:50%;overflow:hidden;}
#clip img{width:9999px;max-width:none;}
#handle{position:absolute;top:0;bottom:0;left:50%;width:0;border-left:2px solid #29d3e8;
 box-shadow:0 0 16px rgba(41,211,232,.7);}
.grip{position:absolute;top:50%;left:0;transform:translate(-50%,-50%);width:40px;height:40px;border-radius:50%;
 background:rgba(9,15,28,.94);border:2px solid #29d3e8;color:#7ee7f5;display:flex;align-items:center;
 justify-content:center;font-size:13px;letter-spacing:-1px;box-shadow:0 0 18px rgba(41,211,232,.55);}
.tag{position:absolute;top:10px;font-family:'IBM Plex Mono',Consolas,monospace;font-size:10px;letter-spacing:.14em;
 padding:5px 9px;border-radius:6px;background:rgba(7,12,22,.85);pointer-events:none;}
.tag.l{left:10px;color:#9cc3ff;border:1px solid #2b4a7a;}
.tag.r{right:10px;color:#ffd88a;border:1px solid #7a5c1e;}
.hud{position:absolute;left:10px;bottom:10px;font-family:'IBM Plex Mono',Consolas,monospace;font-size:10px;
 color:#b9c8de;background:rgba(7,12,22,.85);border:1px solid #24365a;border-radius:6px;padding:5px 9px;pointer-events:none;}
.legend{position:absolute;right:10px;bottom:10px;display:flex;gap:6px;pointer-events:none;}
.lg{display:flex;align-items:center;gap:4px;font-family:'IBM Plex Mono',Consolas,monospace;font-size:9px;
 color:#cfe0f4;background:rgba(7,12,22,.85);border:1px solid #24365a;border-radius:999px;padding:3px 8px;}
.lg i{width:7px;height:7px;border-radius:50%;display:inline-block;}
.scan{position:absolute;left:0;width:100%;height:110px;pointer-events:none;mix-blend-mode:screen;opacity:.5;
 background:linear-gradient(180deg,transparent,rgba(41,211,232,.10) 45%,rgba(41,211,232,.22) 50%,rgba(41,211,232,.10) 55%,transparent);
 animation:scan 6.5s linear infinite;}
@keyframes scan{0%{top:-22%;}100%{top:112%;}}
#bar{max-width:1100px;margin:6px auto 0;display:flex;justify-content:space-between;gap:10px;
 font-family:'IBM Plex Mono',Consolas,monospace;font-size:10px;color:#8fa3bf;letter-spacing:.08em;padding:0 2px;}
@media (prefers-reduced-motion: reduce){.scan{animation:none;display:none;}}
"""

_CMP_JS = """
const stage=document.getElementById('stage'),wrap=document.getElementById('wrap');
const clip=document.getElementById('clip'),handle=document.getElementById('handle'),
      preImg=document.getElementById('preImg'),read=document.getElementById('read');
let drag=false,touched=false;
function sendH(){try{window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:setFrameHeight',
  height:wrap.offsetHeight+8},'*');}catch(e){}}
function fit(){if(preImg){preImg.style.width=stage.clientWidth+'px';}sendH();}
function setP(p){if(!clip)return;p=Math.max(2,Math.min(98,p));clip.style.width=p+'%';
  if(handle)handle.style.left=p+'%';
  if(read)read.textContent='WIPE '+p.toFixed(0)+'%  ·  PRE \\u25C2 | \\u25B8 POST';}
function fromEvent(e){const r=stage.getBoundingClientRect();setP((e.clientX-r.left)/r.width*100);}
if(clip){
 stage.addEventListener('pointerdown',e=>{drag=true;touched=true;try{stage.setPointerCapture(e.pointerId);}catch(x){}fromEvent(e);});
 stage.addEventListener('pointermove',e=>{if(drag)fromEvent(e);});
 stage.addEventListener('pointerup',()=>{drag=false;});
 stage.addEventListener('pointercancel',()=>{drag=false;});
 stage.addEventListener('dblclick',()=>{touched=true;setP(50);});
 stage.addEventListener('keydown',e=>{const cur=parseFloat(clip.style.width)||50;
   if(e.key==='ArrowLeft'){touched=true;setP(cur-(e.shiftKey?10:2));e.preventDefault();}
   if(e.key==='ArrowRight'){touched=true;setP(cur+(e.shiftKey?10:2));e.preventDefault();}});
 setP(50);
 if(!window.matchMedia('(prefers-reduced-motion: reduce)').matches){
   setTimeout(()=>{let t0=null;const anim=ts=>{if(touched)return;if(!t0)t0=ts;
     const t=(ts-t0)/1400;if(t<1){setP(50+Math.sin(t*Math.PI*2)*7);requestAnimationFrame(anim);}
     else setP(50);};requestAnimationFrame(anim);},500);}
}
try{window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:componentReady',apiVersion:1},'*');}catch(e){}
if(typeof ResizeObserver!=='undefined'){new ResizeObserver(fit).observe(wrap);}
window.addEventListener('resize',fit);window.addEventListener('load',fit);
setTimeout(fit,60);setTimeout(fit,400);fit();
"""

def comparison_component(pre_b64: str, post_b64: str, mode: str, hud: str,
                         pre_lbl: str, post_lbl: str, key: str) -> None:
    legend = "".join(
        f"<span class='lg'><i style='background:{SEV_HEX[i]}'></i>{SEV_SHORT[i]}</span>"
        for i in range(4))
    wipe = mode == "Before / After wipe"
    if wipe:
        body = f"""
<div id="wrap"><div id="stage" tabindex="0">
 <img src="data:image/jpeg;base64,{post_b64}" alt="post-event">
 <div id="clip"><img id="preImg" src="data:image/jpeg;base64,{pre_b64}" alt="pre-event"></div>
 <div class="scan"></div>
 <div id="handle"><div class="grip">◂▸</div></div>
 <div class="tag l">PRE-EVENT · {esc(pre_lbl)}</div><div class="tag r">POST-EVENT · {esc(post_lbl)}</div>
 <div class="hud">{esc(hud)}</div><div class="legend">{legend}</div>
</div><div id="bar"><span id="read">WIPE 50%</span><span>drag · double-click resets · ← → keys</span></div></div>"""
    else:
        lbl = {"Post + evidence": f"POST-EVENT · {esc(post_lbl)}",
               "Change heat-map": "CHANGE EVIDENCE · Δ",
               "Pre-event": f"PRE-EVENT · {esc(pre_lbl)}"}.get(mode, "")
        body = f"""
<div id="wrap"><div id="stage" tabindex="0" style="cursor:default">
 <img src="data:image/jpeg;base64,{post_b64}" alt="view">
 <div class="scan"></div>
 <div class="tag r">{lbl}</div>
 <div class="hud">{esc(hud)}</div><div class="legend">{legend}</div>
</div><div id="bar"><span id="read">{esc(mode.upper())}</span><span>RoofRisk · CV-03</span></div></div>"""
    html_doc = f"<style>{_CMP_CSS}</style>{body}<script>{_CMP_JS}</script>"
    # components.v1.html has no `key` parameter in this Streamlit version
    st_html(html_doc, height=560, scrolling=False)

# ---------------------------------------------------------------- HTML builders
def sev_chip(cls: int, small: bool = False) -> str:
    c = SEV_HEX[cls]
    pad = "2px 7px" if small else "3px 9px"
    return (f"<span class='rr-sev' style='color:{c};border-color:{c}55;background:{c}14;padding:{pad}'>"
            f"<span style='width:6px;height:6px;border-radius:50%;background:{c};display:inline-block'></span>"
            f"{SEV_NAMES[cls]}</span>")

def conf_bar(conf: float) -> str:
    c = CYAN if conf >= 0.85 else (AMBER if conf >= 0.70 else RED)
    return (f"<div style='display:flex;align-items:center;gap:7px'><div class='rr-bar' style='flex:1'>"
            f"<div style='width:{conf*100:.0f}%;background:{c}'></div></div>"
            f"<span style='font-family:var(--mono);font-size:.66rem;color:{c}'>{conf:.2f}</span></div>")

def base_cls_score(s: float) -> int:
    if s >= CLASS_B[2]: return 3
    if s >= CLASS_B[1]: return 2
    if s >= CLASS_B[0]: return 1
    return 0

def score_bar(s: float) -> str:
    c = SEV_HEX[base_cls_score(s)]
    return (f"<div style='display:flex;align-items:center;gap:7px'><div class='rr-bar' style='flex:1'>"
            f"<div style='width:{s*100:.0f}%;background:linear-gradient(90deg,#155e75,{c})'></div></div>"
            f"<span style='font-family:var(--mono);font-size:.66rem;color:#b9c8de'>{s:.2f}</span></div>")

def kpi_html(label: str, value: str, sub: str, color: str, spark: str = "") -> str:
    img = f"<img src='data:image/png;base64,{spark}' alt=''/>" if spark else ""
    return (f"<div class='rr-kpi' style='--kc:{color}'><div class='l'>{label}</div>"
            f"<div class='v'>{value}</div><div class='s'>{sub}</div>{img}</div>")

def stepper_html(states: List[str], lats: List[str]) -> str:
    nodes = []
    for i, ((name, col), state, lat) in enumerate(zip(STAGES, states, lats)):
        mark = "✓" if state == "done" else f"{i+1:02d}"
        nodes.append(f"<div class='rr-step {state}' style='--sc:{col}'>"
                     f"<div class='n'>{mark}</div><div><div class='t'>{name}</div>"
                     f"<div class='ms'>{lat}</div></div></div>")
    return "<div class='rr-steps'>" + "".join(nodes) + "</div>"

def log_html(lines: List[Tuple[str, str, str]]) -> str:
    rows = []
    for t, tag, msg in lines:
        col = dict(STAGES).get(tag, CYAN)
        rows.append(f"<div><span style='color:#5f7392'>[{t}]</span> "
                    f"<span class='tag' style='color:{col}'>{tag:<9}</span> {esc(msg)}</div>")
    return "<div class='rr-log'>" + "".join(rows) + "</div>"

def facet_table_html(p: Prop, views: Dict[str, Dict[str, Any]]) -> str:
    rows = []
    for f in p.facets:
        v = views[f"{p.pid}:{f.fid}"]
        st_chip = {"auto": "<span style='color:#5f7392'>auto</span>",
                   "review": f"<span style='color:{AMBER}'>needs review</span>",
                   "accepted": f"<span style='color:{GREEN}'>accepted ✓</span>",
                   "corrected": f"<span style='color:{CYAN}'>corrected ✎</span>"}[v["status"]]
        if v["dim"]: st_chip += f" <span style='color:#5f7392'>· below τ</span>"
        tarp = f" <span class='rr-chip' style='border-color:#2b4a7a;color:#9cc3ff;padding:1px 7px'>TARP</span>" if f.tarp_det else ""
        rows.append(f"<tr class='{'dim' if v['dim'] else ''}'>"
                    f"<td style='font-family:var(--mono);color:{CYAN}'>{f.fid}{tarp}</td>"
                    f"<td>{esc(f.material)}<div style='font-family:var(--mono);font-size:.6rem;color:#5f7392'>{f.orient}-facing</div></td>"
                    f"<td>{f.age_yr} yr ±3</td><td>{f.area_m2:.0f} m²</td>"
                    f"<td style='min-width:110px'>{score_bar(f.score)}</td>"
                    f"<td>{sev_chip(v['cls'], True)}</td>"
                    f"<td style='min-width:110px'>{conf_bar(v['conf'])}</td>"
                    f"<td style='font-family:var(--mono);font-size:.64rem'>{st_chip}</td></tr>")
    return ("<div class='rr-tablewrap'><table class='rr-table'><thead><tr>"
            "<th>FACET</th><th>MATERIAL</th><th>AGE (TEXTURE)</th><th>AREA</th>"
            "<th>Δ CHANGE</th><th>SEVERITY</th><th>CONFIDENCE</th><th>STATE</th>"
            "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")

def spark_f1(taus: np.ndarray, f1s: np.ndarray, tau: float) -> str:
    if not MPL_OK: return ""
    fig, ax = plt.subplots(figsize=(2.6, 0.5), dpi=110)
    fig.patch.set_alpha(0); ax.set_facecolor("none")
    ax.plot(taus, f1s, color="#29d3e8", lw=1.6)
    ax.fill_between(taus, f1s, color="#29d3e8", alpha=0.15)
    idx = int(np.argmin(np.abs(taus - tau)))
    ax.scatter([taus[idx]], [f1s[idx]], color="#e14fd2", s=18, zorder=3)
    ax.set_xlim(taus[0], taus[-1]); ax.set_ylim(0, 1.02)
    ax.axis("off"); fig.tight_layout(pad=0)
    buf = io.BytesIO(); fig.savefig(buf, format="png", transparent=True, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()

# ---------------------------------------------------------------- plotly figures
def _fig_layout(fig: "go.Figure", height: int = 300, title: str = "") -> "go.Figure":
    fig.update_layout(
        height=height, margin=dict(l=44, r=16, t=34 if title else 12, b=36),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,21,36,.6)",
        font=dict(family="Space Grotesk, Segoe UI, sans-serif", color="#cfe0f4", size=11),
        title=dict(text=title, font=dict(size=12, color="#8fa3bf"), x=0.01),
        xaxis=dict(gridcolor="#1c2a44", zerolinecolor="#1c2a44"),
        yaxis=dict(gridcolor="#1c2a44", zerolinecolor="#1c2a44"),
        hoverlabel=dict(bgcolor="#0f1a2e", bordercolor="#24365a", font=dict(color="#e8eef8")),
        showlegend=False)
    return fig

def fig_sweep(taus, f1s, precs, recs, tau) -> "go.Figure":
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=taus, y=f1s, name="F1", line=dict(color=CYAN, width=3),
                             fill="tozeroy", fillcolor="rgba(41,211,232,.08)",
                             hovertemplate="τ=%{x:.2f}<br>F1=%{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=taus, y=precs, name="Precision", line=dict(color=AMBER, width=1.6, dash="dash"),
                             hovertemplate="τ=%{x:.2f}<br>P=%{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=taus, y=recs, name="Recall", line=dict(color=GREEN, width=1.6, dash="dot"),
                             hovertemplate="τ=%{x:.2f}<br>R=%{y:.3f}<extra></extra>"))
    fig.add_vline(x=tau, line_dash="dot", line_color=MAGENTA,
                  annotation_text=f"τ={tau:.2f}", annotation_font=dict(color=MAGENTA, size=11))
    _fig_layout(fig, 300, "DETECTION TRADE-OFF vs THRESHOLD τ (live)")
    fig.update_layout(yaxis_range=[0, 1.02], showlegend=True,
                      legend=dict(orientation="h", y=1.14, x=0.55, font=dict(size=10)))
    return fig

def fig_confusion(cm: np.ndarray) -> "go.Figure":
    fig = go.Figure(go.Heatmap(z=cm, x=SEV_NAMES, y=SEV_NAMES,
                               colorscale=[[0, "#0d1524"], [0.5, "#155e75"], [1, "#29d3e8"]],
                               text=cm.astype(str), texttemplate="%{text}",
                               textfont=dict(size=13, color="#e8eef8"), showscale=False,
                               hovertemplate="pred %{y} · truth %{x}<br>n=%{z}<extra></extra>"))
    _fig_layout(fig, 300, "SEVERITY CONFUSION (rows=pred, cols=truth)")
    fig.update_layout(xaxis_title="ground truth", yaxis_title="prediction",
                      yaxis=dict(autorange="reversed", gridcolor="#1c2a44"))
    return fig

def fig_reliability(rel_c, rel_a, rel_n, ece) -> "go.Figure":
    fig = go.Figure()
    fig.add_trace(go.Bar(x=rel_c, y=rel_a, width=0.042, marker_color=CYAN, opacity=0.85,
                         text=[str(n) for n in rel_n], textposition="outside",
                         textfont=dict(size=9, color="#8fa3bf"),
                         hovertemplate="conf≈%{x:.2f}<br>acc=%{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0.5, 1], y=[0.5, 1], line=dict(color="#5f7392", dash="dash", width=1.4),
                             hoverinfo="skip"))
    _fig_layout(fig, 300, f"CALIBRATION · ECE = {ece:.3f} (labels = bin n)")
    fig.update_layout(xaxis_range=[0.48, 1.0], yaxis_range=[0, 1.05],
                      xaxis_title="confidence", yaxis_title="accuracy")
    return fig

def fig_baselines(f1_live: float, triage_live: float) -> "go.Figure":
    names = ["Manual inspection", "Zero-shot SAM + diff", "RoofRisk (live)"]
    f1s = [0.71, 0.78, f1_live]; lat = [1320.0, 4.1, triage_live]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=names, x=f1s, orientation="h", marker_color=["#5b6b85", AMBER, CYAN],
                         text=[f"{v:.2f}" for v in f1s], textposition="outside",
                         textfont=dict(color="#e8eef8"),
                         customdata=lat, hovertemplate="%{y}<br>F1=%{x:.2f}<br>triage=%{customdata:.1f}s/roof<extra></extra>"))
    _fig_layout(fig, 300, "BASELINE COMPARISON · DAMAGE F1 (hover for triage time)")
    fig.update_layout(xaxis_range=[0, 1.08])
    return fig

def fig_map(scene: Dict[str, Any], rolls: Dict[str, Dict[str, Any]], sel_pid: str) -> "go.Figure":
    props = scene["props"]
    cd = [[p.pid, p.address, SEV_NAMES[rolls[p.pid]["pred"]],
           f"{rolls[p.pid]['conf']:.2f}", money(rolls[p.pid]["estimate"]), p.claim] for p in props]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[p.cx for p in props], y=[p.cy for p in props], mode="markers",
        marker=dict(size=[13 + min(14, rolls[p.pid]["estimate"] / 30000) for p in props],
                    color=[SEV_HEX[rolls[p.pid]["pred"]] for p in props],
                    line=dict(width=1.5, color="#070c16"), opacity=0.95),
        customdata=cd,
        hovertemplate="<b>%{customdata[1]}</b><br>%{customdata[5]}<br>severity %{customdata[2]}"
                      "<br>conf %{customdata[3]} · est %{customdata[4]}<extra></extra>"))
    sp = next(p for p in props if p.pid == sel_pid)
    fig.add_trace(go.Scatter(x=[sp.cx], y=[sp.cy], mode="markers",
                             marker=dict(size=34, symbol="circle-open", color=CYAN, line=dict(width=2.5)),
                             hoverinfo="skip"))
    fig.add_layout_image(dict(source="data:image/jpeg;base64," + scene["post_small_b64"],
                              x=0, y=0, sizex=SCENE_W, sizey=SCENE_H, xref="x", yref="y",
                              xanchor="left", yanchor="top", sizing="stretch", layer="below", opacity=0.92))
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=0, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0a1120",
                      xaxis=dict(range=[0, SCENE_W], visible=False, fixedrange=True),
                      yaxis=dict(range=[SCENE_H, 0], visible=False, fixedrange=True),
                      dragmode=False, showlegend=False,
                      hoverlabel=dict(bgcolor="#0f1a2e", bordercolor="#24365a",
                                      font=dict(color="#e8eef8", family="Space Grotesk, sans-serif")))
    return fig

def fig_sevdist(scene, rolls) -> "go.Figure":
    sums = [0, 0, 0, 0]; cnts = [0, 0, 0, 0]
    for p in scene["props"]:
        c = rolls[p.pid]["pred"]; sums[c] += rolls[p.pid]["estimate"]; cnts[c] += 1
    fig = go.Figure(go.Bar(y=SEV_NAMES, x=sums, orientation="h", marker_color=SEV_HEX,
                           text=[f"{money(v)} · {n}" for v, n in zip(sums, cnts)],
                           textposition="outside", textfont=dict(color="#e8eef8", size=10),
                           hovertemplate="%{y}<br>reserve %{x:$,.0f}<extra></extra>"))
    _fig_layout(fig, 230, "RESERVE EXPOSURE BY SEVERITY")
    fig.update_layout(yaxis=dict(autorange="reversed", gridcolor="#1c2a44"))
    return fig

# ---------------------------------------------------------------- compat wrappers
def _ver_new() -> bool:
    try:
        parts = st.__version__.split(".")
        return (int(parts[0]), int(parts[1])) >= (1, 49)
    except Exception:
        return True

_NEW = _ver_new()

def img_show(arr: np.ndarray, caption: str = "") -> None:
    cap = caption or None
    variants = ([{"width": "stretch"}, {"use_container_width": True}] if _NEW
                else [{"use_container_width": True}, {"width": "stretch"}])
    for kw in variants:
        try:
            st.image(arr, caption=cap, **kw); return
        except (TypeError, StreamlitAPIException):
            continue
    st.image(arr, caption=cap)

def plotly_show(fig: "go.Figure", key: str, selectable: bool = False) -> Any:
    cfg = dict(displayModeBar=False, responsive=True)
    sel = dict(on_select="rerun", selection_mode="points") if selectable else {}
    width_variants = ([{"width": "stretch"}, {"use_container_width": True}] if _NEW
                      else [{"use_container_width": True}, {"width": "stretch"}])
    for wkw in width_variants:
        try:
            return st.plotly_chart(fig, config=cfg, key=key, **sel, **wkw)
        except (TypeError, StreamlitAPIException):
            continue
    if selectable:
        for wkw in width_variants:
            try:
                return st.plotly_chart(fig, config=cfg, key=key, **wkw)
            except (TypeError, StreamlitAPIException):
                continue
    return st.plotly_chart(fig, config=cfg, key=key)

# ---------------------------------------------------------------- exports
def _pdf_safe(s: str) -> str:
    rep = {"Δ": "delta ", "τ": "tau ", "ρ": "rho ", "μ": "mu ", "σ": "sigma ",
           "²": "2", "·": " - ", "✓": "ok", "✎": "edit", "⚠": "!", "—": "-", "–": "-",
           "◂": "<", "▸": ">", "→": "->", "≈": "~", "±": "+/-", "×": "x"}
    for a, b in rep.items(): s = s.replace(a, b)
    return s.encode("latin-1", "replace").decode("latin-1")

def recommendation(p: Prop, roll: Dict[str, Any]) -> str:
    base = {3: "Fast-track field adjuster. Severe facet change with physical evidence (tarp / deck exposure).",
            2: "Desk review. Request contractor scope; moderate shingle loss confirmed on change map.",
            1: "Monitor. Minor granule loss detected; no immediate payout action.",
            0: "No significant change detected. Close triage or retain for portfolio monitoring."}[roll["pred"]]
    if p.repeats >= 3:
        base = "SIU HOLD: repeat-claim pattern (3 claims in 14 months). " + base
    return base

def build_pdf(scene: Dict[str, Any], p: Prop, views: Dict[str, Dict[str, Any]],
              roll: Dict[str, Any], tau: float, audit: List[Dict[str, Any]]) -> Optional[bytes]:
    if not PDF_OK: return None
    storm = STORMS[scene["storm_idx"]]
    tiles = render_tiles(scene, p, views, 720, True, True, True, True, True, 0.75, 45, tau)

    def rl_img(arr: np.ndarray, w: float) -> RLImage:
        pil = Image.fromarray(arr.astype(np.uint8))
        b = io.BytesIO(); pil.save(b, "PNG"); b.seek(0)
        return RLImage(b, width=w, height=w * pil.height / pil.width)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=38, rightMargin=38,
                            topMargin=42, bottomMargin=44)
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=17,
                        textColor=rl_colors.HexColor("#0b1322"), spaceAfter=2, alignment=0)
    sub = ParagraphStyle("sub", parent=styles["Normal"], fontName="Helvetica", fontSize=8.5,
                         textColor=rl_colors.HexColor("#5a6b85"))
    body = ParagraphStyle("body", parent=styles["Normal"], fontName="Helvetica", fontSize=8.6,
                          leading=12, textColor=rl_colors.HexColor("#22304a"))
    story: List[Any] = []
    brand = Table([[Paragraph("<b>ROOFRISK</b>", ParagraphStyle("b", parent=h1, fontSize=15,
                              textColor=rl_colors.HexColor("#0e7490"))),
                    Paragraph("EVIDENCE PACKET<br/><font size=8 color='#5a6b85'>Facet-level change evidence - claims audit</font>",
                              ParagraphStyle("r", parent=h1, fontSize=12, alignment=2))]],
                  colWidths=[260, 274])
    brand.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("LINEBELOW", (0, 0), (-1, 0), 1.2, rl_colors.HexColor("#0e7490"))]))
    story += [brand, Spacer(1, 10),
              Paragraph(_pdf_safe(f"{p.address}"), h1),
              Paragraph(_pdf_safe(f"{p.claim}  ·  {storm['cat']} {storm['name']}  ·  {storm['place']}"), sub),
              Spacer(1, 8)]
    meta = [[f"Pre-event capture: {storm['pre']}", f"Post-event capture: {storm['post']}"],
            [f"GSD {GSD_M*100:.1f} cm/px  ·  LoFTR RMSE 0.42 px", f"Geo: {p.lat:.5f}, {p.lon:.5f} (EPSG:4326)"],
            [f"Insured value: ${p.insured:,}", f"Reserve estimate: ${roll['estimate']:,}"],
            [f"Decision threshold tau = {tau:.2f}", f"Property severity: {SEV_NAMES[roll['pred']]}"],
            [f"Capture device: {p.device}  ·  lighting: {p.lighting}", f"Repeat claims (14 mo): {p.repeats}"]]
    mt = Table([[_pdf_safe(a), _pdf_safe(b)] for a, b in meta], colWidths=[267, 267])
    mt.setStyle(TableStyle([("FONTNAME", (0, 0), (-1, -1), "Helvetica"), ("FONTSIZE", (0, 0), (-1, -1), 8),
                            ("TEXTCOLOR", (0, 0), (-1, -1), rl_colors.HexColor("#22304a")),
                            ("BACKGROUND", (0, 0), (-1, -1), rl_colors.HexColor("#eef4fa")),
                            ("BOX", (0, 0), (-1, -1), 0.6, rl_colors.HexColor("#c8d6e8")),
                            ("INNERGRID", (0, 0), (-1, -1), 0.4, rl_colors.HexColor("#dbe6f2")),
                            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    story += [mt, Spacer(1, 10)]
    imgs = Table([[rl_img(tiles["pre"], 258), rl_img(tiles["post_ov"], 258)],
                  [Paragraph("PRE-EVENT orthophoto (registered)", sub),
                   Paragraph("POST-EVENT + facet masks, change heat-map, evidence boxes", sub)]],
                 colWidths=[267, 267])
    imgs.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story += [imgs, Spacer(1, 8), rl_img(tiles["heat"], 380),
              Paragraph("Change-evidence heat-map (histogram-matched pixel delta, siamese detector simulated)", sub),
              Spacer(1, 10)]
    rows = [["FACET", "MATERIAL", "AGE", "AREA m2", "DELTA", "SEVERITY", "CONF", "STATE"]]
    sev_cells = []
    for i, f in enumerate(p.facets, start=1):
        v = views[f"{p.pid}:{f.fid}"]
        rows.append([f.fid + (" +TARP" if f.tarp_det else ""), f.material, f"{f.age_yr}y",
                     f"{f.area_m2:.0f}", f"{f.score:.2f}", SEV_NAMES[v["cls"]],
                     f"{v['conf']:.2f}", v["status"]])
        sev_cells.append((5, i, SEV_HEX[v["cls"]]))
    ft = Table([[_pdf_safe(c) for c in r] for r in rows],
               colWidths=[52, 118, 34, 46, 44, 76, 40, 60])
    tstyle = [("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 7.6),
              ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
              ("BACKGROUND", (0, 0), (-1, 0), rl_colors.HexColor("#0b1322")),
              ("TEXTCOLOR", (0, 0), (-1, 0), rl_colors.white),
              ("TEXTCOLOR", (0, 1), (-1, -1), rl_colors.HexColor("#22304a")),
              ("ROWBACKGROUNDS", (0, 1), (-1, -1), [rl_colors.white, rl_colors.HexColor("#f2f6fb")]),
              ("BOX", (0, 0), (-1, -1), 0.6, rl_colors.HexColor("#c8d6e8")),
              ("INNERGRID", (0, 1), (-1, -1), 0.3, rl_colors.HexColor("#e2eaf4")),
              ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    for col, r, hexc in sev_cells:
        tstyle.append(("TEXTCOLOR", (col, r), (col, r), rl_colors.HexColor(hexc)))
        tstyle.append(("FONTNAME", (col, r), (col, r), "Helvetica-Bold"))
    ft.setStyle(TableStyle(tstyle))
    story += [ft, Spacer(1, 10)]
    rec = recommendation(p, roll)
    story += [Paragraph("<b>Triage recommendation</b>", body),
              Paragraph(_pdf_safe(rec), body), Spacer(1, 8),
              Paragraph("<b>Methodology &amp; provenance</b>", body),
              Paragraph(_pdf_safe(
                  f"Pipeline: aerial imagery -> orthorectification -> facet segmentation ({MODELS['facet-seg']}) "
                  f"-> siamese change detection ({MODELS['change-det']}) -> ordinal severity ({MODELS['severity']}). "
                  f"Pre/post histogram matched per channel; co-registration {MODELS['coreg']}. "
                  f"Imagery is seeded synthetic demo data (seed={scene['seed']}, CC0, generated in-app). "
                  f"Model-stage latencies simulated. Human corrections are recorded in the audit trail below."), body),
              Spacer(1, 8)]
    prop_audit = [a for a in audit if p.pid in a.get("target", "")]
    if prop_audit:
        story += [Paragraph("<b>Audit trail (this parcel)</b>", body)]
        for a in prop_audit[-6:]:
            story.append(Paragraph(_pdf_safe(f"{a['ts']}  {a['actor']}  {a['action']}  {a['target']}  {a['detail']}  #{a['hash']}"), sub))
    payload = json.dumps({k: {kk: str(vv) for kk, vv in v.items() if kk != "f"}
                          for k, v in views.items() if v["pid"] == p.pid}, sort_keys=True)
    digest = hashlib.sha256(payload.encode()).hexdigest()[:16]
    story += [Spacer(1, 10),
              Paragraph(_pdf_safe(f"Content hash: {digest}  ·  Decision-support demonstration only - not a coverage "
                                  f"determination. Verify against policy terms and field inspection."), sub)]

    def footer(canv, doc_):
        canv.saveState()
        canv.setStrokeColor(rl_colors.HexColor("#0e7490")); canv.setLineWidth(0.8)
        canv.line(38, 34, letter[0] - 38, 34)
        canv.setFont("Helvetica", 7); canv.setFillColor(rl_colors.HexColor("#5a6b85"))
        canv.drawString(38, 24, "RoofRisk CV-03 - facet-level change evidence - synthetic demo")
        canv.drawRightString(letter[0] - 38, 24, f"page {doc_.page}")
        canv.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()

def build_json(scene, p, views, roll, tau, audit) -> bytes:
    storm = STORMS[scene["storm_idx"]]
    facets = []
    for f in p.facets:
        v = views[f"{p.pid}:{f.fid}"]
        facets.append(dict(facet=f.fid, material=f.material, age_yr=f.age_yr, area_m2=f.area_m2,
                           orientation=f.orient, change_score=round(f.score, 4),
                           severity=SEV_NAMES[v["cls"]], confidence=round(v["conf"], 3),
                           tarp_detected=f.tarp_det, impacts_est=f.impacts, state=v["status"],
                           polygon=[[round(x, 1), round(y, 1)] for x, y in f.poly]))
    payload = dict(product="RoofRisk CV-03", claim=p.claim, address=p.address,
                   storm={k: storm[k] for k in ("cat", "name", "place", "date", "hail", "wind")},
                   captures=dict(pre=storm["pre"], post=storm["post"]),
                   geo=dict(lat=p.lat, lon=p.lon, gsd_cm=GSD_M * 100),
                   threshold_tau=tau, property_severity=SEV_NAMES[roll["pred"]],
                   reserve_estimate_usd=roll["estimate"], models=MODELS,
                   facets=facets,
                   audit=[a for a in audit if p.pid in a.get("target", "")],
                   licence_register=[dict(dataset=a, status=b, licence=c) for a, b, c in LICENCE_REGISTER],
                   generated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   notice="Seeded synthetic demonstration. Decision support only.")
    raw = json.dumps(payload, indent=2, default=str)
    payload["content_hash"] = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return json.dumps(payload, indent=2, default=str).encode()

def portfolio_csv(scene, rolls) -> bytes:
    rows = []
    for p in scene["props"]:
        r = rolls[p.pid]
        rows.append(dict(claim=p.claim, address=p.address, lat=p.lat, lon=p.lon,
                         severity=SEV_NAMES[r["pred"]], change_score=round(r["score"], 3),
                         confidence=round(r["conf"], 3), reserve_estimate_usd=r["estimate"],
                         insured_usd=p.insured, facets=len(p.facets),
                         review_pending=r["review"], repeat_claims=p.repeats,
                         device=p.device, lighting=p.lighting, zone=p.zone,
                         triage_latency_s=p.latency))
    return pd.DataFrame(rows).to_csv(index=False).encode()

# ---------------------------------------------------------------- audit helpers
def push_audit(action: str, target: str, detail: str) -> None:
    entry = dict(ts=datetime.now(timezone.utc).strftime("%H:%M:%S"), actor="adjuster.demo",
                 action=action, target=target, detail=detail)
    entry["hash"] = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()[:10]
    st.session_state["rr_audit"].append(entry)

def set_override(key: str, new: Optional[Dict[str, Any]], action: str, detail: str) -> None:
    prev = st.session_state["rr_ov"].get(key)
    st.session_state["rr_undo"].append((key, dict(prev) if prev else None))
    if new is None: st.session_state["rr_ov"].pop(key, None)
    else: st.session_state["rr_ov"][key] = new
    push_audit(action, key, detail)

# ================================================================ MAIN FLOW
# Read persisted control values WITHOUT pre-seeding widget keys (avoids Streamlit
# "default value + session state" warnings). Widgets bind to the same keys below.
storm_idx = st.session_state.get("rr_storm", 0)
seed_off = st.session_state.get("rr_seed_off", 0)
speed = st.session_state.get("rr_speed", "Standard")
tau = float(st.session_state.get("rr_tau", 0.10))
view_mode = st.session_state.get("rr_view", "Before / After wipe")
quality_name = st.session_state.get("rr_quality", "Standard")
show_mask = st.session_state.get("rr_mask", True)
show_outline = st.session_state.get("rr_outline", True)
show_heat = st.session_state.get("rr_heat", True)
show_box = st.session_state.get("rr_box", True)
show_label = st.session_state.get("rr_label", True)
heat_int = st.session_state.get("rr_heatint", 70) / 100.0
mask_op = st.session_state.get("rr_maskop", 45)
QW = {"Preview": 720, "Standard": 960, "Detail": 1280}[quality_name]

storm = STORMS[storm_idx]
seed = storm["seed"] * 1000 + seed_off
scene_key = (storm_idx, seed)
if ss("rr_lastkey", None) != scene_key:
    st.session_state["rr_lastkey"] = scene_key
    st.session_state["rr_sim_done"] = False
    st.session_state["rr_first_paint"] = True
    st.session_state["rr_ov"] = {}
    st.session_state["rr_undo"] = []
    st.session_state["rr_audit"] = []
    st.session_state["rr_sel"] = None
    st.session_state["rr_map_last"] = None
ss("rr_ov", {}); ss("rr_undo", []); ss("rr_audit", []); ss("rr_sim_done", False)
ss("rr_first_paint", True); ss("rr_sel", None); ss("rr_map_last", None)

scene = build_scene(storm_idx, seed)
views, rolls = eff_views(scene, tau, st.session_state["rr_ov"])
metrics = compute_metrics(scene, views, rolls, tau)
taus_sw, f1s_sw, precs_sw, recs_sw = sweep_curves(scene, st.session_state["rr_ov"])

if st.session_state["rr_sel"] not in rolls:
    st.session_state["rr_sel"] = max(rolls, key=lambda k: (rolls[k]["pred"], rolls[k]["score"]))
sel_pid = st.session_state["rr_sel"]
sel_prop = next(p for p in scene["props"] if p.pid == sel_pid)
sel_roll = rolls[sel_pid]
anim = "rr-anim" if st.session_state["rr_first_paint"] else ""

# ---------------- sidebar control deck
with st.sidebar:
    st.markdown(
        "<div style='display:flex;align-items:center;gap:10px;margin-bottom:6px'>"
        "<div class='rr-radar'></div><div><div style='font-weight:700;letter-spacing:.08em'>ROOF<span style='color:#29d3e8'>RISK</span></div>"
        "<div style='font-family:var(--mono);font-size:.56rem;letter-spacing:.22em;color:#8fa3bf'>CONTROL DECK · CV-03</div></div></div>",
        unsafe_allow_html=True)
    st.markdown(
        f"<div class='rr-note' style='--nc:{AMBER}'><b style='color:{AMBER}'>⛈ {esc(storm['cat'])}</b> · {esc(storm['name'])}<br>"
        f"<span style='font-family:var(--mono);font-size:.64rem;color:#8fa3bf'>{esc(storm['place'])} · {esc(storm['date'])}<br>"
        f"hail {esc(storm['hail'])} · wind {esc(storm['wind'])} · {scene['meta']['parcels']} parcels · {scene['meta']['facets']} facets</span></div>",
        unsafe_allow_html=True)

    st.markdown("<div class='rr-sec'>STORM & SIMULATION</div>", unsafe_allow_html=True)
    st.selectbox("Storm area", options=list(range(len(STORMS))),
                 format_func=lambda i: f"{STORMS[i]['cat']} · {STORMS[i]['place']}", key="rr_storm")
    st.selectbox("Simulation speed", ["Standard", "Cinematic", "Instant"], key="rr_speed",
                 help="Cinematic ≈ narrated trace, compressed. Instant skips animation.")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("▶ Replay simulation", key="rr_replay_sb"):
            st.session_state["rr_sim_done"] = False
            st.session_state["rr_first_paint"] = True
            st.rerun()
    with c2:
        if st.button("🎲 Randomize seed", key="rr_rand"):
            st.session_state["rr_seed_off"] = random.randint(1, 99999)
            st.rerun()

    st.markdown("<div class='rr-sec'>DETECTION</div>", unsafe_allow_html=True)
    st.slider("Change-score threshold τ", 0.02, 0.60, 0.10, 0.01, key="rr_tau",
              help="Facets with Δ below τ are suppressed from triage. Tarp evidence always escalates.")
    st.markdown(
        f"<div style='font-family:var(--mono);font-size:.64rem;color:#8fa3bf;margin-top:-4px'>"
        f"F1 <span style='color:{CYAN}'>{metrics['f1']:.3f}</span> · FPR <span style='color:{RED}'>{metrics['fpr']:.3f}</span>"
        f" · flagged <span style='color:{AMBER}'>{metrics['flagged_n']}/{scene['meta']['parcels']}</span> — live</div>",
        unsafe_allow_html=True)

    st.markdown("<div class='rr-sec'>EVIDENCE LAYERS</div>", unsafe_allow_html=True)
    st.selectbox("Viewer mode", ["Before / After wipe", "Post + evidence", "Change heat-map", "Pre-event"], key="rr_view")
    st.selectbox("Render quality", ["Preview", "Standard", "Detail"], index=1, key="rr_quality")
    st.toggle("Facet masks", key="rr_mask")
    st.toggle("Facet outlines", key="rr_outline")
    st.toggle("Change heat-map", key="rr_heat")
    st.toggle("Damage boxes", key="rr_box")
    st.toggle("Facet labels", key="rr_label")
    st.slider("Heat-map intensity", 0, 100, 70, key="rr_heatint")
    st.slider("Mask opacity", 0, 100, 45, key="rr_maskop")

    st.markdown("<div class='rr-sec'>EXPORT</div>", unsafe_allow_html=True)
    pdf_bytes = build_pdf(scene, sel_prop, views, sel_roll, tau, st.session_state["rr_audit"])
    if pdf_bytes:
        st.download_button("⬇ Claim packet (PDF)", data=pdf_bytes,
                           file_name=f"RoofRisk_{sel_prop.claim}.pdf", mime="application/pdf", key="rr_dl_pdf_sb")
    else:
        st.markdown(f"<div class='rr-note' style='--nc:{AMBER}'>reportlab unavailable — JSON export still active.</div>",
                    unsafe_allow_html=True)
    st.download_button("⬇ Evidence bundle (JSON)",
                       data=build_json(scene, sel_prop, views, sel_roll, tau, st.session_state["rr_audit"]),
                       file_name=f"RoofRisk_{sel_prop.claim}.json", mime="application/json", key="rr_dl_json_sb")
    st.download_button("⬇ Portfolio triage (CSV)", data=portfolio_csv(scene, rolls),
                       file_name=f"RoofRisk_{storm['cat']}_portfolio.csv", mime="text/csv", key="rr_dl_csv_sb")
    if st.button("↺ Reset demo", key="rr_reset"):
        st.toast("Defaults restored — replaying simulation", icon="↺")
        st.session_state.clear()
        st.rerun()
    st.markdown(
        "<div style='font-family:var(--mono);font-size:.56rem;color:#5f7392;letter-spacing:.1em;margin-top:14px'>"
        "SEEDED SYNTHETIC DATA · NO API KEYS<br>DECISION SUPPORT DEMO ONLY</div>",
        unsafe_allow_html=True)

# ---------------- header
now_utc = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
st.markdown(
    f"<div class='rr-head'><div class='rr-brand'>"
    f"<svg width='40' height='40' viewBox='0 0 40 40'><defs><linearGradient id='lg' x1='0' y1='0' x2='1' y2='1'>"
    f"<stop offset='0' stop-color='#29d3e8'/><stop offset='1' stop-color='#3f8cff'/></linearGradient></defs>"
    f"<path d='M4 22 L20 8 L36 22' fill='none' stroke='url(#lg)' stroke-width='3.4' stroke-linecap='round'/>"
    f"<path d='M9 22 L20 13 L31 22 L31 32 L9 32 Z' fill='#0f1a2e' stroke='#223252'/>"
    f"<path d='M20 13 L20 32' stroke='#ff5470' stroke-width='2'/>"
    f"<circle cx='27' cy='26' r='3' fill='#ffc53d'/></svg>"
    f"<div><div class='rr-word'>ROOF<b>RISK</b></div>"
    f"<div class='rr-sub'>CV-03 · FACET-LEVEL CHANGE EVIDENCE · CLAIMS AUDIT</div></div></div>"
    f"<div class='rr-headright'>"
    f"<span class='rr-chip'>⛈ {esc(storm['cat'])} · {esc(storm['place'])}</span>"
    f"<span class='rr-chip'>{esc(now_utc)}</span>"
    f"<span class='rr-chip live'><span class='rr-dot'></span>SIM LIVE</span>"
    f"<div class='rr-radar'></div></div></div>",
    unsafe_allow_html=True)

# ---------------- live pipeline simulation (auto-plays on first load / replay / storm change)
m = scene["meta"]
sim_lines: List[Tuple[str, str, str]] = [
    ("t+0.00", "INGEST",    f"{storm['cat']} · 2 orthomosaics · {m['parcels']} parcels · GSD {GSD_M*100:.1f} cm/px · seed {seed}"),
    ("t+0.12", "INGEST",    f"quality gate pass {m['parcels']}/{m['parcels']} · blur σ<1.2 · cloud<8% · scene built in {m['gens_ms']:.0f} ms (real)"),
    ("t+0.41", "ORTHO+REG", "DEM warp · EPSG:32614 · 1024² tiles ×18 · orthorectified"),
    ("t+0.66", "ORTHO+REG", "LoFTR matches 2,148 · RMSE 0.42 px · per-channel histogram matched (μ/σ)"),
    ("t+1.02", "FACETS",    f"Mask2Former-R50 · {m['facets']} roof facets segmented · mean IoU 0.93 · geo-registered"),
    ("t+1.38", "CHANGE",    "ChangeFormer-B siamese Δ · genuine pixel change map 1680×1120 computed"),
    ("t+1.52", "CHANGE",    "non-roof change gated (driveway vehicle) · illumination residual suppressed"),
    ("t+1.72", "SEVERITY",  f"ordinal ConvNeXt-T · τ={tau:.2f} · tarp colour-evidence hits: {sum(f.tarp_det for p in scene['props'] for f in p.facets)}"),
    ("t+1.94", "EVIDENCE",  f"{m['facets']} masks · heat crops · matched exemplars hashed · ECE {metrics['ece']:.3f}"),
    ("t+2.10", "EVIDENCE",  f"triage: {metrics['flagged_n']} flagged · {len(metrics['review'])} to human review · packet {sel_prop.claim} ready"),
]
lat_labels = ["120 ms", "540 ms", "360 ms", "700 ms", "320 ms", "160 ms"]

stepper_ph = st.empty(); log_ph = st.empty()
if not st.session_state["rr_sim_done"]:
    dt = {"Instant": 0.0, "Standard": 0.17, "Cinematic": 0.46}[speed]
    prog = st.progress(0)
    states = ["pending"] * 6
    shown: List[Tuple[str, str, str]] = []
    li = 0
    for i in range(6):
        states[i] = "active"
        stepper_ph.markdown(stepper_html(states, ["…"] * 6), unsafe_allow_html=True)
        while li < len(sim_lines) and sim_lines[li][1] == STAGES[i][0]:
            shown.append(sim_lines[li]); li += 1
            log_ph.markdown(log_html(shown[-7:]), unsafe_allow_html=True)
            if dt: time.sleep(dt)
        states[i] = "done"
        prog.progress(int((i + 1) / 6 * 100))
    stepper_ph.markdown(stepper_html(states, lat_labels), unsafe_allow_html=True)
    log_ph.empty(); prog.empty()
    st.session_state["rr_sim_done"] = True
    st.session_state["rr_sim_log"] = sim_lines
else:
    stepper_ph.markdown(stepper_html(["done"] * 6, lat_labels), unsafe_allow_html=True)

rc1, rc2 = st.columns([5, 1.4])
with rc2:
    if st.button("▶ Replay live simulation", key="rr_replay_main"):
        st.session_state["rr_sim_done"] = False
        st.session_state["rr_first_paint"] = True
        st.rerun()
with rc1:
    st.markdown(
        f"<div style='font-family:var(--mono);font-size:.62rem;color:#5f7392;letter-spacing:.08em;padding-top:8px'>"
        f"MODEL-STAGE LATENCIES SIMULATED · CHANGE MATH REAL · p95 {metrics['triage_p95']:.1f}s/roof vs 22 min manual</div>",
        unsafe_allow_html=True)

# ---------------- KPI strip
spark = spark_f1(taus_sw, f1s_sw, tau)
speedup = 1320.0 / max(0.1, metrics["triage_med"])
st.markdown(
    f"<div class='rr-kpis {anim}'>"
    + kpi_html("DAMAGE-DETECTION F1", f"{metrics['f1']:.3f}", f"P {metrics['prec']:.2f} · R {metrics['rec']:.2f} · live vs τ", CYAN, spark)
    + kpi_html("SEVERITY RANK ρ", f"{metrics['rho']:.3f}", "Spearman vs labelled damage", GREEN)
    + kpi_html("CLAIM TRIAGE TIME", f"{metrics['triage_med']:.1f}s", f"per roof · ≈{speedup:.0f}× faster than manual", BLUE)
    + kpi_html("FALSE-POSITIVE RATE", f"{metrics['fpr']:.3f}", f"FP {metrics['fp']} · TN {metrics['tn']}", RED)
    + kpi_html("RESERVE EXPOSURE", money(metrics["exposure"]), f"{metrics['flagged_n']} flagged parcels · {storm['cat']}", AMBER)
    + kpi_html("HUMAN REVIEW", str(len(metrics["review"])), f"{metrics['al_count']} corrected → active learning", MAGENTA)
    + "</div>", unsafe_allow_html=True)

# ---------------- tabs
tab_live, tab_port, tab_metrics = st.tabs(["🛰️ Live Assessment", "🗺️ Portfolio Exposure", "📊 Metrics & Audit"])

# ================= TAB 1 : LIVE =================
with tab_live:
    tiles = render_tiles(scene, sel_prop, views, QW, show_mask, show_outline, show_heat,
                         show_box, show_label, heat_int, mask_op, tau)
    pos_n = sum(1 for f in sel_prop.facets if views[f"{sel_prop.pid}:{f.fid}"]["positive"])
    hud = f"Δ {pos_n}/{len(sel_prop.facets)} facets flagged · τ {tau:.2f} · {sel_prop.claim}"
    layer_sig = f"{int(show_mask)}{int(show_outline)}{int(show_heat)}{int(show_box)}{int(show_label)}"
    if view_mode == "Before / After wipe":
        comparison_component(b64jpeg(tiles["pre"]), b64jpeg(tiles["post_ov"]), view_mode, hud,
                             storm["pre"][5:10], storm["post"][5:10],
                             key=f"cmp_{seed}_{sel_pid}_{quality_name}_{tau}_{heat_int}_{mask_op}_{layer_sig}")
    else:
        img = {"Post + evidence": tiles["post_ov"], "Change heat-map": tiles["heat"],
               "Pre-event": tiles["pre"]}[view_mode]
        comparison_component("", b64jpeg(img), view_mode, hud,
                             storm["pre"][5:10], storm["post"][5:10],
                             key=f"cmp1_{seed}_{sel_pid}_{view_mode}_{quality_name}_{tau}_{heat_int}_{mask_op}")
    st.markdown(
        f"<div class='{anim}' style='font-family:var(--mono);font-size:.62rem;color:#8fa3bf;letter-spacing:.06em;"
        f"margin:2px 0 14px;text-align:center'>PRE {esc(storm['pre'])} · POST {esc(storm['post'])} · GSD {GSD_M*100:.1f} cm/px · "
        f"LoFTR RMSE 0.42 px · {esc(sel_prop.address)} · {sel_prop.lat:.5f}, {sel_prop.lon:.5f}</div>",
        unsafe_allow_html=True)

    col_queue, col_claim = st.columns([1.15, 1.6])

    # ---- triage queue (search / filter / sort / select — all live)
    with col_queue:
        st.markdown("<div class='rr-sec'>CLAIM TRIAGE QUEUE</div>", unsafe_allow_html=True)
        q = st.text_input("Search address / claim", key="rr_q", placeholder="e.g. Bluestem or CLM-26-41…")
        fc1, fc2 = st.columns(2)
        with fc1:
            sort_by = st.selectbox("Sort", ["Severity ↓", "Lowest confidence", "Exposure ↓", "Address A–Z"], key="rr_sort")
        with fc2:
            sev_filter = st.multiselect("Severity", SEV_NAMES, default=SEV_NAMES, key="rr_sevfilter")
        only_review = st.toggle("Only parcels needing review", key="rr_onlyreview")
        plist = list(scene["props"])
        if q.strip():
            qq = q.strip().lower()
            plist = [p for p in plist if qq in p.address.lower() or qq in p.claim.lower()]
        plist = [p for p in plist if SEV_NAMES[rolls[p.pid]["pred"]] in sev_filter]
        if only_review:
            plist = [p for p in plist if rolls[p.pid]["review"] > 0]
        if sort_by == "Severity ↓":
            plist.sort(key=lambda p: (-rolls[p.pid]["pred"], -rolls[p.pid]["score"]))
        elif sort_by == "Lowest confidence":
            plist.sort(key=lambda p: rolls[p.pid]["conf"])
        elif sort_by == "Exposure ↓":
            plist.sort(key=lambda p: -rolls[p.pid]["estimate"])
        else:
            plist.sort(key=lambda p: p.address)
        st.markdown(f"<div style='font-family:var(--mono);font-size:.62rem;color:#5f7392;margin-bottom:6px'>"
                    f"{len(plist)} of {len(scene['props'])} parcels shown</div>", unsafe_allow_html=True)
        if not plist:
            st.markdown(f"<div class='rr-note' style='--nc:{AMBER}'>No parcels match “{esc(q)}” with current filters.</div>",
                        unsafe_allow_html=True)
        for rank, p in enumerate(plist, start=1):
            r = rolls[p.pid]
            ra, rb, rc, rd = st.columns([0.42, 2.5, 1.05, 0.85], vertical_alignment="center")
            with ra:
                st.markdown(f"<div style='font-family:var(--mono);font-size:.7rem;color:#5f7392;text-align:center'>{rank:02d}</div>",
                            unsafe_allow_html=True)
            with rb:
                flags = ""
                if p.repeats >= 3: flags += f" <span style='color:{MAGENTA};font-family:var(--mono);font-size:.58rem'>⚠ REPEAT×3</span>"
                if r["review"]: flags += f" <span style='color:{AMBER};font-family:var(--mono);font-size:.58rem'>◷ {r['review']} review</span>"
                tarp = any(f.tarp_det for f in p.facets)
                if tarp: flags += f" <span style='color:#9cc3ff;font-family:var(--mono);font-size:.58rem'>▮ TARP</span>"
                st.markdown(
                    f"<div class='rr-addr {'sel' if p.pid == sel_pid else ''}'><div class='a'>{esc(p.address)}</div>"
                    f"<div class='m'>{esc(p.claim)} · Δ {r['score']:.2f} · conf {r['conf']:.2f} · {money(r['estimate'])}{flags}</div></div>",
                    unsafe_allow_html=True)
            with rc:
                st.markdown(sev_chip(r["pred"], True), unsafe_allow_html=True)
            with rd:
                if st.button("Viewing" if p.pid == sel_pid else "Open", key=f"open_{p.pid}"):
                    st.session_state["rr_sel"] = p.pid
                    st.rerun()

    # ---- claim detail panel
    with col_claim:
        st.markdown("<div class='rr-sec'>CLAIM EVIDENCE PANEL</div>", unsafe_allow_html=True)
        chips = sev_chip(sel_roll["pred"])
        if any(f.tarp_det for f in sel_prop.facets):
            chips += " <span class='rr-chip' style='border-color:#2b4a7a;color:#9cc3ff'>▮ TARP VERIFIED</span>"
        if sel_prop.repeats >= 3:
            chips += f" <span class='rr-chip' style='border-color:{MAGENTA}66;color:{MAGENTA}'>⚠ REPEAT-CLAIM PATTERN ×3 / 14 mo</span>"
        if sel_roll["review"]:
            chips += f" <span class='rr-chip' style='border-color:{AMBER}66;color:{AMBER}'>◷ {sel_roll['review']} NEEDS REVIEW</span>"
        st.markdown(
            f"<div class='rr-card {anim}'><div style='display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap'>"
            f"<div><div style='font-weight:700;font-size:1.05rem'>{esc(sel_prop.address)}</div>"
            f"<div style='font-family:var(--mono);font-size:.64rem;color:#8fa3bf'>{esc(sel_prop.claim)} · {esc(storm['cat'])}</div></div>"
            f"<div style='display:flex;gap:6px;flex-wrap:wrap;align-items:flex-start'>{chips}</div></div>"
            f"<div class='rr-meta'>"
            f"<div><b>INSURED</b> ${sel_prop.insured:,}</div><div><b>RESERVE EST.</b> {money(sel_roll['estimate'])} ±20%</div>"
            f"<div><b>DEVICE</b> {esc(sel_prop.device)}</div><div><b>LIGHTING</b> {esc(sel_prop.lighting)}</div>"
            f"<div><b>ZONE</b> {esc(sel_prop.zone)}</div><div><b>PIPELINE</b> {sel_prop.latency:.2f}s (sim)</div>"
            f"</div></div>", unsafe_allow_html=True)
        rec_col = SEV_HEX[sel_roll["pred"]] if sel_roll["pred"] else CYAN
        st.markdown(f"<div class='rr-note' style='--nc:{rec_col}'><b>Recommendation</b> — {esc(recommendation(sel_prop, sel_roll))}</div>",
                    unsafe_allow_html=True)
        st.markdown(facet_table_html(sel_prop, views), unsafe_allow_html=True)

        # facet inspector
        st.markdown("<div class='rr-sec'>FACET INSPECTOR · MATCHED EVIDENCE</div>", unsafe_allow_html=True)
        fidx = st.selectbox("Inspect facet", options=list(range(len(sel_prop.facets))),
                            format_func=lambda i: (lambda f, v: f"{f.fid} · {SEV_NAMES[v['cls']]} · Δ {f.score:.2f} · conf {v['conf']:.2f}"
                                                   )(sel_prop.facets[i], views[f"{sel_prop.pid}:{sel_prop.facets[i].fid}"]),
                            key=f"rr_fsel_{sel_pid}")
        f = sel_prop.facets[fidx]; v = views[f"{sel_prop.pid}:{f.fid}"]
        x0, y0, x1, y1 = sel_prop.bbox
        sx, sy = QW / (x1 - x0), (QW * 2 // 3) / (y1 - y0)
        xs = [(px - x0) * sx for px, py in f.poly]; ys = [(py - y0) * sy for px, py in f.poly]
        pad = 14
        cx0 = max(0, int(min(xs)) - pad); cy0 = max(0, int(min(ys)) - pad)
        cx1 = min(QW, int(max(xs)) + pad); cy1 = min(QW * 2 // 3, int(max(ys)) + pad)
        ic1, ic2 = st.columns(2)
        with ic1: img_show(tiles["post_ov"][cy0:cy1, cx0:cx1], f"Post-event · {f.fid} ({f.orient}-facing)")
        with ic2: img_show(tiles["heat"][cy0:cy1, cx0:cx1], f"Change evidence · Δ {f.score:.2f}")
        st.markdown(
            f"<div style='font-family:var(--mono);font-size:.64rem;color:#8fa3bf;margin:4px 0 8px'>"
            f"{esc(f.material)} · age est. {f.age_yr} yr ±3 (texture) · {f.area_m2:.0f} m² · ≈{f.impacts} hail impacts"
            f"{' · TARP colour-evidence detected' if f.tarp_det else ''}</div>", unsafe_allow_html=True)
        key = f"{sel_prop.pid}:{f.fid}"
        ac1, ac2, ac3 = st.columns([1, 1.35, 0.8])
        with ac1:
            if st.button("✓ Accept prediction", key=f"acc_{key}", disabled=v["status"] == "accepted"):
                set_override(key, dict(cls=v["cls"], conf=v["conf"], status="accepted"),
                             "ACCEPT", f"{SEV_NAMES[v['cls']]} conf {v['conf']:.2f}")
                st.toast(f"{f.fid} accepted · logged to audit trail", icon="✅")
                st.rerun()
        with ac2:
            new_cls = st.selectbox("Override severity", SEV_NAMES, index=v["cls"], key=f"ovr_{key}")
        with ac3:
            if st.button("Apply ✎", key=f"apply_{key}"):
                set_override(key, dict(cls=SEV_NAMES.index(new_cls), conf=1.0, status="corrected"),
                             "CORRECT", f"{SEV_NAMES[v['cls']]} → {new_cls}")
                st.toast(f"{f.fid} corrected → {new_cls} · queued for active learning · metrics updated", icon="✎")
                st.rerun()
        pc1, pc2, pc3 = st.columns([1.15, 1.3, 0.9])
        with pc1:
            if st.button("✓ Accept all facets", key=f"accall_{sel_pid}"):
                for f2 in sel_prop.facets:
                    k2 = f"{sel_prop.pid}:{f2.fid}"; v2 = views[k2]
                    if v2["status"] not in ("accepted", "corrected"):
                        set_override(k2, dict(cls=v2["cls"], conf=v2["conf"], status="accepted"),
                                     "ACCEPT", f"{SEV_NAMES[v2['cls']]} conf {v2['conf']:.2f}")
                st.toast(f"{sel_prop.claim}: all facets accepted", icon="✅")
                st.rerun()
        with pc2:
            if pdf_bytes:
                st.download_button("⬇ Download claim packet (PDF)", data=pdf_bytes,
                                   file_name=f"RoofRisk_{sel_prop.claim}.pdf", mime="application/pdf",
                                   key="rr_dl_pdf_main", type="primary")
            else:
                st.download_button("⬇ Evidence bundle (JSON)",
                                   data=build_json(scene, sel_prop, views, sel_roll, tau, st.session_state["rr_audit"]),
                                   file_name=f"RoofRisk_{sel_prop.claim}.json", mime="application/json",
                                   key="rr_dl_json_main", type="primary")
        with pc3:
            if st.button("↩ Undo", key="rr_undo_claim", disabled=not st.session_state["rr_undo"]):
                k, prev = st.session_state["rr_undo"].pop()
                if prev is None: st.session_state["rr_ov"].pop(k, None)
                else: st.session_state["rr_ov"][k] = prev
                push_audit("UNDO", k, "reverted last review action")
                st.toast("Last review action undone", icon="↩")
                st.rerun()

    with st.expander("⟟ Pipeline trace · typed stage I/O (full simulation log)"):
        st.markdown(log_html(st.session_state.get("rr_sim_log", sim_lines)), unsafe_allow_html=True)
        st.markdown(
            "<div style='font-family:var(--mono);font-size:.62rem;color:#5f7392;margin-top:8px'>"
            + " · ".join(f"{k}: {esc(vv)}" for k, vv in MODELS.items()) + "</div>", unsafe_allow_html=True)

# ================= TAB 2 : PORTFOLIO =================
with tab_port:
    st.markdown(
        f"<div class='{anim}' style='display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px'>"
        f"<span class='rr-chip'>⛈ {esc(storm['cat'])} · {esc(storm['name'])}</span>"
        f"<span class='rr-chip'>{esc(storm['date'])}</span><span class='rr-chip'>hail {esc(storm['hail'])}</span>"
        f"<span class='rr-chip'>wind {esc(storm['wind'])}</span>"
        f"<span class='rr-chip'>{scene['meta']['parcels']} parcels · {scene['meta']['facets']} facets</span>"
        f"<span class='rr-chip' style='border-color:#155e75;color:#7ee7f5'>flagged {metrics['flagged_n']} · reserve {money(metrics['exposure'])}</span></div>",
        unsafe_allow_html=True)
    mc1, mc2 = st.columns([2.1, 1])
    with mc1:
        st.markdown("<div class='rr-sec'>STORM FOOTPRINT · POST-EVENT ORTHOMOSAIC</div>", unsafe_allow_html=True)
        if PLOTLY_OK:
            event = plotly_show(fig_map(scene, rolls, sel_pid), key="rr_map", selectable=True)
            try:
                pts = event.selection.points if event and event.selection else []
                if pts:
                    pid = pts[0]["customdata"][0]
                    if pid != st.session_state["rr_map_last"]:
                        st.session_state["rr_map_last"] = pid
                        st.session_state["rr_sel"] = pid
                        addr = next(p.address for p in scene["props"] if p.pid == pid)
                        st.toast(f"Selected {addr} — open Live Assessment to inspect", icon="🛰️")
                        st.rerun()
            except Exception:
                pass
        else:
            img_show(scene["post"][:], "Post-event orthomosaic (plotly unavailable — install requirements for interactive map)")
        st.markdown("<div style='font-family:var(--mono);font-size:.6rem;color:#5f7392;letter-spacing:.08em'>"
                    "MARKER SIZE ∝ RESERVE ESTIMATE · COLOUR = SEVERITY · CLICK A MARKER TO SELECT · CYAN RING = VIEWING</div>",
                    unsafe_allow_html=True)
    with mc2:
        st.markdown("<div class='rr-sec'>EXPOSURE</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='rr-kpis' style='grid-template-columns:1fr 1fr'>"
                    + kpi_html("TOTAL RESERVE", money(metrics["exposure"]), "flagged parcels", AMBER)
                    + kpi_html("FLAGGED", f"{metrics['flagged_n']}/{scene['meta']['parcels']}", f"τ={tau:.2f}", RED)
                    + "</div>", unsafe_allow_html=True)
        if PLOTLY_OK:
            plotly_show(fig_sevdist(scene, rolls), key="rr_sevdist")
        zone_rows = []
        for z in ["NW", "NE", "SW", "SE"]:
            zp = [p for p in scene["props"] if p.zone == z]
            fl = [p for p in zp if rolls[p.pid]["flagged"]]
            zone_rows.append(f"<tr><td style='font-family:var(--mono);color:{CYAN}'>{z}</td><td>{len(zp)}</td>"
                             f"<td>{len(fl)}</td><td>{money(sum(rolls[p.pid]['estimate'] for p in fl))}</td></tr>")
        st.markdown("<div class='rr-tablewrap'><table class='rr-table'><thead><tr><th>ZONE</th><th>PARCELS</th>"
                    "<th>FLAGGED</th><th>RESERVE</th></tr></thead><tbody>" + "".join(zone_rows) + "</tbody></table></div>",
                    unsafe_allow_html=True)
        st.markdown("<div class='rr-sec'>TOP RISKS</div>", unsafe_allow_html=True)
        top = sorted(scene["props"], key=lambda p: -rolls[p.pid]["estimate"])[:3]
        for p in top:
            r = rolls[p.pid]
            tc1, tc2 = st.columns([3, 1], vertical_alignment="center")
            with tc1:
                st.markdown(f"<div class='rr-addr'><div class='a'>{esc(p.address)}</div>"
                            f"<div class='m'>{sev_chip(r['pred'], True)} <span style='color:#8fa3bf'>{money(r['estimate'])} · Δ {r['score']:.2f}</span></div></div>",
                            unsafe_allow_html=True)
            with tc2:
                if st.button("Inspect", key=f"top_{p.pid}"):
                    st.session_state["rr_sel"] = p.pid
                    st.toast("Parcel selected — open Live Assessment tab", icon="🛰️")
                    st.rerun()

# ================= TAB 3 : METRICS & AUDIT =================
with tab_metrics:
    st.markdown(
        f"<div class='rr-kpis {anim}'>"
        + kpi_html("F1 (LIVE)", f"{metrics['f1']:.3f}", f"TP {metrics['tp']} · FP {metrics['fp']} · FN {metrics['fn']}", CYAN)
        + kpi_html("RANK ρ", f"{metrics['rho']:.3f}", "severity ordering vs truth", GREEN)
        + kpi_html("FPR", f"{metrics['fpr']:.3f}", "false alarms on undamaged facets", RED)
        + kpi_html("ECE", f"{metrics['ece']:.3f}", "expected calibration error", BLUE)
        + kpi_html("ACTIVE LEARNING", str(metrics["al_count"]), "human corrections queued", MAGENTA)
        + "</div>", unsafe_allow_html=True)
    if PLOTLY_OK:
        cc1, cc2 = st.columns(2)
        with cc1: plotly_show(fig_sweep(taus_sw, f1s_sw, precs_sw, recs_sw, tau), key="rr_sweep")
        with cc2: plotly_show(fig_confusion(metrics["cm"]), key="rr_cm")
        cc3, cc4 = st.columns(2)
        with cc3: plotly_show(fig_reliability(metrics["rel_c"], metrics["rel_a"], metrics["rel_n"], metrics["ece"]), key="rr_rel")
        with cc4: plotly_show(fig_baselines(metrics["f1"], metrics["triage_med"]), key="rr_base")
    else:
        st.markdown(f"<div class='rr-note' style='--nc:{AMBER}'>Install plotly (in requirements.txt) for interactive charts. "
                    f"Live values — F1 {metrics['f1']:.3f} · ρ {metrics['rho']:.3f} · FPR {metrics['fpr']:.3f} · ECE {metrics['ece']:.3f}</div>",
                    unsafe_allow_html=True)

    st.markdown("<div class='rr-sec'>PER-SLICE EVALUATION · MINIMUM GATE F1 ≥ 0.80</div>", unsafe_allow_html=True)
    srows = []
    for s in metrics["slices"]:
        chip = (f"<span style='color:{GREEN};font-family:var(--mono);font-size:.64rem'>PASS</span>" if s["ok"]
                else f"<span style='color:{RED};font-family:var(--mono);font-size:.64rem'>BELOW GATE → REVIEW</span>")
        srows.append(f"<tr><td style='font-family:var(--mono);color:{CYAN}'>{esc(s['slice'])}</td>"
                     f"<td>{s['n']}</td><td>{s['f1']:.3f}</td><td>{chip}</td></tr>")
    st.markdown("<div class='rr-tablewrap'><table class='rr-table'><thead><tr><th>SLICE</th><th>FACETS n</th>"
                "<th>F1</th><th>GATE</th></tr></thead><tbody>" + "".join(srows) + "</tbody></table></div>",
                unsafe_allow_html=True)
    st.markdown(f"<div class='rr-note' style='--nc:{BLUE}'>Slices below gate are routed to the human-review queue rather than "
                f"auto-decisioned. Corrections above feed the active-learning set and update every metric on this page immediately.</div>",
                unsafe_allow_html=True)

    qc1, qc2 = st.columns([1.25, 1])
    with qc1:
        st.markdown("<div class='rr-sec'>HUMAN-IN-THE-LOOP · LOW-CONFIDENCE QUEUE</div>", unsafe_allow_html=True)
        review = sorted(metrics["review"], key=lambda v: v["conf"])[:6]
        if not review:
            st.markdown(f"<div class='rr-note' style='--nc:{GREEN}'>Queue clear — all low-confidence predictions have been "
                        f"accepted or corrected. ✓</div>", unsafe_allow_html=True)
        pmap = {p.pid: p for p in scene["props"]}
        for v in review:
            p = pmap[v["pid"]]
            r1, r2, r3, r4 = st.columns([2.6, 0.9, 1.25, 0.75], vertical_alignment="center")
            with r1:
                st.markdown(f"<div class='rr-addr'><div class='a' style='font-size:.78rem'>{esc(p.address)} · "
                            f"<span style='color:{CYAN};font-family:var(--mono)'>{v['fid']}</span></div>"
                            f"<div class='m'>{sev_chip(v['cls'], True)} Δ {v['score']:.2f} · conf <span style='color:{RED}'>{v['conf']:.2f}</span></div></div>",
                            unsafe_allow_html=True)
            with r2:
                if st.button("✓ Accept", key=f"rq_acc_{v['key']}"):
                    set_override(v["key"], dict(cls=v["cls"], conf=v["conf"], status="accepted"),
                                 "ACCEPT", f"{SEV_NAMES[v['cls']]} conf {v['conf']:.2f}")
                    st.toast(f"{v['fid']} accepted", icon="✅"); st.rerun()
            with r3:
                nc = st.selectbox("Override", SEV_NAMES, index=v["cls"], key=f"rq_ovr_{v['key']}",
                                  label_visibility="collapsed")
            with r4:
                if st.button("Apply", key=f"rq_app_{v['key']}"):
                    set_override(v["key"], dict(cls=SEV_NAMES.index(nc), conf=1.0, status="corrected"),
                                 "CORRECT", f"{SEV_NAMES[v['cls']]} → {nc}")
                    st.toast(f"Corrected → {nc} · active learning +1", icon="✎"); st.rerun()
    with qc2:
        st.markdown("<div class='rr-sec'>AUDIT TRAIL</div>", unsafe_allow_html=True)
        ac1, ac2 = st.columns([1, 1.4])
        with ac1:
            if st.button("↩ Undo last", key="rr_undo_metrics", disabled=not st.session_state["rr_undo"]):
                k, prev = st.session_state["rr_undo"].pop()
                if prev is None: st.session_state["rr_ov"].pop(k, None)
                else: st.session_state["rr_ov"][k] = prev
                push_audit("UNDO", k, "reverted last review action")
                st.toast("Undone", icon="↩"); st.rerun()
        with ac2:
            st.download_button("⬇ Audit + evidence (JSON)",
                               data=build_json(scene, sel_prop, views, sel_roll, tau, st.session_state["rr_audit"]),
                               file_name=f"RoofRisk_{sel_prop.claim}_audit.json", mime="application/json",
                               key="rr_dl_audit")
        audit = st.session_state["rr_audit"]
        if not audit:
            st.markdown("<div class='rr-note'>No review actions yet. Accept or correct a prediction — every action is "
                        "hash-chained here and embedded in the exported claim packet.</div>", unsafe_allow_html=True)
        else:
            arows = []
            for a in reversed(audit[-10:]):
                col = {"ACCEPT": GREEN, "CORRECT": CYAN, "UNDO": AMBER}.get(a["action"], MUT)
                arows.append(f"<tr><td style='font-family:var(--mono);font-size:.62rem;color:#5f7392'>{a['ts']}</td>"
                             f"<td style='font-family:var(--mono);font-size:.62rem;color:{col}'>{a['action']}</td>"
                             f"<td style='font-family:var(--mono);font-size:.62rem'>{esc(a['target'])}</td>"
                             f"<td style='font-size:.66rem'>{esc(a['detail'])}</td>"
                             f"<td style='font-family:var(--mono);font-size:.6rem;color:#5f7392'>#{a['hash']}</td></tr>")
            st.markdown("<div class='rr-tablewrap'><table class='rr-table'><thead><tr><th>UTC</th><th>ACTION</th>"
                        "<th>TARGET</th><th>DETAIL</th><th>HASH</th></tr></thead><tbody>" + "".join(arows) + "</tbody></table></div>",
                        unsafe_allow_html=True)

    with st.expander("⟟ Data & model register · licences · failure modes"):
        lrows = "".join(f"<tr><td>{esc(a)}</td><td>{esc(b)}</td><td style='font-family:var(--mono);font-size:.64rem;color:{CYAN}'>{esc(c)}</td></tr>"
                        for a, b, c in LICENCE_REGISTER)
        st.markdown("<div class='rr-tablewrap'><table class='rr-table'><thead><tr><th>DATASET</th><th>STATUS</th>"
                    "<th>LICENCE</th></tr></thead><tbody>" + lrows + "</tbody></table></div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='font-family:var(--mono);font-size:.64rem;color:#8fa3bf;margin-top:10px;line-height:2'>"
            + "<br>".join(f"{k}: {esc(vv)}" for k, vv in MODELS.items())
            + "<br>Known failure modes (simulated): specular wet roofs, deep tree occlusion, sub-10 cm GSD, "
              "pre-existing tarps, adjacent-facet heat bleed. OOD inputs rejected at quality gate."
            + "<br>Privacy: no people present in synthetic aerials; production pipeline blurs persons/vehicles per GDPR policy."
            + "</div>", unsafe_allow_html=True)

# ---------------- footer
st.markdown(
    "<div class='rr-foot'>ROOFRISK · CV-03 · COMPUTER VISION &amp; VISUAL INTELLIGENCE — REMOTE SENSING / CHANGE DETECTION<br>"
    "SEEDED SYNTHETIC DEMONSTRATION · DECISION SUPPORT ONLY — NOT A COVERAGE DETERMINATION<br>"
    "facet-seg v0.9.2 · change v0.8.1 · severity v0.7.4 · LoFTR coreg · © 2026</div>",
    unsafe_allow_html=True)

st.session_state["rr_first_paint"] = False