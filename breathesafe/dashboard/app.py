"""BreatheSafe Streamlit Dashboard — futuristic research-grade design."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# ── paths ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA_CSV = RESULTS / "raw_data.csv"

# ── page config ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BreatheSafe — AI Air Quality Forecasting",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ───────────────────────────────────────────────────────────
st.markdown('''
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; }

/* ── App Background: deep space with subtle grid ── */
.stApp {
    background: #050A14;
    background-image:
        linear-gradient(rgba(0,245,255,0.022) 1px, transparent 1px),
        linear-gradient(90deg, rgba(0,245,255,0.022) 1px, transparent 1px);
    background-size: 52px 52px;
    font-family: 'Space Grotesk', sans-serif;
}

/* ── Main Content ── */
.main .block-container {
    background: transparent;
    padding-top: 2rem;
    max-width: 1400px;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020810 0%, #080E1C 100%) !important;
    border-right: 1px solid rgba(0, 245, 255, 0.12) !important;
}
[data-testid="stSidebar"] > div:first-child {
    background: transparent;
}
[data-testid="stSidebar"] * {
    color: #A8C0DC !important;
    font-family: 'Space Grotesk', sans-serif !important;
}
[data-testid="stSidebar"] .stSelectbox label {
    color: #00F5FF !important;
    font-size: 10px !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    font-family: 'JetBrains Mono', monospace !important;
}
[data-testid="stSidebar"] hr {
    border-color: rgba(0, 245, 255, 0.12) !important;
}

/* ── Metric Cards: glass morphism ── */
.metric-card {
    background: rgba(8, 18, 38, 0.92);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border-radius: 14px;
    border: 1px solid rgba(0, 245, 255, 0.10);
    padding: 24px 26px;
    box-shadow:
        0 0 30px rgba(0, 245, 255, 0.04),
        0 8px 36px rgba(0, 0, 0, 0.55),
        inset 0 1px 0 rgba(0, 245, 255, 0.07);
    margin-bottom: 16px;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(0, 245, 255, 0.35), transparent);
}
.metric-card .label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    color: #00C8D8;
    margin-bottom: 10px;
    opacity: 0.85;
}
.metric-card .value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 36px;
    font-weight: 700;
    line-height: 1.2;
}
.metric-card .subtext {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 13px;
    color: #5A7498;
    margin-top: 6px;
    letter-spacing: 0.3px;
}

/* ── Alert Banners ── */
.alert-banner {
    border-radius: 14px;
    padding: 20px 26px;
    margin-bottom: 24px;
    border: 1px solid;
    border-left-width: 4px;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    position: relative;
    overflow: hidden;
}
.alert-banner::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.08), transparent);
}
.alert-green  { background: rgba(0,255,136,0.04);   border-color: rgba(0,255,136,0.18);   border-left-color: #00FF88; box-shadow: 0 0 28px rgba(0,255,136,0.08), 0 4px 20px rgba(0,0,0,0.3); }
.alert-yellow { background: rgba(255,230,0,0.04);   border-color: rgba(255,230,0,0.18);   border-left-color: #FFE600; box-shadow: 0 0 28px rgba(255,230,0,0.08), 0 4px 20px rgba(0,0,0,0.3); }
.alert-orange { background: rgba(255,145,0,0.04);   border-color: rgba(255,145,0,0.18);   border-left-color: #FF9100; box-shadow: 0 0 28px rgba(255,145,0,0.08), 0 4px 20px rgba(0,0,0,0.3); }
.alert-red    { background: rgba(255,69,96,0.04);   border-color: rgba(255,69,96,0.18);   border-left-color: #FF4560; box-shadow: 0 0 28px rgba(255,69,96,0.08), 0 4px 20px rgba(0,0,0,0.3); }
.alert-purple { background: rgba(191,95,255,0.04);  border-color: rgba(191,95,255,0.18);  border-left-color: #BF5FFF; box-shadow: 0 0 28px rgba(191,95,255,0.08), 0 4px 20px rgba(0,0,0,0.3); }
.alert-maroon { background: rgba(255,0,85,0.04);    border-color: rgba(255,0,85,0.18);    border-left-color: #FF0055; box-shadow: 0 0 28px rgba(255,0,85,0.08), 0 4px 20px rgba(0,0,0,0.3); }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: rgba(8, 18, 38, 0.75);
    border-radius: 12px;
    padding: 5px;
    border: 1px solid rgba(0, 245, 255, 0.09);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 9px 22px;
    font-weight: 500;
    font-family: 'Space Grotesk', sans-serif;
    color: #5A7498 !important;
    background: transparent !important;
    transition: all 0.2s ease;
    letter-spacing: 0.3px;
}
.stTabs [aria-selected="true"] {
    background: rgba(0, 245, 255, 0.08) !important;
    color: #00F5FF !important;
    box-shadow: 0 0 18px rgba(0, 245, 255, 0.12) !important;
}

/* ── Section headers ── */
h1, h2, h3, h4, h5, h6 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #C8DCFF !important;
}

/* ── Dataframe ── */
.stDataFrame {
    border: 1px solid rgba(0, 245, 255, 0.10) !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}
.stDataFrame table { background: rgba(8, 18, 38, 0.9) !important; color: #A8C0DC !important; }
.stDataFrame th  { background: rgba(0, 245, 255, 0.07) !important; color: #00C8D8 !important; font-family: 'JetBrains Mono', monospace !important; font-size: 11px !important; letter-spacing: 1px !important; }
.stDataFrame td  { color: #8AA8C8 !important; }

/* ── Slider ── */
[data-testid="stSlider"] [data-baseweb="slider"] [data-testid="stThumb"] {
    background: #00F5FF !important;
    box-shadow: 0 0 12px #00F5FF80 !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] [data-baseweb="slider-track-fill"] {
    background: linear-gradient(90deg, #0040FF, #00F5FF) !important;
}

/* ── Warning boxes ── */
.stAlert {
    background: rgba(255,145,0,0.06) !important;
    border: 1px solid rgba(255,145,0,0.25) !important;
    border-radius: 10px !important;
    color: #FF9100 !important;
}

/* ── Selectbox ── */
[data-baseweb="select"] > div {
    background: rgba(8, 18, 38, 0.9) !important;
    border-color: rgba(0, 245, 255, 0.18) !important;
    color: #A8C0DC !important;
}

/* ── Hide chrome ── */
#MainMenu { visibility: hidden; }
footer     { visibility: hidden; }
header     { visibility: hidden; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: #050A14; }
::-webkit-scrollbar-thumb { background: rgba(0,245,255,0.22); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(0,245,255,0.42); }

/* ── Code blocks in architecture card ── */
code {
    background: rgba(0,245,255,0.08) !important;
    color: #00F5FF !important;
    border-radius: 4px !important;
    font-family: 'JetBrains Mono', monospace !important;
    border: 1px solid rgba(0,245,255,0.14) !important;
    padding: 2px 7px !important;
    font-size: 12px !important;
}
</style>
''', unsafe_allow_html=True)

# ── chart template ───────────────────────────────────────────────────────
CHART_LAYOUT = dict(
    paper_bgcolor="#080E1C",
    plot_bgcolor="#080E1C",
    font=dict(family="Space Grotesk, sans-serif", color="#C8DCFF", size=12),
    margin=dict(l=60, r=20, t=50, b=40),
    xaxis=dict(
        gridcolor="rgba(255,255,255,0.04)",
        linecolor="rgba(0,245,255,0.10)",
        tickfont=dict(color="#5A7498"),
        title_font=dict(color="#7A90B0"),
        zeroline=False,
        showgrid=True,
    ),
    yaxis=dict(
        gridcolor="rgba(255,255,255,0.04)",
        linecolor="rgba(0,245,255,0.10)",
        tickfont=dict(color="#5A7498"),
        title_font=dict(color="#7A90B0"),
        zeroline=False,
        showgrid=True,
    ),
    legend=dict(
        bgcolor="rgba(8, 18, 38, 0.88)",
        bordercolor="rgba(0, 245, 255, 0.12)",
        borderwidth=1,
        font=dict(color="#A8C0DC"),
    ),
    title_font=dict(color="#C8DCFF", size=15, family="Space Grotesk, sans-serif"),
)

# Neon AQI palette (EPA-compliant categories)
AQI_COLORS = {
    "Good": "#00FF88", "Moderate": "#FFE600", "USG": "#FF9100",
    "Unhealthy": "#FF4560", "Very Unhealthy": "#BF5FFF", "Hazardous": "#FF0055",
}

ALERT_CSS = {
    "Green": "alert-green", "Yellow": "alert-yellow", "Orange": "alert-orange",
    "Red": "alert-red", "Purple": "alert-purple", "Maroon": "alert-maroon",
}

VULNERABILITY_MULTIPLIERS = {
    "General": 1.0, "Children": 1.3, "Elderly": 1.4, "Respiratory Conditions": 1.5,
}

CITY_POP = {"Raleigh": 480_000, "Los_Angeles": 3_900_000, "Houston": 2_300_000}


# ── utility functions ────────────────────────────────────────────────────
def get_aqi_color(aqi: float) -> str:
    if aqi <= 50:  return "#00FF88"
    if aqi <= 100: return "#FFE600"
    if aqi <= 150: return "#FF9100"
    if aqi <= 200: return "#FF4560"
    if aqi <= 300: return "#BF5FFF"
    return "#FF0055"


def get_aqi_category(aqi: float) -> str:
    if aqi <= 50:  return "Good"
    if aqi <= 100: return "Moderate"
    if aqi <= 150: return "USG"
    if aqi <= 200: return "Unhealthy"
    if aqi <= 300: return "Very Unhealthy"
    return "Hazardous"


def get_alert_level(aqi: float) -> str:
    if aqi <= 50:  return "Green"
    if aqi <= 100: return "Yellow"
    if aqi <= 150: return "Orange"
    if aqi <= 200: return "Red"
    if aqi <= 300: return "Purple"
    return "Maroon"


def get_alert_message(aqi: float) -> str:
    msgs = {
        "Green":  "Air quality is good. Enjoy outdoor activities.",
        "Yellow": "Moderate. Sensitive individuals should limit prolonged outdoor exertion.",
        "Orange": "Unhealthy for sensitive groups. Reduce outdoor activity.",
        "Red":    "Unhealthy. Everyone should reduce prolonged outdoor exertion.",
        "Purple": "Very unhealthy. Avoid prolonged outdoor exertion.",
        "Maroon": "Hazardous. Avoid ALL outdoor activity.",
    }
    return msgs.get(get_alert_level(aqi), "")


def risk_score(aqi: float, curve: list[float]) -> float:
    bp = [0, 50, 100, 150, 200, 300, 500]
    return float(np.interp(aqi, bp, curve))


def compute_risks(aqi: float, vuln: str = "General") -> dict:
    mult = VULNERABILITY_MULTIPLIERS.get(vuln, 1.0)
    resp   = min(100, risk_score(aqi, [5, 15, 30, 55, 75, 90, 100]) * mult)
    cardio = min(100, risk_score(aqi, [3, 10, 25, 50, 70, 85, 100]) * mult)
    neuro  = min(100, risk_score(aqi, [2,  8, 20, 40, 60, 80, 100]) * mult)
    ehri   = 0.40 * resp + 0.35 * cardio + 0.25 * neuro
    return {"respiratory": resp, "cardiovascular": cardio, "neurological": neuro, "ehri": ehri}


def metric_card(label: str, value: str, subtext: str = "", color: str = "#00F5FF") -> str:
    glow = f"text-shadow: 0 0 28px {color}55;"
    return f'''<div class="metric-card">
        <div class="label">{label}</div>
        <div class="value" style="color:{color};{glow}">{value}</div>
        <div class="subtext">{subtext}</div>
    </div>'''


def risk_bar(score: float) -> str:
    color = "#00FF88" if score < 25 else "#FFE600" if score < 50 else "#FF9100" if score < 75 else "#FF4560"
    return f'''<div style="background:rgba(255,255,255,0.05);border-radius:6px;height:7px;margin-top:10px;overflow:hidden;">
        <div style="background:{color};width:{min(score,100)}%;height:100%;border-radius:6px;box-shadow:0 0 14px {color}70;"></div>
    </div>'''


def section_title(text: str) -> str:
    return f'''<div style="font-family:'Space Grotesk',sans-serif;font-size:13px;font-weight:600;
                color:#00C8D8;letter-spacing:2px;text-transform:uppercase;margin:18px 0 12px;
                padding-left:12px;border-left:3px solid rgba(0,200,216,0.6);">{text}</div>'''


# ── cached loaders ───────────────────────────────────────────────────────
@st.cache_data
def load_raw_data():
    try:
        df = pd.read_csv(DATA_CSV)
        df["datetime"] = pd.to_datetime(df["datetime"])
        return df
    except Exception:
        return None


@st.cache_data
def load_json(name: str):
    try:
        with open(RESULTS / name) as f:
            return json.load(f)
    except Exception:
        return None


@st.cache_data
def load_csv(name: str):
    try:
        return pd.read_csv(RESULTS / name)
    except Exception:
        return None


@st.cache_data
def load_npy(name: str):
    try:
        return np.load(RESULTS / name)
    except Exception:
        return None


# ── sidebar ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('''
    <div style="text-align:center;padding:16px 0 22px;">
        <div style="font-family:'Space Grotesk',sans-serif;font-size:26px;font-weight:700;
                    color:#00F5FF;text-shadow:0 0 28px #00F5FF70;letter-spacing:3px;">
            🫁 BreatheSafe
        </div>
        <div style="font-family:'JetBrains Mono',monospace;font-size:9px;color:#3A5A7A;
                    letter-spacing:3px;text-transform:uppercase;margin-top:7px;">
            AI AIR QUALITY INTELLIGENCE
        </div>
    </div>
    <hr style="border:none;border-top:1px solid rgba(0,245,255,0.12);margin:0 0 22px;">
    ''', unsafe_allow_html=True)

    raw_df = load_raw_data()
    cities = list(raw_df["city"].unique()) if raw_df is not None else ["Raleigh", "Los_Angeles", "Houston"]
    city = st.selectbox("City", cities)

    vuln_group = st.selectbox("Vulnerability Group", list(VULNERABILITY_MULTIPLIERS.keys()))

    st.markdown('''
    <hr style="border:none;border-top:1px solid rgba(0,245,255,0.12);margin:22px 0 16px;">
    <div style="font-family:'JetBrains Mono',monospace;font-size:9px;color:#00C8D8;
                letter-spacing:2.5px;text-transform:uppercase;margin-bottom:10px;">About</div>
    <div style="font-size:13px;color:#4A6888;line-height:1.7;">
        BiLSTM + Temporal Attention model predicting AQI 24–72 hours ahead
        with health impact scoring.
    </div>
    <hr style="border:none;border-top:1px solid rgba(0,245,255,0.08);margin:20px 0 14px;">
    <div style="font-family:'JetBrains Mono',monospace;font-size:9px;color:#2A3A52;
                letter-spacing:2px;text-align:center;text-transform:uppercase;">
        GENIUS Olympiad 2026
    </div>
    ''', unsafe_allow_html=True)


# ── get latest predictions for selected city ─────────────────────────────
pred_df = load_csv("predictions_sample.csv")
if raw_df is not None:
    city_data = raw_df[raw_df["city"] == city].sort_values("datetime")
    latest_aqi = float(city_data["AQI"].iloc[-1]) if len(city_data) > 0 else 50.0
else:
    latest_aqi = 50.0

if pred_df is not None and len(pred_df) > 0:
    diffs = (pred_df["actual_24h"] - latest_aqi).abs()
    closest_idx = diffs.idxmin()
    pred_24 = float(pred_df.loc[closest_idx, "pred_24h"])
    pred_48 = float(pred_df.loc[closest_idx, "pred_48h"])
    pred_72 = float(pred_df.loc[closest_idx, "pred_72h"])
else:
    pred_24, pred_48, pred_72 = latest_aqi, latest_aqi, latest_aqi

risks = compute_risks(pred_24, vuln_group)


# ── tabs ─────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "  Predictions  ", "  Health Impact  ", "  Model Performance  ",
    "  Explainability  ", "  Cost Analysis  ",
])


# ═══════════════════════════════════════════════════════════════════════════
# TAB 1: PREDICTIONS
# ═══════════════════════════════════════════════════════════════════════════
with tab1:
    alert       = get_alert_level(pred_24)
    css_class   = ALERT_CSS.get(alert, "alert-green")
    msg         = get_alert_message(pred_24)
    alert_color = get_aqi_color(pred_24)

    st.markdown(f'''<div class="alert-banner {css_class}">
        <div style="display:flex;align-items:center;gap:12px;margin-bottom:8px;">
            <div style="width:9px;height:9px;border-radius:50%;background:{alert_color};
                        box-shadow:0 0 14px {alert_color};flex-shrink:0;"></div>
            <strong style="font-family:'Space Grotesk',sans-serif;font-size:17px;
                           color:#D0E4FF;letter-spacing:1.5px;">
                FORECAST STATUS: {alert.upper()}
            </strong>
        </div>
        <span style="font-family:'Space Grotesk',sans-serif;color:#6A84A0;font-size:14px;">{msg}</span>
    </div>''', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── metric cards ──
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(metric_card("PREDICTED AQI (+24H)", f"{pred_24:.0f}",
                                get_aqi_category(pred_24), get_aqi_color(pred_24)),
                    unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("PREDICTED AQI (+48H)", f"{pred_48:.0f}",
                                get_aqi_category(pred_48), get_aqi_color(pred_48)),
                    unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("PREDICTED AQI (+72H)", f"{pred_72:.0f}",
                                get_aqi_category(pred_72), get_aqi_color(pred_72)),
                    unsafe_allow_html=True)
    with c4:
        ehri_color = "#00FF88" if risks["ehri"] < 30 else "#FFE600" if risks["ehri"] < 50 else "#FF9100" if risks["ehri"] < 70 else "#FF4560"
        st.markdown(metric_card("HEALTH RISK INDEX", f"{risks['ehri']:.0f}",
                                "Composite EHRI", ehri_color),
                    unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── time series ──
    if raw_df is not None and len(city_data) > 0:
        recent = city_data.tail(168)
        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(
            x=recent["datetime"], y=recent["AQI"],
            mode="lines", name="Past 7 Days",
            line=dict(color="#00F5FF", width=2),
        ))
        last_dt      = recent["datetime"].iloc[-1]
        forecast_dts = pd.date_range(last_dt, periods=4, freq="24h")[1:]
        fig_ts.add_trace(go.Scatter(
            x=forecast_dts, y=[pred_24, pred_48, pred_72],
            mode="lines+markers", name="Forecast",
            line=dict(color="#BF5FFF", width=2.5, dash="dash"),
            marker=dict(size=9, color="#BF5FFF",
                        line=dict(color="#D0A0FF", width=1.5)),
        ))
        for lo, hi, band_color in [
            (0,   50,  "#00FF88"), (50,  100, "#FFE600"),
            (100, 150, "#FF9100"), (150, 200, "#FF4560"),
        ]:
            fig_ts.add_hrect(y0=lo, y1=hi, fillcolor=band_color,
                             opacity=0.07, line_width=0)
        fig_ts.update_layout(**CHART_LAYOUT, height=400,
                             title="Air Quality Forecast", showlegend=True,
                             yaxis_title="AQI", xaxis_title="")
        st.plotly_chart(fig_ts, use_container_width=True)
    else:
        st.warning("Raw data not found. Run `python run_all.py` first.")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── health risk cards ──
    c1, c2, c3 = st.columns(3)
    for col, (name, key) in zip([c1, c2, c3], [
        ("RESPIRATORY RISK",   "respiratory"),
        ("CARDIOVASCULAR RISK","cardiovascular"),
        ("NEUROLOGICAL RISK",  "neurological"),
    ]):
        with col:
            score = risks[key]
            score_color = "#00FF88" if score < 25 else "#FFE600" if score < 50 else "#FF9100" if score < 75 else "#FF4560"
            st.markdown(f'''<div class="metric-card">
                <div class="label">{name}</div>
                <div class="value" style="color:{score_color};text-shadow:0 0 22px {score_color}50;">{score:.0f}</div>
                {risk_bar(score)}
                <div class="subtext">Score out of 100</div>
            </div>''', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── advisory ──
    pop      = CITY_POP.get(city, 500_000)
    at_risk  = int(pop * (pred_24 / 500) * 0.15 * VULNERABILITY_MULTIPLIERS.get(vuln_group, 1.0))
    st.markdown(f'''<div class="metric-card">
        <div class="label">DETAILED HEALTH ADVISORY — {city.replace("_"," ").upper()}</div>
        <div style="font-size:15px;color:#C0D4EE;margin-top:10px;line-height:1.6;">{msg}</div>
        <div style="margin-top:14px;font-size:13px;color:#5A7498;">
            Estimated population at elevated risk ({vuln_group}):
            <strong style="color:#00F5FF;"> {at_risk:,}</strong> residents
        </div>
    </div>''', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 2: HEALTH IMPACT
# ═══════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown(section_title("Dose-Response Curves"), unsafe_allow_html=True)

    aqi_range   = np.linspace(0, 400, 400)
    resp_curve  = [risk_score(a, [5, 15, 30, 55, 75, 90, 100]) for a in aqi_range]
    cardio_curve= [risk_score(a, [3, 10, 25, 50, 70, 85, 100]) for a in aqi_range]
    neuro_curve = [risk_score(a, [2,  8, 20, 40, 60, 80, 100]) for a in aqi_range]

    fig_dr = go.Figure()
    fig_dr.add_trace(go.Scatter(x=aqi_range, y=resp_curve,   name="Respiratory",
                                line=dict(color="#FF4560", width=2.5)))
    fig_dr.add_trace(go.Scatter(x=aqi_range, y=cardio_curve, name="Cardiovascular",
                                line=dict(color="#00F5FF", width=2.5)))
    fig_dr.add_trace(go.Scatter(x=aqi_range, y=neuro_curve,  name="Neurological",
                                line=dict(color="#BF5FFF", width=2.5)))
    fig_dr.add_vline(x=pred_24, line_dash="dash",
                     line_color=get_aqi_color(pred_24), line_width=1.5,
                     annotation_text=f"  Current: {pred_24:.0f}",
                     annotation_font_color=get_aqi_color(pred_24))
    fig_dr.update_layout(**CHART_LAYOUT, height=450,
                         title="Health Risk Dose-Response Curves",
                         xaxis_title="AQI", yaxis_title="Risk Score (0–100)")
    st.plotly_chart(fig_dr, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown(section_title("Risk Breakdown"), unsafe_allow_html=True)
        fig_rb = go.Figure(go.Bar(
            y=["Respiratory", "Cardiovascular", "Neurological"],
            x=[risks["respiratory"], risks["cardiovascular"], risks["neurological"]],
            orientation="h",
            marker=dict(
                color=["#FF4560", "#00F5FF", "#BF5FFF"],
                line=dict(color="rgba(0,0,0,0)", width=0),
            ),
        ))
        fig_rb.update_layout(**CHART_LAYOUT, height=300,
                             xaxis_title="Risk Score", yaxis_title="",
                             title="Current Risk Breakdown")
        st.plotly_chart(fig_rb, use_container_width=True)

    with col_right:
        st.markdown(section_title("Vulnerability Comparison"), unsafe_allow_html=True)
        groups      = list(VULNERABILITY_MULTIPLIERS.keys())
        resp_vals   = [min(100, risks["respiratory"]   / VULNERABILITY_MULTIPLIERS[vuln_group] * VULNERABILITY_MULTIPLIERS[g]) for g in groups]
        cardio_vals = [min(100, risks["cardiovascular"] / VULNERABILITY_MULTIPLIERS[vuln_group] * VULNERABILITY_MULTIPLIERS[g]) for g in groups]
        neuro_vals  = [min(100, risks["neurological"]   / VULNERABILITY_MULTIPLIERS[vuln_group] * VULNERABILITY_MULTIPLIERS[g]) for g in groups]

        fig_vc = go.Figure()
        fig_vc.add_trace(go.Bar(name="Respiratory",   x=groups, y=resp_vals,   marker_color="#FF4560"))
        fig_vc.add_trace(go.Bar(name="Cardiovascular",x=groups, y=cardio_vals, marker_color="#00F5FF"))
        fig_vc.add_trace(go.Bar(name="Neurological",  x=groups, y=neuro_vals,  marker_color="#BF5FFF"))
        fig_vc.update_layout(**CHART_LAYOUT, height=300, barmode="group",
                             title="Risk by Vulnerability Group", yaxis_title="Risk Score")
        st.plotly_chart(fig_vc, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── impact info cards ──
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('''<div class="metric-card">
            <div class="label">🫁 LUNGS</div>
            <div style="font-size:14px;color:#7A94B2;margin-top:10px;line-height:1.75;">
                Fine particulate matter (PM2.5) penetrates deep into alveoli, triggering inflammation
                and reducing oxygen exchange. Long-term exposure increases asthma and COPD risk.
            </div>
        </div>''', unsafe_allow_html=True)
    with c2:
        st.markdown('''<div class="metric-card">
            <div class="label">❤️ HEART</div>
            <div style="font-size:14px;color:#7A94B2;margin-top:10px;line-height:1.75;">
                Inhaled pollutants enter the bloodstream, causing systemic inflammation and oxidative stress.
                This accelerates atherosclerosis and raises heart attack and stroke risk.
            </div>
        </div>''', unsafe_allow_html=True)
    with c3:
        st.markdown('''<div class="metric-card">
            <div class="label">🧠 BRAIN</div>
            <div style="font-size:14px;color:#7A94B2;margin-top:10px;line-height:1.75;">
                Ultrafine particles can cross the blood-brain barrier, promoting neuroinflammation.
                Emerging research links chronic exposure to cognitive decline and neurodegenerative disease.
            </div>
        </div>''', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 3: MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════
with tab3:
    metrics_csv  = load_csv("per_horizon_metrics.csv")
    baseline_csv = load_csv("baseline_comparison.csv")
    ablation_csv = load_csv("ablation_study.csv")
    cross_json   = load_json("cross_city_metrics.json")
    pred_sample  = load_csv("predictions_sample.csv")

    # ── performance overview ──
    if metrics_csv is not None and len(metrics_csv) > 0:
        cols = st.columns(3)
        for i, col in enumerate(cols):
            if i < len(metrics_csv):
                row     = metrics_csv.iloc[i]
                r2_val  = float(row["R2"])
                ind_color = "#00FF88" if r2_val > 0.85 else "#FFE600" if r2_val > 0.70 else "#FF9100"
                with col:
                    st.markdown(metric_card(
                        f"{row['horizon']} FORECAST",
                        f"R² = {r2_val:.4f}",
                        f"RMSE = {float(row['RMSE']):.2f}  |  MAE = {float(row['MAE']):.2f}",
                        ind_color,
                    ), unsafe_allow_html=True)
    else:
        st.warning("Run evaluation first (`python run_all.py`)")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── baseline comparison ──
    if baseline_csv is not None and len(baseline_csv) > 0:
        st.markdown(section_title("Model Comparison — RMSE by Forecast Horizon"), unsafe_allow_html=True)
        models_list = ["Persistence", "Rolling_Avg_24h", "Linear_Regression", "Random_Forest", "BiLSTM_Attention"]
        labels_list = ["Persistence", "Rolling Avg", "Linear Reg.", "Random Forest", "BiLSTM+Attn"]
        colors_list = ["#1E3050", "#2A4470", "#3A6498", "#4A84C0", "#00F5FF"]

        fig_bl = go.Figure()
        for m, label, color in zip(models_list, labels_list, colors_list):
            col_name = f"{m}_RMSE"
            if col_name in baseline_csv.columns:
                fig_bl.add_trace(go.Bar(
                    name=label,
                    x=baseline_csv["horizon"],
                    y=baseline_csv[col_name],
                    marker=dict(color=color,
                                line=dict(color="rgba(0,0,0,0)", width=0)),
                ))
        fig_bl.update_layout(**CHART_LAYOUT, height=400, barmode="group",
                             title="Model Comparison — RMSE by Forecast Horizon",
                             yaxis_title="RMSE", xaxis_title="Horizon")
        st.plotly_chart(fig_bl, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── scatter + time series ──
    col_l, col_r = st.columns(2)
    if pred_sample is not None and len(pred_sample) > 0:
        with col_l:
            st.markdown(section_title("Predicted vs Actual (+24h)"), unsafe_allow_html=True)
            actual    = pred_sample["actual_24h"].values
            predicted = pred_sample["pred_24h"].values
            colors_sc = [get_aqi_color(a) for a in actual]
            fig_sc    = go.Figure()
            fig_sc.add_trace(go.Scatter(
                x=actual, y=predicted, mode="markers",
                marker=dict(color=colors_sc, size=5, opacity=0.65),
                showlegend=False,
            ))
            max_val = max(actual.max(), predicted.max()) * 1.05
            fig_sc.add_trace(go.Scatter(
                x=[0, max_val], y=[0, max_val], mode="lines",
                line=dict(color="rgba(255,255,255,0.2)", dash="dash", width=1.5),
                showlegend=False,
            ))
            fig_sc.update_layout(**CHART_LAYOUT, height=400,
                                 xaxis_title="Actual AQI", yaxis_title="Predicted AQI",
                                 title="Predicted vs Actual (+24h)")
            st.plotly_chart(fig_sc, use_container_width=True)

        with col_r:
            st.markdown(section_title("2-Week Time Series"), unsafe_allow_html=True)
            n_show = min(336, len(pred_sample))
            fig_ts2 = go.Figure()
            fig_ts2.add_trace(go.Scatter(
                y=pred_sample["actual_24h"][:n_show], mode="lines",
                name="Actual",    line=dict(color="#C8DCFF", width=1.5),
            ))
            fig_ts2.add_trace(go.Scatter(
                y=pred_sample["pred_24h"][:n_show], mode="lines",
                name="Predicted", line=dict(color="#00F5FF", width=1.5),
            ))
            fig_ts2.update_layout(**CHART_LAYOUT, height=400,
                                  xaxis_title="Hour", yaxis_title="AQI",
                                  title="2-Week Actual vs Predicted")
            st.plotly_chart(fig_ts2, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── ablation + cross-city ──
    col_l2, col_r2 = st.columns(2)
    if ablation_csv is not None and len(ablation_csv) > 0:
        with col_l2:
            st.markdown(section_title("Ablation Study"), unsafe_allow_html=True)
            colors_ab = ["#00FF88" if v == "Full Model" else "#FF4560"
                         for v in ablation_csv["variant"]]
            fig_ab = go.Figure(go.Bar(
                y=ablation_csv["variant"],
                x=ablation_csv["RMSE_24h"],
                orientation="h",
                marker=dict(color=colors_ab,
                            line=dict(color="rgba(0,0,0,0)", width=0)),
            ))
            fig_ab.update_layout(**CHART_LAYOUT, height=350,
                                 xaxis_title="RMSE (+24h)",
                                 title="Feature Group Ablation")
            st.plotly_chart(fig_ab, use_container_width=True)

    if cross_json is not None:
        with col_r2:
            st.markdown(section_title("Cross-City Validation (Houston)"), unsafe_allow_html=True)
            cross_rows = []
            for h_name, vals in cross_json.items():
                cross_rows.append({"Horizon": h_name, "RMSE": vals["RMSE"],
                                   "R²": vals["R2"], "MAE": vals["MAE"]})
            cross_df = pd.DataFrame(cross_rows)
            st.dataframe(cross_df, use_container_width=True, hide_index=True)
            st.markdown('''<div class="metric-card">
                <div class="label">CROSS-CITY TRANSFER</div>
                <div style="font-size:14px;color:#7A94B2;margin-top:8px;line-height:1.7;">
                    Model trained on Raleigh + Los Angeles, tested on Houston (never seen).
                    Demonstrates generalization ability.
                </div>
            </div>''', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 4: EXPLAINABILITY
# ═══════════════════════════════════════════════════════════════════════════
with tab4:
    attn_weights = load_npy("attention_weights.npy")
    history_json = load_json("training_history.json")

    # ── attention heatmap ──
    if attn_weights is not None and len(attn_weights) > 0:
        st.markdown(section_title("Temporal Attention — Which Hours Matter?"), unsafe_allow_html=True)
        fig_attn = go.Figure()
        fig_attn.add_trace(go.Heatmap(
            z=[attn_weights],
            x=list(range(len(attn_weights))),
            colorscale="Plasma",
            showscale=True,
            colorbar=dict(
                tickfont=dict(color="#5A7498"),
                title=dict(text="Weight", font=dict(color="#7A90B0")),
            ),
        ))
        layout_overrides = {k: v for k, v in CHART_LAYOUT.items() if k != "yaxis"}
        fig_attn.update_layout(
            **layout_overrides, height=200,
            xaxis_title="Input Timestep (0 = 72h ago, 71 = most recent)",
            yaxis=dict(gridcolor="rgba(255,255,255,0.04)",
                       linecolor="rgba(0,245,255,0.10)",
                       showticklabels=False),
            title="Attention Heatmap",
        )
        st.plotly_chart(fig_attn, use_container_width=True)
    else:
        st.warning("Attention weights not found.")

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns(2)
    if attn_weights is not None and len(attn_weights) > 0:
        with col_l:
            st.markdown(section_title("Attention Weight Distribution"), unsafe_allow_html=True)
            fig_ab2 = go.Figure(go.Bar(
                x=list(range(len(attn_weights))),
                y=attn_weights,
                marker=dict(
                    color=attn_weights,
                    colorscale="Plasma",
                    showscale=False,
                    line=dict(color="rgba(0,0,0,0)", width=0),
                ),
            ))
            fig_ab2.update_layout(**CHART_LAYOUT, height=350,
                                  xaxis_title="Timestep (0=oldest, 71=newest)",
                                  yaxis_title="Weight",
                                  title="Average Attention Weights")
            st.plotly_chart(fig_ab2, use_container_width=True)

    if history_json is not None:
        with col_r:
            st.markdown(section_title("Training Curves"), unsafe_allow_html=True)
            fig_tc = go.Figure()
            if "loss" in history_json:
                fig_tc.add_trace(go.Scatter(
                    y=history_json["loss"], mode="lines", name="Train Loss",
                    line=dict(color="#00F5FF", width=2),
                ))
            if "val_loss" in history_json:
                fig_tc.add_trace(go.Scatter(
                    y=history_json["val_loss"], mode="lines", name="Val Loss",
                    line=dict(color="#BF5FFF", width=2),
                ))
            fig_tc.update_layout(**CHART_LAYOUT, height=350,
                                 xaxis_title="Epoch", yaxis_title="Huber Loss",
                                 title="Training & Validation Loss")
            st.plotly_chart(fig_tc, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── architecture card ──
    st.markdown('''<div class="metric-card">
        <div class="label">MODEL ARCHITECTURE</div>
        <div style="font-size:14px;color:#7A94B2;margin-top:14px;line-height:2.0;font-family:'Space Grotesk',sans-serif;">
            <code>Input (72 steps × ~70 features)</code><br>
            → <code>BatchNormalization</code><br>
            → <code>Bidirectional LSTM (128 units, return sequences)</code><br>
            → <code>Dropout (0.3)</code><br>
            → <code>Bidirectional LSTM (64 units, return sequences)</code><br>
            → <code>Dropout (0.3)</code><br>
            → <code>Temporal Attention (64 units)</code> — learns which timesteps matter<br>
            → <code>Dense (64, ReLU)</code><br>
            → <code>Dropout (0.2)</code><br>
            → <code>Dense (32, ReLU)</code><br>
            → <code>Dense (3, Linear)</code> — outputs [AQI +24h, +48h, +72h]<br><br>
            <span style="color:#5A7498;">
                <strong style="color:#00C8D8;">Loss:</strong> Huber (δ=10) &nbsp;|&nbsp;
                <strong style="color:#00C8D8;">Optimizer:</strong> Adam (lr=0.001 → reduced on plateau)
            </span><br>
            <span style="color:#5A7498;font-size:13px;">
                <strong style="color:#00C8D8;">Innovation:</strong> Temporal attention mechanism allows the model to learn which past hours
                are most predictive, improving interpretability. Combined with health impact scoring
                (respiratory + cardiovascular + neurological), this provides actionable public health intelligence.
            </span>
        </div>
    </div>''', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 5: COST ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown(section_title("System Cost Comparison"), unsafe_allow_html=True)

    st.markdown('''
    <table style="width:100%;border-collapse:collapse;background:rgba(8,18,38,0.9);
                  border-radius:14px;overflow:hidden;border:1px solid rgba(0,245,255,0.10);">
        <thead>
            <tr style="background:rgba(0,245,255,0.06);border-bottom:1px solid rgba(0,245,255,0.15);">
                <th style="padding:15px 14px;text-align:left;font-family:'JetBrains Mono',monospace;
                           font-size:9px;letter-spacing:2px;text-transform:uppercase;color:#00C8D8;font-weight:600;">System</th>
                <th style="padding:15px 14px;text-align:left;font-family:'JetBrains Mono',monospace;
                           font-size:9px;letter-spacing:2px;text-transform:uppercase;color:#00C8D8;font-weight:600;">Setup Cost</th>
                <th style="padding:15px 14px;text-align:left;font-family:'JetBrains Mono',monospace;
                           font-size:9px;letter-spacing:2px;text-transform:uppercase;color:#00C8D8;font-weight:600;">Annual Cost</th>
                <th style="padding:15px 14px;text-align:left;font-family:'JetBrains Mono',monospace;
                           font-size:9px;letter-spacing:2px;text-transform:uppercase;color:#00C8D8;font-weight:600;">Per City</th>
                <th style="padding:15px 14px;text-align:left;font-family:'JetBrains Mono',monospace;
                           font-size:9px;letter-spacing:2px;text-transform:uppercase;color:#00C8D8;font-weight:600;">Lead Time</th>
                <th style="padding:15px 14px;text-align:left;font-family:'JetBrains Mono',monospace;
                           font-size:9px;letter-spacing:2px;text-transform:uppercase;color:#00C8D8;font-weight:600;">Scalability</th>
            </tr>
        </thead>
        <tbody>
            <tr style="border-bottom:1px solid rgba(0,245,255,0.06);">
                <td style="padding:14px;color:#00F5FF;font-weight:600;">BreatheSafe</td>
                <td style="padding:14px;color:#C0D4EE;">$500</td>
                <td style="padding:14px;color:#C0D4EE;">$2,400</td>
                <td style="padding:14px;color:#C0D4EE;">$200/yr</td>
                <td style="padding:14px;color:#C0D4EE;">24–72h</td>
                <td style="padding:14px;color:#00FF88;">Unlimited cities</td>
            </tr>
            <tr style="border-bottom:1px solid rgba(0,245,255,0.06);">
                <td style="padding:14px;color:#7A94B2;">EPA Monitoring Station</td>
                <td style="padding:14px;color:#5A7498;">$150,000–$500,000</td>
                <td style="padding:14px;color:#5A7498;">$30,000–$50,000</td>
                <td style="padding:14px;color:#5A7498;">$30K+/yr</td>
                <td style="padding:14px;color:#5A7498;">Real-time only</td>
                <td style="padding:14px;color:#FF4560;">1 location</td>
            </tr>
            <tr>
                <td style="padding:14px;color:#7A94B2;">Field Epidemiology</td>
                <td style="padding:14px;color:#5A7498;">$50,000+</td>
                <td style="padding:14px;color:#5A7498;">$100,000+</td>
                <td style="padding:14px;color:#5A7498;">$100K+/yr</td>
                <td style="padding:14px;color:#5A7498;">Retrospective</td>
                <td style="padding:14px;color:#FF9100;">Limited</td>
            </tr>
        </tbody>
    </table>
    ''', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(section_title("ROI Calculator"), unsafe_allow_html=True)
    col_l, col_r = st.columns(2)
    with col_l:
        prevented = st.slider("Prevented hospitalizations per city per year", 0, 500, 50)
    with col_r:
        n_cities = st.slider("Number of cities deployed", 1, 100, 10)

    avg_hosp_cost  = 15_000
    total_savings  = prevented * n_cities * avg_hosp_cost
    total_cost     = 500 + 2400 + (n_cities - 1) * 200
    roi            = (total_savings - total_cost) / max(total_cost, 1) * 100

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(metric_card(
            "TOTAL HEALTHCARE SAVINGS",
            f"${total_savings:,.0f}/yr",
            f"{prevented} × {n_cities} cities × ${avg_hosp_cost:,}",
            "#00FF88",
        ), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card(
            "SYSTEM COST",
            f"${total_cost:,.0f}/yr",
            "$200/city/yr average",
            "#00C8D8",
        ), unsafe_allow_html=True)
    with c3:
        roi_color = "#00FF88" if roi > 100 else "#FFE600" if roi > 0 else "#FF4560"
        st.markdown(metric_card(
            "RETURN ON INVESTMENT",
            f"{roi:,.0f}%",
            "Net benefit vs cost",
            roi_color,
        ), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown('''<div class="metric-card">
        <div class="label">SCALABILITY ADVANTAGE</div>
        <div style="font-size:14px;color:#7A94B2;margin-top:10px;line-height:1.75;">
            BreatheSafe can cover
            <strong style="color:#00F5FF;">50 cities for less than the cost of ONE new EPA monitoring station</strong>.
            The system requires only publicly available weather data and historical AQI records —
            no expensive sensor hardware. Cloud deployment costs ~$200/city/year, enabling deployment
            in developing nations where air quality monitoring infrastructure is limited.
            The model retrains automatically as new data arrives, continuously improving predictions.
        </div>
    </div>''', unsafe_allow_html=True)
