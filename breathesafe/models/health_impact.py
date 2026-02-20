"""Health impact scoring — respiratory, cardiovascular, neurological risks."""
from __future__ import annotations

import numpy as np


# ── EPA/WHO-inspired dose-response breakpoints ──────────────────────────
_AQI_BP = np.array([0, 50, 100, 150, 200, 300, 500], dtype=float)

RISK_CURVES = {
    "respiratory":     np.array([5, 15, 30, 55, 75, 90, 100], dtype=float),
    "cardiovascular":  np.array([3, 10, 25, 50, 70, 85, 100], dtype=float),
    "neurological":    np.array([2,  8, 20, 40, 60, 80, 100], dtype=float),
}

VULNERABILITY_MULTIPLIERS = {
    "General": 1.0,
    "Children": 1.3,
    "Elderly": 1.4,
    "Respiratory Conditions": 1.5,
}

EHRI_WEIGHTS = {"respiratory": 0.40, "cardiovascular": 0.35, "neurological": 0.25}


def _interp_risk(aqi: float, curve: np.ndarray) -> float:
    """Linearly interpolate risk score for a given AQI."""
    return float(np.interp(aqi, _AQI_BP, curve))


def compute_risks(aqi: float, vulnerability: str = "General") -> dict:
    """Return all risk scores for a given AQI and vulnerability group."""
    mult = VULNERABILITY_MULTIPLIERS.get(vulnerability, 1.0)
    risks = {}
    for name, curve in RISK_CURVES.items():
        raw = _interp_risk(aqi, curve)
        risks[name] = min(100.0, raw * mult)

    risks["ehri"] = sum(EHRI_WEIGHTS[k] * risks[k] for k in EHRI_WEIGHTS)
    return risks


def dose_response_points(n: int = 500) -> dict:
    """Return arrays for plotting smooth dose-response curves."""
    aqi_range = np.linspace(0, 400, n)
    result = {"aqi": aqi_range}
    for name, curve in RISK_CURVES.items():
        result[name] = np.array([_interp_risk(a, curve) for a in aqi_range])
    return result


# ── alert system ─────────────────────────────────────────────────────────
ALERT_LEVELS = [
    (0,   50,  "Green",  "#00C853", "Air quality is good. Enjoy outdoor activities."),
    (51,  100, "Yellow", "#FFD600", "Moderate air quality. Unusually sensitive individuals should limit prolonged outdoor exertion."),
    (101, 150, "Orange", "#FF9100", "Unhealthy for sensitive groups. Children, elderly, and those with respiratory conditions should reduce outdoor activity."),
    (151, 200, "Red",    "#FF1744", "Unhealthy. Everyone should reduce prolonged outdoor exertion. Sensitive groups should stay indoors."),
    (201, 300, "Purple", "#8E24AA", "Very unhealthy. Everyone should avoid prolonged outdoor exertion. Sensitive groups should remain indoors."),
    (301, 500, "Maroon", "#6A1B29", "Hazardous. Everyone should avoid ALL outdoor activity. Emergency conditions."),
]


def get_alert(aqi: float) -> dict:
    for lo, hi, level, color, msg in ALERT_LEVELS:
        if lo <= aqi <= hi:
            return {"level": level, "color": color, "message": msg, "aqi": aqi}
    return {"level": "Maroon", "color": "#6A1B29", "message": ALERT_LEVELS[-1][4], "aqi": aqi}


def get_aqi_color(aqi: float) -> str:
    """Return hex color for an AQI value."""
    for lo, hi, _, color, _ in ALERT_LEVELS:
        if lo <= aqi <= hi:
            return color
    return "#6A1B29"


def get_aqi_category(aqi: float) -> str:
    cats = [
        (0, 50, "Good"), (51, 100, "Moderate"), (101, 150, "USG"),
        (151, 200, "Unhealthy"), (201, 300, "Very Unhealthy"), (301, 500, "Hazardous"),
    ]
    for lo, hi, name in cats:
        if lo <= aqi <= hi:
            return name
    return "Hazardous"
