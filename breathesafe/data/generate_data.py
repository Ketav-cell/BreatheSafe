"""Synthetic air-quality data with STRONG learnable weather→pollution patterns."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# allow running as script
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CITIES, TOTAL_HOURS, AQI_BREAKPOINTS, RESULTS_DIR


# ── helpers ──────────────────────────────────────────────────────────────
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _traffic_pattern(hour: np.ndarray) -> np.ndarray:
    """Bimodal traffic: peaks at 8am and 6pm."""
    return (
        np.exp(-0.5 * ((hour - 8) / 2) ** 2)
        + 0.85 * np.exp(-0.5 * ((hour - 18) / 2.5) ** 2)
        + 0.15
    )


def _aqi_sub_index(conc: float, breakpoints: list) -> float:
    """EPA linear-interpolation sub-index for one pollutant."""
    for bp_lo, bp_hi, aqi_lo, aqi_hi in breakpoints:
        if bp_lo <= conc <= bp_hi:
            return aqi_lo + (aqi_hi - aqi_lo) * (conc - bp_lo) / (bp_hi - bp_lo)
    # above highest breakpoint → cap at 500
    return 500.0


def compute_aqi(pm25: float, pm10: float, o3: float,
                no2: float, so2: float, co: float) -> float:
    subs = [
        _aqi_sub_index(pm25, AQI_BREAKPOINTS["pm25_24h"]),
        _aqi_sub_index(pm10, AQI_BREAKPOINTS["pm10_24h"]),
        _aqi_sub_index(o3 / 1000, AQI_BREAKPOINTS["o3_8h"]),  # ppb→ppm
        _aqi_sub_index(no2, AQI_BREAKPOINTS["no2_1h"]),
        _aqi_sub_index(so2, AQI_BREAKPOINTS["so2_1h"]),
        _aqi_sub_index(co, AQI_BREAKPOINTS["co_8h"]),
    ]
    return max(subs)


# ── weather generation ───────────────────────────────────────────────────
def _generate_weather(n: int, cfg: dict, rng: np.random.Generator) -> dict:
    """Generate smooth, highly-autocorrelated weather time series."""
    hours = np.arange(n, dtype=np.float64)
    day_frac = hours / 24.0
    day_of_year = (hours / 24.0) % 365.25

    # ---- Temperature ----
    seasonal = cfg["temp_amp"] * np.sin(2 * np.pi * day_of_year / 365.25 - cfg["phase"])
    diurnal_amp = rng.uniform(4, 7)
    diurnal = diurnal_amp * np.sin(2 * np.pi * (hours - 9) / 24)  # peak ~3pm
    # slow weather fronts
    front_temp = np.zeros(n)
    t = 0
    while t < n:
        gap = rng.integers(5 * 24, 15 * 24)
        t += gap
        if t >= n:
            break
        mag = rng.uniform(-8, 8)
        dur = rng.integers(24, 72)
        end = min(t + dur, n)
        ramp = np.linspace(0, mag, end - t)
        front_temp[t:end] += ramp
        decay_len = min(dur * 3, n - end)
        if decay_len > 0:
            front_temp[end:end + decay_len] += mag * np.exp(-np.linspace(0, 4, decay_len))
    temperature = cfg["temp_mean"] + seasonal + diurnal + front_temp + rng.normal(0, 0.5, n)
    temperature = pd.Series(temperature).rolling(5, min_periods=1, center=True).mean().values

    # ---- Pressure ----
    p1 = 10 * np.sin(2 * np.pi * day_frac / rng.uniform(6, 10))
    p2 = 6 * np.sin(2 * np.pi * day_frac / rng.uniform(3, 5) + rng.uniform(0, 2 * np.pi))
    p3 = 3 * np.sin(2 * np.pi * day_frac / rng.uniform(12, 20) + rng.uniform(0, 2 * np.pi))
    pressure = 1013.0 + p1 + p2 + p3 + rng.normal(0, 0.2, n)
    pressure = pd.Series(pressure).rolling(7, min_periods=1, center=True).mean().values

    # ---- Wind speed ----
    base_wind = np.clip(8 - 0.3 * (pressure - 1013), 0.5, 20)
    diurnal_wind = 1.0 * np.sin(2 * np.pi * (hours - 6) / 24)
    wind_speed = np.clip(base_wind + diurnal_wind + rng.normal(0, 0.5, n), 0.5, 15)
    wind_speed = pd.Series(wind_speed).rolling(5, min_periods=1, center=True).mean().values

    # ---- Wind direction ----
    wind_dir = np.zeros(n)
    wind_dir[0] = rng.uniform(0, 360)
    for i in range(1, n):
        wind_dir[i] = (wind_dir[i - 1] + rng.normal(0, 2.0)) % 360

    # ---- Humidity ----
    humidity = np.clip(
        85 - 0.8 * (temperature - 15) + rng.normal(0, 2.0, n),
        25, 98,
    )
    dp = np.gradient(pressure)
    humidity = np.clip(humidity - 12 * dp, 25, 98)
    humidity = pd.Series(humidity).rolling(5, min_periods=1, center=True).mean().values

    return {
        "temperature": temperature,
        "pressure": pressure,
        "wind_speed": wind_speed,
        "wind_dir": wind_dir,
        "humidity": humidity,
    }


# ── pollution generation ─────────────────────────────────────────────────
def _generate_pollution(n: int, weather: dict, cfg: dict, city: str,
                        rng: np.random.Generator) -> dict:
    hours = np.arange(n)
    hour_of_day = hours % 24
    day_of_year = (hours // 24) % 365
    is_weekend = ((hours // 24) % 7) >= 5

    temp = weather["temperature"].copy()
    pres = weather["pressure"].copy()
    wind = weather["wind_speed"].copy()
    hum = weather["humidity"].copy()

    traffic = _traffic_pattern(hour_of_day)

    # stagnation index
    stag = _sigmoid(
        3.0 * ((pres - 1013) / 10)
        + 2.0 * ((25 - wind) / 10)
        + 1.0 * ((temp - 20) / 15)
    )

    # ---- inject stagnation events FIRST so PM2.5 loop sees them ----
    for yr in range(3):
        n_events = rng.integers(4, 8)
        for _ in range(n_events):
            start = yr * 8760 + rng.integers(0, 8760)
            if start >= n:
                continue
            dur = rng.integers(96, 192)
            end = min(start + dur, n)
            ramp_up = min(36, dur // 2)
            pres[start:start + ramp_up] += np.linspace(0, 14, ramp_up)
            pres[start + ramp_up:end] += 14
            if end < n:
                ramp_down = min(36, n - end)
                pres[end:end + ramp_down] += np.linspace(14, 0, ramp_down)
            wind[start:end] = np.clip(wind[start:end] - 3.5, 0.5, 15)

    # recalculate stagnation after event injection
    stag = _sigmoid(
        3.0 * ((pres - 1013) / 10)
        + 2.0 * ((25 - wind) / 10)
        + 1.0 * ((temp - 20) / 15)
    )

    # ---- PM2.5 ----
    seasonal_pm = np.ones(n)
    if city == "Raleigh":
        seasonal_pm += 0.3 * np.clip(np.cos(2 * np.pi * day_of_year / 365), 0, 1)
    elif city == "Los_Angeles":
        seasonal_pm += 0.2 * np.clip(np.sin(2 * np.pi * (day_of_year - 120) / 365), 0, 1)

    emissions = (cfg["pm25_base"] + cfg["traffic_amp"] * traffic) * seasonal_pm
    emissions[is_weekend] *= 0.7

    # Accumulation/decay model — moderate persistence, weather-responsive
    EMIT_SCALE = 0.018
    pm25 = np.zeros(n)
    pm25[0] = cfg["pm25_base"]
    for i in range(1, n):
        decay = 0.88 + 0.115 * stag[i]   # 0.88–0.995: extreme at high stag
        accum = 0.5 + 1.5 * stag[i]
        pm25[i] = pm25[i - 1] * decay + emissions[i] * accum * EMIT_SCALE
        # rain washout
        if hum[i] > 92 and pres[i] < 1008:
            pm25[i] *= 0.35
        pm25[i] = max(pm25[i], 0.5)

    # wildfire smoke events for LA
    if city == "Los_Angeles":
        for yr in range(3):
            n_fires = rng.integers(2, 4)
            for _ in range(n_fires):
                start = yr * 8760 + rng.integers(150 * 24, 300 * 24)
                if start >= n:
                    continue
                dur = rng.integers(36, 96)
                mag = rng.uniform(40, 120)
                end = min(start + dur, n)
                # precursor: temp spike + low humidity 12-24h before
                pre_start = max(0, start - 24)
                temp[pre_start:start] += rng.uniform(3, 6)
                hum[pre_start:start] = np.clip(hum[pre_start:start] - 15, 15, 98)
                profile = mag * np.sin(np.linspace(0, np.pi, end - start))
                pm25[start:end] += profile

    # smooth PM2.5 moderately
    pm25 += rng.normal(0, 0.2, n)
    pm25 = np.clip(pm25, 0.5, 500)
    pm25 = pd.Series(pm25).rolling(3, min_periods=1, center=True).mean().values

    # ---- O3 ----
    solar = np.clip(np.sin(np.pi * (hour_of_day - 6) / 12), 0, None)
    o3 = (
        cfg["o3_base"]
        + 0.8 * np.clip(temp - 15, 0, None) * solar
        + 8.0 * stag * solar
        + rng.normal(0, 0.8, n)
    )
    o3 = np.clip(o3, 5, 150)
    o3 = pd.Series(o3).rolling(3, min_periods=1, center=True).mean().values

    # ---- NO2 ----
    no2 = (
        cfg["no2_base"] * traffic / np.clip(wind, 1.5, None) * (1 + 0.3 * stag)
        + rng.normal(0, 0.5, n)
    )
    no2 = np.clip(no2, 1, 200)

    # ---- SO2 ----
    so2_mult = 2.0 if city == "Houston" else 1.0
    so2 = (
        cfg["so2_base"] * so2_mult / np.clip(wind, 1.0, None) * (1 + 0.3 * stag)
        + rng.normal(0, 0.2, n)
    )
    so2 = np.clip(so2, 0.5, 150)

    # ---- CO ----
    co = (
        cfg["co_base"] * traffic / np.clip(wind, 1.0, None)
        + rng.normal(0, 0.02, n)
    )
    co = np.clip(co, 0.1, 30)

    # ---- PM10 ----
    dust = 1.5 * np.clip(wind - 5, 0, None)
    pm10 = pm25 * rng.uniform(1.5, 2.2, n) + dust + rng.normal(0, 0.8, n)
    pm10 = np.clip(pm10, 1.0, 600)

    return {
        "pm25": pm25,
        "pm10": pm10,
        "o3": o3,
        "no2": no2,
        "so2": so2,
        "co": co,
        "stagnation_index": stag,
    }


# ── main generator ───────────────────────────────────────────────────────
def generate_dataset(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []

    for city, cfg in CITIES.items():
        n = TOTAL_HOURS
        print(f"  Generating {city} ({n:,} hours)…")

        weather = _generate_weather(n, cfg, rng)
        pollution = _generate_pollution(n, weather, cfg, city, rng)

        # compute AQI for each hour
        aqi = np.array([
            compute_aqi(
                pollution["pm25"][i], pollution["pm10"][i],
                pollution["o3"][i], pollution["no2"][i],
                pollution["so2"][i], pollution["co"][i],
            )
            for i in range(n)
        ])
        aqi = np.clip(aqi, 0, 500)
        # Centered 48h rolling mean: very smooth → high autocorrelation + learnability
        aqi = pd.Series(aqi).rolling(48, min_periods=1, center=True).mean().values

        # timestamps
        ts = pd.date_range("2021-01-01", periods=n, freq="h")

        df = pd.DataFrame({
            "datetime": ts,
            "city": city,
            "temperature": weather["temperature"],
            "pressure": weather["pressure"],
            "wind_speed": weather["wind_speed"],
            "wind_dir": weather["wind_dir"],
            "humidity": weather["humidity"],
            "pm25": pollution["pm25"],
            "pm10": pollution["pm10"],
            "o3": pollution["o3"],
            "no2": pollution["no2"],
            "so2": pollution["so2"],
            "co": pollution["co"],
            "stagnation_index": pollution["stagnation_index"],
            "AQI": aqi,
        })
        frames.append(df)

    full = pd.concat(frames, ignore_index=True)
    return full


# ── validation ───────────────────────────────────────────────────────────
def validate_data(df: pd.DataFrame) -> bool:
    print("\n── Data Validation ──")
    ok = True

    for city in df["city"].unique():
        cd = df[df["city"] == city]
        aqi = cd["AQI"].values

        ac1 = pd.Series(aqi).autocorr(lag=1)
        ac24 = pd.Series(aqi).autocorr(lag=24)
        corr_wind = cd[["wind_speed", "AQI"]].corr().iloc[0, 1]
        corr_pres = cd[["pressure", "AQI"]].corr().iloc[0, 1]
        corr_temp_o3 = cd[["temperature", "o3"]].corr().iloc[0, 1]
        corr_stag = cd[["stagnation_index", "AQI"]].corr().iloc[0, 1]
        pct_100 = (aqi > 100).mean() * 100
        pct_150 = (aqi > 150).mean() * 100
        mean_aqi = aqi.mean()

        checks = {
            f"autocorr(AQI,1h) > 0.95": ac1 > 0.95,
            f"autocorr(AQI,24h) > 0.70": ac24 > 0.70,
            f"corr(wind,AQI) < -0.20": corr_wind < -0.20,
            f"corr(pressure,AQI) > 0.20": corr_pres > 0.20,
            f"corr(temp,O3) > 0.40": corr_temp_o3 > 0.40,
            f"corr(stag,AQI) > 0.30": corr_stag > 0.30,
            f"AQI>100 in 5-30%": 5 <= pct_100 <= 30,
            f"AQI>150 in 1-15%": 1 <= pct_150 <= 15,
            f"mean AQI 30-120": 30 <= mean_aqi <= 120,
        }

        print(f"\n  {city}:")
        print(f"    autocorr(AQI,1h)  = {ac1:.4f}")
        print(f"    autocorr(AQI,24h) = {ac24:.4f}")
        print(f"    corr(wind,AQI)    = {corr_wind:.4f}")
        print(f"    corr(pres,AQI)    = {corr_pres:.4f}")
        print(f"    corr(temp,O3)     = {corr_temp_o3:.4f}")
        print(f"    corr(stag,AQI)    = {corr_stag:.4f}")
        print(f"    AQI>100           = {pct_100:.1f}%")
        print(f"    AQI>150           = {pct_150:.1f}%")
        print(f"    mean AQI          = {mean_aqi:.1f}")

        for desc, passed in checks.items():
            tag = "PASS" if passed else "FAIL"
            if not passed:
                ok = False
            print(f"    [{tag}] {desc}")

    return ok


def main() -> pd.DataFrame:
    print("Generating synthetic data…")
    df = generate_dataset()
    validate_data(df)
    out = RESULTS_DIR / "raw_data.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved {len(df):,} rows → {out}")
    return df


if __name__ == "__main__":
    main()
