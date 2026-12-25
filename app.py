"""
SmogSense AI - Lahore air-quality forecast and health advisory.

Corrected v2: the forecast target is real ground-station daily-mean PM2.5 for
Lahore (Pakistan Air Quality Initiative / Hawanama station network, CC BY 4.0),
not the CAMS modelled value. CAMS/Open-Meteo PM2.5, PM10 and weather are used
as input features alongside ground-station lags, because CAMS under-reads
Lahore ground stations by about 42% on average (mean 69 vs 99 ug/m3 over
2022-2026 paired days) and much more in November.

Models: three direct Linear Regression models (1, 2 and 3 days ahead),
compared with Random Forest, Gradient Boosting and persistence in the notebook
and scored on the held-out 2026 test year against ground-station values.

Run locally:  pip install -r requirements.txt  &&  streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from html import escape
import requests
import streamlit as st
from sklearn.linear_model import LinearRegression

LAT, LON, TZ = 31.5497, 74.3436, "Asia/Karachi"  # central Lahore
HAWANAMA = "https://hawanama-152782825429.asia-south1.run.app/api/v1"
AIR = ["pm2_5", "pm10"]
WEATHER = {
    "temperature_2m": "temp_mean_c",
    "relative_humidity_2m": "humidity_mean_pct",
    "wind_speed_10m": "wind_speed_mean_kmh",
    "precipitation": "precipitation_mm",
}
# (PM2.5 upper limit, AQI upper limit, category, colour, advice) - US EPA 2024
LEVELS = [
    (9.0, 50, "Good", "#00e400",
     "Air quality is satisfactory; normal outdoor activity."),
    (35.4, 100, "Moderate", "#ffff00",
     "Acceptable; unusually sensitive people should consider shorter or lighter outdoor exertion."),
    (55.4, 150, "Unhealthy for sensitive groups", "#ff7e00",
     "Children, older adults and people with heart or lung disease should reduce prolonged or heavy outdoor exertion."),
    (125.4, 200, "Unhealthy", "#ff0000",
     "Everyone should reduce prolonged outdoor exertion; sensitive groups should avoid it. Wear a well-fitted N95/KN95 mask outdoors."),
    (225.4, 300, "Very unhealthy", "#8f3f97",
     "Avoid outdoor activity; keep windows closed and use an air purifier if available. Sensitive groups should stay indoors."),
    (500.4, 500, "Hazardous", "#7e0023",
     "Stay indoors and avoid all outdoor exertion. Seek medical advice if breathlessness or chest pain occurs."),
]
SENSITIVE_EXTRA = (" Sensitive-group note: limit time outdoors and keep any "
                   "prescribed medicine with you.")


def rate(pm):
    """Daily-mean PM2.5 (ug/m3) -> (AQI, category, colour, advice), EPA 2024."""
    pm = np.floor(max(float(pm), 0.0) * 10) / 10  # EPA truncates to 1 decimal
    low_pm, low_aqi = 0.0, 0
    for high_pm, high_aqi, name, colour, advice in LEVELS:
        if pm <= high_pm or high_pm == 500.4:
            aqi = low_aqi + (high_aqi - low_aqi) * (min(pm, high_pm) - low_pm) / (high_pm - low_pm)
            return round(aqi), name, colour, advice
        low_pm, low_aqi = high_pm + 0.1, high_aqi + 1


def category(pm):
    """AQI category index 0-5 for a PM2.5 value or array."""
    pm = np.floor(np.maximum(np.asarray(pm, float), 0) * 10 + 1e-6) / 10
    return np.digitize(pm, [9.05, 35.45, 55.45, 125.45, 225.45])


def features(d, ahead):
    """Features known on day t for predicting ground PM2.5 on day t + ahead.

    Fusion inputs: ground-station lags/rolling mean, CAMS modelled PM2.5/PM10,
    day-t weather and seasonal terms. No future weather is used, which is one
    reason the 2- and 3-day forecasts are less accurate than the 1-day one.
    """
    x = pd.DataFrame(index=d.index)
    x["ground_pm25"] = d.ground_pm25
    for k in (1, 2, 3, 7):
        x[f"glag{k}"] = d.ground_pm25.shift(k)
    x["groll7"] = d.ground_pm25.rolling(7).mean()
    x["pm2_5"] = d.pm2_5
    x["pm10"] = d.pm10
    x["clag1"] = d.pm2_5.shift(1)
    x["croll7"] = d.pm2_5.rolling(7).mean()
    for column in WEATHER.values():
        x[column] = d[column]
    target = d.index + pd.Timedelta(days=ahead)
    doy = np.array([t.timetuple().tm_yday for t in target], dtype=float)
    x["sin"] = np.sin(2 * np.pi * doy / 365.25)
    x["cos"] = np.cos(2 * np.pi * doy / 365.25)
    x["month"] = target.month
    x["smog"] = target.month.isin([10, 11, 12, 1]).astype(int)
    return x


@st.cache_data
def history():
    """Paired CAMS/weather + ground-station daily data for training."""
    cams = (pd.read_csv("lahore.csv", parse_dates=["date"])
              .drop_duplicates("date").set_index("date").sort_index().asfreq("D"))
    cams.loc[cams.pm2_5 < 5, ["pm2_5", "pm10"]] = np.nan  # modelled-gap days
    ground = (pd.read_csv("lahore_ground.csv", parse_dates=["date"])
                .drop_duplicates("date").set_index("date").sort_index())
    return cams.join(ground[["ground_pm25"]], how="inner")


@st.cache_data
def ground_history():
    return (pd.read_csv("lahore_ground.csv", parse_dates=["date"])
              .drop_duplicates("date").set_index("date").sort_index())


@st.cache_resource
def train():
    """Final live models: trained on all historical rows."""
    d, models = history(), {}
    for ahead in (1, 2, 3):
        rows = features(d, ahead).assign(y=d.ground_pm25.shift(-ahead)).dropna()
        models[ahead] = LinearRegression().fit(rows.drop(columns="y"), rows.y)
    return models


@st.cache_data
def backtest():
    """Honest accuracy: train before the last year in the CSV, test on that year.

    This is the same chronological protocol as the notebook (2026 test year),
    applied to each forecast horizon so the website never borrows the
    notebook's 1-day accuracy figures for its 2- and 3-day cards.
    """
    d = history()
    test_year = d.index.max().year
    out = []
    for ahead in (1, 2, 3):
        rows = features(d, ahead).assign(
            y=d.ground_pm25.shift(-ahead),
            target_date=d.index + pd.Timedelta(days=ahead)).dropna()
        tr = rows[rows.target_date < f"{test_year}-01-01"]
        te = rows[rows.target_date >= f"{test_year}-01-01"]
        model = LinearRegression().fit(tr.drop(columns=["y", "target_date"]), tr.y)
        pred = np.maximum(model.predict(te.drop(columns=["y", "target_date"])), 0)
        persist = te.ground_pm25.to_numpy()
        out.append({
            "Horizon": f"{ahead} day" + ("s" if ahead > 1 else ""),
            "MAE (ug/m3)": round(float(np.mean(np.abs(te.y - pred))), 1),
            "RMSE (ug/m3)": round(float(np.sqrt(np.mean((te.y - pred) ** 2))), 1),
            "Persistence RMSE": round(float(np.sqrt(np.mean((te.y - persist) ** 2))), 1),
            "AQI category exact %": round(100 * float(np.mean(category(te.y) == category(pred))), 1),
            "Test days": len(te),
        })
    return pd.DataFrame(out), test_year


def _get(url, variables, **extra):
    params = {"latitude": LAT, "longitude": LON, "timezone": TZ,
              "hourly": ",".join(variables), "past_days": 10, "forecast_days": 1}
    params.update(extra)
    r = requests.get(url, timeout=30, params=params)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=1800)
def live():
    """Live ground-station current/recent data plus CAMS/weather inputs."""
    warnings = []
    today = pd.Timestamp.now(tz=TZ).tz_localize(None).normalize()

    # Real ground stations first: current city average + recent daily means.
    cities = requests.get(f"{HAWANAMA}/cities", timeout=30).json()["cities"]
    lahore = next(c for c in cities if c["name"] == "Lahore")
    hist = requests.get(f"{HAWANAMA}/cities/lahore/historical-from-stations",
                        params={"hours": 240, "resolution": "daily"},
                        timeout=30).json()["daily"]
    ground_recent = pd.DataFrame(hist)
    ground_recent["date"] = pd.to_datetime(ground_recent.date)
    ground_recent = (ground_recent[(ground_recent.date < today) &
                                   (ground_recent.hours_with_data >= 18)]
                     .set_index("date").sort_index())
    ground_recent = ground_recent.rename(columns={"pm25_mean": "ground_pm25"})[["ground_pm25"]]

    # CAMS modelled PM + weather as fusion inputs / comparison outlook.
    air = _get("https://air-quality-api.open-meteo.com/v1/air-quality", AIR,
               current="pm2_5,pm10,us_aqi", forecast_days=4)
    air_hourly = pd.DataFrame(air["hourly"])
    air_hourly["time"] = pd.to_datetime(air_hourly.time)
    daily = air_hourly.set_index("time").resample("D").mean(numeric_only=True)
    try:
        met = _get("https://api.open-meteo.com/v1/forecast", list(WEATHER))
        met_hourly = pd.DataFrame(met["hourly"])
        met_hourly["time"] = pd.to_datetime(met_hourly.time)
        weather_daily = (met_hourly.set_index("time").resample("D")
                         .mean(numeric_only=True).rename(columns=WEATHER))
        weather_daily["precipitation_mm"] *= 24
        daily = daily.join(weather_daily)
    except Exception:
        warnings.append("Live weather feed could not be reached, so forecast "
                        "weather inputs use seasonal averages. Ground-station "
                        "and CAMS PM values are still live.")
        hist_df = history()
        for column in WEATHER.values():
            monthly_mean = hist_df.groupby(hist_df.index.month)[column].mean()
            daily[column] = [monthly_mean.get(day.month, hist_df[column].mean())
                             for day in daily.index]
    cams_recent = daily[daily.index < today]
    recent = ground_recent.join(cams_recent, how="inner").dropna().tail(10)
    if len(recent) < 8:
        raise ValueError("Live feeds returned fewer than 8 complete paired days")
    outlook_daily = air_hourly.set_index("time").resample("D").pm2_5.agg(["mean", "count"])
    outlook = {day: float(row["mean"]) for day, row in outlook_daily.iterrows()
               if day >= today and row["count"] == 24}
    updated = pd.to_datetime(lahore["last_update"]).tz_convert(TZ)
    current = {
        "label": (f"Ground-station average AQI at {updated:%d %b %H:%M} PKT - "
                  f"PM2.5 {lahore['avg_pm25']:.0f} ug/m3 across "
                  f"{lahore['station_count']} Lahore stations "
                  f"(CAMS modelled current PM2.5 {air['current']['pm2_5']:.0f} ug/m3, "
                  f"NowCast AQI {round(air['current']['us_aqi'])})"),
        "us_aqi": float(lahore["avg_aqi"]),
        "pm2_5": float(lahore["avg_pm25"]),
    }
    return current, recent, outlook, warnings



@st.cache_data(ttl=1800)
def extras():
    """Lahore-only versatility layer (inspired by Punjab EPA's Lahore page):
    area-by-area stations + map coordinates, 7-day hourly ground trend,
    CAMS multi-pollutant snapshot and next-24h hourly outlook. Each part
    fails independently so the core dashboard never breaks."""
    out = {}
    try:
        stations = requests.get(f"{HAWANAMA}/cities/lahore/current",
                                timeout=30).json()["stations"]
        sdf = pd.DataFrame([x for x in stations
                            if x.get("pm25_concentration") is not None])
        sdf = sdf.rename(columns={"station_name": "Area",
                                  "pm25_concentration": "PM2.5",
                                  "aqi": "AQI"}).sort_values(
                                      "AQI", ascending=False)
        try:
            locs = requests.get(f"{HAWANAMA}/openaq/locations",
                                timeout=30).json()["results"]
            ldf = pd.DataFrame([x for x in locs if x["city"] == "Lahore"])
            ldf["key"] = ldf["location"].str.strip().str.lower()
            sdf["key"] = sdf["Area"].str.strip().str.lower()
            sdf = sdf.merge(ldf[["key", "lat", "lon"]], on="key", how="left")
        except Exception:
            sdf["lat"] = np.nan
            sdf["lon"] = np.nan
        out["stations"] = sdf
    except Exception:
        out["stations"] = None
    try:
        hist = requests.get(
            f"{HAWANAMA}/cities/lahore/historical-from-stations",
            params={"hours": 168, "resolution": "hourly"},
            timeout=30).json()["hourly"]
        hdf = pd.DataFrame(hist)
        hdf["time"] = (pd.to_datetime(hdf["timestamp"])
                       .dt.tz_convert(TZ).dt.tz_localize(None))
        out["hourly_ground"] = hdf.sort_values("time")
    except Exception:
        out["hourly_ground"] = None
    try:
        air = _get("https://air-quality-api.open-meteo.com/v1/air-quality",
                   ["pm2_5", "us_aqi"],
                   current=("pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,"
                            "sulphur_dioxide,ozone,us_aqi"),
                   forecast_days=2, past_days=0)
        out["pollutants"] = air["current"]
        odf = pd.DataFrame(air["hourly"])
        odf["time"] = pd.to_datetime(odf["time"])
        try:
            met = _get("https://api.open-meteo.com/v1/forecast",
                       ["temperature_2m", "wind_speed_10m"],
                       forecast_days=2, past_days=0)
            mdf = pd.DataFrame(met["hourly"])
            mdf["time"] = pd.to_datetime(mdf["time"])
            odf = odf.merge(mdf, on="time", how="left")
        except Exception:
            odf["temperature_2m"] = np.nan
            odf["wind_speed_10m"] = np.nan
        out["hourly_outlook"] = odf
    except Exception:
        out["pollutants"] = None
        out["hourly_outlook"] = None
    return out


def offline():
    """Demo fallback if live feeds are unreachable (e.g. no internet in viva)."""
    d = history()
    recent = d[["ground_pm25", "pm2_5", "pm10", *WEATHER.values()]].dropna().tail(10)
    last = recent.iloc[-1]
    aqi, *_ = rate(last.ground_pm25)
    current = {"label": (f"Offline ground-station daily mean, "
                         f"{recent.index[-1]:%d %b %Y} - PM2.5 "
                         f"{last.ground_pm25:.0f} ug/m3"),
               "us_aqi": aqi, "pm2_5": float(last.ground_pm25)}
    return current, recent, {}, []



# --- Presentation layer -----------------------------------------------------
# Premium dark dashboard: animated hero, AQI gauge, glass cards, styled
# Plotly charts. All data/model logic above is unchanged.

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] { font-family:'Inter',sans-serif; }
.stApp { background:
  radial-gradient(1100px 520px at 85% -10%, rgba(143,63,151,.38), transparent 60%),
  radial-gradient(900px 500px at -10% 20%, rgba(255,126,0,.20), transparent 55%),
  radial-gradient(800px 600px at 50% 115%, rgba(0,180,216,.18), transparent 60%),
  linear-gradient(160deg,#070b18 0%,#0b1120 45%,#0d0a1a 100%);
  color:#e8ecf6; }
.block-container { max-width:1180px; padding-top:2.2rem; padding-bottom:3rem; }
@keyframes fadeUp { from{opacity:0; transform:translateY(22px)} to{opacity:1; transform:none} }
@keyframes pulse { 0%{box-shadow:0 0 0 0 rgba(74,222,128,.55)} 70%{box-shadow:0 0 0 10px rgba(74,222,128,0)} 100%{box-shadow:0 0 0 0 rgba(74,222,128,0)} }
@keyframes drift { 0%{transform:translate(0,0) scale(1)} 50%{transform:translate(-46px,26px) scale(1.12)} 100%{transform:translate(0,0) scale(1)} }
@keyframes shimmer { 0%{background-position:0% 50%} 50%{background-position:100% 50%} 100%{background-position:0% 50%} }
.hero { position:relative; overflow:hidden; border-radius:26px; padding:38px 40px 32px;
  background:linear-gradient(120deg,rgba(255,126,0,.16),rgba(143,63,151,.20) 45%,rgba(0,180,216,.16));
  border:1px solid rgba(255,255,255,.14); backdrop-filter:blur(14px);
  box-shadow:0 24px 60px rgba(0,0,0,.45); animation:fadeUp .8s ease both; }
.hero::before,.hero::after{content:""; position:absolute; border-radius:50%; filter:blur(46px); opacity:.55; animation:drift 11s ease-in-out infinite;}
.hero::before{width:340px;height:340px;right:-70px;top:-130px;background:#8f3f97;}
.hero::after{width:280px;height:280px;left:-60px;bottom:-150px;background:#ff7e00;animation-delay:-5s;}
.hero h1{position:relative;z-index:1;font-family:'Space Grotesk',sans-serif;font-size:clamp(2.3rem,5.4vw,4rem);
  line-height:1.02;margin:10px 0 12px;font-weight:700;letter-spacing:-.02em;
  background:linear-gradient(90deg,#fff,#ffd9a0,#f0abfc,#7dd3fc,#fff);background-size:220% auto;
  -webkit-background-clip:text;background-clip:text;color:transparent;animation:shimmer 7s linear infinite;}
.hero p{position:relative;z-index:1;color:#c6cde0;font-size:1.04rem;max-width:760px;margin:0;line-height:1.65;}
.eyebrow{position:relative;z-index:1;display:inline-flex;gap:9px;align-items:center;font-size:.78rem;font-weight:700;
  letter-spacing:.16em;text-transform:uppercase;color:#dbe7ff;background:rgba(255,255,255,.09);
  border:1px solid rgba(255,255,255,.18);padding:7px 13px;border-radius:999px;}
.live-dot{width:9px;height:9px;border-radius:50%;background:#4ade80;animation:pulse 1.8s infinite;}
.chips{position:relative;z-index:1;display:flex;flex-wrap:wrap;gap:10px;margin-top:22px;}
.chip{background:rgba(7,11,24,.45);border:1px solid rgba(255,255,255,.14);border-radius:14px;padding:10px 15px;font-size:.86rem;color:#c6cde0;}
.chip b{color:#fff;font-size:1rem;}
.section{margin:38px 0 6px;animation:fadeUp .8s ease both;}
.section h2{font-family:'Space Grotesk',sans-serif;font-size:1.75rem;margin:0;color:#fff;letter-spacing:-.01em;}
.section p{color:#9aa6bf;margin:5px 0 0;font-size:.95rem;}
.glass{background:rgba(255,255,255,.055);border:1px solid rgba(255,255,255,.12);border-radius:22px;
  padding:24px 26px;backdrop-filter:blur(12px);box-shadow:0 18px 44px rgba(0,0,0,.35);animation:fadeUp .8s ease both;}
.fcard{position:relative;overflow:hidden;height:100%;border-radius:22px;padding:24px 24px 20px;color:#fff;
  background:linear-gradient(165deg,rgba(255,255,255,.10),rgba(255,255,255,.035));
  border:1px solid rgba(255,255,255,.14);box-shadow:0 18px 44px rgba(0,0,0,.38);
  transition:transform .35s ease,box-shadow .35s ease;animation:fadeUp .85s ease both;}
.fcard:hover{transform:translateY(-7px);box-shadow:0 28px 58px rgba(0,0,0,.5);}
.fcard::before{content:"";position:absolute;inset:0 0 auto 0;height:6px;background:var(--c);}
.fcard::after{content:"";position:absolute;width:190px;height:190px;border-radius:50%;right:-80px;top:-80px;
  background:var(--c);opacity:.28;filter:blur(38px);}
.fday{font-size:.82rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase;color:#aeb9d4;}
.faqi{font-family:'Space Grotesk',sans-serif;font-size:4.3rem;font-weight:700;line-height:1.02;margin:8px 0 2px;}
.fcat{display:inline-block;background:var(--c);color:#10131f;font-weight:800;font-size:.82rem;
  padding:5px 12px;border-radius:999px;margin:6px 0 12px;}
.fpm{font-size:1.06rem;color:#e8ecf6}.fpm b{font-size:1.25rem}
.fnote{color:#aeb9d4;font-size:.9rem;line-height:1.55;margin-top:10px;position:relative;z-index:1;}
.scale{height:14px;border-radius:999px;margin:16px 0 7px;position:relative;
  background:linear-gradient(90deg,#00e400 0 10%,#ffff00 10% 20%,#ff7e00 20% 30%,#ff0000 30% 40%,#8f3f97 40% 60%,#7e0023 60% 100%);}
.marker{position:absolute;top:-6px;width:5px;height:26px;border-radius:3px;background:#fff;
  box-shadow:0 0 0 2px rgba(0,0,0,.45),0 4px 14px rgba(0,0,0,.5);transform:translateX(-50%);}
.scale-labels{display:flex;justify-content:space-between;color:#8b96b2;font-size:.72rem;font-weight:600;}
.kpi{font-family:'Space Grotesk',sans-serif;font-size:2.5rem;font-weight:700;color:#fff;line-height:1.05;}
.kpilabel{color:#9aa6bf;font-size:.82rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;}
.advice{border-left:5px solid var(--c);background:rgba(255,255,255,.05);border-radius:0 16px 16px 0;
  padding:16px 20px;color:#dbe2f2;line-height:1.65;animation:fadeUp .8s ease both;}
.footer{margin-top:44px;padding:26px 28px;border-radius:20px;background:rgba(255,255,255,.04);
  border:1px solid rgba(255,255,255,.10);color:#8b96b2;font-size:.86rem;line-height:1.7;}
.footer b{color:#dbe2f2}
.nav{display:flex;flex-wrap:wrap;gap:9px;margin:18px 0 4px;animation:fadeUp .8s ease both;}
.nav a{color:#dbe7ff;text-decoration:none;font-size:.86rem;font-weight:700;background:rgba(255,255,255,.07);
  border:1px solid rgba(255,255,255,.15);padding:8px 15px;border-radius:999px;transition:all .25s ease;}
.nav a:hover{background:rgba(240,171,252,.22);transform:translateY(-2px);}
.tblwrap{max-height:460px;overflow-y:auto;border-radius:18px;border:1px solid rgba(255,255,255,.12);
  background:rgba(255,255,255,.04);animation:fadeUp .8s ease both;}
table.areas{width:100%;border-collapse:collapse;font-size:.93rem;}
table.areas th{position:sticky;top:0;background:#141b31;color:#9aa6bf;text-align:left;
  padding:13px 16px;font-size:.76rem;letter-spacing:.12em;text-transform:uppercase;z-index:1;}
table.areas td{padding:11px 16px;border-top:1px solid rgba(255,255,255,.06);color:#e8ecf6;}
table.areas tr:hover td{background:rgba(255,255,255,.05);}
.pill{display:inline-block;min-width:52px;text-align:center;font-weight:800;color:#10131f;
  padding:4px 11px;border-radius:999px;}
.mini{border-radius:18px;padding:18px;background:rgba(255,255,255,.055);
  border:1px solid rgba(255,255,255,.12);text-align:center;animation:fadeUp .8s ease both;
  transition:transform .3s ease;}
.mini:hover{transform:translateY(-5px);}
.mini .v{font-family:'Space Grotesk',sans-serif;font-size:1.65rem;font-weight:700;color:#fff;}
.mini .l{color:#9aa6bf;font-size:.78rem;font-weight:700;letter-spacing:.1em;text-transform:uppercase;margin-top:3px;}
.hourcard{border-radius:16px;padding:14px 8px;text-align:center;color:#fff;
  background:linear-gradient(165deg,rgba(255,255,255,.10),rgba(255,255,255,.03));
  border:1px solid rgba(255,255,255,.13);border-top:5px solid var(--c);animation:fadeUp .8s ease both;}
.hourcard .h{color:#9aa6bf;font-size:.78rem;font-weight:700;}
.hourcard .a{font-family:'Space Grotesk',sans-serif;font-size:1.7rem;font-weight:700;line-height:1.15;}
.hourcard .t{color:#aeb9d4;font-size:.78rem;}
div[data-testid="stExpander"]{background:rgba(255,255,255,.045);border:1px solid rgba(255,255,255,.12);border-radius:16px;}
div[data-testid="stCheckbox"] label{color:#dbe2f2;font-weight:600;}
@media(max-width:700px){.hero{padding:28px 22px}.faqi{font-size:3.4rem}}

/* ===== Premium layer: motion, depth, shine ===== */
html{scroll-behavior:smooth;}
::selection{background:#f0abfc;color:#10131f;}
::-webkit-scrollbar{width:11px;height:11px;}
::-webkit-scrollbar-track{background:#0b1120;}
::-webkit-scrollbar-thumb{background:linear-gradient(#8f3f97,#ff7e00);border-radius:8px;border:2px solid #0b1120;}
@keyframes floaty{0%{transform:translateY(0) translateX(0);opacity:0}
 12%{opacity:.85}88%{opacity:.7}100%{transform:translateY(-340px) translateX(38px);opacity:0}}
@keyframes ringSpin{to{transform:rotate(360deg)}}
@keyframes breathe{0%,100%{box-shadow:0 0 0 0 rgba(240,171,252,.0),0 24px 60px rgba(0,0,0,.45)}
 50%{box-shadow:0 0 64px 6px rgba(143,63,151,.35),0 24px 60px rgba(0,0,0,.45)}}
@keyframes shine{0%{left:-80%}100%{left:130%}}
@keyframes tickerMove{0%{transform:translateX(0)}100%{transform:translateX(-50%)}}
@keyframes markerIn{from{left:0}to{left:var(--pos)}}
@keyframes barGrow{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@keyframes popIn{0%{opacity:0;transform:scale(.86) translateY(16px)}100%{opacity:1;transform:none}}
.hero{animation:fadeUp .8s ease both,breathe 6s ease-in-out 1s infinite;border-radius:30px;}
.hero-grid{position:relative;z-index:1;display:flex;gap:34px;align-items:center;flex-wrap:wrap;}
.hero-main{flex:1 1 520px;min-width:280px;}
.particles{position:absolute;inset:0;overflow:hidden;pointer-events:none;}
.particles i{position:absolute;bottom:-12px;border-radius:50%;background:radial-gradient(circle,#fff,rgba(255,255,255,0) 70%);
 animation:floaty linear infinite;}
.aqi-ring{position:relative;width:218px;height:218px;flex:0 0 auto;margin:0 auto;animation:popIn 1s cubic-bezier(.2,.9,.25,1.2) both .25s;}
.aqi-ring .ring{position:absolute;inset:0;border-radius:50%;
 background:conic-gradient(from 210deg,#00e400 0 10%,#ffff00 10% 20%,#ff7e00 20% 30%,#ff0000 30% 40%,#8f3f97 40% 60%,#7e0023 60% 78%,rgba(255,255,255,.10) 78% 100%);
 -webkit-mask:radial-gradient(farthest-side,transparent calc(100% - 17px),#000 calc(100% - 16px));
 mask:radial-gradient(farthest-side,transparent calc(100% - 17px),#000 calc(100% - 16px));}
.aqi-ring .halo{position:absolute;inset:-16px;border-radius:50%;border:1px dashed rgba(255,255,255,.22);animation:ringSpin 26s linear infinite;}
.aqi-ring .core{position:absolute;inset:24px;border-radius:50%;display:flex;flex-direction:column;align-items:center;justify-content:center;
 background:rgba(7,11,24,.62);border:1px solid rgba(255,255,255,.14);backdrop-filter:blur(8px);text-align:center;}
.aqi-ring .num{font-family:'Space Grotesk',sans-serif;font-size:4.1rem;font-weight:700;line-height:1;color:#fff;}
.aqi-ring .lab{color:#9aa6bf;font-size:.72rem;font-weight:800;letter-spacing:.2em;margin-top:5px;}
.aqi-ring .cat{margin-top:8px;background:var(--c);color:#10131f;font-weight:800;font-size:.78rem;padding:4px 12px;border-radius:999px;}
.ticker{margin-top:16px;overflow:hidden;border-radius:999px;border:1px solid rgba(255,255,255,.13);
 background:rgba(7,11,24,.5);backdrop-filter:blur(10px);animation:fadeUp .8s ease both .15s;
 -webkit-mask-image:linear-gradient(90deg,transparent,#000 6%,#000 94%,transparent);
 mask-image:linear-gradient(90deg,transparent,#000 6%,#000 94%,transparent);}
.ticker-track{display:flex;gap:44px;width:max-content;padding:10px 22px;white-space:nowrap;animation:tickerMove 38s linear infinite;}
.ticker:hover .ticker-track{animation-play-state:paused;}
.ticker span{color:#c6cde0;font-size:.88rem;font-weight:600;}
.ticker b{color:#fff;}
.ticker .dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:8px;vertical-align:baseline;}
.section h2{position:relative;display:inline-block;padding-bottom:9px;}
.section h2::after{content:"";position:absolute;left:0;bottom:0;height:4px;width:64%;border-radius:4px;
 background:linear-gradient(90deg,#ff7e00,#f0abfc,#38bdf8);transform-origin:left;animation:barGrow 1.1s cubic-bezier(.2,.8,.2,1) both;}
.fcard{transform-style:preserve-3d;}
.fcard:hover{transform:translateY(-9px) rotateX(2.5deg) rotateY(-2deg) scale(1.015);}
.fcard .shine{position:absolute;top:0;bottom:0;width:55%;left:-80%;transform:skewX(-18deg);
 background:linear-gradient(90deg,transparent,rgba(255,255,255,.16),transparent);pointer-events:none;}
.fcard:hover .shine{animation:shine .9s ease;}
.glass,.mini,.hourcard,.chip{transition:transform .35s ease,box-shadow .35s ease,border-color .35s ease;}
.chip:hover{transform:translateY(-3px);border-color:rgba(240,171,252,.55);}
.mini:hover,.hourcard:hover{box-shadow:0 20px 42px rgba(0,0,0,.45);}
.marker{animation:markerIn 1.6s cubic-bezier(.2,.8,.2,1) both .3s;}
.nav{position:sticky;top:8px;z-index:50;padding:9px;border-radius:999px;background:rgba(10,15,30,.72);
 border:1px solid rgba(255,255,255,.12);backdrop-filter:blur(14px);box-shadow:0 14px 36px rgba(0,0,0,.4);}
.nav a{border:none;background:transparent;}
.nav a:hover{background:linear-gradient(90deg,rgba(255,126,0,.35),rgba(240,171,252,.35));color:#fff;}
table.areas td{transition:background .2s ease;}
.pill{box-shadow:inset 0 -3px 0 rgba(0,0,0,.18),0 4px 12px rgba(0,0,0,.3);}
div[data-testid="stExpander"]{transition:border-color .3s ease,background .3s ease;}
div[data-testid="stExpander"]:hover{border-color:rgba(240,171,252,.45);}
@media(max-width:760px){.aqi-ring{width:178px;height:178px}.aqi-ring .num{font-size:3.2rem}.nav{border-radius:22px}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
"""

PLOT_LAYOUT = dict(
    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter", color="#c6cde0"),
    margin=dict(l=45, r=25, t=55, b=45),
    title_font=dict(family="Space Grotesk", size=18, color="#ffffff"),
    legend=dict(orientation="h", y=1.12, x=0),
    xaxis=dict(gridcolor="rgba(255,255,255,.07)", zeroline=False),
    yaxis=dict(gridcolor="rgba(255,255,255,.07)", zeroline=False),
    hovermode="x unified",
)


def style_fig(fig, height=380):
    fig.update_layout(**PLOT_LAYOUT, height=height)
    return fig


def advice_for(pm, sensitive):
    aqi, name, colour, advice = rate(pm)
    if sensitive and aqi > 50:
        advice += SENSITIVE_EXTRA
    return aqi, name, colour, advice


def section(title, subtitle="", anchor=""):
    st.markdown(f"<div class='section' id='{anchor}'><h2>{title}</h2>"
                + (f"<p>{subtitle}</p>" if subtitle else "") + "</div>",
                unsafe_allow_html=True)


def forecast_card(column, label, day, pm, sensitive, delay):
    aqi, name, colour, advice = advice_for(pm, sensitive)
    column.markdown(
        f"<div class='fcard' style='--c:{colour};animation-delay:{delay}s'>"
        "<div class='shine'></div>"
        f"<div class='fday'>{label} &middot; {day:%d %B %Y}</div>"
        f"<div class='faqi'>{aqi}</div>"
        f"<div style='color:#9aa6bf;font-size:.8rem;font-weight:700;letter-spacing:.14em'>US AQI</div>"
        f"<span class='fcat'>{escape(name)}</span>"
        f"<div class='fpm'>PM2.5 daily mean <b>{pm:.0f} &micro;g/m&sup3;</b></div>"
        f"<div class='fnote'>{escape(advice)}</div></div>",
        unsafe_allow_html=True)
    return aqi


st.set_page_config(page_title="SmogSense AI — Lahore Air Quality",
                   page_icon="🌫️", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

try:
    now, recent, outlook, live_warnings = live()
    is_live = True
except Exception as exc:  # keep the demo working without internet
    now, recent, outlook, live_warnings = offline()
    is_live = False

past, models = history(), train()
today = pd.Timestamp.now(tz=TZ).tz_localize(None).normalize()
aqi_now = round(now["us_aqi"])
_, name, colour, advice = next(
    (None, lvl[2], lvl[3], lvl[4]) for lvl in LEVELS if aqi_now <= lvl[1] or lvl[1] == 500)

try:
    extra = extras() if is_live else {}
except Exception:
    extra = {}

# --- Hero -------------------------------------------------------------------
status = "Live ground-station data" if is_live else "Offline demo mode"
particles = "".join(
    f"<i style='left:{(i * 37) % 100}%;width:{4 + i % 5}px;height:{4 + i % 5}px;"
    f"animation-duration:{9 + i % 7}s;animation-delay:-{i * 1.3:.1f}s'></i>"
    for i in range(26))
st.markdown(
    "<div class='hero'>"
    f"<div class='particles'>{particles}</div>"
    "<div class='hero-grid'><div class='hero-main'>"
    f"<span class='eyebrow'><span class='live-dot'></span>{status} &middot; Lahore, Pakistan</span>"
    "<h1>SmogSense AI</h1>"
    "<p>Intelligent air-pollution forecasting and health advisory for Lahore. "
    "Real ground-station PM2.5 from the PAQI / Hawanama network, fused with "
    "CAMS modelled air and weather, forecast 1–3 days ahead by machine learning.</p>"
    "<div class='chips'>"
    f"<span class='chip'>PM2.5 <b>{now['pm2_5']:.0f} &micro;g/m&sup3;</b></span>"
    "<span class='chip'>Model <b>Linear Regression fusion</b></span>"
    "<span class='chip'>2026 test R&sup2; <b>0.840</b></span>"
    "<span class='chip'>Coverage <b>Lahore only</b></span>"
    "</div></div>"
    f"<div class='aqi-ring' style='--c:{colour}'><div class='halo'></div>"
    "<div class='ring'></div><div class='core'>"
    f"<div class='num'>{aqi_now}</div><div class='lab'>US AQI NOW</div>"
    f"<div class='cat'>{escape(name)}</div></div></div>"
    "</div></div>", unsafe_allow_html=True)

# --- Live area ticker ---------------------------------------------------------
_ticker_sdf = extra.get("stations")
if _ticker_sdf is not None and len(_ticker_sdf):
    _items = []
    for _, _r in _ticker_sdf.head(14).iterrows():
        _, _, _c, _ = advice_for(_r["PM2.5"], False)
        _items.append(f"<span><i class='dot' style='background:{_c}'></i>"
                      f"{escape(str(_r['Area']))} <b>AQI {_r['AQI']:.0f}</b></span>")
    _track = "".join(_items)
    st.markdown(f"<div class='ticker'><div class='ticker-track'>{_track}{_track}</div></div>",
                unsafe_allow_html=True)

st.markdown(
    "<div class='nav'>"
    "<a href='#now'>Right now</a><a href='#areas'>Lahore by area</a>"
    "<a href='#forecast'>3-day forecast</a><a href='#hourly'>Next 24 hours</a>"
    "<a href='#trends'>7-day trend</a><a href='#accuracy'>Accuracy</a>"
    "<a href='#health'>Health advisory</a><a href='#faq'>FAQ</a></div>",
    unsafe_allow_html=True)
sensitive = st.checkbox(
    "Sensitive group (child, older adult, asthma or heart disease)")
if sensitive and aqi_now > 50:
    advice += SENSITIVE_EXTRA
if not is_live:
    st.warning("Live data could not be reached. Showing OFFLINE demo mode "
               "from the historical dataset instead — this is not live.")
for warning in live_warnings:
    st.warning(warning)

# --- Right now: gauge + scale + advice --------------------------------------
section("Right now in Lahore" if is_live else "Last day in the dataset (offline)",
        escape(now["label"]), anchor="now")
left, right = st.columns([1.15, 1])
gauge = go.Figure(go.Indicator(
    mode="gauge+number", value=aqi_now,
    number=dict(font=dict(size=64, family="Space Grotesk", color="#ffffff")),
    title=dict(text=f"US AQI — {name}", font=dict(size=19, color="#ffffff")),
    gauge=dict(
        axis=dict(range=[0, 500], tickvals=[0, 50, 100, 150, 200, 300, 400, 500],
                  tickfont=dict(color="#9aa6bf", size=11)),
        bar=dict(color=colour, thickness=0.32),
        bgcolor="rgba(255,255,255,.06)", borderwidth=0,
        steps=[dict(range=[0, 50], color="rgba(0,228,0,.55)"),
               dict(range=[50, 100], color="rgba(255,255,0,.55)"),
               dict(range=[100, 150], color="rgba(255,126,0,.6)"),
               dict(range=[150, 200], color="rgba(255,0,0,.6)"),
               dict(range=[200, 300], color="rgba(143,63,151,.75)"),
               dict(range=[300, 500], color="rgba(126,0,35,.85)")],
        threshold=dict(line=dict(color="#ffffff", width=4), thickness=0.85,
                       value=aqi_now))))
gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=340,
                    margin=dict(l=35, r=35, t=70, b=10),
                    font=dict(family="Inter", color="#c6cde0"))
left.plotly_chart(gauge, width="stretch")

who = now["pm2_5"] / 15.0
marker_pct = min(aqi_now, 500) / 5.0
right.markdown(
    "<div class='glass'>"
    "<div class='kpilabel'>Ground-station PM2.5</div>"
    f"<div class='kpi'>{now['pm2_5']:.0f} &micro;g/m&sup3;</div>"
    f"<p style='color:#c6cde0;line-height:1.65;margin:12px 0 4px'>That is about "
    f"<b style='color:#fff'>{who:.0f}&times;</b> the WHO 24-hour guideline of "
    "15 &micro;g/m&sup3;. The marker shows where Lahore sits on the US AQI scale:</p>"
    f"<div class='scale'><div class='marker' style='--pos:{marker_pct:.1f}%;left:{marker_pct:.1f}%'></div></div>"
    "<div class='scale-labels'><span>0 Good</span><span>100</span><span>200</span>"
    "<span>300</span><span>500 Hazardous</span></div></div>",
    unsafe_allow_html=True)
st.markdown(f"<div class='advice' style='--c:{colour}'><b>Health advice:</b> "
            f"{escape(advice)}</div>", unsafe_allow_html=True)


# --- Lahore by area + map (Punjab-EPA-style versatility, Lahore only) -------
sdf = extra.get("stations")
if sdf is not None and len(sdf):
    worst, best = sdf.iloc[0], sdf.iloc[-1]
    median_aqi = float(sdf["AQI"].median())
    section("Lahore by area",
            f"{len(sdf)} reporting areas, worst first. Median area AQI "
            f"{median_aqi:.0f}. Worst: {escape(str(worst['Area']))} "
            f"({worst['AQI']:.0f}) · Cleanest: {escape(str(best['Area']))} "
            f"({best['AQI']:.0f}). Low-cost sensor readings are unvalidated — "
            "treat single extreme areas with caution.", anchor="areas")
    query = st.text_input("Search an area", placeholder="e.g. DHA, Model Town, Shahdara")
    shown = sdf[sdf["Area"].str.contains(query, case=False, na=False)] if query else sdf
    rows_html = []
    for rank, (_, r) in enumerate(shown.iterrows(), 1):
        _, cat, cat_colour, _ = advice_for(r["PM2.5"], False)
        rows_html.append(
            f"<tr><td>{rank}</td><td><b>{escape(str(r['Area']))}</b></td>"
            f"<td><span class='pill' style='background:{cat_colour}'>"
            f"{r['AQI']:.0f}</span></td><td>{escape(cat)}</td>"
            f"<td>{r['PM2.5']:.0f} µg/m³</td></tr>")
    st.markdown(
        "<div class='tblwrap'><table class='areas'><tr><th>#</th><th>Area</th>"
        "<th>AQI</th><th>Level</th><th>PM2.5</th></tr>"
        + "".join(rows_html) + "</table></div>", unsafe_allow_html=True)
    mdf = sdf.dropna(subset=["lat", "lon"])
    if len(mdf) >= 5:
        fig = px.scatter_mapbox(
            mdf, lat="lat", lon="lon", color="AQI", size="PM2.5",
            hover_name="Area",
            hover_data={"AQI": ":.0f", "PM2.5": ":.0f",
                        "lat": False, "lon": False},
            color_continuous_scale=[(0, "#00e400"), (0.2, "#ffff00"),
                                    (0.3, "#ff7e00"), (0.4, "#ff0000"),
                                    (0.6, "#8f3f97"), (1, "#7e0023")],
            range_color=[0, 500], size_max=22, zoom=10.1,
            center=dict(lat=31.52, lon=74.35),
            title=f"Lahore station map ({len(mdf)} located areas)")
        fig.update_layout(mapbox_style="open-street-map",
                          paper_bgcolor="rgba(0,0,0,0)",
                          font=dict(family="Inter", color="#c6cde0"),
                          title_font=dict(family="Space Grotesk", size=18,
                                          color="#ffffff"),
                          margin=dict(l=0, r=0, t=50, b=0), height=480,
                          coloraxis_colorbar=dict(title="AQI"))
        st.plotly_chart(fig, width="stretch")

# --- Forecast cards + chart --------------------------------------------------
section("3-day forecast",
        "Ground-station daily-mean PM2.5, converted to US EPA AQI category. "
        "Each horizon is its own direct model — no future weather is used.",
        anchor="forecast")
last = recent.index[-1]
if is_live and last < today - pd.Timedelta(days=1):
    st.info(f"Latest complete day in the live feed is {last:%d %b %Y}; "
            "forecast dates below follow from that day.")
forecast, rows = {}, []
labels = {0: "Today", 1: "Tomorrow", 2: "Day after"}
for i, (column, ahead) in enumerate(zip(st.columns(3), (1, 2, 3))):
    pm = float(models[ahead].predict(features(recent, ahead).iloc[[-1]])[0])
    pm = min(max(pm, 0.0), 500.0)
    day = last + pd.Timedelta(days=ahead)
    forecast[day] = pm
    label = labels.get((day - today).days, day.strftime("%A"))
    aqi = forecast_card(column, label, day, pm, sensitive, 0.12 * i)
    _, _, fcolour, _ = advice_for(pm, sensitive)
    rows.append({"Day": f"{label}<br>{day:%d %b}", "PM2.5": pm,
                 "AQI": aqi, "colour": fcolour})

fdf = pd.DataFrame(rows)
fig = go.Figure()
fig.add_bar(x=fdf.Day, y=fdf["PM2.5"], marker=dict(
    color=fdf.colour, line=dict(color="rgba(255,255,255,.35)", width=1.5)), text=[f"{v:.0f} µg/m³" for v in fdf["PM2.5"]],
    textposition="outside", textfont=dict(size=15, color="#ffffff"),
    name="Forecast PM2.5",
    hovertemplate="%{x}<br>PM2.5 %{y:.0f} µg/m³<extra></extra>")
fig.add_scatter(x=fdf.Day, y=fdf.AQI, mode="lines+markers+text", name="AQI",
                line=dict(color="#7dd3fc", width=3, shape="spline"),
                marker=dict(size=11, color="#0b1120",
                            line=dict(color="#7dd3fc", width=3)),
                text=[f"AQI {v}" for v in fdf.AQI], textposition="top center",
                textfont=dict(size=13, color="#7dd3fc"),
                hovertemplate="%{x}<br>AQI %{y}<extra></extra>")
fig.add_hline(y=15, line_dash="dot", line_color="#4ade80",
              annotation_text="WHO 24h guideline 15 µg/m³",
              annotation_font_color="#4ade80")
fig.update_layout(title="Forecast PM2.5 (bars) and AQI (line)",
                  yaxis_title="µg/m³  ·  AQI", showlegend=True)
st.plotly_chart(style_fig(fig, 400), width="stretch")

if outlook:
    shown = ", ".join(f"{day:%d %b} {value:.0f} µg/m³"
                      for day, value in sorted(outlook.items())[:3])
    with st.expander("Why the CAMS outlook looks lower"):
        st.write(
            f"Model inputs end on {last:%d %b %Y} (last complete day). For "
            f"comparison only, the CAMS modelled hourly outlook gives daily "
            f"means of {shown}. CAMS under-reads Lahore ground stations by "
            "about 42% on average, so station values run higher. Our models "
            "do not use those future hourly values, so the two can differ "
            "sharply when pollution clears or rises abruptly — that gap is "
            "itself useful information, and it is why the current-conditions "
            "gauge above should be read alongside the forecast cards. "
            "Forecast AQI uses US EPA 2024 breakpoints; general guidance, "
            "not medical advice.")


# --- Next 24 hours + pollutants ---------------------------------------------
odf = extra.get("hourly_outlook")
pol = extra.get("pollutants")
if odf is not None and len(odf):
    section("Next 24 hours",
            "Hourly CAMS modelled outlook for central Lahore (the 3-day "
            "cards above are our ground-station model).", anchor="hourly")
    upcoming = odf[odf["time"] >= pd.Timestamp.now(tz=TZ).tz_localize(None)
                   .floor("h")].head(24)
    for start in (0, 4):
        cols = st.columns(4)
        for col, (_, r) in zip(cols, upcoming.iloc[start:start + 4].iterrows()):
            _, _, hcolour, _ = advice_for(r["pm2_5"], False)
            temp = (f"{r['temperature_2m']:.0f}°C · "
                    f"{r['wind_speed_10m']:.0f} km/h wind"
                    if pd.notna(r.get("temperature_2m")) else "modelled")
            col.markdown(
                f"<div class='hourcard' style='--c:{hcolour}'>"
                f"<div class='h'>{r['time']:%a %I %p}</div>"
                f"<div class='a'>{r['us_aqi']:.0f}</div>"
                f"<div class='t'>AQI · PM2.5 {r['pm2_5']:.0f} µg/m³<br>{temp}</div></div>",
                unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_scatter(x=upcoming["time"], y=upcoming["us_aqi"], name="Hourly AQI",
                    mode="lines+markers",
                    line=dict(color="#f0abfc", width=3.5, shape="spline"),
                    marker=dict(size=7), fill="tozeroy",
                    fillcolor="rgba(240,171,252,.15)",
                    hovertemplate="%{x|%a %I %p}<br>AQI %{y:.0f}<extra></extra>")
    for lvl_aqi, lvl_colour in [(100, "#ffff00"), (150, "#ff7e00"),
                                (200, "#ff0000"), (300, "#8f3f97")]:
        fig.add_hline(y=lvl_aqi, line_dash="dot", line_color=lvl_colour,
                      opacity=0.55)
    fig.update_layout(title="Hourly AQI outlook — next 24 hours (CAMS modelled)",
                      yaxis_title="US AQI")
    st.plotly_chart(style_fig(fig, 380), width="stretch")
if pol:
    section("All pollutants right now",
            "CAMS modelled snapshot for central Lahore. Our headline AQI "
            "above is the real ground-station average; these gases are "
            "modelled comparison values.")
    items = [("PM2.5", pol.get("pm2_5"), "µg/m³"), ("PM10", pol.get("pm10"), "µg/m³"),
             ("CO", (pol.get("carbon_monoxide") or 0) / 1000, "mg/m³"),
             ("NO₂", pol.get("nitrogen_dioxide"), "µg/m³"),
             ("SO₂", pol.get("sulphur_dioxide"), "µg/m³"),
             ("O₃", pol.get("ozone"), "µg/m³")]
    for col, (label, value, unit) in zip(st.columns(6), items):
        shown_v = f"{value:.1f}" if value is not None and value < 10 else (
            f"{value:.0f}" if value is not None else "—")
        col.markdown(f"<div class='mini'><div class='v'>{shown_v}</div>"
                     f"<div class='l'>{label}<br>{unit}</div></div>",
                     unsafe_allow_html=True)

# --- 7-day hourly trend heatmap ----------------------------------------------
hdf = extra.get("hourly_ground")
if hdf is not None and len(hdf) > 24:
    peak = hdf.loc[hdf["aqi_mean"].idxmax()]
    low = hdf.loc[hdf["aqi_mean"].idxmin()]
    section("Last 7 days, hour by hour",
            f"Ground-station mean AQI. Peak {peak['aqi_mean']:.0f} at "
            f"{peak['time']:%d %b %I %p} · Lowest {low['aqi_mean']:.0f} at "
            f"{low['time']:%d %b %I %p} · {len(hdf)} reporting hours. "
            "Lahore typically peaks overnight and dips mid-afternoon.",
            anchor="trends")
    hdf = hdf.assign(day=hdf["time"].dt.strftime("%a %d %b"),
                     hour=hdf["time"].dt.hour)
    pivot = hdf.pivot_table(index="day", columns="hour", values="aqi_mean",
                            aggfunc="mean")
    order = list(dict.fromkeys(hdf["day"]))
    pivot = pivot.reindex(order)
    fig = px.imshow(pivot, aspect="auto",
                    color_continuous_scale=[(0, "#00e400"), (0.2, "#ffff00"),
                                            (0.3, "#ff7e00"), (0.4, "#ff0000"),
                                            (0.6, "#8f3f97"), (1, "#7e0023")],
                    range_color=[0, 500], text_auto=".0f",
                    labels=dict(x="Hour of day", y="", color="AQI"),
                    title="Hourly ground-station AQI — last 7 days")
    fig.update_traces(textfont=dict(size=10))
    fig.update_layout(**{**PLOT_LAYOUT, "hovermode": "closest"}, height=420)
    st.plotly_chart(fig, width="stretch")

# --- Accuracy ----------------------------------------------------------------
scores, test_year = backtest()
section("How accurate is it?",
        f"Measured on the held-out {test_year} test year against real "
        "ground-station values — never trained on.", anchor="accuracy")
cols = st.columns(3)
for i, row in scores.iterrows():
    cols[i].markdown(
        f"<div class='glass' style='animation-delay:{0.12*i}s;text-align:center'>"
        f"<div class='kpilabel'>{row['Horizon']} ahead</div>"
        f"<div class='kpi'>{row['RMSE (ug/m3)']:.1f}</div>"
        "<div style='color:#9aa6bf;font-size:.85rem'>RMSE µg/m³</div>"
        f"<p style='color:#c6cde0;margin:12px 0 0;line-height:1.6'>"
        f"MAE {row['MAE (ug/m3)']:.1f} &middot; AQI category exact "
        f"{row['AQI category exact %']:.0f}%<br>Persistence RMSE "
        f"{row['Persistence RMSE']:.1f} &middot; {int(row['Test days'])} test days</p></div>",
        unsafe_allow_html=True)
with st.expander("Full accuracy table and method"):
    st.dataframe(scores, hide_index=True, width="stretch")
    st.write(
        "Each horizon is a separate direct Linear Regression model predicting "
        "ground-station daily-mean PM2.5 from ground lags (1, 2, 3, 7 days), "
        "a 7-day rolling mean, CAMS PM2.5/PM10, weather and seasonal terms "
        "known on the input day. The previous CAMS-only model scored MAE 31.3 "
        "/ RMSE 43.6 against ground values in 2026; this corrected fusion "
        "model roughly halves that error.")

# --- Past years ---------------------------------------------------------------
section("Compared with past years",
        "Same week in previous years, ground-station daily means.")
day = st.selectbox("Forecast date", list(forecast), index=1,
                   format_func=lambda d: f"{d:%d %B %Y}")
ground_past = ground_history()
near = []
for year in range(ground_past.index.year.min(), day.year):
    centre = day - pd.DateOffset(years=day.year - year)
    values = ground_past.ground_pm25.loc[centre - pd.Timedelta(days=3):
                                         centre + pd.Timedelta(days=3)].dropna()
    if len(values):
        near.append({"Year": str(year), "PM2.5": float(values.mean())})
if near:
    usual = float(np.mean([r["PM2.5"] for r in near]))
    change = 100 * (forecast[day] - usual) / usual
    near.append({"Year": f"{day.year} forecast", "PM2.5": forecast[day]})
    ndf = pd.DataFrame(near)
    colours = ["#7dd3fc"] * (len(ndf) - 1) + ["#f0abfc"]
    fig = go.Figure(go.Bar(
        x=ndf.Year, y=ndf["PM2.5"],
        marker=dict(color=colours,
                    line=dict(color="rgba(255,255,255,.3)", width=1.2)),
        text=[f"{v:.0f}" for v in ndf["PM2.5"]], textposition="outside",
        textfont=dict(size=14, color="#ffffff"),
        hovertemplate="%{x}<br>%{y:.0f} µg/m³<extra></extra>"))
    fig.add_hline(y=usual, line_dash="dash", line_color="#ffd9a0",
                  annotation_text=f"{len(near)-1}-year average {usual:.0f} µg/m³ "
                                  f"({change:+.0f}% forecast)",
                  annotation_font_color="#ffd9a0")
    fig.update_layout(title="Same week in past years (±3 days, µg/m³)",
                      yaxis_title="PM2.5 µg/m³", showlegend=False)
    st.plotly_chart(style_fig(fig, 400), width="stretch")

# --- Ground vs CAMS charts -----------------------------------------------------
section("Ground stations vs the model",
        "Why we corrected the target: CAMS modelled PM2.5 under-reads real "
        "Lahore stations by about 42% on average — more than double in November.")
recent_plot = recent[["ground_pm25", "pm2_5"]].rename(
    columns={"ground_pm25": "Ground stations", "pm2_5": "CAMS modelled"})
# Live join loses the index name (ground "date" vs CAMS "time"); restore it
# explicitly so reset_index() always yields a "date" column for Plotly.
rdf = recent_plot.rename_axis("date").reset_index()
fig = go.Figure()
fig.add_scatter(x=rdf.date, y=rdf["Ground stations"], name="Ground stations",
                mode="lines+markers", line=dict(color="#f0abfc", width=3.5, shape="spline"),
                marker=dict(size=8), fill="tozeroy",
                fillcolor="rgba(240,171,252,.14)",
                hovertemplate="%{x|%d %b}<br>Ground %{y:.0f} µg/m³<extra></extra>")
fig.add_scatter(x=rdf.date, y=rdf["CAMS modelled"], name="CAMS modelled",
                mode="lines+markers", line=dict(color="#7dd3fc", width=3, dash="dot", shape="spline"),
                marker=dict(size=7), fill="tozeroy",
                fillcolor="rgba(125,211,252,.10)",
                hovertemplate="%{x|%d %b}<br>CAMS %{y:.0f} µg/m³<extra></extra>")
fig.update_layout(title="Recent complete days: ground vs CAMS PM2.5 (µg/m³)",
                  yaxis_title="PM2.5 µg/m³")
st.plotly_chart(style_fig(fig, 400), width="stretch")

monthly = pd.DataFrame({
    "Ground stations": ground_past.ground_pm25.resample("MS").mean(),
    "CAMS modelled": past.pm2_5.resample("MS").mean(),
}).rename_axis("date").reset_index()
fig = go.Figure()
fig.add_scatter(x=monthly.date, y=monthly["Ground stations"], name="Ground stations",
                mode="lines", line=dict(color="#f0abfc", width=3.5, shape="spline"),
                fill="tozeroy", fillcolor="rgba(240,171,252,.15)",
                hovertemplate="%{x|%b %Y}<br>Ground %{y:.0f} µg/m³<extra></extra>")
fig.add_scatter(x=monthly.date, y=monthly["CAMS modelled"], name="CAMS modelled",
                mode="lines", line=dict(color="#7dd3fc", width=3, dash="dot", shape="spline"),
                fill="tozeroy", fillcolor="rgba(125,211,252,.10)",
                hovertemplate="%{x|%b %Y}<br>CAMS %{y:.0f} µg/m³<extra></extra>")
for yr in range(2023, 2027):
    fig.add_vrect(x0=f"{yr}-10-01", x1=f"{yr+1}-01-31",
                  fillcolor="rgba(255,126,0,.07)", line_width=0,
                  annotation_text="smog season" if yr == 2025 else "",
                  annotation_font_color="#ffb27a", annotation_position="top left")
fig.update_layout(title="Monthly average PM2.5 since 2023 (µg/m³)",
                  yaxis_title="PM2.5 µg/m³",
                  xaxis=dict(rangeslider=dict(visible=True, thickness=0.06),
                             gridcolor="rgba(255,255,255,.07)"))
st.plotly_chart(style_fig(fig, 440), width="stretch")


# --- Health advisory scale + FAQ ----------------------------------------------
section("What does Lahore's AQI mean?",
        "US EPA 2024 bands used by SmogSense. Punjab EPA publishes a "
        "slightly shifted scale (Satisfactory 51–100, Moderate 101–150, "
        "Unhealthy 201–300), so category names can differ at the edges.",
        anchor="health")
ranges = ["0–50", "51–100", "101–150", "151–200", "201–300", "301–500"]
for (pm_hi, aqi_hi, cat, cat_colour, cat_advice), rng in zip(LEVELS, ranges):
    here = " ← Lahore is here now" if cat == name else ""
    with st.expander(f"{cat} · AQI {rng}{here}"):
        st.markdown(
            f"<div class='advice' style='--c:{cat_colour}'>{escape(cat_advice)}"
            f"{escape(SENSITIVE_EXTRA) if aqi_hi > 50 else ''}</div>",
            unsafe_allow_html=True)
section("Common questions", anchor="faq")
faq_worst = (f"{escape(str(sdf.iloc[0]['Area']))} at AQI "
             f"{sdf.iloc[0]['AQI']:.0f} in our station network."
             if sdf is not None and len(sdf) else "See the area table above.")
for question, answer in [
    ("What is Lahore's AQI right now?",
     f"AQI {aqi_now} ({name}), PM2.5 {now['pm2_5']:.0f} µg/m³ — "
     f"{escape(now['label'])}."),
    ("Which area of Lahore has the worst air right now?", faq_worst),
    ("Why does SmogSense differ from Punjab EPA's number?",
     "Different networks and scales: Punjab EPA averages its 10 "
     "government stations on its own bands; SmogSense averages the wider "
     "PAQI/Hawanama ground network on US EPA bands. Both agree Lahore is "
     "unhealthy in smog season — compare the category, not just the digit."),
    ("How often does this update?",
     "Ground-station values update hourly; the 3-day forecast refreshes "
     "when a new complete day is available."),
    ("Is the forecast a guarantee?",
     "No. It is a machine-learning estimate scored honestly on held-out "
     "2026 data above. Abrupt rain or clearing can change conditions "
     "faster than a daily model can follow — read the current gauge "
     "alongside the forecast cards."),
]:
    with st.expander(question):
        st.write(answer)

st.markdown(
    "<div class='footer'><b>Team</b> — Mira Waheed (2025(S)CS-19) &middot; "
    "Iqra Abdul Malik (2025(S)CS-46) &middot; Muhammad Junaid Aslam (2025(S)CS-35)<br>"
    "<b>Supervised by</b> Ms. Nimra Akram, Department of Computer Science, "
    "University of Engineering and Technology, Lahore.<br>"
    "<b>Sources</b> — Pakistan Air Quality Initiative / Hawanama ground-station "
    "network (CC BY 4.0; low-cost sensors plus reference monitors where "
    "available, readings unvalidated), Open-Meteo CAMS/weather, US EPA 2024 "
    "PM2.5 AQI breakpoints. Station-mean values hide large differences "
    "between individual Lahore neighbourhoods. General guidance, not "
    "medical advice.</div>", unsafe_allow_html=True)
