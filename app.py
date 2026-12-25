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


def card(column, title, aqi, name, colour, note):
    text = "#000" if colour in ("#00e400", "#ffff00", "#ff7e00") else "#fff"
    column.markdown(
        f"<div style='background:{colour};color:{text};padding:14px;border-radius:8px;"
        f"min-height:190px'>{title}"
        f"<div style='font-size:44px;font-weight:700;line-height:1.1'>{aqi}</div>"
        f"<b>{name}</b><br>{note}</div>",
        unsafe_allow_html=True)


def advice_for(pm, sensitive):
    aqi, name, colour, advice = rate(pm)
    if sensitive and aqi > 50:
        advice += SENSITIVE_EXTRA
    return aqi, name, colour, advice


st.set_page_config(page_title="SmogSense AI", layout="wide")
st.title("SmogSense AI: Lahore air quality")
st.caption("Ground-station PM2.5 forecasting and health advisory for Lahore - "
           "UET Lahore, Department of Computer Science. Current values are "
           "real Lahore station averages (PAQI/Hawanama); CAMS modelled values "
           "are shown only for comparison.")

sensitive = st.checkbox(
    "Sensitive group (child, older adult, asthma or heart disease)")

try:
    now, recent, outlook, live_warnings = live()
    is_live = True
except Exception as exc:  # keep the demo working without internet
    now, recent, outlook, live_warnings = offline()
    is_live = False
    st.warning(f"Live data could not be reached ({exc}). Showing OFFLINE demo "
               f"mode from the historical dataset instead - this is not live.")

for warning in live_warnings:
    st.warning(warning)
past, models = history(), train()
today = pd.Timestamp.now(tz=TZ).tz_localize(None).normalize()

# --- Right now -------------------------------------------------------------
# Ground-station average AQI. The CAMS NowCast figure in the label is a
# modelled comparison only; CAMS under-reads Lahore stations substantially.
aqi_now = round(now["us_aqi"])
_, name, colour, advice = next(
    (None, lvl[2], lvl[3], lvl[4]) for lvl in LEVELS if aqi_now <= lvl[1] or lvl[1] == 500)
if sensitive and aqi_now > 50:
    advice += SENSITIVE_EXTRA
st.subheader("Right now" if is_live else "Last day in the historical dataset (offline)")
card(st.container(), now["label"], aqi_now, name, colour, advice)

# --- Forecast --------------------------------------------------------------
st.subheader("Forecast (ground-station daily-mean PM2.5)")
last = recent.index[-1]
if is_live and last < today - pd.Timedelta(days=1):
    st.info(f"Latest complete day in the live feed is {last:%d %b %Y}; "
            "forecast dates below follow from that day.")
forecast = {}
labels = {0: "Today", 1: "Tomorrow", 2: "Day after"}
for column, ahead in zip(st.columns(3), (1, 2, 3)):
    pm = float(models[ahead].predict(features(recent, ahead).iloc[[-1]])[0])
    pm = min(max(pm, 0.0), 500.0)
    day = last + pd.Timedelta(days=ahead)
    forecast[day] = pm
    aqi, name, colour, advice = advice_for(pm, sensitive)
    label = labels.get((day - today).days, day.strftime("%A"))
    card(column, f"{label}, {day:%d %b %Y}", aqi, name, colour,
         f"Forecast station-mean daily PM2.5: {pm:.0f} ug/m3. {advice}")

if outlook:
    shown = ", ".join(f"{day:%d %b} {value:.0f} ug/m3"
                      for day, value in sorted(outlook.items())[:3])
    st.caption(
        f"Model inputs end on {last:%d %b %Y} (last complete day). For "
        f"comparison only, the CAMS modelled hourly outlook gives daily "
        f"means of {shown} - CAMS under-reads ground stations, so expect "
        f"station values to run higher. Our models do not use those future "
        f"hourly values, "
        "so the two can differ sharply when pollution clears or rises "
        "abruptly after the last complete day - that gap is itself useful "
        "information, and it is why the current-conditions card above should "
        "be read alongside the forecast cards.")
st.caption("Forecast AQI is derived from the forecast daily-mean PM2.5 using "
           "US EPA 2024 breakpoints. Forecasts further ahead are less certain; "
           "see measured accuracy below. General guidance, not medical advice.")

# --- Accuracy --------------------------------------------------------------
scores, test_year = backtest()
with st.expander(f"Measured forecast accuracy ({test_year} held-out test year)"):
    st.dataframe(scores, hide_index=True, width="stretch")
    st.write(
        "Each horizon is a separate direct Linear Regression model predicting "
        "ground-station daily-mean PM2.5 from ground lags (1, 2, 3, 7 days), "
        "a 7-day rolling mean, CAMS PM2.5/PM10, weather and seasonal terms "
        "known on the input day. No future weather is used. The previous "
        "CAMS-only model scored MAE 31.3 / RMSE 43.6 against ground values "
        "in 2026; this corrected fusion model is measured in the table above.")

# --- Comparison with past years --------------------------------------------
st.subheader("Compared with past years")
day = st.selectbox("Date", list(forecast), index=1,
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
    st.metric(f"Forecast compared with the {len(near)}-year average for this week",
              f"{forecast[day]:.0f} ug/m3",
              f"{change:+.0f}% vs {usual:.0f} ug/m3", delta_color="inverse")
    near.append({"Year": f"{day.year} forecast", "PM2.5": forecast[day]})
    st.plotly_chart(px.bar(pd.DataFrame(near), x="Year", y="PM2.5",
                           title="Same week in past years (3 days either side, ug/m3)"),
                    width="stretch")

recent_plot = recent[["ground_pm25", "pm2_5"]].rename(
    columns={"ground_pm25": "Ground stations", "pm2_5": "CAMS modelled"})
st.plotly_chart(px.line(recent_plot.reset_index(), x="date",
                        y=["Ground stations", "CAMS modelled"],
                        title="Recent complete days: ground vs CAMS PM2.5 (ug/m3)"),
                width="stretch")
monthly = pd.DataFrame({
    "Ground stations": ground_past.ground_pm25.resample("MS").mean(),
    "CAMS modelled": past.pm2_5.resample("MS").mean(),
}).reset_index()
st.plotly_chart(px.line(monthly, x="date", y=["Ground stations", "CAMS modelled"],
                        title="Monthly average PM2.5: ground stations vs CAMS (ug/m3)"),
                width="stretch")

st.caption("Team: Mira Waheed (2025(S)CS-19), Iqra Abdul Malik (2025(S)CS-46), "
           "Muhammad Junaid Aslam (2025(S)CS-35). Supervised by Ms. Nimra Akram. "
           "Sources: Pakistan Air Quality Initiative / Hawanama ground-station "
           "network (CC BY 4.0, low-cost sensors plus reference monitors where "
           "available, readings unvalidated), Open-Meteo CAMS/weather; US EPA "
           "2024 PM2.5 AQI breakpoints. Station-mean values hide large "
           "differences between individual Lahore neighbourhoods.")
