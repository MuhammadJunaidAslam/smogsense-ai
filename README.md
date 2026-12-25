# SmogSense AI

**An Intelligent Air Pollution Forecasting and Health Advisory System for Lahore City**

Team: Mira Waheed 2025(S)CS-19 · Iqra Abdul Malik 2025(S)CS-46 · Muhammad Junaid Aslam 2025(S)CS-35
Supervised by Ms. Nimra Akram, Department of Computer Science, University of Engineering and Technology, Lahore.

SmogSense AI forecasts **ground-station daily-mean PM2.5 for Lahore**, converts
the forecast into a US EPA AQI category, and gives plain-language health advice,
including extra guidance for sensitive groups. It has two interfaces:

1. **`SmogSense_AI.ipynb`** — data cleaning, exploration, feature engineering,
   Linear Regression / Random Forest / Gradient Boosting comparison against a
   persistence baseline, seasonal and multi-horizon evaluation, an interactive
   Jupyter dashboard, and (Section 9) the correction from modelled CAMS values
   to real ground-station PM2.5.
2. **`app.py`** — a live Streamlit website (scope extension beyond the proposal):
   current ground-station average AQI/PM2.5, today / tomorrow / day-after
   ground-calibrated forecasts with health advice, comparison with the same
   week in past years, measured forecast accuracy, and an offline demo
   fallback if the live feeds are unreachable.

## Data source — read this before the demo

**Corrected target:** daily-mean PM2.5 from real Lahore ground stations
(Pakistan Air Quality Initiative / Hawanama network, CC BY 4.0; low-cost
sensors plus reference monitors where available, readings unvalidated).
`lahore_ground.csv` contains 1,459 daily station-mean rows, 27 December 2022
to 24 December 2026. `lahore.csv` contains CAMS modelled PM2.5/PM10 and
weather (1,461 rows, 9 Dec 2022–8 Dec 2026) used as input features.

Why the correction: over 1,443 paired days CAMS mean PM2.5 is 69.4 µg/m³
versus ground-station mean 98.6 µg/m³ — CAMS under-reads by about 42% on
average, and by more than double in November. On 25 Dec 2026 at 15:00 PKT,
CAMS current PM2.5 was 68 µg/m³ while the ground-station average was
186 µg/m³ across 146 stations (AQI 274). Forecasting the CAMS value alone
therefore does not describe the air people breathe.

The proposal planned U.S. Consulate monitor data; that feed has been offline
since March 2025, so the PAQI/Hawanama station network is used instead and
the change is stated openly in the report.

## Results (chronological split, no shuffling)

**Corrected ground-station results (primary):**

- Paired train/validation/test: 728 / 365 / 342 rows
- 2026 next-day test, Linear Regression fusion model: **MAE 17.62,
  RMSE 24.94 µg/m³, R² 0.840, AQI exact 58.5%, within one category 95.6%,
  bias about 0**
- Ground persistence RMSE 27.58 µg/m³, so RMSE is about **9.6% below
  persistence**
- Old CAMS-target model scored against ground truth: MAE 31.30,
  RMSE 43.55 µg/m³, R² 0.512, AQI exact 41.8%, bias −17.7 µg/m³ —
  the correction roughly halves the error against real values
- Corrected horizons: 1-day RMSE 24.94, 2-day 31.70, 3-day 35.23 µg/m³
- Smog-season ground RMSE 36.45 vs non-smog 18.18 µg/m³

**Modelled baseline (for comparison only):** predicting the CAMS value
itself gave MAE 14.05, RMSE 19.63, R² 0.815 on 2026. Those figures describe
forecasting a model output, not measured air.

Full tables: `results_ground_test.csv`, `results_ground_seasonal.csv`,
`results_ground_horizons.csv`, `results_cams_bias_by_month.csv`, plus the
modelled-baseline `results_test.csv` etc.

## Run the notebook

Put `lahore.csv` and `lahore_ground.csv` in the same folder as `SmogSense_AI.ipynb`, then **Run All**
(local Jupyter or Google Colab). It writes the three results CSVs above.

Notebook dependencies: pandas, NumPy, scikit-learn, Matplotlib, ipywidgets.

## Run the website locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).
An internet connection is needed for live values; without one, the app switches
to a clearly labelled offline demo mode using the historical dataset.

## Put the website online (Streamlit Community Cloud)

1. Create a **public** GitHub repository, e.g. `smogsense-ai`.
2. Upload `app.py`, `lahore.csv`, `lahore_ground.csv` and `requirements.txt` to the repository root
   (uploading this README too is good practice).
3. Sign in at <https://share.streamlit.io> with GitHub.
4. **Create app** → choose the repository, branch `main`, main file `app.py` → **Deploy**.
5. Wait for the build, open the public link, and check the current AQI card,
   the three forecast cards and the accuracy expander before sharing it.

No API key is needed: Hawanama (CC BY 4.0, credit PAQI) and Open-Meteo's
air-quality/weather APIs are used without a key, with attribution in the
app footer.

## Files

| File | Purpose |
|---|---|
| `SmogSense_AI.ipynb` | Executed notebook: modelling, evaluation, Jupyter dashboard |
| `app.py` | Live Streamlit website |
| `lahore.csv` | Daily CAMS modelled PM/weather features, Dec 2022 – Dec 2026 |
| `lahore_ground.csv` | Daily ground-station mean PM2.5 (PAQI/Hawanama), Dec 2022 – Dec 2026 |
| `results_ground_*.csv` | Corrected ground-station results |
| `results_cams_bias_by_month.csv` | CAMS vs ground bias by month |
| `requirements.txt` | Website dependencies |
| `results_test.csv` | 2026 model comparison vs persistence |
| `results_seasonal.csv` | Smog vs non-smog performance |
| `results_horizons.csv` | 1/2/3-day forecast accuracy |
| `results_test_predictions_2026.csv` | Observed vs forecast, 2026 |
| `figures/` | Report/presentation charts |
| `SmogSense_AI_Final_Report.docx` / `.pdf` | Final report |
| `SmogSense_AI_Presentation.pptx` / `.pdf` | Demo presentation |
| `DEMO_AND_VIVA.md` | Demo script and likely viva questions |

## Limitations

Ground values are a station mean from a low-cost sensor network plus
reference monitors where available, published unvalidated; individual
neighbourhoods differ widely and station-network composition changes over
time. Emissions, crop burning and traffic are not modelled directly.
Forecasts use only information known on the input day (no future weather),
so abrupt rain/clearing can make the daily forecast differ from current
conditions — the app shows the CAMS outlook alongside for comparison.
Advisories are general EPA-category guidance, not medical advice.
