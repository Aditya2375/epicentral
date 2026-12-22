# Epicentral

A triage tool for the first 72 hours after an earthquake: a calibrated forecast of whether another damaging shock is coming, and a ranked list of the settlements closest to the epicentre.

Live: https://aditya2375.github.io/epicentral/

## What it does

Give it a mainshock — magnitude, depth, location, time — and it returns:

- **Probability** of at least one M5.0+ aftershock within 72 hours and 100 km, calibrated against observed outcomes.
- **Expected count** of M5.0+ aftershocks in that window, from a Poisson model on the same inputs.
- **Exposure**: population and settlements within 100 km, plus every city of 50,000+ within 300 km, ranked by population and distance.
- **What actually happened**, for any historical event old enough to have 72 hours of catalogue after it.

Everything runs in the browser. No API key, no account, no network call after the page loads.

## How it works

- **Catalogue.** USGS ANSS Comprehensive Catalogue (ComCat), 63,060 tectonic earthquakes of M5.0+ from 1990 to 2026.
- **Training set.** 3,374 shallow (≤100 km) M6.0+ mainshocks, declustered by rejecting any event preceded within 72 hours and 150 km by an M5.5+.
- **Target.** At least one M5.0+ event within 72 hours and 100 km.
- **Features (10).** Magnitude, log depth, regional M5+ rate over 10 years within 500 km, local rate over 1 year within 300 km, 30-day activity within 300 km, distance and time to the nearest M7+ in the prior 5 years, time since the last M6+ within 200 km, absolute latitude, and the local M5+/M6+ ratio.
- **Model.** Gradient boosting (scikit-learn), 300 trees, exported to JSON and re-implemented in JavaScript so the browser reproduces the training-time prediction. Parity is checked to 1e-7 on exported test rows.
- **Calibration.** Isotonic regression fitted on 2012–2016, scored on 2017–2026.
- **Baselines.** Magnitude-only logistic regression and the training climatology, so the lift is visible rather than asserted.

## Results (out of sample, 824 mainshocks from 2017)

| Estimator | AUC | Brier | Log loss |
| --- | --- | --- | --- |
| Model | 0.703 | 0.220 | 0.629 |
| Magnitude only | 0.665 | 0.228 | 0.649 |
| Climatology | 0.500 | 0.255 | 0.703 |

Expected-count model: mean absolute error 2.31 aftershocks against 2.89 for the training mean.

## Limitations

- Fixed windows (72 h, 100 km), fixed threshold (M5.0+).
- No rupture geometry, focal mechanism or fault database.
- Population is a distance screen, not a ground-motion model.
- Global averages hide local physics; deep and intraplate events are the weakest cases.
- A screening aid, not an evacuation order.

## Running it

Static site, no build step:

```
python3 -m http.server 8000
```

Then open http://localhost:8000.

Rebuild the data and model (needs `numpy`, `scikit-learn`):

```
python3 fetch.py          # pull the catalogue from USGS
python3 build_dataset.py  # mainshocks, features, targets
python3 train.py          # fit, calibrate, export model.json
python3 assets.py         # compact catalogue, cities, coastlines
python3 add_cases.py      # band rates and the out-of-sample cases
```

## Data credits

- Earthquakes: USGS ComCat, public domain.
- Cities: GeoNames `cities15000`, CC BY 4.0.
- Coastlines: Natural Earth 1:110m, public domain.

MIT licensed.
