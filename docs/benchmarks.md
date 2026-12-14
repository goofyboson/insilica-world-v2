# Benchmarks against published climate models

InSilica's annual-mean climate is scored by `tools/benchmark.py` with the statistics used in published model intercomparisons. The
observations are averaged over each model cell before scoring, as an evaluation regridded to a model's grid does. The statistics:

- global (or regional) mean bias;
- area-weighted RMSE;
- centred pattern correlation;
- the ratio of the model's spatial standard deviation to the observed one (Gleckler et al. 2008; Bock et al. 2020's ESMValTool metrics).

Each scoring runs one year from a state at equilibrium (the EARTH test's procedure), over the model's own ocean.

## How to run

```
PYTHONPATH=src INSILICA_CACHE=cache python tools/benchmark.py <state.iw2> [days]
```

Observations:

- WOA23 1991–2020 annual SST (`tests/data/woa23_sst_n4.npz`);
- GPCP v2.3 1991–2020 precipitation;
- CERES EBAF Ed4.2 2001–2022 outgoing longwave and absorbed sunlight;
- NSIDC 1991–2020 sea-ice extent (quoted).

## InSilica at n = 4 (~480 km cells), coupled equilibrium

The three Earths: `earth10hj` is the tests' Earth since #455, with 20 hybrid air layers. `earth10h` has 16 hybrid air layers (#437).
`earth10` has 10 isentropic air layers and was the tests' Earth before #455.

| Field | Earth | Mean (model / obs) | Bias | RMSE | Pattern corr | SD ratio |
|---|---|---|---|---|---|---|
| SST, ice-free sea 60°S–60°N (°C) | earth10hj | 22.22 / 20.53 | +1.69 | 3.27 | 0.949 | 0.82 |
| | earth10h | 22.15 / 20.53 | +1.62 | 3.74 | 0.929 | 0.75 |
| | earth10 | 22.85 / 20.53 | +2.32 | 3.87 | 0.939 | 0.78 |
| Precipitation (mm/day) | earth10hj | 3.03 / 2.69 | +0.34 | 2.38 | 0.550 | 1.47 |
| | earth10h | 3.07 / 2.69 | +0.38 | 2.11 | 0.532 | 1.23 |
| | earth10 | 3.03 / 2.69 | +0.34 | 3.35 | 0.330 | 1.81 |
| OLR (W/m²) | earth10hj | 235.2 / 240.5 | −5.2 | 14.6 | 0.892 | 0.99 |
| | earth10h | 236.4 / 240.5 | −4.1 | 15.4 | 0.866 | 0.90 |
| | earth10 | 239.4 / 240.5 | −1.0 | 17.5 | 0.853 | 1.13 |
| Absorbed sunlight (W/m²) | earth10hj | 238.9 / 241.5 | −2.7 | 25.6 | 0.950 | 0.88 |
| | earth10h | 242.8 / 241.5 | +1.2 | 25.4 | 0.949 | 0.92 |
| | earth10 | 244.1 / 241.5 | +2.5 | 26.3 | 0.945 | 0.95 |

Sea-ice extent (Mkm², >0.1 m; NSIDC 1991–2020):

| Month | Hemisphere | earth10hj | earth10h | earth10 | NSIDC |
|---|---|---|---|---|---|
| March | north | 5.5 | 1.9 | 9.8 | ~15.0 |
| March | south | 0.2 | 0.0 | 0.0 | ~3.0 |
| September | north | 0.0 | 0.0 | 0.0 | ~6.2 |
| September | south | 3.0 | 0.0 | 0.6 | ~18.6 |

## Published models, for comparison (approximate)

These are typical values for the CMIP5 and CMIP6 coupled models, taken from the multi-model evaluations: Bock et al. 2020, *JGR
Atmospheres* 125, e2019JD032321; Flato et al. 2013, IPCC AR5 WG1 ch. 9; Eyring et al. 2021, IPCC AR6 WG1 ch. 3. They're quoted as
ranges from memory of those assessments, so treat them as indicative until checked against the papers' own tables and figures.

| Field | Typical CMIP5/6 model |
|---|---|
| SST, annual | RMSE ~0.6–1.5 K against observations; Southern Ocean warm biases of 1–3 K common, smaller in CMIP6 |
| Precipitation, annual | pattern correlation ~0.75–0.85 (it rose from CMIP3 to CMIP6); global mean ~2.9–3.1 mm/day against GPCP ~2.7; the double ITCZ persists |
| OLR and absorbed sunlight | global means tuned to within a few W/m² of CERES; pattern correlations ~0.95–0.98; regional RMSE ~5–10 W/m² |
| Sea ice | Arctic March extent mostly within ±3 Mkm² of observed, wide spread in September; Antarctic biases large in many models |

Those models run at 1°–2° (100–200 km) with 30–90 air layers and 30–75 ocean levels. InSilica at n = 4 runs at ~480 km with 20 air
layers and 3 ocean layers.

## Where InSilica stands

**Close to published models:**

- global means: precipitation +13%, as many CMIP models; the top-of-atmosphere budget within 1–2%;
- SST pattern (correlation 0.95);
- absorbed sunlight's pattern (0.95).

**Well behind them:**

- **Precipitation pattern:** correlation 0.55 against ~0.8. The zonal bands pass the RAIN test, but the east–west structure (warm pools,
  monsoons, the subtropical dry zones) is weak and too spread out (SD ratio 1.47).
- **SST RMSE:** 3.3 K against ~1 K, from the polar seas and the Southern Ocean (+4–6 K).
- **OLR RMSE:** 14.6 against ~5–10 W/m², from the free troposphere's excess vapor (AIRS, SPEC #449–#452).
- **Sea ice:** far too little at both poles.

**From 10 to 20 air layers** (`earth10` → `earth10hj`): precipitation correlation 0.33 → 0.55, OLR correlation 0.85 → 0.89, SST RMSE
3.87 → 3.27 K.

## Next benchmarks to add

- **Seasonal cycle:** monthly SST, precipitation and OLR against the observed climatologies' monthly means.
- **Zonal-mean winds and temperature** against a reanalysis (NCEP is in the cache; ERA5 would need a download).
- **Process benchmarks** already in the suite: BOMEX, RICO, DYCOMS and RCE against MicroHH LES. They're reported by the tools in
  `tools/bomex*.py` and `tools/les_*.py`.
- **Higher resolution:** the same scores at n = 6 (~120 km), the published models' resolution.
