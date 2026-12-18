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

## The tests' Earth since SPEC #462 (`earth10hzj` from WOA23, its fourth year)

This is the hybrid air in 20 layers over the hybrid ocean (17 layers), measured in the year after 3 coupled years from WOA23 (the Earth test's procedure).

| Field | Mean (model / obs) | Bias | RMSE | Pattern corr | Typical CMIP5/6 |
|---|---|---|---|---|---|
| SST, ice-free sea 60°S–60°N (°C) | 19.87 / 20.53 | −0.66 | 2.25 | 0.976 | RMSE ~0.6–1.5 K |
| Precipitation (mm/day) | 2.85 / 2.69 | +0.16 | 1.76 | 0.630 | r ~0.75–0.85 |
| OLR (W/m²) | 230.1 / 240.5 | −10.4 | 15.3 | 0.925 | bias within a few W/m², r ~0.95–0.98 |
| Clear-sky OLR (W/m²) | 254.1 / 268.3 | −14.2 | 16.0 | 0.983 | |
| Absorbed sunlight (W/m²) | 238.4 / 241.5 | −3.1 | 22.9 | 0.960 | r ~0.95–0.98 |
| Clear-sky absorbed (W/m²) | 290.3 / 287.2 | +3.1 | 25.3 | 0.953 | |
| Clouds' net effect (W/m²) | −27.9 / −17.9 | −10.0 | 19.9 | 0.430 | |

Sea ice: March north 13.9 Mkm² (NSIDC ~15.0), September south 6.8 (~18.6), September north 0 (~6.2).

**Where the planet's +8 W/m² comes from**, by band (SPEC #468, #470, #471):
- **40°S–40°N:** clear-sky OLR is 13–19 W/m² low, from upper-tropospheric vapor relative to temperature.
- **Poleward of 50°:** clear-sky absorbed sunlight is 13–17 W/m² high. The seas lack ice; it's an ice–albedo loop.
- **Partial offset:** the clouds cool 10 W/m² more than CERES.

Started at the March equinox from WOA23, the Southern Ocean's first summer heats a 15–25 m mixed layer by +155–169 W/m². From then on its winters are too warm to freeze.

**Trials, none adopted** (fourth year, same procedure):

| Trial | Net (W/m²) | Notes |
|---|---|---|
| `earth10hzd` | +13.4 | IFS deep updraft; clouds −19.6, r 0.35 |
| `earth10hzr` | +12.1 | adds ECHAM5's falling critical humidity; SST passes |
| `earth10hzdo` | +13.5 | resolved outflow, 26 layers; tropical 300 hPa RH 0.8 → 0.6 |
| `earth10hzjw` | — | sea-ice start, seawater freezing, snow, melt ramp: March north 11.1 Mkm², September south 0.2 |
| `earth10hzf` | +6.5 | 12 zone layers (25 in all), the remap's `multi`: SST −1.30 K, clouds −31.0, r 0.34; no decks |
| `earth10hzjc` | +10.0 | closure buoyancy from cloud base (`CBA`): SST −0.20 K, clouds −25.7 but r 0.17 (Southern Ocean cloud lost) |
| `earth10hzjy` | +8.0 | dry thermals capped at 0.1 ρ w* (`DRYW`): every band within 1.5 W/m² of the tests' Earth; with `cb_cap` 0.1, SST RMSE 2.20 |
| `earth10hzj` + `thin_skip` | +8.5 | thin layers share wind with the nearest massive ones (#467): neutral at n = 4; the n = 6 tests' Earth runs with it |
| `earth10hzjy` + `thin_skip` | +8.6 | both (the candidate package): SST −0.65 K, RMSE 2.20; clouds −27.7, r 0.44 |
| `earth10hzj` + `top_tau` 20 d + `revap_rhl` 0.9 (#484, adopted) | +8.1 | precipitation RMSE 1.61, SD ratio 0.97; land rain 2.49 against 2.26 |
| `earth10hzwdl`: 25 layers + IFS deep criterion + Lock mixing (#495, trial) | +11.8 | absorbed −1.3; clouds −20.9, r 0.48 (best); OLR −12.0; clear-sky −10.4 |
| n = 6 tests' Earth (`thin_skip`, then the package) | +5.1 | SST −2.72 K, RMSE 3.36; clouds −30.5, r 0.59; ice March north 15.1, September south 15.6 Mkm² |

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

## Started from the observed ocean (`earth10hzj`, 3 coupled years from WOA23)

Here the hybrid air in 20 layers runs over the hybrid ocean (17 layers) started from WOA23. After three coupled years, the next year scores:

| Field | Mean (model / obs) | Bias | RMSE | Pattern corr | SD ratio |
|---|---|---|---|---|---|
| SST, ice-free sea 60°S–60°N (°C) | 19.87 / 20.53 | −0.66 | 2.25 | 0.976 | 0.83 |
| Precipitation (mm/day) | 2.85 / 2.69 | +0.16 | 1.76 | 0.630 | 1.13 |
| OLR (W/m²) | 230.1 / 240.5 | −10.4 | 15.3 | 0.925 | 0.92 |
| Clear-sky OLR (W/m²) | 254.1 / 268.3 | −14.2 | 16.0 | 0.983 | 0.83 |
| Absorbed sunlight (W/m²) | 238.4 / 241.5 | −3.1 | 22.9 | 0.960 | 0.91 |

More results from this run:

- **Cold tongue:** 26.55 °C against WOA23's 26.11.
- **Thermocline (150–700 m):** within +0.9 K in the tropics.
- **Sea ice:** March north 13.9 Mkm² (NSIDC ~15.0).
- **Top of atmosphere:** the planet gains +8.3 W/m².

The sea is near the observed one, and the air's longwave is the error:

- Clear-sky OLR is 14 W/m² low. CERES's clear-sky is the clear scenes' own, a few W/m² above a model's clouds-removed clear-sky.
- The clouds' longwave effect is 24.0 W/m², against CERES's 27.8.
- Against AIRS, the free troposphere is too moist at 600–700 hPa poleward of 20° (relative humidity ~0.55 against ~0.35) and at 300–400 hPa
  in the deep tropics (0.8 against 0.4).

At the "equilibria" in the table above, the accelerated spin-up has stored this imbalance in a thermocline 6–20 K too warm. That warm
thermocline erased the cold tongue (SPEC #458).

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
