"""CLIMATE (the moist three-layer aquaplanet's climate, n = 4) and WEATHER (its storms and rain at n = 5) for stage V2-2b.
Spin-ups are cached (runcache); only the measured phase runs every time."""
import os

import numpy as np
import cupy as cp
import pytest

from conftest import fmt
from insilica import runcache
from insilica.grid.trisk import cell_winds
from insilica.world import World

CLIMATE_SPIN_YEARS, WEATHER_SPIN_YEARS = 15, 1   # the 100 m slab settles in ~10 years (#54)
COUPLED_SPIN_YEARS = 20                          # the coupled ocean's ice and halocline are in place by ~15 years (#77)
COUPLED_YEARS = 3                                # measured years: one year's ocean heat transport varies by about ±0.1 PW (#108)


def _year_ticks(w, years):
    return int(round(years * 365 * 86400 / w.dt))


def coupled_spun(n=4, preset='coupled'):
    """A coupled air-ocean world ('coupled', or 'basin' with its ocean walled, #79) after its cached spin-up (V2-3; whole
    days, so the ocean's daily sums are empty)."""
    w0 = World(n, preset)
    return runcache.spun_up(f'{preset}-n{n}', lambda: World(n, preset), _year_ticks(w0, COUPLED_SPIN_YEARS))[0]


def _band(Ah, lat, f, lo, hi):
    m = (np.abs(lat) >= lo) & (np.abs(lat) < hi)
    return float(np.sum(Ah[m] * f[m]) / np.sum(Ah[m]))


@pytest.mark.xdist_group('grid4')
def test_climate(record):
    """CLIMATE The moist three-layer aquaplanet with seasons (n = 4, year 5): temperature, energy balance, Hadley cell, trades, westerlies, rain pattern"""
    w0 = World(4, 'aqua')
    w, _ = runcache.spun_up('climate', lambda: World(4, 'aqua'), _year_ticks(w0, CLIMATE_SPIN_YEARS))
    g = w.grid
    A = cp.asarray(g.areaCell)
    Ah = g.areaCell / g.areaCell.sum()
    lat = np.degrees(g.lat)
    east = np.stack([-np.sin(g.lon), np.cos(g.lon), np.zeros(g.N)], 1)
    per = int(round(86400 / w.dt))
    b = w.L - 1
    rain, Ts, toa, wxb = cp.zeros(g.N), cp.zeros(g.N), cp.zeros(g.N), cp.zeros(g.N)
    ub = np.zeros(g.N)
    m60 = (lat > 55) & (lat < 65)
    ts60 = []
    mu0 = w.h[b].copy()
    for _ in range(365):
        for _ in range(per):
            w.step(1)
            rain += w.physics.rain; Ts += w.physics.tsurf; toa += w.physics.sw_abs - w.physics.olr; wxb += w.physics.wx[b - 1]
        ub += np.sum(cell_winds(g, w.u[b].get()) * east, 1)
        ts60.append(float(np.sum(Ah[m60] * w.physics.tsurf.get()[m60]) / np.sum(Ah[m60])))
    ns, T = 365 * per, 365 * 86400.0
    rain = (rain / ns * 86400).get(); Ts = (Ts / ns).get(); ub /= 365
    toa = float(cp.sum(toa / ns * A) / cp.sum(A))
    # the bottom layer's northward mass transport (residual: its crossings and mass change, eddies included), 1e9 kg/s
    src = (-((w.h[b] - mu0) / T + wxb / T) * A).get()
    o = np.argsort(lat)
    cum, ls = np.cumsum(src[o]), lat[o]
    tr = {x: cum[np.searchsorted(ls, x) - 1] / 1e9 for x in (-30, -20, -10, 10, 20, 30)}
    band = lambda f, lo, hi: _band(Ah, lat, f, lo, hi)
    ts, eqp, sub = float(np.sum(Ah * Ts)), band(Ts, 0, 10) - band(Ts, 80, 90), band(rain, 15, 30)
    itcz, mid, glob = band(rain, 0, 10) / sub, band(rain, 40, 60) / sub, float(np.sum(Ah * rain))
    trades, west = band(ub, 5, 25), band(ub, 35, 55)
    hadley = all(tr[x] < 0 for x in (10, 20, 30)) and all(tr[x] > 0 for x in (-10, -20, -30))
    # (#486, owner 2026-12-17: 'Revisit the limit') the mean surface within TRACMIP's AquaControl range, slab-ocean aquaplanets with a
    # seasonal cycle and present-day-like CO2: 290.4-300.7 K across its models (Voigt et al. 2016); 288 +/- 3 K was Earth's, with land and ice
    ok = (290.4 <= ts <= 300.7 and abs(toa) < 1 and hadley and trades < 0 and west > 0 and itcz > 2 and mid > 0.5
          and 2 <= glob <= 3)
    record('CLIMATE', f'year {CLIMATE_SPIN_YEARS + 1}: mean surface {ts:.2f} K; TOA {toa:+.2f} W/m²; bottom-layer northward transport '
           f'(1e9 kg/s) at 30S/20S/10S/10N/20N/30N {"/".join(f"{tr[x]:+.0f}" for x in (-30, -20, -10, 10, 20, 30))}; '
           f'bottom-layer wind 5–25° {trades:+.2f} m/s, 35–55° {west:+.2f} m/s; rain {glob:.2f} mm/day, ITCZ / subtropics ×{itcz:.2f}, '
           f'40–60° / subtropics ×{mid:.2f}; deferred to the ocean stage (#52): equator − pole {eqp:.1f} K, 60°N seasonal range '
           f'{max(ts60) - min(ts60):.1f} K',
           '290.4–300.7 K (TRACMIP AquaControl, #486); |TOA| < 1 W/m²; equatorward bottom flow within 30°; trades 5–25°; westerlies 35–55°; ITCZ > 2× and '
           '40–60° > 0.5× the subtropics; global 2–3 mm/day', ok)
    assert ok


@pytest.mark.xdist_group('grid4')
def test_climate_coupled(record):
    """CLIMATE coupled The air over the three-layer ocean in one basin (`basin`, n = 4, three years after a cached spin-up): the air's balance against the ocean's uptake, its circulation and rain, and the ocean's heat transport, thermocline tilt, east–west SST contrast, sea ice and seasons"""
    w = coupled_spun(4, 'basin')
    w.track_ocean_heat_transport()
    g, sea = w.grid, w.sea
    A = cp.asarray(g.areaCell)
    Ah = g.areaCell / g.areaCell.sum()
    lat = np.degrees(g.lat)
    x = (np.degrees(np.angle(np.exp(1j * g.lon))) + 180.0) % 360.0      # longitude east of the wall at 180°
    east = np.stack([-np.sin(g.lon), np.cos(g.lon), np.zeros(g.N)], 1)
    per = int(round(86400 / w.dt))
    b = w.L - 1
    rc, Lf = sea.cfg['rho'] * sea.cfg['cw'], w.physics.p['Lf']
    stored = lambda: float(cp.sum(A * (rc * cp.sum(sea.h * (sea.T - 273.15), axis=0) - Lf * w.ice)))   # ocean and ice, J
    rain, Ts, toa, wxb, sst, zt = (cp.zeros(g.N) for _ in range(6))
    ub = np.zeros(g.N)
    m60 = (lat > 55) & (lat < 65)
    ts60, icelat = [], []
    mu0, E0 = w.h[b].copy(), stored()
    for _ in range(365 * COUPLED_YEARS):
        for _ in range(per):
            w.step(1)
            rain += w.physics.rain; Ts += w.physics.tsurf; toa += w.physics.sw_abs - w.physics.olr; wxb += w.physics.wx[b - 1]
            sst += sea.T[0]; zt += sea.h[0] + sea.h[1]
        ub += np.sum(cell_winds(g, w.u[b].get()) * east, 1)
        ts60.append(float(np.sum(Ah[m60] * w.physics.tsurf.get()[m60]) / np.sum(Ah[m60])))
        ice = w.ice.get() > 1.0                                    # kg/m², ~1 mm
        icelat.append(float(np.min(np.abs(lat[ice]))) if ice.any() else 90.0)
    ns, T = 365 * per * COUPLED_YEARS, 365 * 86400.0 * COUPLED_YEARS
    rain = (rain / ns * 86400).get(); Ts = (Ts / ns).get(); ub /= 365 * COUPLED_YEARS
    sst = (sst / ns).get() - 273.15; zt = (zt / ns).get()
    toa = float(cp.sum(toa / ns * A) / cp.sum(A))
    uptake = (stored() - E0) / T / float(cp.sum(A))
    o = np.argsort(lat)
    ls = lat[o]
    at = lambda cum, xs: {v: cum[np.searchsorted(ls, v) - 1] for v in xs}
    tr = {v: c / 1e9 for v, c in at(np.cumsum((-((w.h[b] - mu0) / T + wxb / T) * A).get()[o]), (-30, -20, -10, 10, 20, 30)).items()}
    # the ocean's northward heat transport (PW): the currents' heat divergence summed from the south pole
    oht = {v: c / 1e15 for v, c in at(np.cumsum((-sea.conv / T * A).get()[o]), (-30, -20, 20, 30)).items()}
    band = lambda f, lo, hi: _band(Ah, lat, f, lo, hi)
    eqm = np.abs(lat) < 5
    third = lambda f, a, c: float(np.sum((g.areaCell * f)[eqm & (x >= a) & (x < c)]) / np.sum(g.areaCell[eqm & (x >= a) & (x < c)]))
    tilt, contrast = third(zt, 0, 120) - third(zt, 240, 360), third(sst, 0, 120) - third(sst, 240, 360)
    m_eq, m_off = (np.abs(lat) < 2) & (x > 240), (np.abs(lat) > 4) & (np.abs(lat) < 8) & (x > 240)
    dip = float(np.sum((g.areaCell * sst)[m_off]) / g.areaCell[m_off].sum() - np.sum((g.areaCell * sst)[m_eq]) / g.areaCell[m_eq].sum())
    ts, eqp, sub = float(np.sum(Ah * Ts)), band(Ts, 0, 10) - band(Ts, 80, 90), band(rain, 15, 30)
    itcz, mid, glob = band(rain, 0, 10) / sub, band(rain, 40, 60) / sub, float(np.sum(Ah * rain))
    trades, west = band(ub, 5, 25), band(ub, 35, 55)
    cycle = np.mean(np.reshape(ts60, (COUPLED_YEARS, 365)), axis=0)   # the mean annual cycle
    seasons = float(cycle.max() - cycle.min())
    hadley = all(tr[v] < 0 for v in (10, 20, 30)) and all(tr[v] > 0 for v in (-10, -20, -30))
    poleward = all(oht[v] <= -0.2 for v in (-30, -20)) and all(oht[v] >= 0.2 for v in (20, 30))
    ok = (abs(ts - 288) <= 3 and abs(toa - uptake) < 1 and hadley and trades < 0 and west > 0 and itcz > 1.3 and mid > 0.5
          and 2 <= glob <= 3 and 30 <= eqp <= 60 and seasons > 3 and poleward and tilt > 10 and contrast > 0.3
          and 50 <= min(icelat) and max(icelat) <= 75)
    record('CLIMATE coupled', f'years {COUPLED_SPIN_YEARS + 1}–{COUPLED_SPIN_YEARS + COUPLED_YEARS} (basin): mean surface {ts:.2f} K; TOA {toa:+.2f} W/m², ocean and ice '
           f'uptake {uptake:+.2f} (air {toa - uptake:+.2f}); bottom-layer northward transport (1e9 kg/s) at 30S/20S/10S/10N/20N/30N '
           f'{"/".join(f"{tr[v]:+.0f}" for v in (-30, -20, -10, 10, 20, 30))}; trades {trades:+.2f} m/s, westerlies {west:+.2f} m/s; '
           f'rain {glob:.2f} mm/day, ITCZ ×{itcz:.2f}, 40–60° ×{mid:.2f}; equator − pole {eqp:.1f} K; 60°N seasons {seasons:.1f} K; '
           f'ocean heat transport (PW) at 30S/20S/20N/30N {"/".join(f"{oht[v]:+.2f}" for v in (-30, -20, 20, 30))}; equatorial '
           f'thermocline west − east {tilt:+.0f} m, SST west − east {contrast:+.2f} K; sea-ice edge {min(icelat):.0f}–{max(icelat):.0f}°; '
           f'reported: equatorial dip (4–8° − 0–2°, east third) {dip:+.2f} K',
           '288 ± 3 K; |TOA − uptake| < 1 W/m²; Hadley, trades, westerlies; ITCZ > 1.3× and 40–60° > 0.5× the subtropics; '
           '2–3 mm/day; equator − pole 30–60 K; 60°N seasons > 3 K; ocean heat transport ≥ 0.2 PW poleward at 20° and 30°; '
           'thermocline tilt > 10 m; SST contrast > 0.3 K; ice edge 50–75°', ok)
    assert ok


@pytest.mark.xdist_group('grid5')
def test_ridge(record):
    """RIDGE v1's T3.6 and T3.7 on `ridge_m` (#84's ridge on the current physics, #504; n = 5, year 2): the ridge top's cooling against the adjacent sea; the rain shadow (windward against lee slope) > 2× (#502)"""
    w0 = World(5, 'ridge_m')
    w, _ = runcache.spun_up('ridge_m-n5', lambda: World(5, 'ridge_m'), _year_ticks(w0, 1))
    g, per = w.grid, int(round(86400 / w.dt))
    lat, lon = np.degrees(g.lat), np.degrees(np.angle(np.exp(1j * g.lon)))
    band = (np.abs(lat) >= 35) & (np.abs(lat) <= 55)
    core, east, west = band & (np.abs(lon) < 5), band & (lon >= 5) & (lon < 15), band & (lon <= -5) & (lon > -15)
    land = w.land.get() > 0.5
    coast = np.zeros(g.N, bool)
    coast[g.eJ[land[g.eI] & ~land[g.eJ]]] = True
    coast[g.eI[land[g.eJ] & ~land[g.eI]]] = True
    rain, T = cp.zeros(g.N), cp.zeros(g.N)
    for _ in range(365 * per):
        w.step(1)
        rain += w.physics.rain
        T += w.physics.tsurf
    rain, T = (rain / (365 * per) * 86400 * 365).get(), (T / (365 * per)).get()
    m = lambda f, c: float(np.sum(g.areaCell[c] * f[c]) / g.areaCell[c].sum())
    cool = m(T, coast) - m(T, core)
    shadow = m(rain, west) / m(rain, east)
    ok = cool > 10 and shadow > 2 and bool(cp.isfinite(w.u).all())   # (#502, owner: no known failures)
    record('RIDGE', f'ridge top {m(T, core):.1f} K, adjacent sea {m(T, coast):.1f} K ({cool:.1f} K colder); rain mm/yr west {m(rain, west):.0f}, '
           f'core {m(rain, core):.0f}, east {m(rain, east):.0f} (×{shadow:.2f})',
           'ridge top > 10 K colder; rain shadow > 2×', ok)
    assert ok


@pytest.mark.xdist_group('grid4')
def test_climate_land(record):
    """CLIMATE land One land mass in the coupled ocean (`continent`, n = 4, the year after a cached spin-up): the air's balance, circulation and rain, and land's larger seasons"""
    w = coupled_spun(4, 'continent')
    g, sea, per = w.grid, w.sea, int(round(86400 / w.dt))
    A, Ah = cp.asarray(g.areaCell), g.areaCell / g.areaCell.sum()
    lat = np.degrees(g.lat)
    east = np.stack([-np.sin(g.lon), np.cos(g.lon), np.zeros(g.N)], 1)
    b = w.L - 1
    rc, Lf = sea.cfg['rho'] * sea.cfg['cw'], w.physics.p['Lf']
    stored = lambda: float(cp.sum(A * ((1 - w.land) * rc * cp.sum(sea.h * (sea.T - 273.15), axis=0) + w.land * sea.c_land * (sea.T[0] - 273.15)
                                       - Lf * w.ice)))
    land = w.land.get() > 0.5
    mid = (lat > 45) & (lat < 65)
    rain, Ts, toa, wxb, evap, river = (cp.zeros(g.N) for _ in range(6))
    ub, tl, ts_ = np.zeros(g.N), [], []
    mu0, E0 = w.h[b].copy(), stored()
    wet0 = float(cp.sum(A * w.land * (w.soil + w.pond + w.ice)))
    for _ in range(365):
        for _ in range(per):
            river += w.mouth
            w.step(1)
            rain += w.physics.rain; Ts += w.physics.tsurf; toa += w.physics.sw_abs - w.physics.olr; wxb += w.physics.wx[b - 1]
            evap += w.physics.evap
        ub += np.sum(cell_winds(g, w.u[b].get()) * east, 1)
        t = w.physics.tsurf.get()
        tl.append(float(np.sum(Ah[mid & land] * t[mid & land]) / np.sum(Ah[mid & land])))
        ts_.append(float(np.sum(Ah[mid & ~land] * t[mid & ~land]) / np.sum(Ah[mid & ~land])))
    ns, T = 365 * per, 365 * 86400.0
    rain, Ts = (rain / ns * 86400).get(), (Ts / ns).get()
    ub /= 365
    toa = float(cp.sum(toa / ns * A) / cp.sum(A))
    uptake = (stored() - E0) / T / float(cp.sum(A))
    o = np.argsort(lat)
    cum, ls = np.cumsum((-((w.h[b] - mu0) / T + wxb / T) * A).get()[o]), lat[o]
    tr = {v: cum[np.searchsorted(ls, v) - 1] / 1e9 for v in (-30, -20, -10, 10, 20, 30)}
    band = lambda f, lo, hi: _band(Ah, lat, f, lo, hi)
    ts, eqp, sub = float(np.sum(Ah * Ts)), band(Ts, 0, 10) - band(Ts, 80, 90), band(rain, 15, 30)
    mid_r, glob = band(rain, 40, 60) / sub, float(np.sum(Ah * rain))
    sea_band = lambda f, lo, hi: float(np.sum((Ah * f)[~land & (np.abs(lat) >= lo) & (np.abs(lat) < hi)]) / np.sum(Ah[~land & (np.abs(lat) >= lo) & (np.abs(lat) < hi)]))
    itcz = sea_band(rain, 0, 10) / sea_band(rain, 15, 30)         # over the sea (#84); equatorial land's rain is reported
    eql = land & (np.abs(lat) < 10)
    req = float(np.sum(g.areaCell[eql] * rain[eql]) / g.areaCell[eql].sum())
    trades, west = band(ub, 5, 25), band(ub, 35, 55)
    sl, ss = max(tl) - min(tl), max(ts_) - min(ts_)
    Al = g.areaCell[land].sum()
    rl = float(np.sum(g.areaCell[land] * rain[land]) / Al)
    el = float(np.sum(g.areaCell[land] * (evap / ns * 86400).get()[land]) / Al)
    rv = float(cp.sum(A * river)) / T * 86400 / Al               # what reached the sea, mm/day of the land
    dw = (float(cp.sum(A * w.land * (w.soil + w.pond + w.ice))) - wet0) / T * 86400 / Al
    lakes = float(np.sum(g.areaCell[land & (w.pond.get() > 50.0)]) / Al)
    hadley = all(tr[v] < 0 for v in (10, 20, 30)) and all(tr[v] > 0 for v in (-10, -20, -30))
    ok = (abs(ts - 288) <= 3 and abs(toa - uptake) < 1 and hadley and trades < 0 and west > 0 and itcz > 1.3 and mid_r > 0.5
          and 2 <= glob <= 3 and sl > ss)
    record('CLIMATE land', f'year {COUPLED_SPIN_YEARS + 1} (continent): mean surface {ts:.2f} K; TOA {toa:+.2f} W/m², uptake {uptake:+.2f} (air {toa - uptake:+.2f}); '
           f'bottom-layer transport at 30S/20S/10S/10N/20N/30N {"/".join(f"{tr[v]:+.0f}" for v in (-30, -20, -10, 10, 20, 30))}; trades {trades:+.2f}, '
           f'westerlies {west:+.2f} m/s; rain {glob:.2f} mm/day (land {rl:.2f}), ITCZ over the sea ×{itcz:.2f}, 40–60° ×{mid_r:.2f}; 45–65°N seasons land {sl:.1f} K, '
           f'sea {ss:.1f} K; reported (#84, #85): equator − pole {eqp:.1f} K, equatorial land rain {req:.2f} mm/day; land evaporation {el:.2f}, rivers and seepage to the sea {rv:.2f}, '
           f'storage change {dw:+.2f} mm/day; open water ≥ 5 cm on {lakes * 100:.1f}% of the land',
           '288 ± 3 K; |TOA − uptake| < 1 W/m²; Hadley, trades, westerlies; ITCZ over the sea > 1.3×, 40–60° > 0.5×; 2–3 mm/day; seasons larger over land; '
           'equator − pole and equatorial land rain reported', ok)
    assert ok


@pytest.mark.xdist_group('grid5')
def test_weather(record):
    """WEATHER Storms and rain of the moist aquaplanet on the current physics (`aqua_m`, the tests' Earth's air over a slab sea, #504; n = 5, 60 days): B4 eddy energy, B9 local intermittent rain, B10 moving tropical clusters"""
    w0 = World(5, 'aqua_m')
    w, _ = runcache.spun_up('weather_m', lambda: World(5, 'aqua_m'), _year_ticks(w0, WEATHER_SPIN_YEARS))
    g = w.grid
    lat = np.degrees(g.lat)
    east = np.stack([-np.sin(g.lon), np.cos(g.lon), np.zeros(g.N)], 1)
    north = np.stack([-np.sin(g.lat) * np.cos(g.lon), -np.sin(g.lat) * np.sin(g.lon), np.cos(g.lat)], 1)
    per = int(round(86400 / w.dt))
    days = 60
    bins = np.clip(((lat + 90) // 2).astype(int), 0, 89)          # 2° latitude bins for zonal means
    U, V, H, R = [], [], [], []
    for _ in range(days):
        rain = cp.zeros(g.N)
        for _ in range(per):
            w.step(1)
            rain += w.physics.rain
        R.append((rain / per * 86400).get())
        u = w.u.get()
        cw = [cell_winds(g, u[k]) for k in range(w.L)]
        U.append(np.stack([np.sum(c * east, 1) for c in cw])); V.append(np.stack([np.sum(c * north, 1) for c in cw]))
        H.append(w.h.get())
    U, V, H, R = map(np.array, (U, V, H, R))                      # (day, layer, cell) / (day, cell)

    def zmean(f):                                                 # time and zonal mean in 2° bins, per layer
        tm = f.mean(0)
        out = np.zeros_like(tm)
        for k in range(tm.shape[0]):
            s = np.bincount(bins, weights=tm[k] * g.areaCell, minlength=90) / np.bincount(bins, weights=g.areaCell, minlength=90)
            out[k] = s[bins]
        return out

    # B4 over the tropospheric layers (decision #60): the top layer is the stratosphere, whose polar-night jet would
    # dominate the mean-flow energy
    mid = (np.abs(lat) >= 30) & (np.abs(lat) <= 60)
    Um, Vm = zmean(U), zmean(V)
    tro = slice(int(w.physics.p['edge_k']), None) if w.L > 2 else slice(None)   # (#504: below the stratosphere's layers; aqua's 1)
    ke_mean = float(np.sum((H.mean(0) * (Um ** 2 + Vm ** 2))[tro][:, mid] * g.areaCell[mid]))
    ke_eddy = float(np.sum((H * ((U - Um) ** 2 + (V - Vm) ** 2)).mean(0)[tro][:, mid] * g.areaCell[mid]))
    b4 = ke_eddy / ke_mean
    # B9: mid-latitude daily rain is local and intermittent
    ml = (np.abs(lat) >= 35) & (np.abs(lat) <= 55)
    x = R[:, ml]
    cv = float(x.std() / x.mean())
    circ = np.abs(np.abs(lat) - 45) < 2.5
    share = []
    for d in range(days):
        r = np.sort(R[d, circ])[::-1]
        if r.sum() > 0:
            share.append(r[:max(1, len(r) // 5)].sum() / r.sum())
    top20 = float(np.median(share))
    # B10: tropical rain clumps that move
    tro = np.abs(lat) <= 10
    rows = np.clip(((lat[tro] + 10) // 2).astype(int), 0, 9)
    wet_row = int(np.argmax(np.bincount(rows, weights=R[:, tro].mean(0), minlength=10)))
    clump = float(np.median([R[d, tro][rows == wet_row].max() / max(R[d, tro][rows == wet_row].mean(), 1e-12) for d in range(days)]))
    corr = float(np.median([np.corrcoef(R[d, tro], R[d - 5, tro])[0, 1] for d in range(5, days)]))
    # (#502, owner: no known failures) B9 and B10 counted against their thresholds (#63's near miss and v1's B10 no longer reported only)
    b9 = cv > 1 and top20 > 0.5
    b10 = clump > 2 and corr < 0.5
    ok = b4 > 0.2 and b9 and b10
    record('WEATHER', f'after {WEATHER_SPIN_YEARS} year, 60 days: B4 eddy / mean-flow kinetic energy at 30–60° in the troposphere (#60) {b4:.2f}; B9 mid-latitude daily rain '
           f'coefficient of variation {cv:.2f}, wettest 20% of cells at 45° get {top20 * 100:.0f}% of the rain (median day), '
           f'{"meets" if b9 else "misses"} > 1 and > 50%; '
           f'B10 wettest tropical row max/mean {clump:.2f}, 5-day map correlation {corr:.2f}',
           'B4 > 0.2; B9 CV > 1 and > 50%; B10 > 2 and < 0.5', ok)
    assert ok


@pytest.mark.xdist_group('grid4')
def test_spinup(record, tmp_path):
    """SPINUP The deep ocean's asynchronous spin-up (V2-5, #107): a recorded coupled year replayed under the ocean alone against the coupled year"""
    from insilica.spinup import Recorder, OceanOnly
    # the replay method on earth as V2-5 tested it (#112, owner): the gray longwave and V2-5's physics; a year into the k-tables'
    # earth the ocean takes up +53 W/m², a drift this daily-forcing test was not made for
    gray = dict(longwave='gray', physics=dict(q_shape=0.0, freeze_dry=0.0, edge_vap=0.0, plume_root=0.0, plume_ent=0.0, conv_revap=0.0))
    w0 = World(4, 'earth', params=gray)
    w = runcache.spun_up('earth-gray-n4', lambda: World(4, 'earth', params=gray), _year_ticks(w0, 1))[0]   # a year in: the ocean still takes up heat
    f = tmp_path / 'start.iw2'
    w.save(f)
    s = w.sea
    sea = (1 - s.land.get()) > 0.5
    At = float(np.sum(w.grid.areaCell[sea]))
    year = float(w.physics.p['year_s'])
    h0 = s.heat()
    rec = Recorder(w)
    w.set_recorder(rec)
    w.step(_year_ticks(w, 1))
    w.set_recorder(None)
    r = World.load(f)
    salt0 = r.sea.salt()
    OceanOnly(r, rec.forcing()).run(1.0)
    d = (r.sea.T[0].get() - s.T[0].get())[sea]
    rms = float(np.sqrt(np.mean(d ** 2)))
    up_c, up_o = (s.heat() - h0) / At / year, (r.sea.heat() - h0) / At / year
    heat = abs(up_o - up_c) / abs(up_c)
    salt = abs(r.sea.salt() - salt0) / salt0
    ok = rms <= 0.5 and heat <= 0.15 and salt <= 1e-13
    record('SPINUP', f'earth n = 4 (gray, V2-5 physics) a year in, the next year coupled and replayed alone (daily forcing, λ 10 W/m²/K, fresh water '
           f'balanced): SST rms {rms:.2f} K (mean {d.mean():+.2f}); heat uptake {up_o:+.2f} against {up_c:+.2f} W/m² ({heat * 100:.0f}% off); '
           f'salt {fmt(salt)}', 'SST rms ≤ 0.5 K; heat within 15%; salt ≤ 1e-13', ok)
    assert ok


# Viking Lander 1's daily-mean surface pressure (Pa) in 10° bins of Ls from 0°, its years together (PDS vl_avep.dat, Tillman's
# sol averages; SPEC #234, #240): mean 797, least 684 near Ls 155, most 892 near Ls 255
VL1_PA = np.array([806, 811, 820, 825, 830, 831, 826, 813, 792, 767, 742, 719, 701, 688, 684, 684, 691, 706, 723, 745, 774, 808, 836,
                   863, 883, 892, 890, 885, 881, 862, 850, 833, 817, 810, 802, 802.])
VL1_SITE = (22.27, -47.95, -3627.0)          # latitude, longitude (°), elevation (m, MOLA)


def mars_ls(w):
    """The season, Ls (°), at the world's time (the orbit the radiation uses)."""
    p = w.physics.p
    e, nu0 = p['ecc'], -p['lam_peri']
    E0 = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu0 / 2))
    M = E0 - e * np.sin(E0) + 2 * np.pi * float(w.time.get()[0]) / p['year_s']
    Ek = M
    for _ in range(8):
        Ek -= (Ek - e * np.sin(Ek) - M) / (1 - e * np.cos(Ek))
    return float(np.degrees(2 * np.arctan2(np.sqrt(1 + e) * np.sin(Ek / 2), np.sqrt(1 - e) * np.cos(Ek / 2)) + p['lam_peri']) % 360)


@pytest.mark.long
@pytest.mark.xdist_group('mars')
def test_mars(record):
    """MARS Mars (n = 4, the second year after a cached first): Viking Lander 1's pressure cycle, the CO2 caps' reach, the tropics' day and night, the solstices' winter jets and polar-night air"""
    name, n = os.environ.get('INSILICA_MARS', 'mars'), int(os.environ.get('INSILICA_MARS_N', 4))   # (#562: a trial Mars, as INSILICA_EARTH)
    w0 = World(n, name)
    year = int(round(w0.physics.p['year_s'] / w0.dt))
    w, _ = runcache.spun_up(f'{name}-n{n}', lambda: World(n, name), year)
    g, L, p = w.grid, w.L, w.physics.p
    lat = np.degrees(g.lat)
    A = g.areaCell
    band = np.clip(((lat + 90) // 5).astype(int), 0, 35)                  # 5° latitude bands, centres −87.5 … 87.5
    blat = np.arange(-87.5, 90, 5)
    zm = lambda f: np.bincount(band, weights=f * A, minlength=36) / np.bincount(band, weights=A, minlength=36)
    s = np.radians(VL1_SITE[:2])
    vl1 = int(np.argmax(g.pos @ np.array([np.cos(s[0]) * np.cos(s[1]), np.cos(s[0]) * np.sin(s[1]), np.sin(s[0])])))
    R = w.core.cpa * w.core.kap
    spd = int(round(p['day_s'] / w.dt))
    trop = cp.asarray(np.abs(lat) < 15)
    At = float(A[np.abs(lat) < 15].sum())
    Ac = cp.asarray(A)
    co2 = lambda: float(cp.sum(Ac * (cp.sum(w.h, axis=0) + w.frost)))
    win = {c: dict(u=cp.zeros_like(w.u), T=cp.zeros_like(w.h), p=cp.zeros_like(w.h), n=0) for c in (90, 270)}
    lsl, pvl, tvl, frost, rng = [], [], [], [], []
    m0, t = co2(), 0
    while t < year:
        n = min(spd, year - t)
        ls0 = mars_ls(w)
        act = [d for c, d in win.items() if abs(((ls0 - c + 180) % 360) - 180) <= 10]
        with w._stream:
            ps = cp.zeros(()); tmax, tmin = cp.full(g.N, -1e9), cp.full(g.N, 1e9)
        for k in range(n):
            w.launch_tick()
            with w._stream:
                ps += w.grav * cp.sum(w.h[:, vl1]); tmax = cp.maximum(tmax, w.Ts); tmin = cp.minimum(tmin, w.Ts)
                if act and k % 8 == 0:
                    T = cp.stack([w.field('T', j) for j in range(L)])
                    pc = w.grav * (cp.cumsum(w.h, axis=0) - 0.5 * w.h)
                    for d in act:
                        d['u'] += w.u; d['T'] += T; d['p'] += pc; d['n'] += 1
        w._stream.synchronize()
        t += n
        lsl.append(ls0); pvl.append(float(ps) / n); tvl.append(float(w.field('T', L - 1)[vl1]))
        frost.append(zm(w.frost.get()))
        rng.append(float(cp.sum(Ac[trop] * (tmax - tmin)[trop])) / At)
    ok_run = bool(np.isfinite(pvl).all() and np.isfinite(rng).all())
    drift = abs(co2() - m0) / m0
    # Viking: each sol's mean at the cell moved to the lander's height (hydrostatic, the bottom layer's temperature)
    lsl, frost = np.array(lsl), np.array(frost)
    pl = np.array(pvl) * np.exp((float(w.b[vl1]) - VL1_SITE[2]) * w.grav / (R * np.array(tvl)))
    b10 = (lsl // 10).astype(int) % 36
    m = np.array([pl[b10 == k].mean() for k in range(36)])
    mean = m.mean() / VL1_PA.mean() - 1
    lmin, lmax = m.argmin() * 10 + 5, m.argmax() * 10 + 5
    off = lambda a, b: abs(((a - b + 180) % 360) - 180)
    swing = (m.max() - m.min()) / (VL1_PA.max() - VL1_PA.min()) - 1
    shape = float(np.sqrt(np.mean((m / m.mean() - VL1_PA / VL1_PA.mean()) ** 2)))
    # the caps' furthest reach: the band nearest the equator with zonal frost over 10 kg/m², any sol
    cs = [blat[(blat < 0) & (f > 10)] for f in frost]
    cn = [blat[(blat > 0) & (f > 10)] for f in frost]
    south = max((c.max() for c in cs if c.size), default=-90.0)
    north = min((c.min() for c in cn if c.size), default=90.0)
    day_night = float(np.mean(rng))
    # the solstices (Ls 90 ± 10, 270 ± 10): the winter hemisphere's jet (zonal-mean east wind, any layer) and its polar-night air
    # (poleward of 75°, the bottom layer against CO2's frost point at its mid-pressure)
    E = np.stack([-np.sin(g.lon), np.cos(g.lon), np.zeros(g.N)], 1)
    sol = {}
    for c, d in win.items():
        nn = max(d['n'], 1)
        u, T, pc = d['u'].get() / nn, d['T'].get() / nn, d['p'].get() / nn
        U = np.array([zm(np.sum(cell_winds(g, u[k]) * E, 1)) for k in range(L)])
        hemi = blat > 0 if c == 270 else blat < 0
        Uh = np.where(hemi[None], U, -np.inf)
        k, j = np.unravel_index(np.argmax(Uh), Uh.shape)
        pole = lat > 75 if c == 270 else lat < -75
        Tf = 3148.0 / (23.102 - np.log(0.01 * p['frost_x'] * pc[L - 1]))
        dev = float(np.sum((A * (T[L - 1] - Tf))[pole]) / A[pole].sum())
        sol[c] = (float(U[k, j]), float(blat[j]), int(k), dev, float(np.sum((A * T[L - 1])[pole]) / A[pole].sum()), d['n'])
    jets = all(60 <= sol[c][0] <= 180 and 40 <= abs(sol[c][1]) <= 70 for c in sol)
    polar = all(abs(sol[c][3]) <= 10 for c in sol)
    ok = (ok_run and abs(mean) <= 0.05 and off(lmin, 155) <= 30 and off(lmax, 255) <= 30 and abs(swing) <= 0.25 and shape <= 0.06
          and abs(south + 55) <= 5 and abs(north - 57.5) <= 5 and 80 <= day_night <= 130 and jets and polar)
    jet = lambda c: f'{sol[c][0]:.0f} m/s at {sol[c][1]:+.1f}° (layer {sol[c][2]})'
    record('MARS', f'year 2 ({year} ticks of {w.dt:.0f} s{"" if ok_run else ", NOT FINITE"}): Viking Lander 1 (10° Ls means at the lander\'s '
           f'height) mean {m.mean():.0f} Pa ({mean * 100:+.1f}%), least {m.min():.0f} at Ls {lmin} ({off(lmin, 155)}° off), most '
           f'{m.max():.0f} at Ls {lmax} ({off(lmax, 255)}° off), swing {m.max() - m.min():.0f} Pa ({swing * 100:+.0f}%), the cycle\'s shape '
           f'{shape * 100:.1f}% rms; the caps\' reach (frost > 10 kg/m²) {south:+.1f}° and {north:+.1f}°; the tropics\' (|lat| < 15°) '
           f'day − night ground {day_night:.0f} K; winter jets Ls 270 {jet(270)}, Ls 90 {jet(90)}; polar-night air (poleward of 75°, '
           f'bottom layer) {sol[270][4]:.0f} K north, {sol[90][4]:.0f} K south, against the frost point {sol[270][3]:+.1f} and '
           f'{sol[90][3]:+.1f} K; reported: CO2 (air and frost) over the year {fmt(drift)}',
           'Viking mean within 5%; least and most within 30° of Ls 155 and 255; swing within 25% of 208 Pa; shape ≤ 6% rms; caps '
           'within 5° of 55°S and 57.5°N; tropical day − night 80–130 K; winter jets 60–180 m/s at 40–70°; polar-night air within 10 K '
           'of the frost point', ok)
    assert ok
