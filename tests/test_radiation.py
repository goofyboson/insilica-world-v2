"""LONGWAVE (V2-6a, SPEC #109, #110): the model's k-table longwave, as an independent NumPy evaluation of its method,
against line-by-line fluxes (tools/lbl.py, saved in tests/data/lbl: four fitted and three unfitted AFGL columns), and the
GPU kernels against that evaluation on a world's own sub-columns, clouds included."""
import os
from pathlib import Path

import cupy as cp
import numpy as np
import pytest

from insilica.radiation import CIA_DATA, DATA, DATA_WIDE, TABLES
from insilica.world import World

REF = Path(__file__).resolve().parent / 'data' / 'lbl'
COLUMNS = ['us_standard_400', 'us_standard_800', 'tropical_400', 'subarctic_winter_400', 'tropical_800',
           'subarctic_winter_400_h2o2', 'us_standard_400_h2o2_dT10']
AIR_COLUMNS = ['early_n2co2', 'co2_half', 'mars', 'mars_polar']   # (#226) in other air (tools/other_air.py), unfitted: the wide tables, broadening, CIA; (V2-7) Mars's mean day and winter pole, 110-215 K
GRAV, M_AIR, NA = 9.80665, 28.9647e-3, 6.02214076e23
SUB_HPA = (0, 1, 5, 20, 50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1e4)   # model-like sub-levels (#110)


def lw_numpy(t, x, y, u, fh, Tt, Tb, Ts, groups, fc=None, tc=None, cia=None, refl=0.0):
    """The model's longwave (lw_column) in NumPy: sub-levels' table positions x (log p), y (T), amounts u (sub x 5),
    H2O's place fh, edge temperatures Tt, Tb; groups (lists of sub-levels, top first), each with cloud cover fc and its
    sub-levels' cloud optical depths tc; cia (#226): (weight per sub-level, the pairs' table T x g x 1e40), collision-induced
    absorption; refl (#366): the share of the longwave reaching the surface it reflects (lw_refl, 1 - eps_s). Returns up and down from the air (group edges), the surface's transmission (per g-point), and the surface's
    Planck radiance per g-point."""
    lk, pg, tp0 = t['logk'], t['planck'], float(t['T_pl'][0])
    NT, NG = lk.shape[2], lk.shape[3]
    x = np.clip(x, 0, lk.shape[1] - 1 - 1e-4); y = np.clip(y, 0, NT - 1 - 1e-4)
    ip, it = x.astype(int), y.astype(int)
    fp, ft = (x - ip)[:, None], (y - it)[:, None]
    v = lambda a, b: lk[:, ip + a, it + b, :]                 # comp x sub x g
    lkc = np.exp(v(0, 0) + (v(1, 0) - v(0, 0)) * fp + (v(0, 1) - v(0, 0)) * ft + (v(0, 0) - v(0, 1) - v(1, 0) + v(1, 1)) * fp * ft)
    tau = u[:, :1] * (lkc[0] + (lkc[1] - lkc[0]) * fh[:, None]) + sum(u[:, c:c + 1] * lkc[c + 1] for c in range(1, 5))
    tau = np.maximum(tau, 0.0)
    if cia is not None:
        wc, C = cia
        tau = tau + wc[:, None] * (C[it] + (C[it + 1] - C[it]) * ft)
    def B(T):
        z = np.clip(np.asarray(T, float) - tp0, 0, pg.shape[0] - 1 - 1e-4)
        j = z.astype(int)
        return pg[j] + (pg[j + 1] - pg[j]) * (z - j)[..., None]
    Bt, Bb, Bs = B(Tt), B(Tb), B(Ts)
    tc = np.zeros(len(x)) if tc is None else tc
    fc = np.zeros(len(groups)) if fc is None else fc
    mu = 1 / 1.66
    def through(I, ta, Bn, Bf):
        z = ta / mu
        tr = np.exp(-z)
        lin = np.where(z > 1e-3, 1 - (1 - tr) / np.maximum(z, 1e-30), z * (0.5 - z / 6))
        return I * tr + Bf * (1 - tr) + (Bn - Bf) * lin
    nk = len(groups)
    dn, up, trs = np.zeros((nk + 1, NG)), np.zeros((nk + 1, NG)), np.ones((nk + 1, NG))
    I = np.zeros(NG)
    for k, sl in enumerate(groups):
        Ic, Id = I.copy(), I.copy()
        for s in sl:
            Ic = through(Ic, tau[s], Bb[s], Bt[s])
            Id = through(Id, tau[s] + tc[s] * mu, Bb[s], Bt[s])
        I = (1 - fc[k]) * Ic + fc[k] * Id
        dn[k + 1] = np.pi * I
    I, tr = refl * I, np.ones(NG)
    up[nk] = np.pi * I
    for k in range(nk - 1, -1, -1):
        Ic, Id, tcl, tcd = I.copy(), I.copy(), tr.copy(), tr.copy()
        for s in groups[k][::-1]:
            t1 = np.exp(-tau[s] / mu)
            Ic, tcl = through(Ic, tau[s], Bt[s], Bb[s]), tcl * t1
            Id, tcd = through(Id, tau[s] + tc[s] * mu, Bt[s], Bb[s]), tcd * t1 * np.exp(-tc[s])
        I, tr = (1 - fc[k]) * Ic + fc[k] * Id, (1 - fc[k]) * tcl + fc[k] * tcd
        up[k], trs[k] = np.pi * I, tr
    return up, dn, trs, Bs


def afgl_terms(t, r, m_air=M_AIR, broad=1.0, grav=GRAV):
    """A saved line-by-line column's layers in the model's terms (each its own group, no clouds); in another air (#226) its
    molar mass, and its lines read at the pressure times its broadening; (V2-7) on another planet, its gravity."""
    p, T = r['p'], r['T']
    pm = (p[1:] - p[:-1]) / np.log(p[1:] / p[:-1])
    Tm = (T[1:] + T[:-1]) / 2
    air = np.diff(p) / grav / m_air * NA / 1e4
    mid = lambda g: (r['vmr_' + g][1:] + r['vmr_' + g][:-1]) / 2
    u = np.stack([mid(g) * air for g in ('H2O', 'CO2', 'O3', 'N2O', 'CH4')], 1)
    P, Tt = t['P'], t['T']
    x = (np.log(P[0]) - np.log(pm * broad)) / ((np.log(P[0]) - np.log(P[-1])) / (len(P) - 1))
    y = (Tm - Tt[0]) / (Tt[1] - Tt[0])
    return x, y, u, mid('H2O') / 0.04, T[:-1], T[1:], T[-1], [[s] for s in range(len(pm))]


def heating(up, dn, p, grav=GRAV, cp_air=1004.64):
    net = up - dn
    return (net[1:] - net[:-1]) / np.diff(p) * grav / cp_air * 86400


@pytest.mark.xdist_group('grid4')
def test_longwave(record):
    """LONGWAVE k-table longwave: against line-by-line on seven AFGL columns (three not fitted), and the GPU kernels against it on a world's sub-columns"""
    t = dict(np.load(DATA))
    worst = dict(olr=0.0, down=0.0, heat=0.0, forcing=0.0)
    olr = {}
    for name in COLUMNS:
        r = np.load(REF / f'lbl_{name}.npz')
        up, dn, tr, Bs = lw_numpy(t, *afgl_terms(t, r))
        U = up.sum(1) + np.pi * (tr * Bs).sum(1)         # the surface black at the lowest level's temperature
        D = dn.sum(1)
        Ur, Dr = r['up'].sum(0), r['dn'].sum(0)
        olr[name] = (U[0], Ur[0], U - D, Ur - Dr, r['p'])
        worst['olr'] = max(worst['olr'], abs(U[0] / Ur[0] - 1))
        worst['down'] = max(worst['down'], abs(D[-1] / Dr[-1] - 1))
        sub = sorted({int(np.argmin(np.abs(r['p'] - q * 100))) for q in SUB_HPA})
        e = np.abs(heating(U[sub], D[sub], r['p'][sub]) - heating(Ur[sub], Dr[sub], r['p'][sub]))
        worst['heat'] = max(worst['heat'], e[1:].max())   # below 1 hPa (#110)
    # (#226) other air: the wide tables, its broadening and collision-induced absorption, against line-by-line in that air
    from insilica.constants import air_props, air_radiation
    sets = {k: (dict(np.load(v[0])), np.load(v[2])) for k, v in TABLES.items()}
    other = dict(olr=0.0, down=0.0, heat=0.0, rel=0.0, over=0)
    olr_air = {}
    for name in AIR_COLUMNS:
        r = np.load(REF / f'lbl_{name}.npz')
        tw, cz = sets['mars' if name.startswith('mars') else 'wide']        # (V2-7) Mars's columns on Mars's own tables
        gas = {str(k): float(v) for k, v in zip(r['air_gas'], r['air_x'])}
        rad = air_radiation(gas)
        # (V2-7) a column on another planet: its gravity, its air's heat capacity at 200 K (as the model's), sub-levels at the same
        # shares of its surface pressure
        g = float(r['grav']) if 'grav' in r.files else GRAV
        cpa, ps = (air_props(gas, t_cp=200.0)['cp'], r['p'][-1] / 1.0e5) if 'grav' in r.files else (1004.64, 1.0)
        terms = afgl_terms(tw, r, m_air=float(r['m_air']), broad=rad['broad'], grav=g)
        p = r['p']
        pm, Tm = (p[1:] - p[:-1]) / np.log(p[1:] / p[:-1]), (r['T'][1:] + r['T'][:-1]) / 2
        wc = np.diff(p) / g / float(r['m_air']) * NA / 1e4 * 1e-20 * (pm / (1.380649e-23 * Tm) * 1e-6) * 1e-20
        up, dn, tr, Bs = lw_numpy(tw, *terms, cia=(wc, np.tensordot(rad['cia'], cz['lw'].astype(float), axes=1)))
        U, D = up.sum(1) + np.pi * (tr * Bs).sum(1), dn.sum(1)
        Ur, Dr = r['up'].sum(0), r['dn'].sum(0)
        olr_air[name] = (U[0], Ur[0])
        other['olr'] = max(other['olr'], abs(U[0] / Ur[0] - 1))
        other['down'] = max(other['down'], abs(D[-1] / Dr[-1] - 1))
        sub = sorted({int(np.argmin(np.abs(p - q * 100 * ps))) for q in SUB_HPA})
        # (owner, 2026-11-17) each sub-level below 1 hPa within 0.2 K/day or within 2% of its cooling, whichever is looser
        e = np.abs(heating(U[sub], D[sub], p[sub], g, cpa) - heating(Ur[sub], Dr[sub], p[sub], g, cpa))[1:]
        hr = np.abs(heating(Ur[sub], Dr[sub], p[sub], g, cpa))[1:]
        other['heat'] = max(other['heat'], e.max())
        other['rel'] = max(other['rel'], (e / hr)[e > 0.2].max() if np.any(e > 0.2) else 0.0)
        other['over'] += int(np.sum((e > 0.2) & (e > 0.02 * hr)))
    for a, b, lev in (('us_standard_400', 'us_standard_800', 0), ('tropical_400', 'tropical_800', 0)):
        Fk, Fr = olr[a][2] - olr[b][2], olr[a][3] - olr[b][3]
        p = olr[a][4]
        for j in (0, int(np.argmin(np.abs(p - (22700 if 'us' in a else 9400))))):    # top and tropopause
            worst['forcing'] = max(worst['forcing'], abs(Fk[j] / Fr[j] - 1))

    # the GPU kernels against the NumPy method on a world's own sub-columns (cloudy after a few steps); (#226) and in N2-CO2 air
    kern, clouds = 0.0, 0.0
    for gases in (None, dict(n2=0.9, co2=0.1)):
        w = World(4, 'earth', params=dict(longwave='ktables', physics={'gases': gases} if gases else {}))
        w.step(24, graph=False)
        w.physics.radiate(w.h, w.theta, w.Ts, w.time, w.rad_every * w.dt, q=w.q, cw=w.cw)
        lw, L, N = w.physics.lw, w.L, w.grid.N
        sub, radf, Ts = lw.sub.get()[:4 * L * 15].reshape(4 * L, 15, N), lw.radf.get(), w.Ts.get()   # (#492: the buffer holds 16 rows per sub-level for QPART; 15 used without)
        tk, C = (t, None) if gases is None else (sets['wide'][0], lw.cia.get().astype(float))
        RW = L + 1
        refl = 1 - float(w.physics.p['eps_s']) if w.physics.p.get('lw_refl', 0) > 0 else 0.0   # (#366) the surface's reflection
        cells = np.linspace(0, N - 1, 64).astype(int)
        for i in cells:
            S = sub[:, :, i].astype(float)
            groups = [list(range(4 * k, 4 * k + 4)) for k in range(L)]
            up, dn, tr, Bs = lw_numpy(tk, S[:, 2], S[:, 3], S[:, 4:9], S[:, 9], S[:, 0], S[:, 1], Ts[i], groups,
                                      fc=S[::4, 11], tc=S[:, 10], cia=None if C is None else (S[:, 14], C), refl=refl)
            ref = np.concatenate([up.sum(1), dn.sum(1), (tr * Bs).sum(1) / Bs.sum()])
            got = radf[:3 * RW, i]
            kern = max(kern, np.max(np.abs(got - ref)) / max(1.0, dn.sum(1)[-1]))
        if gases is None:
            clouds = float(np.mean(sub[::4, 11, :] > 0.01))
    ok = (worst['olr'] <= 0.01 and worst['down'] <= 0.01 and worst['heat'] <= 0.2 and worst['forcing'] <= 0.10 and kern <= 1e-4
          and other['olr'] <= 0.01 and other['down'] <= 0.01 and other['over'] == 0)
    record('LONGWAVE', f'seven AFGL columns (three unfitted): OLR {worst["olr"] * 100:.2f}%, surface down {worst["down"] * 100:.2f}%, '
           f'heating {worst["heat"]:.3f} K/day per sub-level below 1 hPa, 2×CO₂ forcing (top, tropopause) {worst["forcing"] * 100:.1f}%; '
           f'other air (#226; 10% CO₂ with 0.1% CH₄ and no O₂, half CO₂, Mars (mean day, winter pole); unfitted, the wide or Mars tables, broadening, collision-induced '
           f'absorption): OLR {other["olr"] * 100:.2f}% (' + ', '.join(f'{a:.1f} against {b:.1f}' for a, b in olr_air.values())
           + f' W/m²), surface down {other["down"] * 100:.2f}%, heating worst {other["heat"]:.3f} K/day, where over 0.2 '
           f'{other["rel"] * 100:.1f}% of the cooling, sub-levels over both {other["over"]}; '
           f'kernels against NumPy {kern:.1e} of the surface down (64 columns each in Earth air and in N₂–CO₂ air, {clouds * 100:.0f}% of layers cloudy)',
           'OLR, surface down ≤ 1%; heating ≤ 0.2 K/day (other air: or ≤ 2% of the cooling, #226); '
           'forcing ≤ 10%; kernels ≤ 1e-4', ok)
    assert ok


EARTH_PRESET = os.environ.get('INSILICA_EARTH', 'earth10hzj')  # (#508: ozone by latitude, measured emissivity, the floor-mass classes inert, rain's gusts; #488: the stratosphere resolved, 23 layers, an absorbing lid; #484: with revap_rhl 0.9; #480: with top_tau 20 d; #479: with thin_skip and DRYW; #462, owner 2026-12-15: 'Yes, switch it': the hybrid air in 20 layers over the hybrid ocean, started from WOA23; #455: earth10hj over the 3-layer ocean; #406: another preset by INSILICA_EARTH)
EARTH_N = int(os.environ.get('INSILICA_EARTH_N', '4'))   # (#503) the Earth test's grid level (n = 4; INSILICA_EARTH_N for another)
EARTH_SPIN_YEARS = 3                             # coupled years from the start (#117; since #462 from WOA23's ocean)
EARTH_CYCLES = (0, 0)                            # (#462) no asynchronous cycles: the spin-up stored the planet's imbalance in a thermocline 6-20 K warm and lost the sea's skill (#458, #461); before, (1 coupled + 20 ocean-only years) x 5, then a coupled year (#107, #117)
OLD_CYCLES = (5, 20)                             # (the asynchronous equilibrium, still TIDES' earth10)


def _earth_equilibrium(preset=None, cycles=None):
    from insilica import spinup
    preset, cycles = preset or EARTH_PRESET, cycles or EARTH_CYCLES
    w = World(EARTH_N, preset)                 # (#462: the tests' Earth, WOA23's ocean and 3 coupled years; #310 ... #125: the earlier Earths, their layers in SPEC)
    year = int(round(365 * 86400 / w.dt))
    w.step(EARTH_SPIN_YEARS * year)
    if cycles[0] == 0:
        return w
    spinup.spin_up(w, *cycles)
    return w.step(year)
EARTH_BUDGET = dict(sun=240.0, olr=239.0, olrc=266.0, lwdn=342.0, sws=161.0)   # Wild et al. 2013, CERES EBAF (W/m²)
# WINDS (SPEC #126): NCEP-NCAR Reanalysis 1, monthly long-term means 1991-2020 (NOAA PSL), annual zonal means in 10°
# bands centred on −85 … 85, cos-weighted; layers by θ from the reanalysis's temperature, mass-weighted: 0 above 380 K
# (to the 10 hPa top), 1 at 305–380 K; the mixed layer against the 10 m wind. (value m/s, band centre °)
WINDS_OBS = dict(trades=(-3.8, -2.9),                     # 10 m at 15°S, 15°N
                 west=((6.4, -55), (1.6, 45)),            # 10 m peak at 35–65°, S and N
                 jet=((24.9, -55), (16.2, 45)),           # 305–380 K peak at 25–65°
                 strat=(26.5, 9.9),                       # above 380 K, peak at 25–85°
                 strat_eq=-4.9)                           # above 380 K, 5°S–5°N
# (reported, #129: 380–500 K and above 500 K, at 5°S/N and their peaks at 25–85°, S and N)
# RAIN (V2-6c, SPEC #134): GPCP v2.3 1991–2020 annual mean (tools/gpcp_rain.py): global, 10° bands from 90°S, the 5°-band maximum's latitude
RAIN_OBS = dict(glob=2.69, bands=(0.36, 0.74, 1.9, 3.07, 2.91, 2.62, 2.01, 2.48, 3.91, 5.18, 2.72, 1.82, 2.5, 2.63, 2.42, 1.8, 0.92, 0.53), peak=7.5)
WINDS_SPLIT = dict(low=((-1.6, -0.6), (26.7, -55), (14.3, 45)), high=((-8.6, -8.1), (26.7, -65), (8.3, 65)))


def _winds(w, usum, hsum, S):
    """Annual zonal means by layer in the observed bands, from the year's summed edge winds and layer masses."""
    from insilica.grid.trisk import cell_winds
    g = w.grid
    lat = np.degrees(g.lat)
    band = np.clip(((lat + 90) // 10).astype(int), 0, 17)
    wsum = np.bincount(band, weights=g.areaCell, minlength=18)
    zm = lambda f: np.bincount(band, weights=f * g.areaCell, minlength=18) / wsum
    east = np.stack([-np.sin(g.lon), np.cos(g.lon), np.zeros(g.N)], 1)
    u, h = usum.get() / S, hsum.get() / S
    U = np.array([zm(np.sum(cell_winds(g, u[k]) * east, 1)) for k in range(w.L)])
    H = np.array([zm(h[k]) for k in range(w.L)])
    return U, H


@pytest.mark.xdist_group('grid4')
def test_earth_budget(record):
    """EARTH earth10's global energy budget with the k-tables, all-sky and clear-sky, against measured (V2-6a, SPEC #109, #112; earth4 since #125, earth5 since #129, earth6 since #142, earth7 since #153, earth8 since #248, earth9 since #260, earth10 since #310)"""
    from insilica import runcache
    w = runcache.spun_up(f'{EARTH_PRESET}-n{EARTH_N}-eq{EARTH_SPIN_YEARS}x{EARTH_CYCLES[0]}x{EARTH_CYCLES[1]}', _earth_equilibrium, 0)[0]
    L, RW = w.L, w.L + 1
    a = cp.asarray(w.grid.areaCell / w.grid.areaCell.sum())
    acc = {k: cp.zeros(()) for k in EARTH_BUDGET}
    day = int(round(86400 / w.dt))
    S = 365 * 4                                  # four samples a day over the measured year
    usum, hsum = cp.zeros_like(w.u), cp.zeros_like(w.h)
    rsum, ssum, tsum = cp.zeros(w.grid.N), cp.zeros(w.grid.N), cp.zeros(w.grid.N)
    for _ in range(S):
        w.step(day // 4)
        usum += w.u; hsum += w.h
        rsum += w.physics.rain; ssum += w.physics.rainp[3]; tsum += w.sea.T[0]
        p, co = w.physics, w.physics.cloudo
        f = p.sw.swf
        acc['sun'] += a @ p.sw_abs
        acc['olr'] += a @ p.olr
        acc['olrc'] += a @ (p.olr + co[L + 2])
        acc['lwdn'] += a @ p.lw.radf[2 * RW - 1]
        acc['sws'] += a @ (p.sw_abs * f[L] / cp.maximum(f[:L + 1].sum(0), 1e-30))
    m = {k: float(v) / S for k, v in acc.items()}
    err = {k: m[k] / EARTH_BUDGET[k] - 1 for k in m}
    names = dict(sun='absorbed sunlight', olr='OLR', olrc='clear-sky OLR', lwdn='surface longwave down', sws='surface sunlight')
    ok = all(abs(e) <= 0.05 for e in err.values())
    record('EARTH', f'{EARTH_PRESET}, n = {EARTH_N}, ' + (f'({EARTH_SPIN_YEARS} coupled years from the start' if EARTH_CYCLES[0] == 0 else f'at equilibrium ({EARTH_SPIN_YEARS} coupled years, {EARTH_CYCLES[0]} × (1 coupled + {EARTH_CYCLES[1]} ocean-only), 1 coupled') + '; the next year): ' + '; '.join(f'{names[k]} {m[k]:.1f} against {EARTH_BUDGET[k]:.0f} ({err[k] * 100:+.1f}%)' for k in m)
           + f'; net {m["sun"] - m["olr"]:+.1f}',
           'each within 5%', ok)

    # WINDS (V2-6b, SPEC #126): the same year's zonal-mean east wind against the reanalysis
    U, H = _winds(w, usum, hsum, S)
    cen = np.arange(-85, 86, 10)
    b = lambda c: int((c + 85) // 10)
    pl = lambda p: f'{p[0]:.1f} at {abs(p[1])}°{"S" if p[1] < 0 else "N"}'

    def peak(k, lo, hi, south):
        s = [b(c) for c in (range(-hi, -lo + 1, 10) if south else range(lo, hi + 1, 10))]
        i = max(s, key=lambda j: U[k, j])
        return U[k, i], cen[i]
    ek = int(w.physics.p['edge_k'])                                # ek: the 305–380 K layer, the stratosphere's layers above it (#129)
    nf = sum(1 for t in w.physics.p['theta_stars'] if 305.0 < t < 380.0)   # (#153, #214: its parts between 305 and 380 K as one, mass-weighted)
    if nf:
        hj = H[ek:ek + nf + 1].sum(0)
        U = np.concatenate([U[:ek], ((U[ek:ek + nf + 1] * H[ek:ek + nf + 1]).sum(0) / hj)[None], U[ek + nf + 1:]])
        H = np.concatenate([H[:ek], hj[None], H[ek + nf + 1:]])
    o, bl = WINDS_OBS, U.shape[0] - 1
    U = np.concatenate([(np.sum(U[:ek] * H[:ek], 0) / np.sum(H[:ek], 0))[None], U])      # row 0: the stratosphere, mass-weighted
    S0 = ek + 1                                                                          # (U's row of the 305–380 K layer)
    tr = (U[bl + 1, b(-15)], U[bl + 1, b(15)])
    we = (peak(bl + 1, 35, 65, True), peak(bl + 1, 35, 65, False))
    je = (peak(S0, 25, 65, True), peak(S0, 25, 65, False))
    st = (peak(0, 25, 85, True)[0], peak(0, 25, 85, False)[0])
    seq = 0.5 * (U[0, b(-5)] + U[0, b(5)])
    split = ''
    if ek == 2:
        sp = WINDS_SPLIT
        split = '; '.join(f'{nm} 5°S/N {U[r, b(-5)]:.1f}/{U[r, b(5)]:.1f} ({sp[key][0][0]}/{sp[key][0][1]}), peaks S {pl(peak(r, 25, 85, True))} '
                          f'({pl(sp[key][1])}), N {pl(peak(r, 25, 85, False))} ({pl(sp[key][2])})'
                          for nm, key, r in (('380–500 K', 'low', 2), ('above 500 K', 'high', 1))) + '; '
    checks = dict(trades=all(abs(m - x) <= 1.5 for m, x in zip(tr, o['trades'])),
                  west=all(abs(m[0] - x[0]) <= 3 and abs(m[1] - x[1]) <= 10 for m, x in zip(we, o['west'])),
                  jet=all(abs(m[0] / x[0] - 1) <= 0.3 and abs(m[1] - x[1]) <= 10 for m, x in zip(je, o['jet'])),   # (#502, owner: no known failures: the southern jet's position counted, #224's exemption ended)
                  strat=all(abs(m - x) <= 15 for m, x in zip(st, o['strat'])) and abs(seq - o['strat_eq']) <= 7)
    okw = all(checks.values())
    hpa = H.mean(1) * 9.80665 / 100
    record('WINDS', f'the same year, annual zonal means (m/s; observed NCEP 1991–2020 in brackets): trades 15°S/N {tr[0]:.1f}/{tr[1]:.1f} '
           f'({o["trades"][0]}/{o["trades"][1]}); surface westerlies S {pl(we[0])} ({pl(o["west"][0])}), N {pl(we[1])} ({pl(o["west"][1])}); '
           f'jet 305–380 K S {pl(je[0])} ({pl(o["jet"][0])}), N {pl(je[1])} ({pl(o["jet"][1])}); above 380 K peak S/N {st[0]:.1f}/{st[1]:.1f} '
           f'({o["strat"][0]}/{o["strat"][1]}), 5°S–5°N {seq:.1f} ({o["strat_eq"]}); unlimited: {split}305–380 K at 5°S/N {U[S0, b(-5)]:.1f}/{U[S0, b(5)]:.1f} (−2.7/−3.4), '
           f'cloud layer peak S/N {peak(S0 + 1, 25, 65, True)[0]:.1f}/{peak(S0 + 1, 25, 65, False)[0]:.1f} (15.3/8.8), layer masses ' + '/'.join(f'{x:.0f}' for x in hpa)
           + ' hPa (above 380 K 126, above 500 K 51); failing: ' + (', '.join(k for k, v in checks.items() if not v) or 'none'),
           'trades ±1.5 m/s; surface westerly peaks ±3 m/s, jet peaks ±30%, each within 10° of observed; above 380 K peaks ±15 m/s, 5°S–5°N ±7 m/s', okw,
           title='WINDS earth10\'s zonal winds against the reanalysis (V2-6b, SPEC #126; earth5 since #129, earth6 since #142, earth7 since #153, earth8 since #248, earth9 since #260, earth10 since #310)')
    # RAIN (V2-6c, #134): the same year's rain (and snow) against GPCP
    g, mm = w.grid, 86400.0 / S
    lat = np.degrees(g.lat)
    r, sn = rsum.get() * mm, ssum.get() * mm
    zmb = lambda x, width: np.bincount(np.clip(((lat + 90) // width).astype(int), 0, 180 // width - 1), weights=x * g.areaCell, minlength=180 // width)         / np.bincount(np.clip(((lat + 90) // width).astype(int), 0, 180 // width - 1), weights=g.areaCell, minlength=180 // width)
    glob = float(np.average(r, weights=g.areaCell))
    z10, z5 = zmb(r, 10), zmb(r, 5)
    pk = -90 + 5 * int(np.argmax(z5)) + 2.5
    ro = RAIN_OBS
    mid = range(4, 14)                                   # 50°S–50°N
    rb = {i: z10[i] / ro['bands'][i] - 1 for i in mid}
    okr = abs(glob / ro['glob'] - 1) <= 0.15 and abs(pk - ro['peak']) <= 10 and all(abs(x) <= 0.20 for x in rb.values()) and np.mean([abs(x) for x in rb.values()]) <= 0.10   # (#547, owner: 20% a band and 10% on average, from 30%)
    record('RAIN', f'the same year (rain and snow, mm/day; GPCP 1991–2020 in brackets): global {glob:.2f} ({ro["glob"]}, {100 * (glob / ro["glob"] - 1):+.0f}%); '
           f'5° maximum at {pk:+.1f}° ({ro["peak"]:+.1f}°); 10° bands 45°S–45°N ' + ', '.join(f'{z10[i]:.2f} ({ro["bands"][i]}, {100 * rb[i]:+.0f}%)' for i in mid)
           + f'; snow {float(np.average(sn, weights=g.areaCell)):.3f} globally, {float(np.average(sn, weights=g.areaCell * (np.abs(lat) > 50))):.2f} poleward of 50°',
           'global within 15%; maximum within 10° of latitude; each 10° band 50°S–50°N within 20%, their mean miss at most 10%', okr,
           title="RAIN earth10's rain against GPCP (V2-6c, SPEC #134; earth6 since #142, earth7 since #153, earth8 since #248, earth9 since #260, earth10 since #310)")

    # SST (V2-7b, SPEC #311): the same year's sea surface against WOA23's annual 1991-2020 (tools/woa_sst.py): the global bias and rms
    # over the sea WOA covers, and the zonal bias in 10° bands 60°S–60°N; limits agreed after the first numbers (#305, #311): bias within
    # ±1 K, rms ≤ 4 K, each 10° band 40°S–40°N within ±2.5 K (poleward of 40° reported: Part 2's ocean)
    woa = np.load(Path(__file__).resolve().parent / 'data' / f'woa23_sst_n{EARTH_N}.npz')['sst']
    A_, land = g.areaCell, w.land.get().astype(bool)
    sm = ~land & np.isfinite(woa)
    dT = np.where(sm, tsum.get() / S - 273.15 - np.nan_to_num(woa), 0.0)
    bias, rms = float(np.average(dT[sm], weights=A_[sm])), float(np.sqrt(np.average(dT[sm] ** 2, weights=A_[sm])))
    sb = [float(np.average(dT[sm & (lat >= x) & (lat < x + 10)], weights=A_[sm & (lat >= x) & (lat < x + 10)])) for x in range(-60, 60, 10)]
    oks = abs(bias) <= 1.0 and rms <= 4.0 and all(abs(x) <= 2.5 for x in sb[2:10])
    record('SST', f'the same year\'s sea surface against WOA23 (annual 1991–2020): bias {bias:+.2f} K, rms {rms:.2f} K; 10° bands 60°S–60°N '
           + ', '.join(f'{x:+.1f}' for x in sb) + ' K', 'bias within ±1 K; rms ≤ 4 K; each 10° band 40°S–40°N within ±2.5 K', oks,
           title='SST the coupled year\'s sea surface against WOA23 (V2-7b, SPEC #311)')

    # OBSERVED SEA (V2-7b, SPEC #311): from the same state, the air over WOA23's monthly surface (#595, owner 2026-12-30: 'yes use monthly'; its annual mean before;
    # straight lines between mid-month values that keep each month's mean, by the world's own date; the sea's mixed layer relaxed to it each day, a 2-day scale), 30 days to adjust and a year measured: the air's own errors apart from the ocean's (#287). The tropical sea's
    # evaporation and the relative humidity there at 2 m (#420; before it the bottom layer's at the surface's pressure), the cloud effect on sunlight over the
    # stratocumulus seas (California, Peru, Namibia) and in 10° bands against CERES EBAF Ed2.8 (2001–2013, tools/ceres_cre.py, over the
    # same cells), and the rain's 10° bands against GPCP. Limits agreed after the first numbers (#305, #311): evaporation 3.5–4.5 mm/day,
    # relative humidity 0.75–0.85, the stratocumulus seas' cloud effect within 15 W/m² of CERES, each rain band 50°S–50°N within 30%, since #547 (owner) within 20% and 10% on average
    # (the bands' cloud effects reported)
    P_, bot = w.physics.p, L - 1
    node = np.load(Path(__file__).resolve().parent / 'data' / f'woa23_sst_monthly_n{EARTH_N}.npz')['node'].astype(float)
    sm = ~land & np.isfinite(node[0])
    Tobs, mR, rr = cp.asarray(np.nan_to_num(node) + 273.15), cp.asarray(sm), 1 - np.exp(-0.5)

    def relax():
        x = ((79 / 365 + float(w.time[0]) / P_['year_s']) % 1) * 12 - 0.5      # (months from mid-January; the run's time 0 is the March equinox)
        i, T0 = int(np.floor(x)), w.sea.T[0]
        T0[...] = cp.where(mR, T0 + rr * ((1 - x + i) * Tobs[i % 12] + (x - i) * Tobs[(i + 1) % 12] - T0), T0)
    for _ in range(30):
        w.step(day)
        relax()
    # (#420, owner 2026-12-08: 'Yes, use 2-m humidity') the relative humidity at 2 m, as models report it against observed near-surface air:
    # the bottom layer's air (at the surface layer's reference height z_r = max(10 m, a tenth of its depth), as air.cu's surface_layer)
    # brought down the surface layer's log profile to the sea's (q_sea q_s(T_s), T_s): X(2 m) = X_s + (X_r - X_s) ln(2/z_h) / ln(z_r/z_h),
    # z_h = 0.40 nu / u* (Beljaars 1995, the kernel's), u* from its drag; neutral (the tropical sea's surface layer is near it)
    rd_ = w.gas['rd']
    def two_metre():
        ps_ = P_['grav'] * w.h.sum(0)
        Tr = w.theta[bot] * (ps_ / P_['p0']) ** P_['kappa']
        depth = rd_ * Tr / P_['grav'] * cp.log(ps_ / cp.maximum(ps_ - P_['grav'] * w.h[bot], 1.0))
        zr = cp.maximum(10.0, 0.1 * depth)
        if '-DZRFV' in w.physics.defs:   # (#550: the kernel's own height then, the log profile's mean over the layer)
            zr = cp.maximum(10.0, cp.minimum(depth / np.e, cp.maximum(100.0, 0.1 * depth)))
        rho = ps_ / (rd_ * Tr)
        Ub = cp.sqrt(w.physics.uabs ** 2 + P_['bulk_gust'] ** 2)
        us = cp.maximum(cp.sqrt(w.physics.cd * Ub / rho), 1e-3)
        zh = 0.40 * 1.5e-5 / us
        f = cp.log(2.0 / zh) / cp.log(zr / zh)
        Ts_ = w.Ts
        qs_ = (P_['q_sea'] if P_['q_sea'] > 0 else 1.0) * 0.622 * 611.0 * cp.exp(17.27 * (Ts_ - 273.15) / (Ts_ - 35.85)) / ps_
        return Ts_ + (Tr - Ts_) * f, qs_ + (w.q[bot] - qs_) * f
    o_ = {k: cp.zeros(g.N) for k in ('evap', 'q', 'th', 'ps', 'sw', 'rain', 'T2', 'q2')}
    # (#497) sampled once in every radiation interval: the sunlight is constant through one, so this is the exact daily mean; four
    # samples a day at fixed hours aliased each sea's local time (the stratocumulus seas' cloud effect +19% California, -22% Peru)
    ns_ = day // w.rad_every
    for _ in range(365):
        for _ in range(ns_):
            w.step(w.rad_every)
            p = w.physics
            o_['evap'] += p.evap; o_['q'] += w.q[bot]; o_['th'] += w.theta[bot]; o_['ps'] += P_['grav'] * w.h.sum(0)
            o_['sw'] += p.cloudo[L + 1]; o_['rain'] += p.rain
            if w.physics.cd is not None:
                T2_, q2_ = two_metre()
                o_['T2'] += T2_; o_['q2'] += q2_
        relax()
    o_ = {k: v.get() / (ns_ * 365) for k, v in o_.items()}
    Ta = o_['th'] * (o_['ps'] / P_['p0']) ** P_['kappa']
    es = 611.2 * np.exp(17.67 * (Ta - 273.15) / (Ta - 29.65))
    rhl = o_['q'] / (0.622 * es / (o_['ps'] - 0.378 * es))           # (the bottom layer's own, reported)
    es2 = 611.2 * np.exp(17.67 * (o_['T2'] - 273.15) / (o_['T2'] - 29.65))
    rh = o_['q2'] / (0.622 * es2 / (o_['ps'] - 0.378 * es2)) if w.physics.cd is not None else rhl
    lon = (np.degrees(g.lon) + 180) % 360 - 180
    trop = sm & (np.abs(lat) < 10)
    sc = sm & (((lat >= 15) & (lat < 30) & (lon >= -140) & (lon < -115)) | ((lat >= -30) & (lat < -10) & (lon >= -95) & (lon < -75))
               | ((lat >= -30) & (lat < -10) & (lon >= -5) & (lon < 12)))
    av = lambda x, msk: float(np.average(x[msk], weights=A_[msk]))
    cer = np.load(Path(__file__).resolve().parent / 'data' / f'ceres_swcre_n{EARTH_N}.npz')['swcre']
    swb = [(av(o_['sw'], sm & (lat >= x) & (lat < x + 10)), av(cer, sm & (lat >= x) & (lat < x + 10))) for x in range(-60, 60, 10)]
    zr = zmb(o_['rain'] * 86400.0, 10)
    ev, rht, scm, sco = av(o_['evap'], trop) * 86400, av(rh, trop), av(o_['sw'], sc), av(cer, sc)
    rhlt = av(rhl, trop)
    rbo = {i: zr[i] / ro['bands'][i] - 1 for i in mid}
    oko = 3.5 <= ev <= 4.5 and 0.75 <= rht <= 0.85 and abs(scm - sco) <= 15 and all(abs(x) <= 0.20 for x in rbo.values()) and np.mean([abs(x) for x in rbo.values()]) <= 0.10
    record('OBSERVED SEA', f'a year over WOA23\'s monthly surface after 30 days (relaxed daily): tropical sea 10°S–10°N evaporation '
           f'{ev:.2f} mm/day, the relative humidity at 2 m there {rht:.2f} (the bottom layer\'s own {rhlt:.2f}); cloud effect on sunlight over the stratocumulus seas '
           f'{scm:+.1f} W/m² (CERES {sco:+.1f}), in 10° bands 60°S–60°N over the sea ' + ', '.join(f'{x:+.0f} ({y:+.0f})' for x, y in swb)
           + ' W/m²; rain, 10° bands 50°S–50°N ' + ', '.join(f'{100 * rbo[i]:+.0f}%' for i in mid)
           + f' against GPCP, global {float(np.average(o_["rain"] * 86400.0, weights=A_)):.2f} mm/day',
           'evaporation 3.5–4.5 mm/day; relative humidity at 2 m 0.75–0.85; stratocumulus seas within 15 W/m² of CERES; each rain band 50°S–50°N within 20%, their mean miss at most 10%', oko,
           title='OBSERVED SEA earth10\'s air over the observed sea surface (V2-7b, SPEC #311)')
    assert ok and okw and okr and oks and oko


@pytest.mark.xdist_group('grid4')
def test_orbit(record):
    """ORBIT Earth's elliptical orbit (V2-6e, SPEC #184): the kernels' Kepler solution against the orbit's own numbers; the air's
    constants from its gases (#216): Earth's mixture against the standard dry air's"""
    from insilica.atmosphere import PAR_ORDER
    from insilica.constants import EARTH_AIR, air_props
    ea, std = air_props(EARTH_AIR), dict(cp=1004.6, rd=287.04, mair=28.9647)
    gas = {k: ea[k] / v - 1 for k, v in std.items()}
    e, lp, Y = 0.0167, np.radians(282.9), 365.0

    def lon(t):                                       # reference: Kepler's equation, Newton to convergence
        E0 = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(-lp / 2))
        M = E0 - e * np.sin(E0) + 2 * np.pi * t / Y
        E = M.copy()
        for _ in range(8):
            E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        return 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2)) + lp, 1 / (1 - e * np.cos(E)) ** 2
    t = np.linspace(0, Y, 365 * 144 + 1)
    L, f = lon(t)
    L = np.unwrap(L)
    sep = t[np.argmax(L >= L[0] + np.pi)]
    peri = Y - t[np.argmax(f)]
    sun = []
    for ecc in (0.0, e):                              # the kernels at the March equinox: same sun, scaled by (a / r)^2
        w = World(4, 'earth7')
        w.physics.par[PAR_ORDER.index('ecc')] = ecc
        w.step(1, graph=False)
        sun.append(float(cp.asnumpy(w.physics.sw_abs) @ w.grid.areaCell))
    ratio, want = sun[1] / sun[0], float(lon(np.zeros(1))[1][0])
    ok = abs(sep - 186.4) <= 0.5 and abs(peri - 76) <= 1.5 and abs(ratio / want - 1) <= 1e-6 and all(abs(x) <= 1e-3 for x in gas.values())
    record('ORBIT', f'March to September equinox {sep:.1f} days (186.4), perihelion {peri:.1f} days before the March equinox (~76, 3 January), '
           f'(a/r)² {f.min():.4f}–{f.max():.4f}; the kernels\' sunlight at the equinox ×{ratio:.7f} against ×{want:.7f}; '
           f'Earth\'s air from its gases (#216): cp {ea["cp"]:.2f} (1004.6), R {ea["rd"]:.2f} (287.04), M {ea["mair"]:.4f} (28.9647), '
           f'worst {max(abs(x) for x in gas.values()):.1e}',
           'equinox interval within 0.5 day; perihelion within 1.5 days; kernels within 1e-6; the air within 1e-3', ok,
           title="ORBIT Earth's elliptical orbit (V2-6e, SPEC #184) and the air from its gases (#216)")
    assert ok
