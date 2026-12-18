"""The model's annual-mean fields scored as published model intercomparisons score them (V2-7c, SPEC #457): bias, area-weighted RMSE
and centred pattern correlation against observed climatologies, the statistics behind CMIP's evaluation (Gleckler et al. 2008;
Bock et al. 2020's ESMValTool metrics), so InSilica's skill sits beside published models' (docs/benchmarks.md).

Fields (a year from a saved state, sampled once in every radiation interval, #497):
  SST          sea surface (ice-free, 60S-60N) against WOA23 1991-2020 annual (tests/data/woa23_sst_n4.npz; n4 only)
  precip       rain and snow against GPCP v2.3 1991-2020 (cache/gpcp-ltm)
  OLR          outgoing longwave against CERES EBAF Ed4.2 2001-2022 (cache/ceres42)
  absorbed SW  absorbed sunlight against CERES EBAF Ed4.2 (rsdt - rsut)
  sea ice      March and September extent (>0.1 m, Mkm2), northern and southern
Each observation is averaged over each cell (its 1-degree points nearest it), the cells' own area weights; WOA23's SST is tools/woa_sst.py's cell means.

Usage: python tools/benchmark.py state.iw2 [days]   (PYTHONPATH=src, INSILICA_CACHE=cache)
"""
import sys
from pathlib import Path

import cupy as cp
import h5py
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))
from insilica.world import World            # noqa: E402
from insilica.grid import CACHE_DIR         # noqa: E402


def to_cells(field, lat_o, lon_o, g):
    """A 1-degree (or any regular) observed field averaged over each cell: every grid point goes to its nearest cell (by direction), each
    cell takes the cos-latitude-weighted mean of its points (missing points left out); a cell with none takes its nearest point."""
    LA, LO = np.meshgrid(np.radians(lat_o), np.radians(lon_o), indexing='ij')
    pts = np.stack([np.cos(LA) * np.cos(LO), np.cos(LA) * np.sin(LO), np.sin(LA)], -1).reshape(-1, 3)
    xyz = np.stack([np.cos(g.lat) * np.cos(g.lon), np.cos(g.lat) * np.sin(g.lon), np.sin(g.lat)], 1)
    X = cp.asarray(xyz)
    near = np.concatenate([cp.asnumpy(cp.argmax(cp.asarray(pts[a:a + 8192]) @ X.T, axis=1)) for a in range(0, len(pts), 8192)])
    v = field.reshape(-1); wt = np.cos(LA).reshape(-1); ok = np.isfinite(v)
    num = np.bincount(near[ok], weights=(v * wt)[ok], minlength=g.N); den = np.bincount(near[ok], weights=wt[ok], minlength=g.N)
    out = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)
    if np.isnan(out).any():                                   # (cells with no point: their nearest point's value)
        P = cp.asarray(pts[ok]); m = np.nonzero(np.isnan(out))[0]
        out[m] = v[ok][cp.asnumpy(cp.argmax(cp.asarray(xyz[m]) @ P.T, axis=1))]
    return out


def ceres(var, g):
    f = h5py.File(CACHE_DIR / 'ceres42' / f'{var}_mon_CERES-EBAF-4-2_RSS_gn_200003-202310.nc', 'r')
    x = f[var][10:274].astype(float)                      # (2001-01 .. 2022-12)
    x[np.abs(x) > 1e10] = np.nan
    return to_cells(np.nanmean(x, 0), f['lat'][:].astype(float), f['lon'][:].astype(float), g)


def gpcp(g):
    f = h5py.File(CACHE_DIR / 'gpcp-ltm' / 'precip.mon.ltm.1991-2020.nc', 'r')
    P = f['precip'][:].astype(float).mean(0); P[(P < 0) | (P > 1e3)] = np.nan
    return to_cells(P, f['lat'][:].astype(float), f['lon'][:].astype(float), g)


def score(m, o, A, mask):
    ok = mask & np.isfinite(o) & np.isfinite(m)
    w = A[ok] / A[ok].sum()
    mm, oo = m[ok], o[ok]
    bias = float(w @ (mm - oo))
    rmse = float(np.sqrt(w @ (mm - oo) ** 2))
    ma, oa = mm - w @ mm, oo - w @ oo
    r = float((w @ (ma * oa)) / np.sqrt((w @ ma ** 2) * (w @ oa ** 2)))
    sd = float(np.sqrt(w @ ma ** 2) / np.sqrt(w @ oa ** 2))         # (the model's spatial spread over the observed)
    return float(w @ mm), float(w @ oo), bias, rmse, r, sd


def main(path, days=365):
    import json, os
    w = World.load(path, physics=json.loads(os.environ.get('BENCH_PHY', '{}')) or None)   # (physics settings over the state's, for sensitivity runs)
    g = w.grid
    A = g.areaCell
    lat, lon = np.degrees(g.lat), np.degrees(g.lon) % 360
    land = w.land.get() > 0.5
    p = w.physics
    day = int(round(86400 / w.dt))
    rho_ice = float(p.p['rho_ice'])
    acc = {k: np.zeros(g.N) for k in ('sst', 'rain', 'olr', 'sw', 'olrc', 'swc')}
    ice = np.zeros((12, g.N))
    n = 0
    t0 = float(w.time.ravel()[0]) / 86400
    ns = day // w.rad_every            # (#497) once in every radiation interval: the exact daily mean (fixed hours aliased local time)
    for d in range(days):
        for _ in range(ns):
            w.step(w.rad_every)
            n += 1
            acc['sst'] += w.sea.T[0].get()
            acc['rain'] += p.rain.get() * 86400
            acc['olr'] += p.olr.get()
            acc['sw'] += p.sw_abs.get()
            acc['olrc'] += (p.olr + p.cloudo[w.L + 2]).get()
            acc['swc'] += (p.sw_abs - p.cloudo[w.L + 1]).get()      # (clear-sky absorbed: the clouds' shortwave effect, row L + 1, taken out)      # (clear-sky: the OLR plus the clouds' longwave effect, as tools/toa.py)
        mo = int(((79 + t0 + d) % 365) / 365 * 12)          # (the calendar month: day 0 the March equinox, day 79)
        ice[mo] += w.ice.get() / rho_ice / max(1, 1)
    for k in acc:
        acc[k] /= n
    sst = acc['sst'] - 273.15
    import os
    if os.environ.get('BENCH_SAVE'):                       # (the annual maps and the observations on the cells, for regional study)
        np.savez(os.environ['BENCH_SAVE'], lat=lat, lon=lon, land=land, area=A, sst=sst, rain=acc['rain'], olr=acc['olr'], sw=acc['sw'],
                 olrc=acc['olrc'], swc=acc['swc'], gpcp=gpcp(g), rlut=ceres('rlut', g), asw=ceres('rsdt', g) - ceres('rsut', g),
                 rlutcs=ceres('rlutcs', g), aswc=ceres('rsdt', g) - ceres('rsutcs', g))
    import os
    wf = os.environ.get('BENCH_WOA') or (ROOT / 'tests' / 'data' / 'woa23_sst_n4.npz' if g.N < 20000 else None)   # (another grid's WOA23 cell means: tools/woa_sst.py at its n)
    woa = np.load(wf)['sst'] if wf else None
    rows = []
    if woa is not None:
        rows.append(('SST (K), ice-free sea 60S-60N', score(sst, woa, A, ~land & (abs(lat) < 60))))
    rows.append(('precipitation (mm/day)', score(acc['rain'], gpcp(g), A, np.ones(g.N, bool))))
    rows.append(('OLR (W/m2)', score(acc['olr'], ceres('rlut', g), A, np.ones(g.N, bool))))
    rows.append(('clear-sky OLR (W/m2)', score(acc['olrc'], ceres('rlutcs', g), A, np.ones(g.N, bool))))
    rows.append(('absorbed sunlight (W/m2)', score(acc['sw'], ceres('rsdt', g) - ceres('rsut', g), A, np.ones(g.N, bool))))
    rows.append(('clear-sky absorbed (W/m2)', score(acc['swc'], ceres('rsdt', g) - ceres('rsutcs', g), A, np.ones(g.N, bool))))
    rows.append(('cloud effect, LW + SW (W/m2)', score(acc['olrc'] - acc['olr'] + acc['sw'] - acc['swc'], ceres('rlutcs', g) - ceres('rlut', g) + ceres('rsutcs', g) - ceres('rsut', g), A, np.ones(g.N, bool))))
    print(f'{Path(path).name}: {days} days; n = {g.n if hasattr(g, "n") else "?"}, {w.L} air layers, {w.sea.L} ocean layers')
    print(f'{"field":32s} {"model":>8s} {"obs":>8s} {"bias":>7s} {"RMSE":>7s} {"corr":>6s} {"sd ratio":>8s}')
    for name, (mm, oo, b, r, c, s) in rows:
        print(f'{name:32s} {mm:8.2f} {oo:8.2f} {b:+7.2f} {r:7.2f} {c:6.3f} {s:8.2f}')
    days_in = np.bincount(np.array([int(((79 + t0 + d) % 365) / 365 * 12) for d in range(days)]), minlength=12)
    ext = lambda th, m: float(A[m & (th > 0.1)].sum() / 1e12)
    for nm, mo in (('March', 2), ('September', 8)):
        if days_in[mo]:
            th = ice[mo] / days_in[mo]
            print(f'sea ice {nm:9s}: north {ext(th, ~land & (lat > 0)):5.1f}, south {ext(th, ~land & (lat < 0)):5.1f} Mkm2 '
                  f'(NSIDC 1991-2020: March ~15.0 / ~3.0, September ~6.2 / ~18.6)')


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 365)
