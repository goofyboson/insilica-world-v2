"""SST observed values (V2-7b, SPEC #311): the World Ocean Atlas 2023 annual objectively analysed temperature at the surface,
1991-2020 decades, 1-degree grid (NOAA NCEI, woa23_decav91C0_t00_01.nc; Locarnini et al. 2024), reduced to the n = 4 cells: per
cell the cos-lat weighted mean of the 1-degree values within 2.5 degrees of its centre (NaN where none: land, sea ice shelves),
at least the sea's freezing point (-1.8 C). The result is tests/data/woa23_sst_n4.npz (sst, degrees C, per cell), read by EARTH's
SST check and the observed-sea year in tests/test_radiation.py. Needs h5py (the `dev` extra).
Usage: python -I tools/woa_sst.py cache/woa23 [n]
With `monthly` (#595): the twelve monthly files of the same atlas (cache/woa23_monthly, woa23_decav91C0_t01_01.nc ... t12_01.nc) into
tests/data/woa23_sst_monthly_n<n>.npz (`node`, degrees C, 12 x cells): the mid-month values between which a straight line keeps each
month's mean (Taylor et al. 2000), at least -1.8 C. OBSERVED SEA's year reads it.
Usage: python -I tools/woa_sst.py cache/woa23_monthly [n] monthly"""
import sys
from pathlib import Path

import h5py
import numpy as np


def main(d, n=4, monthly=False):
    """n (#503): the grid level; the radius 2.5 degrees at n = 4, halved per level (about half a cell spacing)"""
    from insilica import grid as gridmod
    g = gridmod.get(n)
    t = []
    for k in range(1, 13) if monthly else (0,):
        f = h5py.File(d + f'/woa23_decav91C0_t{k:02d}_01.nc', 'r')
        t.append(f['t_an'][0, 0].astype(float))
    t = np.array(t)
    lat, lon = f['lat'][:].astype(float), f['lon'][:].astype(float)
    assert t.shape[1:] == (180, 360), 'unexpected grid'
    t[(t > 100) | (t < -10)] = np.nan                            # (the file's fill value)
    LA, LO = np.meshgrid(np.radians(lat), np.radians(lon), indexing='ij')
    x = np.stack([np.cos(LA) * np.cos(LO), np.cos(LA) * np.sin(LO), np.sin(LA)], -1)
    ok = np.isfinite(t).all(0)
    X, T, W = x[ok], t[:, ok], np.cos(LA[ok])
    c = np.stack([np.cos(g.lat) * np.cos(g.lon), np.cos(g.lat) * np.sin(g.lon), np.sin(g.lat)], -1)
    out = np.full((len(t), g.N), np.nan)
    near = np.cos(np.radians(2.5 * 2.0 ** (4 - n)))
    for i in range(g.N):
        m = X @ c[i] > near
        if m.any():
            out[:, i] = np.average(T[:, m], axis=1, weights=W[m])
    out = np.where(np.isfinite(out), np.maximum(out, -1.8), np.nan)
    p = Path(__file__).resolve().parents[1] / 'tests' / 'data' / f'woa23_sst_{"monthly_" if monthly else ""}n{n}.npz'
    if monthly:
        B = 0.75 * np.eye(12) + 0.125 * (np.roll(np.eye(12), 1, 1) + np.roll(np.eye(12), -1, 1))   # (a month's mean from its node and its neighbours')
        out = np.maximum(np.linalg.solve(B, out), -1.8)
        np.savez_compressed(p, node=out.astype(np.float32))
    else:
        out = out[0]
        np.savez(p, sst=out)
    print(f'{p}: {int(np.isfinite(out).all(0).sum() if monthly else np.isfinite(out).sum())} of {g.N} cells, {np.nanmin(out):.2f} to {np.nanmax(out):.2f} C')


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != 'monthly']
    main(a[0], int(a[1]) if len(a) > 1 else 4, 'monthly' in sys.argv)
