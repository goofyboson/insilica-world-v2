"""The mixed (bottom) air layer's heat and vapor budget by the column's stages (V2-7, SPEC #321): air_column compiled with -DVAPDIAG
-DHEATDIAG writes the layer's mu q, mu theta and mu at ten points of the column step (and its radiative heating and sensible heat); the
crossing's exchange after the column and the rest of the step (dynamics, transport) are taken around Layers.exchange. Each stage's
tendency counts what it does to the layer's own temperature and vapor (the air it brings or takes at the layer's mean leaves them
unchanged): W/m^2 as c_p mu dT and L_v mu dq, so their sum is the layer's moist static energy (its theta_e) budget.
Optionally under WOA23's annual sea surface (relaxed daily, as OBSERVED SEA).
Usage: python tools/ml_budget.py <saved world .iw2> [days] [--observed-sea] [--spin days] [up=N: the layer N above the bottom] [key=value air parameters]"""
import sys

import cupy as cp
import numpy as np

from insilica.atmosphere import PAR_ORDER
from insilica.world import World

STAGES = ['surface (evaporation)', 'heating: radiation', 'heating: sensible', 'heating: the rest (condensation)', 'crossing (in column)',
          'plume mixing', 'plume lifts base air', 'lifts entrained, detrains', 'downdraft', 'shallow plume', 'conv. rain evaporation',
          "crossing's exchange", 'dynamics and transport']


def main(path, days=10.0, observed=False, spin=30, pars=(), up=0):
    w = World.load(path); g = w.grid; p = w.physics; L = w.L; bot = L - 1 - up   # (up: that many layers above the mixed layer)
    for k_, v_ in pars:
        p.par[PAR_ORDER.index(k_)] = float(v_); p.p[k_] = float(v_); print('set', k_, v_)
    day = int(round(86400 / w.dt))
    relax = lambda: None
    if observed:
        sst = np.load('tests/data/woa23_sst_n4.npz')['sst']; land_ = w.land.get().astype(bool)
        msk = cp.asarray(np.isfinite(sst) & ~land_); Tobs = cp.asarray(np.nan_to_num(sst) + 273.15); r = 1 - np.exp(-0.5)
        def relax():
            T0 = w.sea.T[0]; T0[...] = cp.where(msk, T0 + r * (Tobs - T0), T0)
        for _ in range(spin):
            w.step(day, graph=False); relax()
    p.k['air_column'] = w.dg.kernel('air_column', 'air.cu', tuple(p.defs) + ('-DVAPDIAG', '-DHEATDIAG'))
    base = 5 * L - 2
    p.dgo = cp.zeros((52 * L + 48, g.N))   # (every VAPDIAG row, the deep plume's to 51L + 46)
    cp_, Lv, p0, kap = float(p.p['cp']), 2.5e6, 1e5, float(p.p['kappa'])
    acc = cp.zeros((2, len(STAGES), g.N)); state = {}
    def ml():                                                     # (the layer's mu, theta, q and Exner now)
        mu = w.h[bot].copy(); pm = (w.h[:bot + 1].sum(0) - 0.5 * w.h[bot]) * 9.80665
        return mu, w.theta[bot].copy(), w.q[bot].copy(), (pm / p0) ** kap
    def add(j, a, b, ex):                                         # (tendency of the layer's own T and q from state a to b, W/m^2 summed)
        (m0, th0, q0), (m1, th1, q1) = a, b
        acc[0, j] += cp_ * m1 * ex * (th1 - th0)
        acc[1, j] += Lv * m1 * (q1 - q0)
    xch = w.core.exchange
    def xch_(wx, h, u, M, psi, theta=None, seq=False):
        if wx is p.wx:
            mu, th, q, ex = ml(); a = (mu, th, q)
            r = xch(wx, h, u, M, psi, theta=theta, seq=seq)
            add(11, a, ml()[:3], ex); state['after'] = ml()
            return r
        return xch(wx, h, u, M, psi, theta=theta, seq=seq)
    w.core.exchange = xch_
    n = int(round(days * 86400 / w.dt)); prev = None
    for t in range(n):
        start = ml()
        w.step(1, graph=False)
        d = p.dgo
        def snap(s):
            m_ = d[base + 20 * L + 4 + s * L + bot]; mm = cp.maximum(m_, 1e-9)
            return (m_, cp.where(m_ > 0, d[base + 10 * L + s * L + bot] / mm, 0), cp.where(m_ > 0, d[base + s * L + bot] / mm, 0))
        ex = start[3]
        if prev is not None:                                      # (the step's dynamics and transport ran before its column)
            add(12, prev, snap(0), ex)
        add(0, snap(0), snap(1), ex)
        # the heating stage: radiation and sensible from their rows, the rest (latent heat of condensation, ...) as the remainder
        a, b = snap(1), snap(2)
        acc[0, 1] += d[40 * L + bot] * w.dt; acc[0, 2] += d[41 * L + bot] * w.dt   # (W/m^2 rows, to J/m^2 per step as the rest)
        acc[0, 3] += cp_ * b[0] * ex * (b[1] - a[1]) - (d[40 * L + bot] + d[41 * L + bot]) * w.dt; acc[1, 3] += Lv * b[0] * (b[2] - a[2])
        for j, s in enumerate(range(2, 9)):
            add(4 + j, snap(s), snap(s + 1), ex)
        prev = state.get('after', ml())[:3]
        if (t + 1) % day == 0:
            relax()
    acc_h = (acc / (n * w.dt)).get()
    lat = np.degrees(g.lat); A = g.areaCell; land = w.land.get() > 0.5
    masks = {'sea 10S-10N': ~land & (np.abs(lat) < 10), 'sea 10-30': ~land & (np.abs(lat) >= 10) & (np.abs(lat) < 30)}
    if observed:
        sst = np.load('tests/data/woa23_sst_n4.npz')['sst']; ok = np.isfinite(sst)
        for lo_, hi_ in ((24, 27), (27, 29), (29, 32)):
            masks[f'sea 20S-20N SST {lo_}-{hi_} C'] = ~land & (np.abs(lat) < 20) & ok & (np.nan_to_num(sst) >= lo_) & (np.nan_to_num(sst) < hi_)
    mu, th, q, ex = (x.get() for x in ml())
    pm_ = 1e5 * ex ** (1 / kap)
    Ta = th * ex
    for nm, m in masks.items():
        av = lambda y: float(np.average(y[m], weights=A[m]))
        print(f'== {nm}: layer {bot} (mean {av(pm_) / 100:.0f} hPa) {av(mu) * 9.80665 / 100:.0f} hPa, {av(Ta) - 273.15:.1f} C, {1e3 * av(q):.1f} g/kg; '
              f'sea {av(w.sea.T[0].get()) - 273.15:.1f} C; tendencies, W/m2: heat (c_p mu dT), vapor (L_v mu dq), sum')
        for j, st in enumerate(STAGES):
            h_, v_ = av(acc_h[0, j]), av(acc_h[1, j])
            print(f'  {st:34s} {h_:+8.1f} {v_:+8.1f} {h_ + v_:+8.1f}')
        h_, v_ = av(acc_h[0].sum(0)), av(acc_h[1].sum(0))
        print(f'  {"sum (storage)":34s} {h_:+8.1f} {v_:+8.1f} {h_ + v_:+8.1f}')


if __name__ == '__main__':
    a = sys.argv[1:]
    obs = '--observed-sea' in a
    spin = int(a[a.index('--spin') + 1]) if '--spin' in a else 30
    pars = [x.split('=') for x in a if '=' in x and not x.startswith('up=')]
    up = int(next((x[3:] for x in a if x.startswith('up=')), 0))
    rest = [x for x in a if x != '--observed-sea' and '=' not in x and x != '--spin' and not (('--spin' in a) and x == str(spin))]
    main(rest[0], float(rest[1]) if len(rest) > 1 else 10.0, obs, spin, pars, up)
