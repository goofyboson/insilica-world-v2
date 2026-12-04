"""(#383) tools/bomex.py's npz against MicroHH's LES of the same case (cache/les/mhh_<case>24.npz from tools/les_case.py): each model layer's
theta and vapor at hours 1, 3, 6, 12, 24 minus the LES's mean over that layer's height range, the plumes' mass flux through each layer's bottom
against the LES's cloud mass flux (rho a w over cloudy points) there, and rain, by window. Args: npz [npz ...] (les=path to change the LES file)"""
import sys, numpy as np
G = 9.80665
NK = int(([a[3:] for a in sys.argv[1:] if a.startswith('nk=')] or ['6'])[0])   # (#394: nk=, layers shown from the bottom; bot=1 from the bottom layer)
BOT = any(a == 'bot=1' for a in sys.argv[1:])
args = [a for a in sys.argv[1:] if not a.startswith(('les=', 'nk=', 'bot='))]
lf = ([a[4:] for a in sys.argv[1:] if a.startswith('les=')] or ['cache/les/mhh_bomex24.npz'])[0]
E = np.load(lf); et, ez, ezh = E['t'], E['z'], E['zh']
def les_layer(X, hr, zb, zt):                                    # (the LES's mean over [zb, zt] at hour hr)
    i = np.argmin(abs(et - hr)); m = (ez >= zb) & (ez <= zt)
    return X[i][m].mean() if m.any() else np.interp(0.5 * (zb + zt), ez, X[i])
def les_win(X, a, b, zz): w = (et > a) & (et <= b); return np.interp(zz, ezh, X[w].mean(0))
for f in args:
    d = np.load(f); P = d['prof']; L_ = P.shape[2]; ks = list(range(L_ - (1 if BOT else 2), L_ - (1 if BOT else 2) - NK, -1)); B = d['books']; ST = list(d['stages']); z, p = d['z'], d['p']; dt = float(d['dt']); F = d['flux']
    pm, h = P[0, 0], P[0, 5]; sc = 101500.0 / (pm[-1] + h[-1] * G / 2)
    zof = lambda pp: np.interp(-pp * sc, -p, z)
    zb, zt, zm = zof(pm + h * G / 2), zof(pm - h * G / 2), zof(pm)
    print(f'===== {f.split("/")[-1]}  (layer: mid height m [bottom-top])')
    print('            ' + ''.join(f'{f"{zm[k]:.0f} [{zb[k]:.0f}-{zt[k]:.0f}]":>20s}' for k in ks))
    for hr in [x for x in (0, 1, 3, 6, 12, 24) if x < P.shape[0]]:
        dth = [P[hr, 1, k] - les_layer(E['th'], hr, zb[k], zt[k]) for k in ks]
        dq = [(P[hr, 2, k] - les_layer(E['qv'], hr, zb[k], zt[k])) * 1e3 for k in ks]
        print(f'  h{hr:2d} dth/dq ' + ''.join(f'{f"{a:+6.2f} K {b:+6.2f}":>20s}' for a, b in zip(dth, dq)))
    if 'ql_path' in E.files:                                       # (#394: liquid water path and the largest layer cover, hourly)
        hs = [hr for hr in (1, 2, 3, 4, 6, 12, 24) if hr < P.shape[0]]
        lo = zm < ez[-1]                                            # (the layers inside the LES's domain only: the free troposphere's clouds aside)
        print('  LWP g/m2 ours/LES   ' + '  '.join(f'h{hr} {(P[hr, 3] * P[hr, 5])[lo].sum() * 1e3:.0f}/{E["ql_path"][np.argmin(abs(et - hr))] * 1e3:.0f}' for hr in hs))
        print('  cover ours/LES      ' + '  '.join(f'h{hr} {P[hr, 4][lo].max():.2f}/{E["ql_cover"][np.argmin(abs(et - hr))]:.2f}' for hr in hs))
    for a, b in [x for x in ((0, 1), (1, 6), (12, 24)) if x[1] < P.shape[0] + 1]:
        Bw = B[a:b].mean(0); dm = (Bw[ST.index('col 3-7 deep plume'), 2] + Bw[ST.index('col 7-8 shallow'), 2]) / dt
        M = np.cumsum(dm)                                          # (kg/m2/s through each layer's bottom)
        Ml = les_win(E['Mql'], a, b, zb)
        wl = (et > a) & (et <= b)
        rl = f'{E["rr"][wl].mean() * 86400:.2f}' if 'rr' in E.files and wl.any() else '~0'
        print(f'  M h{a}-{b} kg/m2/s ours/LES ' + ''.join(f'{f"{M[k]:.4f}/{Ml[k]:.4f}":>20s}' for k in ks) + f'   rain {F[a:b, 2].mean():.2f} mm/d (LES {rl})')
