"""(#373) tools/bomex.py's npz against BOMEX's LES budget. The LES holds BOMEX's start steady (Siebesma et al. 2003), so its convection and
surface fluxes together give each level minus the large-scale forcing on the start: subsidence -w dthl/dz plus the -2 K/day cooling, and
-w dqt/dz plus the moisture advection. Here that is a mass mean over each model layer's start pressure range (scaled to BOMEX's 1015 hPa column,
as tools/bomex.py does), against the model's tendencies of every process but the forcing, by group, in the windows given. Args: npz [a-b ...]"""
import sys, numpy as np
d = np.load(sys.argv[1]); P = d['prof']; B = d['books']; ST = list(d['stages']); z, p, thl, qt = d['z'], d['p'], d['thl'], d['qt']
L = P.shape[2]; G = 9.80665; DAY = 86400.0; dt = float(d['dt'])
ks = list(range(L - 1, L - 9, -1))
wz = np.where(z <= 1500, -0.65e-2 * z / 1500, np.where(z <= 2100, -0.65e-2 * (2100 - z) / 600, 0.0))
radz = np.where(z <= 1500, -2.0, np.where(z <= 2500, -2.0 * (2500 - z) / 1000, 0.0))
qadz = np.where(z <= 300, -1.2e-8, np.where(z <= 500, -1.2e-8 * (500 - z) / 200, 0.0)) * DAY * 1e3
Fth = -wz * np.gradient(thl, z) * DAY + radz                     # (K/day)
Fq = -wz * np.gradient(qt, z) * DAY * 1e3 + qadz                  # (g/kg/day)
pm, h = P[0, 0], P[0, 5]; ps = pm[-1] + h[-1] * G / 2; sc = 101500.0 / ps
pt, pb = (pm - h * G / 2) * sc, (pm + h * G / 2) * sc
def lmean(F, k):                                                  # (the mass mean over the layer: uniform in pressure)
    m = (p >= pt[k]) & (p <= pb[k])
    return F[m].mean() if m.any() else np.interp(-pm[k] * sc, -p, F)
les_th = np.array([-lmean(Fth, k) for k in range(L)]); les_q = np.array([-lmean(Fq, k) for k in range(L)])
zk = np.interp(-pm * sc, -p, z)
groups = {'surface': ['surface'], 'plumes': ['col 3-7 deep plume', 'col 7-8 shallow'], 'remap (comp. subsidence)': ['remap+exchange', 'col 9-end + exchange'],
          'mix (zone eddies)': ['mix'], 'cloud/condensation': ['col 0-1 pre-heat', 'col 1-2 heat+cond', 'col 2-3 cross/ML'], 'rain evap': ['col 8-9 rain evap'],
          'radiation+other': ['radiate', 'other']}
print('layer            ' + ''.join(f'{k:>8d}' for k in ks))
print('z m              ' + ''.join(f'{zk[k]:8.0f}' for k in ks))
print('== LES (minus the forcing on the start)')
print('  theta K/day    ' + ''.join(f'{les_th[k]:8.2f}' for k in ks))
print('  q g/kg/day     ' + ''.join(f'{les_q[k]:8.2f}' for k in ks))
wins = [tuple(int(x) for x in a.split('-')) for a in sys.argv[2:]] or [(0, 1), (2, 6), (12, 24)]
for a, b in wins:
    Bw = B[a:b].mean(0); hh = P[a:b + 1, 5].mean(0)
    for j, (nm, un, sc_, les) in enumerate((('theta', 'K/day', 1, les_th), ('q', 'g/kg/day', 1e3, les_q))):
        X = Bw[:, j] / hh / dt * DAY * sc_
        print(f'== model hours {a}-{b}: {nm} {un} (all but the forcing)')
        tot = sum(X[ST.index(s)] for s in ST if s != 'forcing')
        for g_, ss in groups.items():
            x = sum(X[ST.index(s)] for s in ss if s in ST)
            if np.abs(x[ks]).max() > 0.05: print(f'  {g_:24s}' + ''.join(f'{x[k]:8.2f}' for k in ks))
        print(f'  {"total":24s}' + ''.join(f'{tot[k]:8.2f}' for k in ks))
        print(f'  {"total - LES":24s}' + ''.join(f'{tot[k] - les[k]:8.2f}' for k in ks))
