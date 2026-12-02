"""(#368) tools/bomex.py's npz: each layer's height, thl/qt against BOMEX's start, cover, cloud water; the plume's mass flux at each interface
(from the plume stages' mass moves), the per-process theta and q tendencies; windows hours 3-6 and 12-24. Args: npz"""
import sys, numpy as np
d = np.load(sys.argv[1]); P = d['prof']; B = d['books']; ST = list(d['stages']); z, p = d['z'], d['p']
L = P.shape[2]; G = 9.80665; DAY = 86400.0
ks = range(L - 1, L - 9, -1)
pm = P[0, 0]; zk = np.interp(-pm * 101500.0 / (pm[-1] + P[0, 5, -1] * G / 2), -p, z)
np.set_printoptions(precision=2, suppress=True, linewidth=200)
print('layer        ' + ''.join(f'{k:>8d}' for k in ks))
print('hPa          ' + ''.join(f'{pm[k] / 100:8.0f}' for k in ks))
print('z m          ' + ''.join(f'{zk[k]:8.0f}' for k in ks))
for nm, i, sc in (('theta', 1, 1), ('q g/kg', 2, 1e3), ('cw g/kg', 3, 1e3), ('cover', 4, 1)):
    print(f'{nm} start    ' + ''.join(f'{P[0, i, k] * sc:8.3f}' for k in ks))
    print(f'{nm} h 3-6    ' + ''.join(f'{P[3:7, i, k].mean(0) * sc:8.3f}' for k in ks))
    print(f'{nm} h 24     ' + ''.join(f'{P[24, i, k] * sc:8.3f}' for k in ks))
for (a, b) in ((2, 6), (12, 24)):
    Bw = B[a:b].mean(0)                                   # (per step, area-weighted means; [stage, (dtheta*h, dq*h, dh), layer])
    dt = float(d['dt']); h = P[a:b, 5].mean(0)
    print(f'===== hours {a}-{b}: K/day | g/kg/day by process (bottom up)')
    for si, nm in enumerate(ST):
        x = Bw[si, 0] / h / dt * DAY
        if np.abs(x[list(ks)]).max() > 0.05: print(f'  {nm:22s} ' + ''.join(f'{x[k]:8.2f}' for k in ks))
    print(f'  {"sum":22s} ' + ''.join(f'{(Bw[:, 0].sum(0) / h / dt * DAY)[k]:8.2f}' for k in ks))
    for si, nm in enumerate(ST):
        x = Bw[si, 1] / h / dt * DAY * 1e3
        if np.abs(x[list(ks)]).max() > 0.05: print(f'  {nm:22s} ' + ''.join(f'{x[k]:8.2f}' for k in ks))
    print(f'  {"sum":22s} ' + ''.join(f'{(Bw[:, 1].sum(0) / h / dt * DAY * 1e3)[k]:8.2f}' for k in ks))
    for si, nm in enumerate(ST):
        x = Bw[si, 2] / dt * G / 100 * DAY
        if np.abs(x[list(ks)]).max() > 1: print(f'  {nm:22s} hPa/d' + ''.join(f'{x[k]:8.1f}' for k in ks))
    # the plume's upward mass flux through the bottom of layer k: the mass its stages put into the layers above that interface
    dm = (Bw[ST.index('col 3-7 deep plume'), 2] + Bw[ST.index('col 7-8 shallow'), 2]) / dt      # kg/m2/s per layer
    rho = pm / (287.0 * P[a:b, 1].mean(0) * (pm / 1e5) ** 0.2857)
    M = np.cumsum(dm)                                     # (through the bottom of layer k: the layers 0..k's gain)
    print('  plume mass flux through each layer\'s bottom (kg/m2/s; /rho m/s):')
    print('                         ' + ''.join(f'{M[k]:8.4f}' for k in ks))
    print('                         ' + ''.join(f'{M[k] / rho[k]:8.4f}' for k in ks))
F = d['flux']
if F.shape[1] > 3: print(f'rain by source h 12-24 (mm/day): condensation above the bottom layer {F[11:, 3].mean():.2f}, in it {F[11:, 4].mean():.2f}, plumes {F[11:, 5].mean():.2f}')
print(f'fluxes h 3-6: LH {F[2:6, 0].mean():.1f} SH~{F[2:6, 1].mean():.1f} rain {F[2:6, 2].mean():.2f} mm/day; h 12-24: LH {F[11:, 0].mean():.1f} SH~{F[11:, 1].mean():.1f} rain {F[11:, 2].mean():.2f}')
