"""(#370) an entraining plume through BOMEX's initial sounding (thl, qt conserved, saturation adjustment), rooted at the subcloud air (thl 298.7,
qt 17 g/kg + 0.5 excess) at 500 m: its virtual-theta excess over the environment with height, for constant entrainment rates, and for the IFS's
deep rate 1.75e-3 (1.3 - RH) (qs / qs_cb)^3 as the model uses it. Run with -I."""
import numpy as np
G, RD, CP, LV, KAP = 9.80665, 287.04, 1004.64, 2.5e6, 0.2857
z = np.arange(0.0, 2600.0, 10.0)
thl = np.interp(z, [0, 520, 1480, 2000, 3000], [298.7, 298.7, 302.4, 308.2, 311.85]); qt = np.interp(z, [0, 520, 1480, 2000, 3000], [17.0, 16.3, 10.7, 4.2, 3.0]) / 1e3
p = np.empty_like(z); p[0] = 101500.0
for i in range(1, len(z)): p[i] = p[i - 1] * np.exp(-G * 10 / (RD * thl[i - 1] * (p[i - 1] / 1e5) ** KAP))
ex = (p / 1e5) ** KAP
qs = lambda T, pp: 0.622 * 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65)) / (pp - 0.378 * 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65)))
def adj(tl, qq, i):                                  # (thl, qt) -> theta, qv, ql
    lo, hi = tl * ex[i], tl * ex[i] + LV / CP * qq          # (bisection: T = Tl + Lv/cp max(0, qt - qs(T)))
    for _ in range(60):
        T = 0.5 * (lo + hi)
        if T - tl * ex[i] - LV / CP * max(0.0, qq - qs(T, p[i])) > 0: hi = T
        else: lo = T
    ql = max(0.0, qq - qs(T, p[i])); return T / ex[i], qq - ql, ql
thv = lambda th, qv, ql: th * (1 + 0.608 * qv - ql)
env = [thv(*adj(thl[i], qt[i], i)) for i in range(len(z))]
rh = [adj(thl[i], qt[i], i)[1] / qs(adj(thl[i], qt[i], i)[0] * ex[i], p[i]) for i in range(len(z))]
i0 = 50
def run(eps):
    tl, qq = thl[i0], qt[i0] + 0.5e-3
    out = {}; qsb = None
    for i in range(i0, len(z)):
        th, qv, ql = adj(tl, qq, i)
        if ql > 0 and qsb is None: qsb = qs(th * ex[i], p[i]); zb = z[i]
        e = eps(i, th, qsb) if ql > 0 else 0.0
        tl += -e * 10 * (tl - thl[i]); qq += -e * 10 * (qq - qt[i])
        out[int(z[i])] = (thv(th, qv, ql) - env[i], e)
    return out, zb
print('z (m):        ' + ''.join(f'{zz:8d}' for zz in (700, 1000, 1300, 1500, 1700, 2000)))
for nm, f in (('eps 0', lambda i, th, b: 0.0), ('eps 1e-3', lambda i, th, b: 1e-3), ('eps 2e-3 (LES)', lambda i, th, b: 2e-3),
              ('IFS deep', lambda i, th, b: 1.75e-3 * (1.3 - min(1, rh[i])) * min(1, qs(th * ex[i], p[i]) / b) ** 3),
              ('IFS shallow', lambda i, th, b: 3.5e-3 * (1.3 - min(1, rh[i])) * min(1, qs(th * ex[i], p[i]) / b) ** 3)):
    o, zb = run(f)
    print(f'{nm:14s}' + ''.join(f'{o[zz][0]:+8.2f}' for zz in (700, 1000, 1300, 1500, 1700, 2000)) + f'   (cloud base {zb:.0f} m; eps at 1000 m {o[1000][1] * 1e3:.2f}e-3)')
print('env RH:       ' + ''.join(f'{rh[int(zz / 10)]:8.2f}' for zz in (700, 1000, 1300, 1500, 1700, 2000)))
