"""(#375; tools/bomex.py's out_tr.npz) the model's deep plume in BOMEX's column (mc-weighted mean), rebuilt offline from its 951 hPa state, and the parts of its buoyancy:
pseudo-adiabatic theta/qv mixing without condensate loading (as plume_ascent) vs reversible thl/qt mixing with loading; the IFS's entrainment vs
the LES's ~2e-3 /m; the model's root vapor vs BOMEX's. Args: tr.npz [hour index]"""
import sys, numpy as np
G, RD, CP, LV, KAP, VF = 9.80665, 287.04, 1004.64, 2.5e6, 0.2857, 0.608
d = np.load(sys.argv[1]); i = int(sys.argv[2]) if len(sys.argv) > 2 else 0
th, q, h, mc, tpT, qpT, MpT = (d[f'{k}_{i}'] for k in ('th', 'q', 'h', 'mc', 'tp', 'qp', 'Mp'))
w = mc / mc.sum(); th, q, h, tpT, qpT, MpT = th @ w, q @ w, h @ w, tpT @ w, qpT @ w, MpT @ w
L = len(th); pb = np.cumsum(h) * G; pt = pb - h * G; pm = pt + h * G / 2
qs = lambda T, p: 0.622 * 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65)) / (p - 0.378 * 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65)))
ex = lambda p: (p / 1e5) ** KAP
def sat(Tl, qt, p):                # liquid temperature Tl = T - Lv/cp ql, total water -> T, qv, ql
    lo, hi = Tl, Tl + LV / CP * qt
    for _ in range(60):
        T = 0.5 * (lo + hi)
        if T - Tl - LV / CP * max(0.0, qt - qs(T, p)) > 0: hi = T
        else: lo = T
    ql = max(0.0, qt - qs(T, p)); return T, qt - ql, ql
# environment: theta linear in p between layer means (the edges at layer tops their mean, as the trace's), its vapor the layer's
def env(p):
    k = np.searchsorted(pt, p) - 1; k = min(max(k, 0), L - 1)
    return np.interp(p, pm, th), q[k], k
k0 = 10; p0 = pt[k0]
eps_ifs = lambda T, p, qe, qsb: 1.75e-3 * (1.3 - min(1, qe / qs(T, p))) * min(1, qs(T, p) / qsb) ** 3
def run(rev, eps, dq0=0.0, loadv=True):
    # start: the model's plume at 951 hPa (its trace), saturated? its theta and vapor
    thp, qv, ql = tpT[k0], qpT[k0] + dq0, 0.0
    T, qv, ql = sat(thp * ex(p0), qv, p0)           # (re-adjust: the dq0 change may condense)
    thl, qt = (T - LV / CP * ql) / ex(p0), qv + ql
    qsb = qs(th[L - 1] * ex(pt[L - 1]), pt[L - 1]); out = {}
    p = p0; dp = 250.0
    while p > pt[3]:
        p2 = p - dp; te, qe, k = env(p - dp / 2)
        dz = RD * te * ex(p - dp / 2) / G * dp / (p - dp / 2)
        # lift (to p2)
        if rev: T, qv, ql = sat(thl * ex(p2), qt, p2)
        else:
            T, qv, ql = sat(thl * ex(p2), qt, p2); qt = qv; thl = T / ex(p2); ql_ = ql; ql = 0.0   # (pseudo: condensate leaves)
        e = eps(T, p2, qe, qsb) if qv >= qs(T, p2) * 0.999 else 0.0
        f = -np.expm1(-e * dz)
        if rev: thl += f * (te - thl); qt += f * (qe - qt)                      # (env clear air: thl = theta)
        else: thl += f * (te - thl); qt += f * (qe - qt)                        # (pseudo: theta and qv, no condensate to evaporate)
        p = p2
        for kk in range(L):
            if abs(p - pt[kk]) < dp / 2 and kk < k0:
                T, qv, ql = sat(thl * ex(p), qt, p)
                thv = T / ex(p) * (1 + VF * qv - (ql if loadv else 0))
                ev = 0.5 * (th[kk] * (1 + VF * q[kk]) + th[kk - 1] * (1 + VF * q[kk - 1]))
                out[kk] = (thv - ev, qt * 1e3, ql * 1e3)
    return out
ks = [9, 8, 7, 6, 5, 4]
zt = {}
zz = 0.0; 
for kk in range(L - 1, 2, -1):
    zz += RD * th[kk] * ex(pm[kk]) / G * h[kk] * G / pm[kk]; zt[kk] = zz
print('layer top          ' + ''.join(f'{k:>9d}' for k in ks))
print('hPa                ' + ''.join(f'{pt[k] / 100:9.0f}' for k in ks))
print('z m (above sfc)    ' + ''.join(f'{zt[k]:9.0f}' for k in ks))
ev = {k: 0.5 * (th[k] * (1 + VF * q[k]) + th[k - 1] * (1 + VF * q[k - 1])) for k in ks}
print('model trace B K    ' + ''.join(f'{tpT[k] * (1 + VF * qpT[k]) - ev[k]:+9.2f}' for k in ks))
print('model eps 1e-3/m   ' + ''.join(f'{np.log(MpT[k] / MpT[k + 1]) / (zt[k] - zt[k + 1]) * 1e3:9.2f}' for k in ks) + '  (its mass growth; ~eps - 0.075)')
print(f'root at 951 hPa: plume theta {tpT[k0]:.2f} q {qpT[k0] * 1e3:.2f} g/kg; env layer {th[k0]:.2f} {q[k0] * 1e3:.2f}; subcloud layer 11 {th[11]:.2f} {q[11] * 1e3:.2f}')
cases = [('A pseudo, IFS eps (model-like)', 0, eps_ifs, 0), ('B reversible + loading, IFS eps', 1, eps_ifs, 0),
         ('C pseudo, eps 2e-3', 0, lambda *a: 2e-3, 0), ('D reversible + loading, eps 2e-3', 1, lambda *a: 2e-3, 0),
         ('E A, root q -0.9 g/kg', 0, eps_ifs, -0.9e-3), ('F D, root q -0.9 g/kg', 1, lambda *a: 2e-3, -0.9e-3)]
for nm, rv, ep, dq in cases:
    o = run(rv, ep, dq)
    print(f'{nm:34s}' + ''.join(f'{o[k][0]:+9.2f}' if k in o else '      nan' for k in ks) + '   ql g/kg ' + ' '.join(f'{o[k][2]:.2f}' for k in ks if k in o))
