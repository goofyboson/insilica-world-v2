"""The deep plume layer by layer (V2-7, SPEC #326): air_column compiled with -DVAPDIAG writes, per cell, the layer the deep plume stops in, its
theta there, its buoyancy sum, its top pressure, its root vapor, its mass after the closure (rows 48L+40..48L+45) and, at each layer's top, its theta,
vapor and mass (48L+46.., 49L+46.., 50L+46..). Under WOA23's sea (relaxed daily): 30 days, then 3 days; the plumes that reach layer 2, 10S-10N sea,
mass-flux weighted, against the undiluted (the mixed layer's theta and root vapor lifted pseudo-adiabatically to the same pressure).
Usage: python tools/plume_trace.py <saved world .iw2> [key=value air parameters]"""
import sys, numpy as np, cupy as cp
from insilica.world import World
from insilica.atmosphere import PAR_ORDER
w = World.load(sys.argv[1]); g = w.grid; L = w.L; ph = w.physics; bot = L - 1
for kv in sys.argv[2:]:
    k_, v_ = kv.split('='); ph.par[PAR_ORDER.index(k_)] = float(v_); ph.p[k_] = float(v_); print('set', k_, v_)
sst = np.load('tests/data/woa23_sst_n4.npz')['sst']; land = w.land.get().astype(bool)
m = cp.asarray(np.isfinite(sst) & ~land); Tobs = cp.asarray(np.nan_to_num(sst) + 273.15)
day = int(round(86400 / w.dt)); r = 1 - np.exp(-0.5)
def relax():
    T0 = w.sea.T[0]; T0[...] = cp.where(m, T0 + r * (Tobs - T0), T0)
for d in range(30):
    w.step(day); relax()
ph.k['air_column'] = w.dg.kernel('air_column', 'air.cu', tuple(ph.defs) + ('-DVAPDIAG',))
ph.dgo = cp.zeros((52 * L + 48, g.N))   # (every VAPDIAG row, the deep plume's to 51L + 46)
lat = np.degrees(g.lat); A = g.areaCell; sea = ~land & (np.abs(lat) < 10)
def qs(T, p):
    e = np.where(T > 273.15, 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65)), 611.2 * np.exp(22.46 * (T - 273.15) / (T - 0.53)))
    return 0.622 * e / (p - 0.378 * e)
def lift(th0, q0, p0, p1):
    """theta of air (th0, q0) at p0 lifted pseudo-adiabatically to p1 (arrays), 2 hPa steps"""
    th, q, p = th0.copy(), q0.copy(), p0.copy()
    for _ in range(600):
        pn = np.maximum(p - 200.0, p1); ex = (pn / 1e5) ** 0.2857
        for _ in range(3):
            T = th * ex; Lx = np.where(T > 273.15, 2.5e6, 2.834e6)
            x = np.maximum(q - qs(T, pn), 0); dq = x / (1 + Lx ** 2 * qs(T, pn) / (1004 * 461.5 * T * T)); th = th + Lx * dq / (1004 * ex); q = q - dq
        p = pn
        if np.all(p <= p1): break
    return th
# the deep plumes reaching the upper troposphere (kd 2): the plume's theta, vapor and theta_e at each layer's top (its last sub-level)
acc = {k: np.zeros(L) for k in ('tp', 'qp', 'te', 'Mp', 'thl', 'rh', 'pt', 'und')}; W = 0.0
for t in range(3 * day):
    w.step(1, graph=False)
    if t % 3: continue
    d = ph.dgo.get()
    kd = d[48 * L + 40][sea].astype(int); mc = d[48 * L + 45][sea]; act = (kd == 2) & (mc > 0)
    if not act.any(): continue
    wt = (A[sea] * mc)[act]
    tp = d[48 * L + 46:49 * L + 46][:, sea][:, act]; qp = d[49 * L + 46:50 * L + 46][:, sea][:, act]; Mp = d[50 * L + 46:51 * L + 46][:, sea][:, act]
    th = w.theta.get()[:, sea][:, act]; q = w.q.get()[:, sea][:, act]
    pb = (cp.cumsum(w.h, 0) * 9.80665).get()[:, sea][:, act]; ptop = pb - (w.h.get()[:, sea][:, act] * 9.80665)   # (each layer's top)
    q0 = d[48 * L + 44][sea][act]
    for k in range(2, bot):
        T = tp[k] * (ptop[k] / 1e5) ** 0.2857
        te = tp[k] * np.exp(2.5e6 * qp[k] / (1004 * T))
        pm = ptop[k] + 0.5 * (pb[k] - ptop[k]); Te = th[k] * (pm / 1e5) ** 0.2857
        und = lift(th[bot], q0, pb[bot - 1], ptop[k])
        for nm, v in (('tp', tp[k]), ('qp', qp[k]), ('te', te), ('Mp', Mp[k]), ('thl', th[k]), ('rh', q[k] / qs(Te, pm)), ('pt', ptop[k]), ('und', und)):
            acc[nm][k] += np.sum(v * wt)
    W += wt.sum()
T0 = None
print('the plumes reaching layer 2 (10S-10N sea, mass-flux weighted): at each layer top: hPa | plume theta, undiluted, diluted by | plume q g/kg, theta_e | plume mass | layer theta, RH')
for k in range(bot - 1, 1, -1):
    a = {n: v[k] / W for n, v in acc.items()}
    print(f'  layer {k}: {a["pt"] / 100:5.0f} | {a["tp"]:6.2f} {a["und"]:6.2f} {a["und"] - a["tp"]:+6.2f} | {1e3 * a["qp"]:5.2f} {a["te"]:6.1f} | {a["Mp"]:5.2f} | {a["thl"]:6.2f} {a["rh"]:.2f}')
