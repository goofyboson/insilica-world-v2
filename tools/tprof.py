"""(#406) States' temperature and vapor at standard pressures against NCEP's annual 1991-2020 means, by region (global; 30S-30N; 30-60;
poleward of 60), averaged over DAYS days stepped from each state (0: the state itself). Args: DAYS state [state ...]"""
import sys, numpy as np, cupy as cp, h5py
from insilica.world import World
D = int(sys.argv[1]); LEV = [925, 850, 700, 500, 300, 200]
fa = h5py.File('cache/ncep-ltm/air.mon.ltm.1991-2020.nc', 'r'); fq = h5py.File('cache/ncep-shum/shum.mon.ltm.1991-2020.nc', 'r')
la_, lo_ = fa['lat'][:], fa['lon'][:]; lev = fa['level'][:].astype(float); TN = fa['air'][:].mean(0) + 273.15
lq = fq['level'][:].astype(float); QN = fq['shum'][:].mean(0) / 1e3
for f in sys.argv[2:]:
    w = World.load(f); g = w.grid; G = 9.80665; day = int(round(86400 / w.dt))
    latd = np.degrees(g.lat); lond = np.degrees(g.lon) % 360
    ji = np.array([int(np.argmin(abs(la_ - x))) for x in latd]); ii = np.round(lond / 2.5).astype(int) % 144
    T = np.zeros((len(LEV), g.N)); Q = np.zeros((len(LEV), g.N)); n = 0
    for s in range(max(D, 1) * 4 if D else 1):
        if D: w.step(day // 4)
        pm = (np.cumsum(w.h.get(), 0) * G - w.h.get() * G / 2); th = w.theta.get(); q = w.q.get()
        tk = th * (pm / 1e5) ** 0.2857
        for j, l in enumerate(LEV):
            for c in range(g.N):
                pc = pm[:, c]
                if l * 100 > pc[-1] or l * 100 < pc[0]: T[j, c] += np.nan; continue
                T[j, c] += np.interp(np.log(l * 100), np.log(pc), tk[:, c]); Q[j, c] += np.interp(np.log(l * 100), np.log(pc), q[:, c])
        n += 1
    T /= n; Q /= n
    regs = dict(glob=np.ones(g.N, bool), trop=np.abs(latd) < 30, mid=(np.abs(latd) >= 30) & (np.abs(latd) < 60), pole=np.abs(latd) >= 60)
    print(f'== {f.split("/")[-1]} (mean Ts {float(w.Ts.mean()):.2f} K)')
    for rn, m in regs.items():
        dT, dQ = [], []
        for j, l in enumerate(LEV):
            k = int(np.argmin(abs(lev - l))); kq = int(np.argmin(abs(lq - l))) if l >= lq.min() else None
            ok = m & np.isfinite(T[j]); A = g.areaCell[ok]
            dT.append(np.average(T[j, ok] - TN[k][ji[ok], ii[ok]], weights=A))
            dQ.append(np.average(Q[j, ok] - QN[kq][ji[ok], ii[ok]], weights=A) * 1e3 if kq is not None else np.nan)
        print(f'  {rn:5s} T-NCEP ' + ' '.join(f'{l}:{x:+5.1f}' for l, x in zip(LEV, dT)) + ' | q-NCEP g/kg ' + ' '.join(f'{x:+5.2f}' for x in dQ))
