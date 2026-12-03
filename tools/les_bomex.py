"""(#382) MicroHH (LES, github.com/microhh/microhh, built with CUDA in WSL Ubuntu at ~/ref/microhh; case dir ~/ref/runs/bomex24: cases/bomex with endtime 86400)
BOMEX stats -> theta, q at our layer heights by hour, cloud mass flux (ql and qlcore masks, rho a w), cloud fraction, and the LES tendencies over hours 12-24. Run inside WSL (python3 with netCDF4). Args: run_dir out.npz (cache/les/mhh_bomex24.npz)"""
import sys, numpy as np, netCDF4 as nc
rd, out = sys.argv[1], sys.argv[2]
D = nc.Dataset(f'{rd}/bomex.default.0000000.nc'); Q = nc.Dataset(f'{rd}/bomex.ql.0000000.nc'); C = nc.Dataset(f'{rd}/bomex.qlcore.0000000.nc')
t = D['time'][:] / 3600; z = D['z'][:]; zh = D['zh'][:]
T = D['thermo/T'][:]; p = D['thermo/phydro'][:]; th = T * (1e5 / p) ** 0.2857; qt = D['thermo/qt'][:]; ql = D['thermo/ql'][:]; qv = qt - ql
rhoh = D['default/rhorefh'][:]
def mf(G): return rhoh * np.ma.filled(G['default/areah'][:], 0) * np.ma.filled(G['default/w'][:], 0)
Mql, Mco = mf(Q), mf(C)
ZS = np.array([292, 544, 873, 1312, 1849, 2200.0])
def at(X, zz, hr): i = np.argmin(abs(t - hr)); return np.interp(ZS, zz, X[i])
print('z m           ' + ''.join(f'{x:8.0f}' for x in ZS))
for hr in (0, 1, 6, 12, 24):
    print(f'h{hr:2d} theta     ' + ''.join(f'{x:8.2f}' for x in at(th, z, hr)) + '   q g/kg ' + ''.join(f'{x * 1e3:7.2f}' for x in at(qv, z, hr)))
w = (t > 12) & (t <= 24)
for nm, M in (('M ql   kg/m2/s', Mql), ('M core kg/m2/s', Mco)):
    print(f'{nm:14s}' + ''.join(f'{x:8.4f}' for x in np.interp(ZS, zh, M[w].mean(0))) + f'   (max {M[w].mean(0).max():.4f} at {zh[np.argmax(M[w].mean(0))]:.0f} m)')
cov = np.ma.filled(Q['default/area'][:], 0)
print('cloud frac    ' + ''.join(f'{x:8.3f}' for x in np.interp(ZS, z, cov[w].mean(0))) + f'   cover {D["thermo/ql_cover"][:][w].mean():.3f}')
DAY = 86400
tt = {k: D[f'tend/{k}'][:] for k in ('thlt_advec', 'qtt_advec', 'thlt_subs', 'qtt_subs', 'thlt_ls', 'qtt_ls', 'thlt_total', 'qtt_total')}
for k, s in (('thlt_advec', 1), ('qtt_advec', 1e3), ('thlt_total', 1), ('qtt_total', 1e3)):
    print(f'{k:14s}' + ''.join(f'{x:8.2f}' for x in np.interp(ZS, z, tt[k][w].mean(0) * DAY * s)) + ('  K/day' if 'thl' in k else '  g/kg/day'))
np.savez(out, t=t, z=z, zh=zh, th=th, qv=qv, ql=ql, Mql=Mql, Mco=Mco, cov=cov, **{k: np.asarray(v) for k, v in tt.items()})
