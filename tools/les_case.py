"""(#382, #388) MicroHH (LES, github.com/microhh/microhh, built with CUDA in WSL Ubuntu at ~/ref/microhh; run directories ~/ref/runs/<case>) statistics
-> one npz for tools/bomex_vs_les.py: theta and vapor profiles by time, the cloud mass flux rho a w over cloudy points (ql) and cloud cores (qlcore),
cloud fraction, surface rain (rr, kg/m2/s, where the case has microphysics) and the theta_l / q_t tendencies by process. A run continued from a
restart writes further stats files (<case>.default.<start>.nc): all are joined in time. Run inside WSL (python3 with netCDF4).
Args: run_dir case out.npz   (cache/les/mhh_<case>24.npz)"""
import glob, sys, numpy as np, netCDF4 as nc
rd, case, out = sys.argv[1:4]
def files(mask): return sorted(glob.glob(f'{rd}/{case}.{mask}.*.nc'))
def cat(mask, var):
    xs = []
    for f in files(mask):
        d = nc.Dataset(f); x = np.ma.filled(d[var][:], 0 if mask != 'default' else np.nan); xs.append(x)
    return np.concatenate(xs, 0)
D0 = nc.Dataset(files('default')[0])
z, zh = D0['z'][:], D0['zh'][:]; rhoh = D0['default/rhorefh'][:]
t = cat('default', 'time') / 3600
T, p = cat('default', 'thermo/T'), cat('default', 'thermo/phydro')
th = T * (1e5 / p) ** 0.2857; qt, ql = cat('default', 'thermo/qt'), cat('default', 'thermo/ql'); qv = qt - ql
Mql = rhoh * cat('ql', 'default/areah') * cat('ql', 'default/w')
Mco = rhoh * cat('qlcore', 'default/areah') * cat('qlcore', 'default/w')
cov = cat('ql', 'default/area')
extra = {}
for k in ('thermo/rr', 'thermo/ql_cover', 'thermo/ql_path', 'thermo/zi'):
    try: extra[k.split('/')[1]] = cat('default', k)
    except (IndexError, KeyError): pass
tt = {}
for k in ('thlt_advec', 'qtt_advec', 'thlt_subs', 'qtt_subs', 'thlt_ls', 'qtt_ls', 'thlt_total', 'qtt_total'):
    try: tt[k] = cat('default', f'tend/{k}')
    except (IndexError, KeyError): pass
o = np.argsort(t, kind='stable'); t = t[o]
sel = lambda X: X[o]
np.savez(out, t=t, z=z, zh=zh, th=sel(th), qv=sel(qv), ql=sel(ql), Mql=sel(Mql), Mco=sel(Mco), cov=sel(cov),
         **{k: sel(v) for k, v in extra.items()}, **{k: sel(v) for k, v in tt.items()})
ZS = np.array([292, 544, 873, 1312, 1849, 2200.0])
w = (t > 12) & (t <= 24)
print(f'{case}: {len(t)} times to {t[-1]:.1f} h; M ql (h12-24) at', ' '.join(f'{x:.4f}' for x in np.interp(ZS, zh, Mql[o][w].mean(0))),
      '| rain' + (f' {extra["rr"][o][w].mean() * 86400:.2f} mm/day (h12-24), {extra["rr"][o][(t > 20) & (t <= 24)].mean() * 86400:.2f} (h20-24)' if 'rr' in extra else ' none'))
