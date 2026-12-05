"""(#406) MicroHH's RCEMIP run (~/ref/runs/rcemip; RCE_small, Wing et al. 2018) -> the window's mean for tools/rce.py's comparison: surface
rain (rr + rs + rg, mm/day), precipitable water (qt_path, mm), liquid and ice paths, OLR and absorbed sunlight at the top, and T, RH (over
liquid above 0 C, ice below), cloud water and ice at 925 / 850 / 700 / 500 / 300 / 200 hPa; the profiles to out.npz. Runs inside WSL
(python3 with netCDF4; HDF5_USE_FILE_LOCKING=FALSE reads a run still writing). Args: run_dir out.npz day0 day1"""
import glob, sys, numpy as np, netCDF4 as nc
rd, out, d0, d1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
f = sorted(glob.glob(f'{rd}/rcemip.default.*.nc'))
xs = {}
for fn in f:
    d = nc.Dataset(fn); t = d['time'][:] / 86400
    w = (t > d0) & (t <= d1)
    if not w.any(): continue
    def add(k, x):
        xs.setdefault(k, []).append(np.ma.filled(x[w], np.nan))
    for k, g in (('T', 'thermo'), ('qt', 'thermo'), ('ql', 'thermo'), ('qi', 'thermo'), ('phydro', 'thermo'), ('ql_frac', 'thermo'), ('qi_frac', 'thermo')):
        add(k, d[g][k][:])
    for k in ('rr', 'rs', 'rg', 'qt_path', 'ql_path', 'qi_path'):
        add(k, d['thermo'][k][:])
    for k in ('lw_flux_up', 'sw_flux_up', 'sw_flux_dn'):
        add(k, d['radiation'][k][:])
    z = d['z'][:]
M = {k: np.nanmean(np.concatenate(v, 0), 0) for k, v in xs.items()}
n = sum(len(v) for v in xs['T'])
def es(T): return np.where(T > 273.15, 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65)), 611.2 * np.exp(22.46 * (T - 273.15) / (T - 0.53)))
p, T = M['phydro'], M['T']; qv = M['qt'] - M['ql'] - M['qi']
RH = qv / (0.622 * es(T) / (p - 0.378 * es(T)))
lev = [925, 850, 700, 500, 300, 200]
I = lambda X, l: np.interp(np.log(l * 100), np.log(p[::-1]), X[::-1])
rain = (M['rr'] + M['rs'] + M['rg']) * 86400
olr, asr = M['lw_flux_up'][-1], M['sw_flux_dn'][-1] - M['sw_flux_up'][-1]
print(f'MicroHH RCE days {d0:.0f}-{d1:.0f} ({n} samples): rain {rain:.2f} mm/day, PW {M["qt_path"]:.1f} mm, LWP {M["ql_path"]*1e3:.0f} g/m2, IWP {M["qi_path"]*1e3:.0f}, '
      f'OLR {olr:.1f}, absorbed SW {asr:.1f} W/m2')
print('  T  ' + ' '.join(f'{l}:{I(T, l):6.1f}' for l in lev))
print('  RH ' + ' '.join(f'{l}:{I(RH, l):6.2f}' for l in lev))
print('  cloud frac (liq+ice) ' + ' '.join(f'{l}:{I(M["ql_frac"] + M["qi_frac"], l):5.2f}' for l in lev))
np.savez(out, z=z, p=p, T=T, qv=qv, RH=RH, ql=M['ql'], qi=M['qi'], rain=rain, pw=M['qt_path'], olr=olr, asr=asr)
