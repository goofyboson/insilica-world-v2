"""Held & Suarez (1994) forcing on the tests' Earth's vertical structure (SPEC #509): its theta classes over its 7-layer hybrid zone, dry, a
controlled test of the many-class dynamics' eddy-driven jet. Started at rest from the area-mean HS equilibrium column (+0.1 K noise), with the
Earth presets' dynamical settings (top_tau 5, wind_cap, flux_force, thin_skip). Prints, averaged over days D0..D, the zonal-mean east wind of
the bottom layer and of the mass-weighted 305-380 K classes, their eddy kinetic energy and poleward-signed u'v' (hemispheres folded), and
each layer's zonal-mean wind and pressure at 30/45/60.
Env: STARS (comma list of theta classes), NZ (zone layers; 0: none), HSSTAB (K per e-fold: a latitude-uniform stability, air.cu -DHSSTAB),
VISC4, IFACE, THIN, TSKIP, PLAIN (without the Earth settings). Usage: python -I tools/hs_layers.py n D0 D"""
import sys, os, json, numpy as np
from insilica import cases
from insilica.cases import PRESETS, SURFACE_DRAG  # noqa: E401
from insilica.atmosphere import held_suarez_theta
from insilica.world import World
from insilica.grid.trisk import cell_winds
from insilica.constants import GRAV, P0

STARS = [float(x) for x in os.environ.get('STARS', '850,650,520,440,380,350,330,322,315,310,305,295,285,275,265').split(',')]
FRAC = (0.22727273, 0.20454545, 0.15909091, 0.13636364, 0.11363636, 0.09090909, 0.06818182); FRAC = tuple(np.array(FRAC) / sum(FRAC))
TOP, NZ = float(os.environ.get('TOPZ', '0.22')), int(os.environ.get('NZ', '7'))
if NZ == 0: TOP = 1e-9


def build(g, seed=1):
    A = g.areaCell / g.areaCell.sum()
    p = np.linspace(50.0, 1e5, 4000)
    thm = np.array([np.sum(A * held_suarez_theta(x, g.lat)) for x in p])
    thm = np.maximum.accumulate(thm[::-1])[::-1]                   # (theta falling with pressure)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (thm[1:] + thm[:-1]) * np.diff(p))])
    mean = lambda lo, hi: (np.interp(hi, p, cum) - np.interp(lo, p, cum)) / max(hi - lo, 1e-6)
    ps, bot = 1e5, 1e5 * (1 - TOP)
    pe = [0.0] + [float(np.interp(-s, -thm, p)) for s in STARS]
    L = len(STARS) + 1 + NZ
    h, th = np.zeros(L), np.zeros(L)
    for k in range(len(STARS) + 1):
        lo = min(pe[k], bot); hi = max(min(pe[k + 1] if k + 1 <= len(STARS) else bot, bot), lo)
        h[k] = (hi - lo) / GRAV; th[k] = mean(max(lo, 50.0), hi) if hi > lo + 1 else (STARS[min(k, len(STARS) - 1)])
    e = [bot]
    for f in (FRAC if NZ else ()): e.append(e[-1] + f * TOP * ps)
    for j in range(NZ):
        k = len(STARS) + 1 + j; h[k] = (e[j + 1] - e[j]) / GRAV; th[k] = mean(e[j], e[j + 1])
    floor = float(os.environ.get('FLOOR', '10'))
    for k in range(L - 2, -1, -1):
        if h[k] < floor: th[k] = max(th[k], th[k + 1])
    h = np.maximum(h, floor)
    rng = np.random.default_rng(seed)
    H = np.repeat(h[:, None], g.N, 1); TH = np.repeat(th[:, None], g.N, 1) + 0.1 * rng.standard_normal((L, g.N))
    return H, np.zeros(g.N), np.zeros((L, g.E)), dict(theta=TH, Ts=np.zeros(g.N))


# HS friction over the zone (sigma 0.78-1; renormalised to HS's whole column integral)
sig = [(1 - TOP + TOP * sum(FRAC[:j]), 1 - TOP + TOP * sum(FRAC[:j + 1])) for j in range(max(NZ, 1))]
Fs = lambda s: (s - 0.7) ** 2 / 0.6 if s > 0.7 else 0.0
sh = np.array([Fs(b) - Fs(a) for a, b in sig]); sh /= max(sh.sum(), 1e-12)
base = PRESETS['held_suarez_hyb']
if NZ:
    air = dict(base['air'], hybrid=dict(base['air']['hybrid'], n=NZ, frac=FRAC, top=TOP, **json.loads(os.environ.get('HYB', '{}'))),
               physics=dict(base['air'].get('physics', {}), theta_stars=list(STARS) + [305.0] * NZ, hyb_n=float(NZ)))
    stress = [0.0] * (len(STARS) + 1) + [SURFACE_DRAG * s for s in sh]
else:
    air = {k: v for k, v in base['air'].items() if k != 'hybrid'}
    air['physics'] = dict(base['air'].get('physics', {}), theta_stars=list(STARS))
    stress = [0.0] * len(STARS) + [SURFACE_DRAG]
spec = dict(base, top_tau=5.0, wind_cap=1, flux_force=1, thin_skip=1, build=build, stress=stress, air=air)
if os.environ.get('PLAIN'): spec = {k: v for k, v in spec.items() if k not in ('top_tau', 'wind_cap', 'flux_force', 'thin_skip')}
if os.environ.get('VISC4'): spec['visc4_U'] = float(os.environ['VISC4'])
if os.environ.get('THIN'): spec['thin_wind'] = float(os.environ['THIN'])
if os.environ.get('FLOOR'): spec['floor'] = float(os.environ['FLOOR'])
if os.environ.get('WCAP'): spec['wind_cap'] = int(os.environ['WCAP'])
if os.environ.get('FF'): spec['flux_force'] = int(os.environ['FF'])
if os.environ.get('TOPT'): spec['top_tau'] = float(os.environ['TOPT'])
if os.environ.get('TOPM'): spec['top_mode'] = int(os.environ['TOPM'])
if os.environ.get('HSSTAB'): spec['air'] = dict(spec['air'], physics=dict(spec['air']['physics'], air_defs=['-DHSSTAB=' + os.environ['HSSTAB']]))
if os.environ.get('TSKIP'): spec['thin_skip'] = int(os.environ['TSKIP'])
if os.environ.get('IFACE'): spec['iface_U'] = float(os.environ['IFACE'])
PRESETS['hs_ml'] = spec

n, D0, D = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
w = World(n, 'hs_ml'); g = w.grid; L = w.L; per = int(round(86400 / w.dt)); lat = np.degrees(g.lat); A = g.areaCell
east = np.stack([-np.sin(g.lon), np.cos(g.lon), np.zeros(g.N)], 1); north = np.stack([-np.sin(g.lat) * np.cos(g.lon), -np.sin(g.lat) * np.sin(g.lon), np.cos(g.lat)], 1)
w.step(D0 * per)
th = w.theta.get(); print('after spin-up: finite', bool(np.isfinite(w.u.get()).all()), 'theta range', th.min(), th.max(), flush=True)
ks = [k for k, s in enumerate(STARS) if 305.0 < s <= 380.0]; ks = ks + [ks[-1] + 1]
acc = {k: np.zeros(g.N) for k in ('ub', 'uj', 'vj', 'uu', 'vv', 'uv')}; nn = 0; dg_ = dict(h=np.zeros(L), thin=np.zeros(L), du=np.zeros(L), xz=np.zeros(L - 1), xc=np.zeros(L - 1), lim=np.zeros(L), n=0); ul = np.zeros((L, g.N)); hl = np.zeros((L, g.N)); pl = np.zeros((L, g.N)); nl_ = [0]
for d in range(D - D0):
    for _ in range(2):
        w.step(per // 2); u = w.u.get(); h = w.h.get()
        cw = [cell_winds(g, u[k]) for k in ks]; hw = h[ks]
        U = sum(np.sum(c * east, 1) * hk for c, hk in zip(cw, hw)) / hw.sum(0); V = sum(np.sum(c * north, 1) * hk for c, hk in zip(cw, hw)) / hw.sum(0)
        Ub = np.sum(cell_winds(g, u[L - 1]) * east, 1)
        if os.environ.get('DIAG'):
            m45 = np.abs(np.abs(lat) - 45) < 2.5
            for k in range(L):
                ck = cell_winds(g, u[k]); ue = np.sum(ck * east, 1)
                dg_['h'][k] += h[k][m45].mean(); dg_['thin'][k] += (h[k][m45] < 100).mean()
                dg_['du'][k] += np.sqrt(np.mean((ue[m45] - ue[m45].mean()) ** 2))
            if w.hyb is not None: dg_['xz'] += np.abs(w.hyb.wx.get())[:, m45].mean(1)
            dg_['xc'] += np.abs(w.physics.wx.get())[:, m45].mean(1); dg_['lim'] += (w.core.scale.get()[:, m45] < 0.999).mean(1); dg_['n'] += 1
        if nn % 4 == 0:
            for k in range(L): ul[k] += h[k] * np.sum(cell_winds(g, u[k]) * east, 1); hl[k] += h[k]; pl[k] += (np.cumsum(h, 0)[k] - h[k] / 2) * 9.80665
            nl_[0] += 1
        for k, x in (('ub', Ub), ('uj', U), ('vj', V), ('uu', U * U), ('vv', V * V), ('uv', U * V)): acc[k] += x
        nn += 1
for k in acc: acc[k] /= nn
eke = 0.5 * (acc['uu'] - acc['uj'] ** 2 + acc['vv'] - acc['vj'] ** 2); uv = acc['uv'] - acc['uj'] * acc['vj']
print(f'FF={os.environ.get("FF")} TOPT={os.environ.get("TOPT")} TOPM={os.environ.get("TOPM")} WCAP={os.environ.get("WCAP")} TOPZ={TOP} HYB={os.environ.get("HYB")} HSSTAB={os.environ.get("HSSTAB")} THIN={os.environ.get("THIN")} TSKIP={os.environ.get("TSKIP")} NZ={NZ} PLAIN={os.environ.get("PLAIN")} hs_ml n={n} days {D0}-{D} L={L} stars={STARS} visc4={spec.get("visc4_U")} iface={spec.get("iface_U")}')
print('lat | u_bot  u_jet(305-380)  EKE  u\'v\'(poleward-signed)')
for c in range(5, 90, 5):
    mN = (lat >= c - 2.5) & (lat < c + 2.5); mS = (lat <= -c + 2.5) & (lat > -c - 2.5)
    a = lambda x, m: np.average(x[m], weights=A[m])
    f = lambda x, s=1: 0.5 * (a(x, mN) + s * a(x, mS))
    print(f'{c:2d} | {f(acc["ub"]):+5.1f}  {f(acc["uj"]):+5.1f}  {f(eke):6.1f}  {f(uv, -1):+6.1f}')
print('layer profiles (zonal-mean u, mass-weighted; mean pressure hPa) at 30/45/60 (hemispheres folded):')
for k in range(L):
    out = []
    for c in (30, 45, 60):
        m = (np.abs(lat) >= c - 2.5) & (np.abs(lat) < c + 2.5)
        out.append(f'{np.sum(ul[k][m] * A[m]) / max(np.sum(hl[k][m] * A[m]), 1e-9):+6.1f} @{np.average(pl[k][m] / nl_[0], weights=A[m]) / 100:5.0f}')
    print(f'k {k:2d}: ' + '   '.join(out))
if os.environ.get('DIAG'):
    n_ = max(dg_['n'], 1)
    print('DIAG at 45 (layer: mean h kg/m2, share of time h<100, rms eddy east wind, |remap exchange| and |crossing| below it kg/m2/step):')
    for k in range(L):
        x = f"{dg_['xz'][k] / n_:7.2f} {dg_['xc'][k] / n_:7.2f}" if k < L - 1 else ''
        print(f"k {k:2d}: {dg_['h'][k] / n_:8.1f} {dg_['thin'][k] / n_:5.2f} {dg_['du'][k] / n_:6.2f} lim {dg_['lim'][k] / n_:5.3f}  {x}")
