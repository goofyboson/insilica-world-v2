"""(#397) The Aqua-Planet Experiment (APE; Neale & Hoskins 2000, Blackburn et al. 2013) on the hybrid Earth's physics: earth10h with
no land, flat, no tides or mountain drag, a slab surface held at APE's CONTROL SST, 27 C (1 - sin^2(3 phi / 2)) inside 60 degrees and
0 C poleward, at perpetual equinox (tilt 0, eccentricity 0); the start is Earth's sea columns' zonal means at rest. After SPIN days it
averages AVG days and prints zonal means by 5-degree band: rain (convective share), evaporation, the surface and ~200 hPa zonal wind,
the largest layer cloud cover, OLR and absorbed sunlight; saved to out.npz. Args: out.npz SPIN AVG [k=v physics ...]"""
import sys, numpy as np, cupy as cp
from insilica import cases
from insilica.cases import PRESETS
from insilica.world import World
from insilica.atmosphere import PAR_ORDER

def sst_control(lat):
    s = np.sin(1.5 * lat) ** 2
    return np.where(np.abs(lat) < np.pi / 3, 27.0 * (1 - s), 0.0) + 273.15

def ape_build(g, base='earth10h'):
    h, b, u, x = getattr(cases, base)(g)
    land = np.asarray(cases.earth_land(g)[0], dtype=bool)
    latd = np.degrees(g.lat); band = np.clip(((latd + 90) // 5).astype(int), 0, 35)
    H, T, Q = h.copy(), x['theta'].copy(), x['q'].copy()
    for j in range(36):
        sea = (band == j) & ~land & (b <= 0)
        src = sea if sea.any() else (band == j)
        cells = band == j
        H[:, cells] = h[:, src].mean(1)[:, None]
        T[:, cells] = (h[:, src] * x['theta'][:, src]).sum(1)[:, None] / np.maximum(h[:, src].sum(1), 1e-30)[:, None]
        Q[:, cells] = (h[:, src] * x['q'][:, src]).sum(1)[:, None] / np.maximum(h[:, src].sum(1), 1e-30)[:, None]
    keep = {k: v for k, v in x.items() if k not in ('ocean', 'ice', 'theta', 'q', 'Ts')}
    return H, np.zeros_like(b), np.zeros_like(u), dict(keep, theta=T, q=Q, Ts=sst_control(g.lat))

PRESETS['ape_h'] = dict(PRESETS['earth10h'], build=ape_build, land=None, ocean=None, tides=False, rough=None, sso=None, cover=None,
                        nbot=None, shelf=0.0)
PRESETS['ape_10'] = dict(PRESETS['earth10'], build=lambda g: ape_build(g, 'earth10'), land=None, ocean=None, tides=False, rough=None, sso=None,
                         cover=None, nbot=None, shelf=0.0)   # (#406: earth10's theta-layer physics, for comparison)

if __name__ == '__main__':
    out, SPIN, AVG = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    phys = dict(tilt=0.0, ecc=0.0, oro=0.0)
    for kv in sys.argv[4:]:
        k_, v_ = kv.split('='); phys[k_] = float(v_)
    w = World(4, 'ape_h', params=dict(physics=phys)); g = w.grid; ph = w.physics; L = w.L
    print('APE: L', L, 'dt', w.dt, 'physics set', phys, flush=True)
    SST = cp.asarray(sst_control(g.lat))
    day = int(round(86400 / w.dt))
    latd = np.degrees(g.lat); band = np.clip(((latd + 90) // 5).astype(int), 0, 35); A = g.areaCell
    xm = g.xm; east = np.stack([-xm[:, 1], xm[:, 0], np.zeros(len(xm))], 1); east /= np.linalg.norm(east, axis=1)[:, None]
    north = np.cross(xm / np.linalg.norm(xm, axis=1)[:, None], east)
    pe, pn = (east * g.ne).sum(1), (north * g.ne).sum(1)
    elat = np.degrees(np.arcsin(xm[:, 2] / np.linalg.norm(xm, axis=1))); eband = np.clip(((elat + 90) // 5).astype(int), 0, 35)
    acc = {k: np.zeros(36) for k in ('rain', 'conv', 'evap', 'olr', 'sw', 'cov')}; uacc = np.zeros((L, 36)); pacc = np.zeros((L, 36)); n = 0
    def zm(x): return np.array([(x[band == j] * A[band == j]).sum() / A[band == j].sum() for j in range(36)])
    nsp, nav = int(SPIN * day), int(AVG * day)
    for s in range(nsp + nav):
        w.Ts[...] = SST
        w.step(1, graph=False)
        if (s + 1) % (10 * day) == 0:
            print(f'day {(s + 1) / day:5.0f}: rain {float((ph.rain * cp.asarray(A)).sum() / A.sum()) * 86400:.2f} mm/day', flush=True)
        if s >= nsp:
            n += 1
            acc['rain'] += zm(ph.rain.get()) * 86400; acc['conv'] += zm(ph.rainp[2].get()) * 86400; acc['evap'] += zm(ph.evap.get()) * 86400
            acc['olr'] += zm(ph.olr.get()); acc['sw'] += zm(ph.sw_abs.get()); acc['cov'] += zm(ph.cloudo[:L].get().max(0))
            uu = w.u.get(); pm = (np.cumsum(w.h.get(), 0) * 9.80665 - w.h.get() * 9.80665 / 2)
            for j in range(36):
                e = eband == j
                M = np.stack([pe[e], pn[e]], 1)
                sol = np.linalg.lstsq(M, uu[:, e].T, rcond=None)[0]
                uacc[:, j] += sol[0]
            pacc += np.stack([zm(pm[k]) for k in range(L)])
    for k in acc: acc[k] /= n
    uacc /= n; pacc /= n
    u200 = np.array([np.interp(np.log(2e4), np.log(pacc[:, j]), uacc[:, j]) for j in range(36)])
    lat_c = np.arange(36) * 5 - 87.5
    gm = lambda x: (x * np.cos(np.radians(lat_c))).sum() / np.cos(np.radians(lat_c)).sum()
    print(f'global: rain {gm(acc["rain"]):.2f} mm/day (convective {gm(acc["conv"]):.2f}), evaporation {gm(acc["evap"]):.2f}, OLR {gm(acc["olr"]):.1f}, absorbed SW {gm(acc["sw"]):.1f} W/m2')
    print(' lat   rain   conv   evap  u_sfc  u_200   cover   OLR    SW')
    for j in range(36):
        print(f'{lat_c[j]:+5.1f} {acc["rain"][j]:6.2f} {acc["conv"][j]:6.2f} {acc["evap"][j]:6.2f} {uacc[-1, j]:6.1f} {u200[j]:6.1f} {acc["cov"][j]:7.2f} {acc["olr"][j]:6.1f} {acc["sw"][j]:6.1f}')
    np.savez(out, lat=lat_c, **acc, u=uacc, p=pacc, u200=u200)
