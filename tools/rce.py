"""(#403) Radiative-convective equilibrium on the hybrid Earth's physics, for RCEMIP (Wing et al. 2018) and MicroHH's RCE run: tools/ape.py's
world with the dynamics off (every column on its own), the sun its annual mean (no diurnal cycle), the slab held at SST (300 K); after SPIN
days it averages AVG days over the columns within 5 degrees of the equator (annual-mean insolation ~418 W/m2, RCEMIP's 409.6): rain,
evaporation, precipitable water, OLR, absorbed sunlight, and each layer's mean pressure, temperature and vapor; saved to out.npz.
With the dynamics off nothing makes wind, so wind= (m/s) holds the zone's wind at that speed (default 0: the bulk fluxes' floor only).
Args: out.npz SPIN AVG [sst=K] [wind=m/s] [k=v physics ...]"""
import sys, numpy as np, cupy as cp
sys.path.insert(0, __file__.rsplit('/', 1)[0].rsplit('\\', 1)[0])
import ape                                                     # (registers PRESETS['ape_h'])
from insilica.cases import PRESETS
from insilica.world import World

PRESETS['rce_h'] = dict(PRESETS['ape_h'], air=dict(PRESETS['ape_h']['air'], mean_sun=True))
PRESETS['rce_10'] = dict(PRESETS['ape_10'], air=dict(PRESETS['ape_10']['air'], mean_sun=True))   # (#406: earth10's physics)

if __name__ == '__main__':
    out, SPIN, AVG = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    PRE = 'rce_h'
    SST, WIND, phys = 300.0, 0.0, dict(tilt=0.0, ecc=0.0, oro=0.0)
    for kv in sys.argv[4:]:
        k_, v_ = kv.split('=')
        if k_ == 'sst': SST = float(v_)
        elif k_ == 'preset': PRE = v_
        elif k_ == 'wind': WIND = float(v_)
        else: phys[k_] = float(v_)
    w = World(4, PRE, params=dict(physics=phys)); g = w.grid; ph = w.physics; L = w.L; G = 9.80665
    w.dynamics = False; w.core.nu4dt = 0.0                     # (as tools/bomex.py: no dynamics, no viscous smoothing in the exchange)
    print('RCE: L', L, 'dt', w.dt, 'SST', SST, 'physics', phys, flush=True)
    xm = g.xm; east = np.stack([-xm[:, 1], xm[:, 0], np.zeros(len(xm))], 1); east /= np.linalg.norm(east, axis=1)[:, None]
    u0 = w.u.copy(); u0[(L - w.hyb.n) if w.hyb is not None else L - 1:] = cp.asarray(WIND * (east * g.ne).sum(1))[None, :]   # (an easterly-free westerly of WIND in the zone)
    eq = np.abs(np.degrees(g.lat)) < 5; A = g.areaCell * eq; A = A / A.sum(); WA = cp.asarray(A)
    day = int(round(86400 / w.dt)); n = 0
    acc = dict(rain=0.0, conv=0.0, evap=0.0, pw=0.0, olr=0.0, sw=0.0); prof = np.zeros((4, L))
    for s in range(int((SPIN + AVG) * day)):
        w.Ts[...] = SST
        if WIND > 0: w.u[...] = u0
        w.step(1, graph=False)
        if (s + 1) % (10 * day) == 0:
            print(f'day {(s + 1) / day:5.0f}: rain {float(ph.rain @ WA) * 86400:.2f} mm/day, PW {float((w.h * w.q).sum(0) @ WA):.1f} mm', flush=True)
        if s >= SPIN * day:
            n += 1
            acc['rain'] += float(ph.rain @ WA) * 86400; acc['conv'] += float(ph.rainp[2] @ WA) * 86400; acc['evap'] += float(ph.evap @ WA) * 86400
            acc['pw'] += float((w.h * w.q).sum(0) @ WA); acc['olr'] += float(ph.olr @ WA); acc['sw'] += float(ph.sw_abs @ WA)
            pm = cp.cumsum(w.h, 0) * G - w.h * G / 2
            prof += np.stack([(pm @ WA).get(), ((w.theta * (pm / 1e5) ** 0.2857) @ WA).get(), (w.q @ WA).get(), (w.h @ WA).get()])
    for k in acc: acc[k] /= n
    prof /= n
    print(f"equatorial RCE: rain {acc['rain']:.2f} mm/day (convective {acc['conv']:.2f}), evaporation {acc['evap']:.2f}, PW {acc['pw']:.1f} mm, "
          f"OLR {acc['olr']:.1f}, absorbed SW {acc['sw']:.1f} W/m2")
    print(' layer   hPa      T K   q g/kg')
    for k in range(L - 1, -1, -1): print(f'  {k:3d} {prof[0, k] / 100:7.1f} {prof[1, k]:8.2f} {prof[2, k] * 1e3:8.3f}')
    np.savez(out, prof=prof, **acc)
