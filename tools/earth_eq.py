"""(#406) tests/test_radiation.py's Earth equilibrium (3 coupled years, 5 x (1 coupled + 20 ocean-only), 1 coupled) for a preset with physics
overrides (k=v; hyb_k=v the zone's mixing), the state saved to out.iw2, then its next year's energy budget against CERES (tools/toa.py's
measures) and the mean surface temperature by coupled year. Args: preset out.iw2 [k=v ...]"""
import sys, numpy as np, cupy as cp
from insilica.world import World
from insilica.atmosphere import PAR_ORDER
from insilica import spinup
w = World(4, sys.argv[1]); out = sys.argv[2]
for kv in sys.argv[3:]:
    k_, v_ = kv.split('=')
    if k_.startswith('hyb_'): setattr(w.hyb, k_[4:], float(v_))
    else: w.physics.par[PAR_ORDER.index(k_)] = float(v_); w.physics.p[k_] = float(v_)
year = int(round(365 * 86400 / w.dt)); a = cp.asarray(w.grid.areaCell / w.grid.areaCell.sum())
for y in range(3):
    w.step(year); print(f'coupled year {y + 1}: mean Ts {float(a @ w.Ts):.2f} K', flush=True)
spinup.spin_up(w, 5, 20, log=lambda c, r: print(f'cycle {c}: coupled year done, mean Ts {float(a @ w.Ts):.2f} K', flush=True))
w.step(year); print(f'final coupled year: mean Ts {float(a @ w.Ts):.2f} K', flush=True)
w.save(out)
L, RW = w.L, w.L + 1; day = int(round(86400 / w.dt)); acc = dict(sun=0.0, olr=0.0, olrc=0.0); S = 0
for _ in range(365 * 4):
    w.step(day // 4); p, co = w.physics, w.physics.cloudo; S += 1
    acc['sun'] += float(a @ p.sw_abs); acc['olr'] += float(a @ p.olr); acc['olrc'] += float(a @ (p.olr + co[L + 2]))
m = {k: v / S for k, v in acc.items()}
print(f'measured year: absorbed sun {m["sun"]:.1f} (240), OLR {m["olr"]:.1f} (239), clear-sky OLR {m["olrc"]:.1f} (266); net {m["sun"] - m["olr"]:+.1f} W/m2; '
      f'mean Ts {float(a @ w.Ts):.2f} K')
