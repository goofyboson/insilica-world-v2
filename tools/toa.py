"""(#406) A state's global energy budget against CERES (as the EARTH test measures it): absorbed sunlight, OLR, clear-sky OLR, the
surface's longwave down and sunlight, and the net, averaged over DAYS days (four samples a day), plus the mean surface temperature's
change. Args: state DAYS [k=v physics ...]"""
import sys, numpy as np, cupy as cp
from insilica.world import World
from insilica.atmosphere import PAR_ORDER
w = World.load(sys.argv[1]); D = int(sys.argv[2])
for kv in sys.argv[3:]:
    k_, v_ = kv.split('=')
    if k_.startswith('hyb_'): setattr(w.hyb, k_[4:], float(v_))
    else: w.physics.par[PAR_ORDER.index(k_)] = float(v_); w.physics.p[k_] = float(v_)
L, RW = w.L, w.L + 1; a = cp.asarray(w.grid.areaCell / w.grid.areaCell.sum()); day = int(round(86400 / w.dt))
acc = dict(sun=0.0, olr=0.0, olrc=0.0, lwdn=0.0, sws=0.0, swc=0.0); ts0 = float(a @ w.Ts); S = 0
for _ in range(D * 4):
    w.step(day // 4); p, co = w.physics, w.physics.cloudo; f = p.sw.swf; S += 1
    acc['sun'] += float(a @ p.sw_abs); acc['olr'] += float(a @ p.olr); acc['olrc'] += float(a @ (p.olr + co[L + 2]))
    acc['lwdn'] += float(a @ p.lw.radf[2 * RW - 1]); acc['sws'] += float(a @ (p.sw_abs * f[L] / cp.maximum(f[:L + 1].sum(0), 1e-30)))
m = {k: v / S for k, v in acc.items()}
obs = dict(sun=240.0, olr=239.0, olrc=266.0, lwdn=342.0, sws=161.0)
print(f'{D} days: ' + '; '.join(f'{k} {m[k]:.1f} ({obs[k]:.0f}, {100 * (m[k] / obs[k] - 1):+.1f}%)' for k in obs) + f'; net {m["sun"] - m["olr"]:+.1f} W/m2; '
      f'LW cloud effect {m["olrc"] - m["olr"]:.1f} (CERES ~27); mean Ts {ts0:.2f} -> {float(a @ w.Ts):.2f} K')
