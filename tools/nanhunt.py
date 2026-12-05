"""(#406) A long run's first NaN: PRESET at n = 4 from its start, DAYS days (coupled), the world saved to out_prefix_ckpt.iw2 every 10 days;
on the first day whose end has a non-finite theta, q or wind, the day and the worst cells are printed and the run stops (rerun from the
checkpoint with tools/bomex.py's nandump or step by step). Args: preset out_prefix DAYS [k=v physics ...]"""
import sys, numpy as np, cupy as cp
from insilica.world import World
from insilica.atmosphere import PAR_ORDER
preset, pre, DAYS = sys.argv[1], sys.argv[2], int(sys.argv[3])
w = World(4, preset)
for kv in sys.argv[4:]:
    k_, v_ = kv.split('='); w.physics.par[PAR_ORDER.index(k_)] = float(v_); w.physics.p[k_] = float(v_)
day = int(round(86400 / w.dt)); lat = np.degrees(w.grid.lat)
for d in range(DAYS):
    if d % 10 == 0: w.save(pre + '_ckpt.iw2'); ck = d
    w.step(day)
    bad = ~cp.isfinite(w.theta).all(0) | ~cp.isfinite(w.q).all(0)
    if bool(bad.any()) or not bool(cp.isfinite(w.u).all()):
        cells = np.where(bad.get())[0]
        print(f'NaN after day {d + 1} (checkpoint day {ck}): {len(cells)} cells, first', cells[:8], 'lat', np.round(lat[cells[:8]], 1),
              'wind finite', bool(cp.isfinite(w.u).all()), flush=True)
        break
    if (d + 1) % 30 == 0:
        print(f'day {d + 1}: ok, mean Ts {float(w.Ts.mean()):.2f} K', flush=True)
else:
    print('no NaN in', DAYS, 'days')
