"""(#406) The asynchronous spin-up's stages checked for NaN: from a checkpoint (tools/nanhunt.py's, ~3 coupled years in), each cycle's
coupled year (checked daily, the world saved every 10 days to out_prefix_c.iw2) and its ocean-only stretch (checked after), as
tests/test_radiation.py's _earth_equilibrium does. Args: state out_prefix CYCLES OCEAN_YEARS"""
import sys, numpy as np, cupy as cp
from insilica.world import World
from insilica.spinup import Recorder, OceanOnly
w = World.load(sys.argv[1]); pre, C, OY = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
day = int(round(86400 / w.dt)); year = int(round(float(w.physics.p['year_s']) / w.dt)); lat = np.degrees(w.grid.lat)
def bad():
    b = ~cp.isfinite(w.theta).all(0) | ~cp.isfinite(w.q).all(0) | ~cp.isfinite(w.Ts)
    return np.where(b.get())[0]
for c in range(C):
    rec = Recorder(w, 365); w.set_recorder(rec)
    for d in range(year // day):
        if d % 10 == 0: w.save(pre + '_c.iw2')
        w.step(day)
        b = bad()
        if len(b): print(f'NaN in cycle {c} coupled day {d + 1}: {len(b)} cells', b[:8], np.round(lat[b[:8]], 1), flush=True); sys.exit()
    w.set_recorder(None)
    print(f'cycle {c}: coupled year ok, mean Ts {float(w.Ts.mean()):.2f}', flush=True)
    oo = OceanOnly(w, rec.forcing(), 1.0e1 if False else __import__('insilica.spinup', fromlist=['LAMBDA']).LAMBDA)
    oo.run(OY)
    b = bad(); sst_ok = bool(cp.isfinite(w.sea.T).all())
    print(f'cycle {c}: {OY} ocean-only years, sea finite {sst_ok}, air NaN cells {len(b)}, mean Ts {float(w.Ts.mean()):.2f}', flush=True)
    if len(b) or not sst_ok: sys.exit()
print('no NaN')
