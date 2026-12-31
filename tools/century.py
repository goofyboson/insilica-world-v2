"""A long coupled run (SPEC #600): does the climate hold still over tens to hundreds of years? Each year's means: the globe's surface air and sea
temperature, the heat gained at the top of the air, the heat the ocean actually took up (its content's change; its top 700 m apart), rain, and each hemisphere's sea ice at its
largest and smallest; a save every SAVE years, from which it carries on if stopped.
Args: preset n years [start state]   (state and log in cache/century/<preset>-n<n>)"""
import json, os, sys, time
import numpy as np, cupy as cp
from insilica.world import World

preset, n, years = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
SAVE = 5
out = f'cache/century/{preset}-n{n}'; os.makedirs(out, exist_ok=True)
log, state = f'{out}/years.jsonl', f'{out}/state.iw2'
done = [json.loads(l) for l in open(log)] if os.path.exists(log) else []
w = World.load(state) if os.path.exists(state) else World.load(sys.argv[4]) if len(sys.argv) > 4 else World(n, preset)
day = int(round(86400 / w.dt)); y0 = int(round(float(w.time[0]) / 86400 / 365))
if done and done[-1]['year'] > y0:                                   # (years logged after the last save are run again)
    done = [d for d in done if d['year'] <= y0]; open(log, 'w').write(''.join(json.dumps(d) + '\n' for d in done))
g = w.grid; land = w.land.get() > .5; la = np.degrees(g.lat); A = cp.asarray(g.areaCell); At = float(A.sum()); As = A * cp.asarray(~land)
rc = w.sea.cfg['rho'] * w.sea.cfg['cw']; wet = cp.asarray(~land)[None]
north, south = As * cp.asarray(la > 0), As * cp.asarray(la < 0)


def heat():
    """The sea's heat content over the planet's area (J/m2): all of it, and over 700 m."""
    h, T = w.sea.h * wet, w.sea.T - 273.15; top = cp.cumsum(h, 0) - h
    return float((h * T * A).sum()) * rc / At, float((cp.clip(700 - top, 0, h) * T * A).sum()) * rc / At


Q0 = heat(); t0 = time.time()
for y in range(y0, years):
    acc = cp.zeros(5); ice = []
    for d in range(365):
        for _ in range(4):
            w.step(day // 4); p = w.physics
            acc += cp.stack([(w.Ts * A).sum() / At, (w.sea.T[0] * As).sum() / As.sum(), ((p.sw_abs - p.olr) * A).sum() / At, (p.rain * A).sum() / At * 86400, (p.olr * A).sum() / At])
        if d % 5 == 0:
            c = w.ice > 1; ice.append(cp.stack([(c * north).sum(), (c * south).sum()]) / 1e12)
    m = (acc / 1460).get(); I = cp.stack(ice).get(); Q1 = heat(); s = 365 * 86400
    r = dict(year=y + 1, T_surface=m[0], T_sea=m[1], net_toa=m[2], olr=m[4], ocean_uptake=(Q1[0] - Q0[0]) / s, ocean_uptake_700m=(Q1[1] - Q0[1]) / s, rain=m[3],
             ice_north=[I[:, 0].max(), I[:, 0].min()], ice_south=[I[:, 1].max(), I[:, 1].min()], minutes=(time.time() - t0) / 60)
    r = {k: [round(float(x), 2) for x in v] if isinstance(v, list) else round(float(v), 3) if k != 'year' else v for k, v in r.items()}
    print(json.dumps(r), flush=True); open(log, 'a').write(json.dumps(r) + '\n'); Q0 = Q1; t0 = time.time()
    if not np.isfinite(m).all():
        print('not finite: stopped'); break
    if (y + 1) % SAVE == 0 or y + 1 == years:
        w.save(state + '.new'); os.replace(state + '.new', state)
