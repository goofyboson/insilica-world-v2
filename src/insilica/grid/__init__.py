"""The planet's mesh: icosahedral Voronoi cells (Lloyd/SCVT) with TRiSK C-grid geometry, built once per level n
and cached on disk (`cache/grids/`, keyed by n, the cell order, the smoothing rule and GRID_VERSION).

GRID_VERSION is bumped by hand whenever a change alters the grids' numbers (SPEC §9 #31); comments and refactors
that leave the numbers alone keep the cache. Test GRID rebuilds n = 4 from scratch and requires it to equal the
cached copy bit for bit, which catches a forgotten bump.

Smoothing (SPEC §9 #30): the engine's grids iterate Lloyd to its tolerance (lloyd='converged'); lloyd='v1' keeps v1's
400-iteration rule for the grids compared with v1's own.

Cell order (SPEC §9 #19): grids are built in v1's numbering ('v1') and then, by default, renumbered along a
space-filling curve for memory locality ('hilbert' or 'morton'); a renumbered grid keeps `perm` (its cell k is
v1-order cell perm[k]). Edges follow by their lower cell, vertices by first appearance."""
import os
import time
from pathlib import Path

import numpy as np

from .icosa import build_grid, hilbert_order, morton_order, reorder
from .trisk import build_trisk

_HERE = Path(__file__).resolve().parent
REPO = _HERE.parents[2]
CACHE_DIR = Path(os.environ.get('INSILICA_CACHE', REPO / 'cache'))
GPU_LLOYD_FROM_N = 6          # n ≥ 6 run the Lloyd iteration on the GPU (CuPy); results differ only by rounding
ORDERS = {'hilbert': hilbert_order, 'morton': morton_order}
LLOYD = {'converged': 200000, 'v1': 400}        # iteration caps; both stop at the 1e-11 rad tolerance
DEFAULT_ORDER = 'hilbert'
ICOSA_KEYS = ('n', 'N', 'pos', 'lat', 'lon', 'area', 'east', 'north', 'nbr', 'deg', 'dist', 'edgeLen', 'edgeDir', 'corners',
              'totalArea', 'lloydIters', 'lloydMoved')


GRID_VERSION = 1

LENGTHS, AREAS = ('de', 'dist', 'edgeLen', 'le'), ('area', 'areaCell', 'areaV', 'kite', 'totalArea')


def for_planet(g, radius, omega, grav):
    """The grid on a planet of this radius (m) and rotation (rad/s) (V2-6e, #186): lengths and areas scaled from the cached
    Earth-sized grid, the Coriolis parameter from the rotation; it carries radius, omega and grav for the presets' builders.
    Earth's own returns the cached grid itself."""
    from ..constants import GRAV, OMEGA, R_PLANET
    if radius == R_PLANET and omega == OMEGA and grav == GRAV:
        return g
    a, s = g.arrays(), radius / R_PLANET
    for k in LENGTHS:
        a[k] = a[k] * s
    for k in AREAS:
        a[k] = a[k] * s * s
    a['fV'] = a['fV'] * (omega / OMEGA)
    a.update(radius=float(radius), omega=float(omega), grav=float(grav))
    return Grid(a)


def turned(g, angle, lon=0.0):
    """(#562) The grid turned by `angle` degrees under the planet's axis, about the equator's point at longitude `lon`: a copy with every
    position and direction turned, its latitudes, longitudes and Coriolis parameter from where the cells now lie, its lengths, areas and
    weights the same. The icosahedral grid has a pentagon on each pole, whose five-fold pattern pushes zonal wavenumber 5 in a polar jet."""
    a = {k: np.array(v) for k, v in g.arrays().items()}
    t, o = np.radians(angle), np.radians(lon)
    k = np.array([np.cos(o), np.sin(o), 0.0])
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
    for q in ('pos', 'corners', 'vPos', 'xe', 'xm', 'ne', 'edgeDir'):
        a[q] = a[q] @ R.T
    x = a['pos']
    a['lat'], a['lon'] = np.arcsin(np.clip(x[:, 2], -1, 1)), np.arctan2(x[:, 1], x[:, 0])
    s, c, sp, cp_ = np.sin(a['lon']), np.cos(a['lon']), np.sin(a['lat']), np.cos(a['lat'])
    a['east'], a['north'] = np.stack([-s, c, 0 * s], 1), np.stack([-sp * c, -sp * s, cp_], 1)
    a['fV'] = 2 * planet_of(g)[1] * a['vPos'][:, 2]
    if hasattr(g, 'radius'):
        a.update(radius=g.radius, omega=g.omega, grav=g.grav)
    return Grid(a)


def planet_of(g):
    """(radius, omega, grav) of the planet a grid is on."""
    from ..constants import GRAV, OMEGA, R_PLANET
    return getattr(g, 'radius', R_PLANET), getattr(g, 'omega', OMEGA), getattr(g, 'grav', GRAV)


def generator_hash():
    """The grids' cache key and save-file stamp: the hand-maintained GRID_VERSION (not a hash of the source)."""
    return f'g{GRID_VERSION}'


class Grid:
    """Host (NumPy) copy of one mesh level. Attributes are v1's array names (pos, area, nbr, eI, …, plus the
    TRiSK arrays cellEdge, ev1, le, w, …); see icosa.py and trisk.py."""

    def __init__(self, arrays):
        self._keys = sorted(arrays)
        for k, v in arrays.items():
            setattr(self, k, v)
        self.n, self.N, self.E, self.NV = int(self.n), int(self.N), int(self.E), int(self.NV)
        self.order = str(arrays.get('order', 'v1'))
        self.lloyd = str(arrays.get('lloyd', 'v1'))

    def arrays(self):
        return {k: getattr(self, k) for k in self._keys}

    def __repr__(self):
        return f'Grid(n={self.n}, N={self.N}, E={self.E}, NV={self.NV}, order={self.order})'


def make(n, xp=None, order=None, lloyd='converged'):
    """Build level n from scratch (no cache), in v1's numbering or renumbered. Returns (Grid, seconds). A renumbered
    grid starts from the (cached) v1-numbered grid with the same smoothing, so Lloyd runs once per level."""
    order = DEFAULT_ORDER if order is None else order
    t0 = time.perf_counter()
    if order != 'v1':
        base = get(n, order='v1', lloyd=lloyd)
        g = reorder({k: getattr(base, k) for k in ICOSA_KEYS}, ORDERS[order](base.pos))
    else:
        if xp is None:
            if n >= GPU_LLOYD_FROM_N:
                import cupy as xp
            else:
                xp = np
        g = build_grid(n, xp=xp, max_iters=LLOYD[lloyd])
    g.update(build_trisk(g))
    g['order'], g['lloyd'] = order, lloyd
    return Grid(g), time.perf_counter() - t0


_mem = {}


def get(n, use_cache=True, order=None, lloyd='converged'):
    """Level n, from memory, the disk cache, or built (and then cached)."""
    order = DEFAULT_ORDER if order is None else order
    key = (n, order, lloyd)
    if key in _mem:
        return _mem[key]
    f = CACHE_DIR / 'grids' / f'n{n}-{order}-{lloyd}-{generator_hash()}.npz'
    if use_cache and f.exists():
        with np.load(f) as z:
            g = Grid({k: (z[k][()] if z[k].ndim == 0 else z[k]) for k in z.files})
    else:
        g, _ = make(n, order=order, lloyd=lloyd)
        if use_cache:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(f'.{os.getpid()}.tmp.npz')
            np.savez(tmp, **g.arrays())
            os.replace(tmp, f)
    _mem[key] = g
    return g
