"""Hybrid air layers (V2-7 H1, SPEC #349; docs/v2-7-hybrid-plan.md): the bottom n layers follow the terrain, holding fixed shares
`frac` (top to bottom, summing to 1) of the column's lowest `top` of its mass; the theta layers above keep their theta* edges. After
each step `remap` moves the air across the terrain-following interfaces and the zone's top so the shares hold again (kernels/hybrid.cu),
then `Layers.exchange` moves its mass and momentum."""
import cupy as cp
import numpy as np

from .constants import P0
from .gpu import NULL, grid_dims


class Hybrid:
    def __init__(self, dg, L, n, top, frac, floor, grav, cp_air, kappa):
        frac = np.asarray(frac, dtype=float)
        assert 1 <= n < L and len(frac) == n and abs(frac.sum() - 1) < 1e-12 and 0 < top < 1
        self.dg, self.L, self.n, self.top = dg, L, int(n), float(top)
        self.frac = cp.asarray(frac)
        self.floor, self.grav, self.cp, self.kappa = float(floor), float(grav), float(cp_air), float(kappa)
        self.wx = cp.zeros((max(L - 1, 1), dg.N))
        self.k = dg.kernel('hyb_remap', 'hybrid.cu')
        self.efix = 1
        self.stars = None                             # (the interfaces' theta*, from the top: where the zone's surplus belongs)
        self.plm = 1                                  # (#351) the slabs on the donors' limited linear profiles (0: upwind)
        self.relax = 1.0                              # (the share of the way back to the shares each step; 1: all)

    def remap(self, h, theta, q=None, cw=None):
        """Theta, vapor and cloud water moved (in place); self.wx the mass moved up across each interface, for Layers.exchange."""
        g, i32, R = self.dg, np.int32, self.dg.dtype.type
        self.k(*grid_dims(g.N), (i32(g.N), i32(self.L), i32(self.n), R(self.top), self.frac, R(self.floor), R(self.grav), R(self.cp),
                                 R(self.kappa), R(P0), h, theta, q if q is not None else NULL, cw if cw is not None else NULL,
                                 self.wx, i32(self.efix), R(self.relax), self.stars if self.stars is not None else NULL, i32(self.plm)))


def split(h, theta, n, top, frac, q=None, u=None, eI=None):
    """A layered start (h (L, N) mass per area top to bottom, theta, optional q (L, N) and edge winds u (L, E) with the edges' first cells
    eI) made hybrid: the column's lowest `top` of its mass sliced into n terrain-following layers by `frac` (top to bottom), each taking
    the mass-weighted theta and q of the air it holds (and the wind of the layer holding its middle); the layers above keep what lies
    above the zone (a layer wholly in it kept at zero mass, to be floored by the caller). Returns h, theta, q, u with L + n layers."""
    L, N = h.shape
    p = np.vstack([np.zeros((1, N)), np.cumsum(h, 0)])            # (the layers' edges in mass from the top)
    M = p[-1]
    zt = M * (1 - top)                                            # (the zone's top)
    edges = [zt]
    for f in frac:
        edges.append(edges[-1] + f * top * M)
    edges[-1] = M
    def take(a, b, x):                                             # the mass and x-content of the column between a and b
        mass, cont = np.zeros(N), np.zeros(N)
        for k in range(L):
            o = np.clip(np.minimum(p[k + 1], b) - np.maximum(p[k], a), 0, None)
            mass += o; cont += o * x[k]
        return mass, cont
    hn, tn, qn, mid = [], [], [], []
    for k in range(L):                                             # the layers above the zone
        o = np.clip(np.minimum(p[k + 1], zt) - p[k], 0, None)
        hn.append(o); tn.append(theta[k]); qn.append(q[k] if q is not None else np.zeros(N))
    for j in range(n):
        a, b = edges[j], edges[j + 1]
        m_, ct = take(a, b, theta)
        hn.append(m_); tn.append(ct / np.maximum(m_, 1e-30))
        if q is not None:
            _, cq = take(a, b, q); qn.append(cq / np.maximum(m_, 1e-30))
        else:
            qn.append(np.zeros(N))
        mid.append(0.5 * (a + b))
    un = None
    if u is not None:
        un = [u[k] for k in range(L)]
        for j in range(n):
            src = np.zeros(N, dtype=int)
            for k in range(L):
                src = np.where((p[k] <= mid[j]) & (mid[j] < p[k + 1]), k, src)
            un.append(u[src[eI], np.arange(u.shape[1])])
        un = np.stack(un)
    return np.stack(hn), np.stack(tn), np.stack(qn), un
