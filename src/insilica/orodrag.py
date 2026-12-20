"""Gravity waves' drag on the air (kernels/drag.cu): the mountains' (V2-6b, SPEC #127; Lott & Miller 1997) and the waves not tied
to the ground (#128; Alexander & Dunkerton 1999, as GFDL's cg_drag)."""
import cupy as cp
import numpy as np

from .constants import GRAV, KAPPA, P0, R_PLANET
from .gpu import NULL, grid_dims

RD = 287.0


def east_north(pos):
    """Unit east and north vectors at points on the unit sphere (N, 3) each."""
    lon, lat = np.arctan2(pos[:, 1], pos[:, 0]), np.arcsin(np.clip(pos[:, 2], -1, 1))
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], 1)
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], 1)
    return east, north


def operators(g):
    """Perot's reconstruction of a cell's wind (east, north) from its edges' normal winds, as grid.trisk.cell_winds:
    (N, 6, 2) coefficients per edge slot; and each edge's normal (the direction of positive u) as (east, north) at its two cells,
    (E, 4)."""
    east, north = east_north(g.pos)
    ce = np.where(g.cellEdge >= 0, g.cellEdge, 0)
    c = np.where(g.cellEdge >= 0, g.cellSign * g.le[ce] * getattr(g, 'radius', R_PLANET), 0.0) / g.areaCell[:, None]
    d = g.xm[ce] - g.pos[:, None, :]
    op = np.stack([c * np.sum(d * east[:, None, :], 2), c * np.sum(d * north[:, None, :], 2)], 2)
    # the normal from the reconstruction itself: a uniform wind W at a cell gives u_e = W . n_e
    t = g.pos[g.eJ] - g.pos[g.eI]
    nrm = np.zeros((g.E, 4))
    for s, cell in ((0, g.eI), (2, g.eJ)):
        n = t - np.sum(t * g.pos[cell], 1)[:, None] * g.pos[cell]
        n /= np.linalg.norm(n, axis=1)[:, None]
        nrm[:, s], nrm[:, s + 1] = np.sum(n * east[cell], 1), np.sum(n * north[cell], 1)
    return op, nrm


class OroDrag:
    """sso: (mu, sigma, gamma, theta) per cell (cases.earth_sso); p: the air physics' settings (oro_g, oro_cd, oro_hnc, oro_ric)."""

    def __init__(self, dg, L, sso, p, dt):
        g, R = dg.host, dg.dtype
        op, nrm = operators(g)
        self.dg, self.L = dg, L
        self.op, self.nrm = cp.asarray(op.reshape(-1), dtype=R), cp.asarray(nrm.reshape(-1), dtype=R)
        self.sso = cp.asarray(np.stack([np.asarray(x, dtype=float) for x in sso]).reshape(-1), dtype=R)
        self.p = [p.get('grav', GRAV), P0, p.get('kappa', KAPPA), p.get('air_rd', RD), p['oro_g'], p['oro_cd'], p['oro_hnc'], p['oro_ric'], dt, 1.0]
        self.par = cp.asarray(self.p, dtype=R)
        self.beta, self.F = cp.zeros((L, g.N), dtype=R), cp.zeros((2 * L, g.N), dtype=R)
        self.k = {n: dg.kernel(n, 'drag.cu') for n in ('oro_cell', 'oro_edge')}

    def apply(self, h, theta, u, dt, diss):
        """One step's drag on the layers' winds u (in place); the kinetic energy removed is added to diss (J/m² per edge)."""
        g, i32, R = self.dg, np.int32, self.dg.dtype.type
        assert dt == self.p[8]
        self.k['oro_cell'](*grid_dims(g.N), (i32(g.N), i32(g.E), i32(self.L), h, theta, u, g.cellEdge, self.op, self.sso,
                                             self.par, self.beta, self.F))
        self.k['oro_edge'](*grid_dims(g.E), (i32(g.N), i32(g.E), i32(self.L), h, g.eI, g.eJ, self.nrm, self.beta, self.F,
                                             R(dt), u, diss))


class WaveDrag:
    """The gravity waves not tied to the ground (#128, #130); p: the air physics' settings (gw_bt, gw_cw, gw_lambda, gw_psrc, gw_cmax,
    gw_dc)."""

    def __init__(self, dg, L, p, dt):
        g, R = dg.host, dg.dtype
        op, nrm = operators(g)
        self.dg, self.L, self.dt = dg, L, dt
        self.op, self.nrm = cp.asarray(op.reshape(-1), dtype=R), cp.asarray(nrm.reshape(-1), dtype=R)
        self.lat = cp.asarray(np.degrees(g.lat), dtype=R)
        self.par = cp.asarray([p.get('grav', GRAV), P0, p.get('kappa', KAPPA), p.get('air_rd', RD), p['gw_bt'], p['gw_cw'], 2 * np.pi / p['gw_lambda'], p['gw_psrc'],
                               p['gw_cmax'], p['gw_dc'], dt, p.get('gw_conv', 0.0),
                               p.get('gw_kel', 0.0), p.get('kel_c', 25.0), p.get('kel_cw', 10.0), p.get('kel_lat', 10.0), p.get('gw_thin', 0.0)], dtype=R)
        # (V2-7, #233) gw_kel: the Kelvin waves' flux (Pa) where convection is at its planetary mean; kel_c, kel_cw their phase
        # speeds' centre and half-width (m/s); kel_lat their equatorial trapping (degrees)
        self.F, self.zero = cp.zeros((2 * L, g.N), dtype=R), cp.zeros((L, g.N), dtype=R)
        self.k = {n: dg.kernel(n, 'drag.cu', ('-DGWTHIN',) if p.get('gw_thin', 0.0) > 0 else ()) for n in ('gw_cell', 'oro_edge', 'gw_mean')}   # (#454: compiled only when on)
        self.conv = None                                       # (#188) the column's convective rain, when gw_conv > 0
        if p.get('gw_conv', 0.0) > 0 or p.get('gw_kel', 0.0) > 0:
            self.cmean = cp.zeros(1, dtype=R)

    def apply(self, h, theta, u, dt, diss):
        """One step's wave forcing on u (in place); the kinetic energy it removed (negative: gave) is added to diss."""
        g, i32, R = self.dg, np.int32, self.dg.dtype.type
        assert dt == self.dt
        if self.conv is not None:
            self.k['gw_mean']((1,), (256,), (i32(g.N), self.conv, g.areaCell, self.cmean))
        self.k['gw_cell'](*grid_dims(g.N), (i32(g.N), i32(g.E), i32(self.L), h, theta, u, g.cellEdge, self.op, self.lat, self.par,
                                            self.conv if self.conv is not None else NULL, self.cmean if self.conv is not None else NULL,
                                            self.F))
        self.k['oro_edge'](*grid_dims(g.E), (i32(g.N), i32(g.E), i32(self.L), h, g.eI, g.eJ, self.nrm, self.zero, self.F,
                                             R(dt), u, diss))


class EmptyBrake:
    """(V2-7, #245) The empty-cell brake (drag.cu brake_edge): an edge wind out of a nearly empty cell into a full one relaxes over
    tau toward the full cell's wind; the kinetic energy changed is added to diss (J/m² per edge)."""

    def __init__(self, dg, L, floor, thin, tau):
        g, R = dg.host, dg.dtype
        op, nrm = operators(g)
        self.dg, self.L, self.floor, self.thin, self.tau = dg, L, floor, thin, tau
        self.op, self.nrm = cp.asarray(op.reshape(-1), dtype=R), cp.asarray(nrm.reshape(-1), dtype=R)
        self.W = cp.zeros((2 * L, g.N), dtype=R)
        self.k = {n: dg.kernel(n, 'drag.cu') for n in ('brake_cell', 'brake_edge')}

    def apply(self, h, u, dt, diss):
        g, i32, R = self.dg, np.int32, self.dg.dtype.type
        self.k['brake_cell'](*grid_dims(g.N), (i32(g.N), i32(self.L), u, g.cellEdge, self.op, i32(g.E), self.W))
        self.k['brake_edge'](*grid_dims(g.E), (i32(g.N), i32(g.E), i32(self.L), h, g.eI, g.eJ, self.nrm, self.W, R(self.floor),
                                               R(self.thin), R(self.tau), R(dt), u, diss))


class EddyLid:
    """(#511) The lid's damping on the eddies only (top_mode 1): each step the top ntop layers' zonally symmetric wind, U(lat) east and V(lat)
    north, is fitted to their edge winds by area-weighted least squares in nbin latitude bands; the edge winds relax over tau toward it
    (drag.cu top_eddy), the kinetic energy removed to diss. The waves are absorbed; the zonal-mean flow keeps its momentum."""

    def __init__(self, dg, grid, tau, ntop, nbin=60):
        from .cases import edge_east_north
        lat, _, en, nn = edge_east_north(grid)
        b = np.clip(((lat + np.pi / 2) / np.pi * nbin).astype(int), 0, nbin - 1)
        w = grid.le * grid.de
        sxx, sxy, syy = (np.bincount(b, weights=w * x, minlength=nbin) for x in (en * en, en * nn, nn * nn))
        det = np.maximum(sxx * syy - sxy * sxy, 1e-30)
        R = dg.dtype
        self.ixx, self.ixy, self.iyy = (cp.asarray(x, dtype=R) for x in (syy / det, -sxy / det, sxx / det))
        self.b, self.ex, self.ey = cp.asarray(b), cp.asarray(en, dtype=R), cp.asarray(nn, dtype=R)
        self.wx, self.wy = cp.asarray(w * en, dtype=R), cp.asarray(w * nn, dtype=R)
        self.dg, self.tau, self.nt, self.nbin = dg, float(tau), int(ntop), int(nbin)
        order = np.argsort(b, kind='stable')
        self.off = cp.asarray(np.concatenate([[0], np.cumsum(np.bincount(b, minlength=nbin))]).astype(np.int32))
        self.idx = cp.asarray(order.astype(np.int32)); self.bi = cp.asarray(b.astype(np.int32))
        self.UV = cp.zeros(2 * self.nt * nbin, dtype=R)
        self.k = dg.kernel('top_eddy', 'drag.cu'); self.kf = dg.kernel('eddy_fit', 'drag.cu')

    def apply(self, h, u, dt, diss):
        g, i32, R = self.dg, np.int32, self.dg.dtype.type
        n = self.nt * self.nbin
        self.kf(((n + 63) // 64,), (64,), (i32(self.nbin), i32(self.nt), i32(g.E), self.off, self.idx, self.wx, self.wy, self.ixx, self.ixy,
                                            self.iyy, u, self.UV))
        self.k(*grid_dims(g.E), (i32(g.N), i32(g.E), i32(self.nt), i32(self.nbin), h, g.eI, g.eJ, R(self.tau), R(dt), u, self.bi, self.ex,
                                 self.ey, self.UV, diss))
