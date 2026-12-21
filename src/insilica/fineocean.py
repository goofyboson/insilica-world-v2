"""(V2-7c, #518) The ocean on a finer grid than the air's (kernels/fine.cu).

At n = 4 (~480 km cells) the ocean's boundary currents and the Antarctic Circumpolar Current are a few cells wide: the coupled Southern
Ocean ran 4-7 K warm on 1.1-1.6 PW of poleward heat transport across 50-60 S (observed ~0.5 at 40 S, ~0 by 60 S; #515), and n = 5
halved it. The ocean's step is 2-6% of the run's time, so the ocean alone can be finer: `fine_n` in the ocean's settings (0: off).

The air's grid keeps an Ocean (the "shell"): the air's surface (layer 0's temperature, its heat capacity, the sea ice, the current
under the wind) and the land's columns. Under it a full Ocean on the fine grid, its coasts the shell's (a fine cell is sea where
its parent, the air cell it lies in, is), its sea floor, walls and barriers its own. Every air step, after the column physics:
each child's layer 0 takes its parent's change of temperature (the shell's capacity being its children's, the heat is exact),
the fine ocean's mixed layer spreads it (ocn_hspread) and takes the fresh water (each parent's total kept), and the shell's
surface becomes its children's capacity-weighted mean again. The wind's impulse the shell's mixed layer took in couple_stress
goes to the fine ocean's layer 0, interpolated smoothly between the shell's cells (a field constant per air cell would put
spurious curl, and Ekman pumping, on every air cell's edge), and the kinetic energy the fine ocean's stirring removes goes to
the air's heat as the shell's own does. On the ocean's step the fine ocean moves and mixes, and the shell's current under the
wind (the wind's drag and the sea ice's drift see it) becomes the fine ocean's surface current, averaged up.
"""
import numpy as np
import cupy as cp

from .gpu import DeviceGrid, NULL, grid_dims


def _xyz(g):
    return np.stack([np.cos(g.lat) * np.cos(g.lon), np.cos(g.lat) * np.sin(g.lon), np.sin(g.lat)], 1)


def parents(g4, g5):
    """Each fine cell's parent: the air cell whose centre is nearest."""
    X4 = cp.asarray(_xyz(g4))
    x5 = _xyz(g5)
    return np.concatenate([cp.asnumpy(cp.argmax(cp.asarray(x5[a:a + 4096]) @ X4.T, axis=1)) for a in range(0, g5.N, 4096)]).astype(np.int64)


def csr(keys, n):
    """Members per key 0 … n−1 in a fixed order: (start (n+1,), order)."""
    order = np.argsort(keys, kind='stable')
    start = np.searchsorted(keys[order], np.arange(n + 1))
    return start.astype(np.int32), order


def lsq_recon(g, wall):
    """(N, 6, 3): a cell's vector from its open edges' normal components by least squares (tangent to the sphere)."""
    R = np.zeros((g.N, 6, 3))
    ne, pos = g.ne, g.pos
    for i in range(g.N):
        es = [(m, e) for m, e in enumerate(g.cellEdge[i]) if e >= 0 and (wall is None or wall[e] > 0)]
        if len(es) < 2:
            continue
        Nm = np.array([ne[e] for _, e in es])
        M = Nm.T @ Nm + np.outer(pos[i], pos[i])
        Mi = np.linalg.inv(M)
        for k, (m, e) in enumerate(es):
            R[i, m] = Mi @ Nm[k]
    return R


def perot_recon(g):
    """(N, 6, 3): Perot's rebuild (trisk.cell_winds) as coefficients on the edges' normal winds, projected onto the tangent plane."""
    from .constants import R_PLANET
    rad = getattr(g, 'radius', R_PLANET)
    R = np.zeros((g.N, 6, 3))
    for m in range(6):
        e = g.cellEdge[:, m]
        ok = e >= 0
        ee = np.where(ok, e, 0)
        v = (g.cellSign[:, m] * g.le[ee] * rad)[:, None] * (g.xm[ee] - g.pos) / g.areaCell[:, None]
        v = v - np.sum(v * g.pos, axis=1)[:, None] * g.pos
        R[:, m] = np.where(ok[:, None], v, 0.0)
    return R


class FineOcean:
    def __init__(self, w, shell, n, rough=None, nbot=None):
        from . import grid as gridmod
        from .ocean import Ocean
        assert shell.land is not None and shell.c_deep == 0 and shell.K, 'the fine ocean (#518) is built for the hybrid ocean under land'
        assert shell.cfg['ek_depth'] <= 0 and not shell.cfg['iso_T'] or True
        self.w, self.shell = w, shell
        g4, dg4 = w.grid, w.dg
        g5 = gridmod.for_planet(gridmod.get(n), **w.planet)
        self.g5, self.dg5 = g5, DeviceGrid(g5)
        dg5 = self.dg5
        land4 = shell.land.get()
        par = parents(g4, g5)
        land5 = land4[par]
        start, order = csr(par, g4.N)
        cnt = np.diff(start)
        assert np.all(cnt[land4 < 0.5] > 0), 'an air sea cell with no fine cell in it'
        cfg5 = dict(shell.cfg)
        cfg5.pop('fine_n', None)
        T0 = shell.T[0].get()[par]
        self.o = Ocean(dg5, cfg5, Tsurf=T0, land=land5, c_land=shell.c_land, c_deep=0.0, grav=shell.grav, day_s=shell.day_s, soil=None)
        o = self.o
        A4, A5 = g4.areaCell, g5.areaCell
        csum = np.zeros(g4.N)
        np.add.at(csum, par, A5)
        r4 = np.where(csum > 0, A4 / np.maximum(csum, 1e-300), 1.0)
        D = lambda a, t=float: cp.asarray(np.ascontiguousarray(a, dtype=np.float64 if t is float else np.int32))
        self.par, self.land5, self.start, self.mem = D(par, int), D(land5), D(start, int), D(order, int)
        self.r4, self.A4, self.A5 = D(r4), D(A4), D(A5)
        # the fine edges' l d to each parent of their two cells, half each (the fine stirring's energy up)
        e5 = np.arange(g5.E)
        keys = np.concatenate([par[g5.eI], par[g5.eJ]])
        eds = np.concatenate([e5, e5])
        lw = np.concatenate([0.5 * g5.le * g5.de] * 2)
        s2, o2 = csr(keys, g4.N)
        self.dstart, self.dlist, self.dlw = D(s2, int), D(eds[o2], int), D(lw[o2] / A4[keys[o2]])
        self.nE = D((g4.cellEdge >= 0).sum(1), int)
        # the shell's impulse: per cell from its open edges; to the fine edges, Gaussian weights over the sea parents near each edge
        wall4 = shell.core.wall.get() if shell.core.wall is not None else None
        self.R4 = D(lsq_recon(g4, wall4))
        self.R5 = D(perot_recon(g5))
        K = 8
        sig = 0.6 * float(np.mean(g4.de))
        rad = getattr(g4, 'radius', 6.371e6)
        nb = [set([i]) | set(int(c) for c in g4.nbr[i][:g4.deg[i]]) for i in range(g4.N)]
        idx = -np.ones((g5.E, K), np.int64)
        wt = np.zeros((g5.E, K))
        xm5 = g5.xm
        for e in range(g5.E):
            cand = sorted(nb[par[g5.eI[e]]] | nb[par[g5.eJ[e]]])
            cand = [c for c in cand if land4[c] < 0.5]
            if not cand:
                continue
            d = np.arccos(np.clip(g4.pos[cand] @ xm5[e], -1, 1)) * rad
            ww = np.exp(-(d / sig) ** 2)
            top = np.argsort(-ww)[:K]
            idx[e, :len(top)] = np.array(cand)[top]
            wt[e, :len(top)] = ww[top] / ww[top].sum()
        self.K, self.widx, self.wwt = K, D(idx, int), D(wt)
        self.ne4, self.ne5 = D(g4.ne), D(g5.ne)
        z = lambda n_: cp.zeros(n_)
        self.u0b, self.s4, self.V4, self.V5 = z(g4.E), z(g4.E), z(3 * g4.N), z(3 * g5.N)
        self.diss5, self.Ec = z(g5.E), z(g4.N)
        self.T0m4, self.T4s = z(g4.N), z(g4.N)
        self.ev5, self.rn5, self.ice5, self.ip5, self.mo5 = z(g5.N), z(g5.N), z(g5.N), z(g5.N), z(g5.N)
        self.k = {nm: dg5.kernel(nm, 'fine.cu') for nm in ('fo_ext', 'fo_heat', 'fo_fresh', 'fo_fresh_shell', 'fo_sync', 'fo_impulse', 'fo_recon',
                                                          'fo_stress', 'fo_diss_cell', 'fo_diss_edge', 'fo_vec_up', 'fo_edge')}
        self.N4, self.E4, self.N5, self.E5 = g4.N, g4.E, g5.N, g5.E

    # ---- every air step ----
    def couple(self, air_h, air_u, c, dt, cd):
        s, o, i32, R = self.shell, self.o, np.int32, self.dg5.dtype.type
        dg4 = self.w.dg
        cp.copyto(self.u0b, s.u[0])
        s.k['couple_stress'](*grid_dims(self.E4), (i32(self.N4), i32(self.E4), i32(air_h.shape[0]), air_h, air_u, s.h, s.u, dg4.eI, dg4.eJ,
                                                   R(c), R(s.cfg['rho']), R(dt), s.diss, s.tau_acc, s.core.wall if s.core.wall is not None else NULL,
                                                   R(s.cfg['land_drag']), cd if cd is not None else NULL))
        self.k['fo_impulse'](*grid_dims(self.E4), (i32(self.N4), i32(self.E4), dg4.eI, dg4.eJ, s.h, s.u, self.u0b, R(s.cfg['rho']), self.s4))
        self.k['fo_recon'](*grid_dims(self.N4), (i32(self.N4), dg4.cellEdge, self.R4, self.s4, self.V4))
        d5 = self.dg5
        self.k['fo_stress'](*grid_dims(self.E5), (i32(self.N5), i32(self.E5), i32(self.K), self.widx, self.wwt, self.V4, self.ne5, d5.eI, d5.eJ,
                                                  o.h, o.u, o.core.wall if o.core.wall is not None else NULL, R(o.cfg['rho']),
                                                  R(dt), o.tau_acc))
        self.diss5.fill(0)
        o.k['ocn_umix'](*grid_dims(self.E5), (i32(self.N5), i32(self.E5), i32(o.L), o.h, o.u, o.hml, d5.eI, d5.eJ,
                                              o.core.wall if o.core.wall is not None else NULL, R(o.cfg['rho']), self.diss5))
        self.k['fo_diss_cell'](*grid_dims(self.N4), (i32(self.N4), self.dstart, self.dlist, self.dlw, self.diss5, self.Ec))
        # (dlw holds l d / 2 over the parent's area: Ec is J/m^2; back to J for the edges)
        cp.multiply(self.Ec, self.A4, out=self.Ec)
        self.k['fo_diss_edge'](*grid_dims(self.E4), (i32(self.E4), dg4.eI, dg4.eJ, self.nE, dg4.le, dg4.de, self.Ec, s.diss))

    def mark_T(self):
        s, o, i32 = self.shell, self.o, np.int32
        self.k['fo_ext'](*grid_dims(self.N5), (i32(self.N5), self.par, self.land5, s.T[0], self.T4s, o.T[0]))
        cp.copyto(self.T0m4, s.T[0])

    def accumulate(self, dt, evap, rain, ice, mouth):
        if evap is not None:
            self.fresh(dt, evap, rain, ice, mouth)
        self.heat_in(dt)

    def fresh(self, dt, evap, rain, ice, mouth):
        s, o, i32, R = self.shell, self.o, np.int32, self.dg5.dtype.type
        c = o.cfg
        if True:
            self.k['fo_fresh'](*grid_dims(self.N5), (i32(self.N5), self.par, self.land5, self.r4, evap, rain, ice, s.ice_prev,
                                                     mouth if mouth is not None else NULL, self.ev5, self.rn5, self.ice5, self.ip5, self.mo5))
            self.k['fo_fresh_shell'](*grid_dims(self.N4), (i32(self.N4), s.land, ice, s.ice_prev, mouth if mouth is not None else NULL))
            o.k['ocn_fresh'](*grid_dims(self.N5), (i32(self.N5), o.h, o.S, self.ev5, self.rn5, self.ice5, self.ip5, R(c['S_ref']),
                                                   R(c['rho']), R(dt), o.fw_acc, o.land, self.mo5 if mouth is not None else NULL, R(c['fw_local']),
                                                   o.h, o.M, self.dg5.areaCell, R(c['fw_floor'])))

    def heat_in(self, dt):
        s, o, i32, R = self.shell, self.o, np.int32, self.dg5.dtype.type
        c = o.cfg
        self.k['fo_heat'](*grid_dims(self.N5), (i32(self.N5), self.par, self.land5, s.T[0], self.T0m4, o.T[0], o.T0m, s.qocean, s.qsw, o.qocean, o.qsw))
        o.k['ocn_hspread'](*grid_dims(self.N5), (i32(self.N5), i32(o.L), o.h, o.T, o.T0m, o.hml, o.cap, o.qocean, o.qsw, R(c['rho'] * c['cw']),
                                                 R(c['sw_R']), R(c['sw_z1']), R(c['sw_z2']), R(dt), o.q_acc, o.sun_acc, o.land))
        self.sync()

    def sync(self):
        s, o, i32 = self.shell, self.o, np.int32
        self.k['fo_sync'](*grid_dims(self.N4), (i32(self.N4), self.start, self.mem, self.A5, self.A4, o.cap, o.T[0], s.land, s.T[0], self.T4s, s.cap))

    # ---- the ocean's step ----
    def step(self, mix):
        s, o, i32 = self.shell, self.o, np.int32
        o.step(mix=mix)
        self.sync()
        d5, dg4 = self.dg5, self.w.dg
        self.k['fo_recon'](*grid_dims(self.N5), (i32(self.N5), d5.cellEdge, self.R5, o.u[0], self.V5))
        self.k['fo_vec_up'](*grid_dims(self.N4), (i32(self.N4), self.start, self.mem, self.A5, self.V5, self.V4))
        self.k['fo_edge'](*grid_dims(self.E4), (i32(self.E4), dg4.eI, dg4.eJ, self.ne4, self.V4, s.core.wall if s.core.wall is not None else NULL, s.u[0]))

    def heat(self):
        o = self.o
        A = cp.asarray(self.g5.areaCell)
        rc = o.cfg['rho'] * o.cfg['cw']
        return float(cp.sum(A * (1 - o.land) * rc * cp.sum(o.h * (o.T - 273.15), axis=0)))

    def salt(self):
        o = self.o
        A = cp.asarray(self.g5.areaCell) * (1 - o.land)
        return float(cp.sum(A * cp.sum(o.h * o.S, axis=0))) * o.cfg['rho'] / 1000.0
