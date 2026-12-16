"""Water moving over and through the land (stage V2-4b, decision #85): surface flow toward lower water surfaces at a set
speed, whatever the grid, lakes where it collects, seepage between soils, and the water reaching the sea. The columns' side
(rain on the pond, soaking in, springs, evaporation, freezing) is in the air column; see kernels/land.cu for the rules."""
import numpy as np
import cupy as cp

from .gpu import NULL, grid_dims

RIVER_SPEED = 1.0     # m/s
K_SEEP = 2.0e4 / 3600.0    # m²/s, v1's K_SEEP (2e4 m² per hour's tick)
RHO_W = 1000.0        # kg/m³
GLEN_A = 1.0e-16 / (365.0 * 86400.0)    # Pa⁻³ s⁻¹, Glen's flow law at about −10 °C, everywhere (#86)
GRAV = 9.81           # m/s²


def fill_pits(b, land, nbr, deg, eps=0.01):
    """(V2-7c, #481) The terrain the water flows over, hydrologically conditioned: every land cell's height raised to the lowest
    level from which it drains to the sea (priority flood from the sea cells, Barnes et al. 2014), each step down the drainage
    path at least eps (m). At n = 4 the coarse terrain makes pits of flat basins (the Congo, the Amazon, the Sudd, Chad), and the
    routing filled each to its spill level: 52 m of water over the Congo's cell, 36,000 km^3 in all, each full cell evaporating at
    the potential rate. Host arrays: b (m), land (0/1), nbr (N, 6) neighbours, deg their counts; returns the filled heights."""
    import heapq
    b, land = np.asarray(b, dtype=float), np.asarray(land) > 0.5
    out, done, heap = b.copy(), ~land, []
    for i in np.where(~land)[0]:
        for j in nbr[i][:deg[i]]:
            if land[j] and not done[j]:
                done[j] = True
                heapq.heappush(heap, (b[j], j))
    while heap:
        h, i = heapq.heappop(heap)
        out[i] = h
        for j in nbr[i][:deg[i]]:
            if not done[j]:
                done[j] = True
                heapq.heappush(heap, (max(b[j], h + eps), j))
    return out


class LandWater:
    def __init__(self, dg, b, land, soilcap, pond, soil, ice, rho_ice=917.0, uflow=RIVER_SPEED, kseep=K_SEEP, grav=GRAV, bw=None):
        """b, land, soilcap: terrain (m), mask and capacity; pond, soil, ice: the world's buffers (kg/m²), changed in place."""
        self.dg, self.b, self.land, self.soilcap = dg, b, land, soilcap
        self.bw = b if bw is None else bw                 # (#481) the water's terrain (route_fill: pits filled); the ice's stays b
        self.pond, self.soil, self.ice = pond, soil, ice
        self.rho_ice, self.uflow, self.kseep = rho_ice, uflow, kseep
        N = dg.N
        z = lambda: cp.zeros(N)
        self.mouth = z()                                  # kg/m² of the sea cell, waiting for the ocean
        self.z, self.zt, self.sp, self.ss, self.pond1, self.soil1 = z(), z(), z(), z(), z(), z()
        self.s, self.g2, self.si, self.ice1, self.calved = z(), z(), z(), z(), z()    # calved: ice given to each sea cell, summed (kg/m²)
        self.ice_prev = None                              # the ocean's, when there is one
        self.geo = None                                   # geology's accumulators (#220), when on
        self.gam = 2.0 * GLEN_A * (rho_ice * grav) ** 3 / 5.0
        self.k = {n: dg.kernel(n, 'land.cu') for n in ('land_heights', 'land_scale', 'land_apply', 'ice_surface', 'ice_slope', 'ice_scale', 'ice_apply')}

    def step(self, dt):
        """One routing step of dt seconds."""
        g, R = self.dg, self.dg.dtype.type
        i32 = np.int32(g.N)
        u, ks, rw = R(self.uflow * dt), R(self.kseep * dt), R(RHO_W)
        self.k['land_heights'](*grid_dims(g.N), (i32, self.bw, self.land, self.pond, self.ice, self.soil, self.soilcap, rw, R(self.rho_ice),
                                                 self.z, self.zt))
        flow = (self.land, self.z, self.pond, self.zt, self.soil, self.soilcap, g.cellEdge, g.eI, g.eJ, g.le, g.de, g.areaCell, rw, u, ks)
        self.k['land_scale'](*grid_dims(g.N), (i32,) + flow + (self.sp, self.ss))
        geo = self.geo
        self.k['land_apply'](*grid_dims(g.N), (i32,) + flow + (self.sp, self.ss, self.pond1, self.soil1, self.mouth,
                                                               geo.row('river') if geo else NULL))
        if geo:
            geo.runoff(self.land, self.pond, self.pond1, self.soil, self.soil1)
        cp.copyto(self.pond, self.pond1)
        cp.copyto(self.soil, self.soil1)
        self.ice_step(dt)

    def ice_step(self, dt):
        """The ice sheets' flow over dt seconds (#86)."""
        g, R = self.dg, self.dg.dtype.type
        i32, ri, gam = np.int32(g.N), R(self.rho_ice), R(self.gam * dt)
        self.k['ice_surface'](*grid_dims(g.N), (i32, self.b, self.land, self.ice, ri, self.s))
        self.k['ice_slope'](*grid_dims(g.N), (i32, self.land, self.s, g.cellEdge, g.eI, g.eJ, g.le, g.de, g.areaCell, self.g2))
        flow = (self.land, self.s, self.g2, self.ice, g.cellEdge, g.eI, g.eJ, g.le, g.de, g.areaCell, ri, gam)
        self.k['ice_scale'](*grid_dims(g.N), (i32,) + flow + (self.si,))
        self.k['ice_apply'](*grid_dims(g.N), (i32,) + flow + (self.si, self.ice1, self.ice_prev if self.ice_prev is not None else NULL, self.calved,
                                                              self.geo.row('iceflow') if self.geo else NULL))
        cp.copyto(self.ice, self.ice1)
