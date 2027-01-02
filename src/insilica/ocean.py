"""The ocean under the air (stage V2-3, kernels/ocean.cu; decisions #64–#74).

Boussinesq layers (three by default; one per entry of gprime, plus one; #101) on the air's grid — the mixed layer (k = 0), the thermocline's water below it and the abyss
(decision #71) — over a flat bottom. Each interface has a fixed density step, g' (decision #64): the interfaces move
freely (wind-driven Ekman pumping, upwelling, Kelvin and Rossby waves), and each layer's temperature T (K) is heat only,
carried with the water. (Density following T within a layer, tried first, grew a spurious instability in thick, weakly
stratified convective columns: the inhomogeneous-layer model's known weakness.) The mixed layer's temperature is the
surface the air sees: the air's column physics heats it (sunlight, longwave, sensible heat, evaporation) and freezes or
melts sea ice over it with its heat capacity ρ_w c_w h₀. The ocean steps on its own interval (1 h; the air's fluxes are
summed over it, nothing is lost): its layers move (the same time-split RK3 core as the air), T is carried by FCT
transport, and the column then mixes heat wherever a layer is colder than the one below (convection; the interfaces stay),
and the mixed layer entrains thermocline water by wind stirring and surface cooling, or shoals in calm, warm weather
(Kraus–Turner, on the temperature jump, with the sunlight counted where it is absorbed, decision #74). Sunlight passing
the mixed layer's base heats the layers below (decision #70).
The wind stress joins the air's bottom layer to the mixed layer every air step, exactly (`couple`). Each layer carries
a salinity S too (decision #76): rain, evaporation and the sea ice's growth and melt freshen or salt the mixed layer (a
virtual salt flux at S_ref), and the column's convection and mixing use the buoyancy of T and S, with an expansion
coefficient α + α2·(T − 0 °C) that falls toward freezing (0.52e-4/K at 0 °C, 3.3e-4/K at 28 °C) as in seawater.
"""
import math

import cupy as cp
import numpy as np

from .constants import GRAV, OMEGA
from .gpu import NULL, grid_dims
from .layers import Layers
from .transport import Transport

ALPHA_REF = 2.0e-4                                              # 1/K: dTmin's buoyancy (decision #68)
OCEAN = dict(depth=4000.0, h_mixed=100.0, h_thermo=600.0, T_thermo=293.15, T_deep=273.15, alpha=0.52e-4, alpha2=1.0e-5, beta=7.6e-4, S_ref=35.0, rho=1025.0, cw=3990.0, dt=3600.0, mix_dt=86400.0,
             gprime=(0.016, 0.016),
             hmin=10.0, hmax=1000.0, dTmin=0.1, m_kt=0.5, n_kt=0.2, visc4_U=0.5, bottom_stress=2.5e-4,
             interface_stress=5.0e-4, thin=2.0, walls=(), sw_R=0.58, sw_z1=0.35, sw_z2=23.0, land_drag=1.0, bed=None, bed_min=50.0, shelf=50.0, h_layers=None,
             kappa_d=0.0, dwf=0.0, kappa_h=0.0, fw_local=0.0, eos_currents=0.0, interface_cd=0.0, ri_b=0.0, T_classes=None, classes_top=1.0, reach=0.0, h_ent=0.0, shelf_bed=0.0,
             ice_drift=0.0, ice_turn=25.0, ice_hmax=4.0, sw_up=0.0, det_class=0.0, S_classes=None, ek_depth=0.0,
             zfix=None, kv=0.0, hml0=50.0, hml_min=10.0, regrid_mix=0.0, iso_T=None, iso_S=None, iso_top=1.0, fw_floor=10.0, kappa_gm=0.0, barriers=(), fine_n=0, remap_ppm=0.0, neutral=0.0, munk=0.0, gm_full=0.0, ml_sub=0.0, move_min=0.0, kv_lat=0.0, kt_decay=0.0)   # (V2-7c, #441) the hybrid ocean: the top layers' fixed thicknesses (m; None: off), the interior's
             # vertical diffusivity (m^2/s), the mixed layer's starting depth and its least (m)   # crossing the interior interfaces (V2-6d, #163: mixing m2/s, deep-water formation), mixing along the layers (#164, m2/s), fresh water with its volume (#165); sea-ice drift (V2-6e, #185: the wind's share, its turn in degrees, the thickness that stops convergence in m); all off


# (V2-7c, #516) Land bridges narrower than a cell: the Isthmus of Panama (closed ~3 Ma) as a polyline (lat, lon degrees) along Central
# America from Colombia to the Isthmus of Tehuantepec. At n = 4 (~480 km cells) its cells hold more sea than land, so the land mask left
# it open and the sea floor averaged over each cell put it 1,400-2,300 m deep: the Pacific ran into the Atlantic through it.
PANAMA = ((7.2, -77.0), (8.0, -77.6), (9.1, -79.7), (8.5, -82.5), (10.0, -84.5), (11.5, -85.8), (13.0, -87.5), (14.3, -89.5),
          (15.5, -92.0), (17.0, -94.8), (18.5, -95.5))


def _cross(p1, p2, q1, q2):
    """Do the segments p1-p2 and q1-q2 (planar, lon / lat degrees) cross?"""
    d = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    d1, d2, d3, d4 = d(q1, q2, p1), d(q1, q2, p2), d(p1, p2, q1), d(p1, p2, q2)
    return (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0)


def barrier_mask(g, barriers):
    """(E,) mask, 0 on the edges whose cell-to-cell segment crosses one of the barriers (polylines of (lat, lon) degrees)."""
    m = np.ones(g.E)
    lat, lon = np.degrees(g.lat), np.degrees(g.lon)
    for line in barriers:
        pts = [(lo, la) for la, lo in line]
        c0 = np.mean([p[0] for p in pts])
        wrap = lambda x: (x - c0 + 180.0) % 360.0 - 180.0 + c0      # longitudes near the barrier's own
        lo_i, lo_j, la_i, la_j = wrap(lon[g.eI]), wrap(lon[g.eJ]), lat[g.eI], lat[g.eJ]
        box = ((np.minimum(lo_i, lo_j) < max(p[0] for p in pts) + 1) & (np.maximum(lo_i, lo_j) > min(p[0] for p in pts) - 1)
               & (np.minimum(la_i, la_j) < max(p[1] for p in pts) + 1) & (np.maximum(la_i, la_j) > min(p[1] for p in pts) - 1)
               & (np.abs(lo_i - lo_j) < 90))
        for e in np.where(box)[0]:
            a, b = (lo_i[e], la_i[e]), (lo_j[e], la_j[e])
            if any(_cross(a, b, pts[k], pts[k + 1]) for k in range(len(pts) - 1)):
                m[e] = 0.0
    return m


def wall_mask(g, walls):
    """(E,) mask, 0 on the edges whose two cells lie on opposite sides of a wall at one of the longitudes (degrees)."""
    m = np.ones(g.E)
    for lon in walls:
        d = np.angle(np.exp(1j * (g.lon - math.radians(lon))))        # longitude from the wall, in (−π, π]
        a, b = d[g.eI], d[g.eJ]
        m[(np.abs(a) < math.pi / 2) & (np.abs(b) < math.pi / 2) & ((a >= 0) != (b >= 0))] = 0.0   # a cell on the wall is east of it
    return m


class Ocean:
    def __init__(self, dg, cfg=None, Tsurf=None, state=None, land=None, c_land=2.0e6, c_deep=0.0, grav=GRAV, day_s=86400.0, soil=None):
        """cfg overrides OCEAN; Tsurf (N, K) starts the mixed layer's temperature (from the air case's surface);
        state = (h, u, T) restores one; land (N, 0/1): cells with no water (#84), walled off, their T[0] the ground's
        temperature with heat capacity c_land; with c_deep > 0 (#118) that is the ground's skin, and T[1] there is the deep
        ground's temperature (capacity c_deep) under it. soil (#218): dict(dz, c, k), the land column under the skin in its place:
        layers dz (m) of soil with volumetric heat capacity c (J/m³/K) and conductivity k (W/m/K), their temperatures Tg (K, N)."""
        self.dg = dg
        self.cfg = c = dict(OCEAN, **(cfg or {}))
        N, E = dg.N, dg.E
        g = dg.host
        from .world import visc4                                 # (world imports this module lazily: no cycle)
        nu4 = visc4(g, c['visc4_U'])
        # the sea floor: flat, or bed(grid), depths in m, shaping the abyss only: it stays under the two upper layers, so shallower seas count as bed_min deep
        # (a floor reaching a layer's interface makes that layer's pressure the floor's slope; shelves and shallow sills wait for that fix)
        depth = np.full(N, float(c['depth'])) if c['bed'] is None else np.maximum(np.asarray(c['bed'](g), dtype=float), c['bed_min'])
        self.b = cp.asarray(-depth)
        # the thermocline's turbulent stress carries the wind's momentum down (decision #69): c ~ C_d |du| ~ 1e-3 x 0.5
        # m/s; without it a mixed layer thinned to its floor by equatorial upwelling ran away toward the wind's speed
        # g' per interface (decision #64): g · 2e-4/K · ΔT for 8 K steps (≈ 20 → 12 → 4 °C), baroclinic gravity waves 3.1 and 1.2 m/s
        L = self.L = len(c['gprime']) + 1
        # the starting thickness of every layer above the abyss: the mixed layer, then the rest (#101)
        upper = list(c['h_layers'] or (c['h_mixed'], c['h_thermo']))
        assert len(upper) == L - 1, 'one starting thickness per layer above the abyss'
        # thin walls (decision #79): at each longitude in walls (degrees), pole to pole, the edges between the cells on its two
        # sides carry no water — a basin's coasts, with no land cells (the air still sees open water there)
        self.wall = wall_mask(g, c['walls']) if len(c['walls']) else None
        if len(c['barriers']):                                  # (#516) land bridges narrower than a cell
            bm = barrier_mask(g, c['barriers'])
            self.wall = bm if self.wall is None else self.wall * bm
        self.c_land, self.c_deep = c_land, c_deep
        self.soil = dict(soil) if soil and len(soil.get('dz') or ()) else None
        if self.soil is not None:
            assert c_deep == 0, 'the land column (#218) replaces the deep ground (c_deep)'
            assert len(self.soil['dz']) <= 16, 'at most 16 soil layers'
        self.grav, self.day_s = grav, day_s                     # the planet's (#186)
        self.land = None
        if land is not None:
            m = self.wall if self.wall is not None else np.ones(g.E)
            m[(land[g.eI] > 0.5) | (land[g.eJ] > 0.5)] = 0.0
            self.wall = m
            self.land = cp.asarray(np.asarray(land, dtype=float))
        assert L <= 20, "ocean.cu holds at most 20 layers (its LMAX)"
        self.core = Layers(dg, L, b=self.b, grav=grav, gprime=list(c['gprime']), stress=[0.0] * (L - 1) + [c['bottom_stress']], nu4=nu4,
                           floor=c['hmin'], vmix=c['interface_stress'], vmix_cd=c['interface_cd'], thin=c['thin'], wall=self.wall, shelf=c['shelf'] if c['bed'] is not None else 0.0,
                           shelf_bed=c['shelf_bed'] > 0)
        if nu4:
            lam = self.core.lap_max()
            assert nu4 * lam * lam * c['dt'] <= 1.0, 'ocean nu4 unstable at its step'
        # (#525) the western boundary currents' width resolved: an ordinary viscosity A = munk beta (sqrt(3) d / pi)^3, the least with which
        # the grid (spacing d) holds the Munk layer (Bryan, Manabe & Pacanowski 1975); 4.2e5 m^2/s at n = 4, as 4-degree oceans use
        if c['munk'] > 0:
            beta = float(np.max(np.abs(g.fV))) / math.sqrt(float(np.sum(g.areaCell)) / (4 * math.pi))
            self.core.nu2 = c['munk'] * beta * (math.sqrt(3) * float(np.mean(g.de)) / math.pi) ** 3
            lam = self.core.lap_max()
            assert nu4 > 0 and (self.core.nu2 * lam + nu4 * lam * lam) * c['dt'] <= 1.0, 'ocean viscosity unstable at its step'
        self.tr = Transport(dg, layers=L, tracers=2)
        if state is None:
            # the thermocline water at T_thermo, no warmer than the surface above it nor colder than the abyss: started warm,
            # near where the subtropics' mixing pumps it (decision #75), its drift stays slow (~0.05 K/yr); the abyss at the
            # freezing point, where polar winters would take it over centuries, so polar ice can form (decision #77)
            Ts = np.asarray(Tsurf, dtype=float)
            # interfaces level at rest: a rising floor thins the abyss to its floor, then the layers above in turn, the mixed layer last
            h = [None] * L
            h[L - 1] = np.maximum(depth - sum(upper), c['hmin'])
            below = h[L - 1]
            for k in range(L - 2, 0, -1):
                h[k] = np.maximum(np.minimum(depth - sum(upper[:k]) - below, upper[k]), c['hmin'])
                below = below + h[k]
            h[0] = depth - below
            h = np.stack(h)
            u = np.zeros((L, E))
            # the layers between: evenly from T_thermo to the abyss's T_deep, no warmer than the surface
            Tk = [c['T_thermo'] + (c['T_deep'] - c['T_thermo']) * (k - 1) / (L - 2) for k in range(1, L - 1)] if L > 2 else []
            if c.get('T_layers'):                              # (#165) each layer's own start, for layers 1 … L−2
                Tk = list(c['T_layers'])
            T = np.stack([Ts] + [np.clip(Ts, c['T_deep'], t) for t in Tk] + [np.full(N, c['T_deep'])])
            S = np.full((L, N), c['S_ref'])
        else:
            h, u, T = state[:3]
            S = state[3] if len(state) > 3 else np.full((L, N), c['S_ref'])
        self.h, self.u, self.T = cp.asarray(h, dtype=float), cp.asarray(u, dtype=float), cp.asarray(T, dtype=float)
        if state is None and land is not None and c_deep > 0:   # the deep ground starts at its skin's temperature
            self.T[1] = cp.where(self.land > 0.5, self.T[0], self.T[1])
        if self.soil is not None:                               # (#218) the column starts at the skin's temperature
            self.soil_dz = cp.asarray([float(d) for d in self.soil['dz']])
            self.Tg = cp.repeat(self.T[0][None, :], len(self.soil['dz']), axis=0)
        self.core.mask(self.u, L)
        self.S = cp.asarray(S, dtype=float)                     # salinity (psu, decision #76)
        self.M = self.h * cp.asarray(g.areaCell)[None, :]
        self.nfast = int(math.ceil(1.2 * self.core.substeps(self.h, c['dt'])))
        z = lambda *s: cp.zeros(s)
        self._Fm, self._M1 = z(L, E), z(L, N)
        self.cap = z(N)                                         # ρ_w c_w h₀, for the air's surface physics
        self.qocean, self.qsw = z(N), z(N)                      # W/m² into the mixed layer, and its sunlight
        self.q_acc, self.sun_acc = z(N), z(N)                   # their non-solar part and the sunlight, summed for the mixing (J/m²)
        self.fw_acc, self.ice_prev = z(N), z(N)                 # fresh water in (kg/m²), summed; the sea ice at the last step
        self.tau_acc, self.taum, self.diss = z(E), z(N), z(E)   # Σ τ² dt on edges; the step's rms stress at cells
        self.wx = z(L - 1, N)
        # The mixed layer is mixed on daily-mean forcing (decision #67): mixed hourly, the day's sunshine shoaled it at
        # once to the Monin-Obukhov depth and folded its warm water into the deep layer, and the night's slow
        # entrainment never won it back (the bulk two-layer model's known diurnal pathology).
        ratio = c['mix_dt'] / c['dt']
        assert abs(ratio - round(ratio)) < 1e-9 and round(ratio) >= 1, 'mix_dt must be a whole number of ocean steps'
        self.mix_every = int(round(ratio))
        k = lambda n: dg.kernel(n, 'ocean.cu')
        self.k = {n: k(n) for n in ('couple_stress', 'ek_spread', 'ocn_column', 'ocn_cap', 'ocn_overturn', 'ocn_pen', 'ocn_fresh', 'ocn_xch_salt',
                                    'ocn_heat', 'ocn_ground', 'land_column', 'ocn_diffuse', 'ocn_sigma', 'ocn_classes', 'ocn_subduct',
                                    'ice_flux', 'ice_limit', 'ice_move', 'ocn_regrid', 'ocn_hcap', 'ocn_hspread', 'ocn_hmix', 'ocn_umix', 'ocn_gm', 'ocn_remap', 'ocn_neutral', 'ocn_gm_full')}
        # (V2-7c, #441) the hybrid ocean: the fixed layers, the mixed layer's depth, layer 0's temperature before the air's step
        self.K = len(c['zfix']) if c['zfix'] else 0
        if self.K:
            assert self.K < L - 1, 'the fixed layers need moving layers under them'
            self.zfix = cp.asarray(np.asarray(c['zfix'], dtype=float))
            self.hml, self.T0m = cp.full(N, float(c['hml0'])), cp.zeros(N)
            # (kv_lat) the interior's diffusion by latitude, the breaking internal waves' (Henyey, Wright & Flatte 1986; Gregg et al. 2003), in MOM6's form
            # (MOM_bkgnd_mixing.F90, HENYEY_IGW_BACKGROUND, N0 / 2 Omega = 20): 1 at 30 degrees, 0.24 at 5, at least 0.01 at the equator
            self.kvf, self.kdec = None, None
            if c['kt_decay'] > 0:                              # (#603) the wind's stirring falls off as exp(-kt_decay |f| z / u*) (Oberhuber 1993)
                self.kdec = cp.asarray(c['kt_decay'] * 2 * getattr(dg.host, 'omega', OMEGA) * np.abs(np.clip(dg.host.pos[:, 2], -1, 1)))
                self.k['ocn_hmix'] = dg.kernel('ocn_hmix', 'ocean.cu', ('-DKTDEC',))
            if c['kv_lat'] > 0:
                sl = np.maximum(np.abs(np.clip(dg.host.pos[:, 2], -1, 1)), 1e-10)
                self.kvf = cp.asarray(np.maximum(0.01, sl * np.arccosh(20.0 / sl) * 2.0 / np.arccosh(40.0)))
        # (#441) the moving layers (and the abyss) as density classes: their temperatures and salinities (K, psu), from layer K down
        self.Tz = self.Sz = None
        if self.K and c['iso_T']:
            assert len(c['iso_T']) == L - self.K and len(c['iso_S']) == L - self.K, 'one class per moving layer and the abyss'
            self.Tz = cp.asarray(np.array([0.0] * self.K + list(c['iso_T']), dtype=float))
            self.Sz = cp.asarray(np.array([0.0] * self.K + list(c['iso_S']), dtype=float))
            self._Tsc_h = cp.zeros((L, N))
        self._iF = None
        if c['ice_drift'] > 0:
            self.enable_ice_drift(c['ice_drift'])
        self._u0b = cp.zeros(E) if c['ek_depth'] > 0 else None   # (#200)
        self.Tc = self.Sc = None
        if c.get('T_classes'):                                  # (#169) density classes for layers 1 … L−1, by temperature at S_ref
            assert len(c['T_classes']) == L - 1, 'one class temperature per layer below the mixed layer'
            self.Tc = cp.asarray(np.array([0.0] + list(c['T_classes']), dtype=float))
            # (#198) each class's salinity (psu), from the observed water of its temperature; S_ref when not given
            self.Sc = cp.asarray(np.array([0.0] + list(c['S_classes']), dtype=float)) if c.get('S_classes') else None
            self._wc, self._Tsc = z(L - 1, N), z(L, N)
        if c['eos_currents'] > 0:                                # (#166) the currents feel each layer's own density
            self.core.sig, self.core.zm = z(L, N), z(L, N)
        self._Tn, self._Sn = z(L, N), z(L, N)                   # (ocn_diffuse's out)
        self._Tr = z(L, N) if c['remap_ppm'] > 0 else None      # (#524) the remap's scratch
        self._hn = z(L, N) if c['kappa_gm'] > 0 else None       # (#515) the eddies' bolus transport's out
        if c['det_class'] >= 2:                                 # (#319) subduction with free temperatures: the mixed layer's T, S at the mixing, the move
            self._T0s, self._S0s, self._ws, self._Tss = z(N), z(N), z(L - 1, N), z(L, N)
        self._du, self.shear = (z(E), z(N)) if c["ri_b"] > 0 else (None, None)   # (#168) the velocity jump at the mixed layer's base
        self.conv = None                                        # the currents' heat convergence, when tracked
        self.fine = None                                        # (#518) the ocean on a finer grid under this one (fineocean.FineOcean; World sets it)
        self.k['cell_speed'] = dg.kernel('cell_speed', 'air.cu')
        self.update_cap()

    def track_heat_transport(self):
        """From now on, sum the currents' heat convergence per cell in self.conv (J/m², relative to 0 °C; decision #80):
        the ocean's heat transport is its integral over latitude. In a world, use World.track_ocean_heat_transport, which
        also recaptures the step's graph."""
        if self.fine is not None:                               # (#518) the fine ocean's
            self.fine.o.track_heat_transport()
            return
        self.conv = cp.zeros(self.dg.N)

    def _heat(self, sign):
        g = self.dg
        self.k['ocn_heat'](*grid_dims(g.N), (np.int32(g.N), np.int32(self.L), self.h, self.T, g.dtype.type(self.cfg['rho'] * self.cfg['cw']),
                                            g.dtype.type(sign), self.conv))

    def ground(self, dt):
        """The deep ground's exchange with its skin over dt (#118), or the land column's conduction (#218); nothing without either."""
        if self.soil is not None and self.land is not None:
            g, R = self.dg, self.dg.dtype.type
            self.k['land_column'](*grid_dims(g.N), (np.int32(g.N), np.int32(len(self.soil['dz'])), self.land, self.T, self.cap, self.Tg,
                                                    self.soil_dz, R(self.soil['c']), R(self.soil['k']), R(dt)))
        if self.c_deep > 0 and self.land is not None:
            g = self.dg
            self.k['ocn_ground'](*grid_dims(g.N), (np.int32(g.N), self.land, self.T, self.cap, g.dtype.type(self.c_deep), g.dtype.type(dt),
                                                  g.dtype.type(self.day_s)))

    def update_cap(self):
        g = self.dg
        if self.K:
            self.k['ocn_hcap'](*grid_dims(g.N), (np.int32(g.N), np.int32(self.L), self.h, self.hml, g.dtype.type(self.cfg['rho'] * self.cfg['cw']),
                                                 self.cap, self._land(), g.dtype.type(self.c_land)))
            if self.fine is not None:                           # (#518) the sea's surface and capacity from the fine ocean's
                self.fine.o.update_cap()
                self.fine.sync()
            return
        self.k['ocn_cap'](*grid_dims(g.N), (np.int32(g.N), self.h, g.dtype.type(self.cfg['rho'] * self.cfg['cw']), self.cap, self._land(),
                                            g.dtype.type(self.c_land)))
        if self.fine is not None:                               # (#518) the sea's surface and capacity from the fine ocean's
            self.fine.o.update_cap()
            self.fine.sync()

    def couple(self, air_h, air_u, c, dt, cd=None):
        """The wind stress over one air step (exactly, momentum conserved); the kinetic energy it removed is left in
        self.diss (J/m² per edge) for the air to take as heat."""
        if self.fine is not None:                               # (#518) the impulse to the fine ocean
            self.fine.couple(air_h, air_u, c, dt, cd)
            return
        g, i32, R = self.dg, np.int32, self.dg.dtype.type
        self.mark()
        self.k['couple_stress'](*grid_dims(g.E), (i32(g.N), i32(g.E), i32(air_h.shape[0]), air_h, air_u, self.h, self.u,
                                                  g.eI, g.eJ, R(c), R(self.cfg['rho']), R(dt), self.diss, self.tau_acc,
                                                  self.core.wall if self.core.wall is not None else NULL, R(self.cfg['land_drag']),
                                                  cd if cd is not None else NULL))
        if self.K:                                             # (#441) the stress spread through the mixed layer's layers at once
            self.k['ocn_umix'](*grid_dims(g.E), (i32(g.N), i32(g.E), i32(self.L), self.h, self.u, self.hml, g.eI, g.eJ,
                                                 self.core.wall if self.core.wall is not None else NULL, R(self.cfg['rho']), self.diss))
            return
        self.spread(self.diss)

    def spread(self, diss):
        """(#200) Spread the stress just given to the mixed layer over the top ek_depth metres (when it is thinner); needs
        mark() before the stress."""
        if self.cfg['ek_depth'] <= 0:
            return
        g, i32, R = self.dg, np.int32, self.dg.dtype.type
        self.k['ek_spread'](*grid_dims(g.E), (i32(g.N), i32(g.E), i32(self.L), self.h, self.u, self._u0b, g.eI, g.eJ, R(self.cfg['ek_depth']),
                                              R(self.cfg['rho']), self.core.wall if self.core.wall is not None else NULL, diss if diss is not None else NULL))

    def mark_T(self):
        """(#441) Remember layer 0's temperature before the air's surface physics (the hybrid's block takes its change)."""
        if self.fine is not None:                               # (#518)
            self.fine.mark_T()
            return
        if self.K:
            cp.copyto(self.T0m, self.T[0])

    def mark(self):
        """(#200) Remember the mixed layer's velocity before a stress (for spread)."""
        if self.cfg['ek_depth'] > 0:
            cp.copyto(self._u0b, self.u[0])

    def _land(self):
        return self.land if self.land is not None else NULL

    def eos(self):
        """The column physics' equation of state as kernel arguments: g, α, α2, β (decision #76)."""
        c, R = self.cfg, self.dg.dtype.type
        return R(self.grav), R(c['alpha']), R(c['alpha2']), R(c['beta'])

    def accumulate(self, dt, evap=None, rain=None, ice=None, mouth=None):
        """Pass the air step's sunlight below the mixed layer's base to the layers below, add the fluxes the mixed layer
        keeps to the mixing's sums, and freshen or salt it with rain, evaporation and the sea ice's change (kg/m²/s, kg/m²)."""
        if self.fine is not None:                               # (#518) the heat and fresh water to the fine ocean
            self.fine.accumulate(dt, evap, rain, ice, mouth)
            return
        g, c, R = self.dg, self.cfg, self.dg.dtype.type
        if evap is not None:
            self.k['ocn_fresh'](*grid_dims(g.N), (np.int32(g.N), self.h, self.S, evap, rain, ice, self.ice_prev, R(c['S_ref']),
                                                 R(c['rho']), R(dt), self.fw_acc, self._land(), mouth if mouth is not None else NULL, R(c['fw_local']),
                                                 self.h, self.M, g.areaCell, R(c['fw_floor'])))
        if self.K:
            self.k['ocn_hspread'](*grid_dims(g.N), (np.int32(g.N), np.int32(self.L), self.h, self.T, self.T0m, self.hml, self.cap, self.qocean,
                                                   self.qsw, R(c['rho'] * c['cw']), R(c['sw_R']), R(c['sw_z1']), R(c['sw_z2']), R(dt),
                                                   self.q_acc, self.sun_acc, self._land()))
            return
        self.k['ocn_pen'](*grid_dims(g.N), (np.int32(g.N), np.int32(self.L), self.h, self.T, self.qocean, self.qsw, R(c['rho'] * c['cw']),
                                           R(c['sw_R']), R(c['sw_z1']), R(c['sw_z2']), R(dt), self.q_acc, self.sun_acc, self._land(),
                                           self.wx if c['sw_up'] > 0 else NULL))

    def step(self, mix=True):
        """One ocean step: the layers move and T is carried; with mix, the mixed layer then overturns / entrains /
        shoals on the forcing summed since the last mixing (mix_dt)."""
        if self.fine is not None:                               # (#518) the fine ocean steps; this one only carries the air's surface
            self.fine.step(mix)
            if mix:
                self.tau_acc.fill(0)
            return
        g, c, i32, R = self.dg, self.cfg, np.int32, self.dg.dtype.type
        self.k['ocn_overturn'](*grid_dims(g.N), (i32(g.N), i32(self.L), self.h, self.T, self.S) + self.eos() + (self._land(),))
        if self.conv is not None:
            self._heat(-1.0)
        if self.core.sig is not None:
            self.k['ocn_sigma'](*grid_dims(g.N), (i32(g.N), i32(self.L), self.T, self.S) + self.eos() + (R(c['S_ref']), self.core.sig))
        self.core.step(self.h, self.u, c['dt'], self.nfast, self._Fm)
        self.tr.mass_after(self.M, self._Fm, self._M1)
        self.tr.step_many(self.M, self._M1, self._Fm, [self.T, self.S], order=3)     # (the heat below touches T only)
        if self.conv is not None:
            self._heat(1.0)
        cp.copyto(self.M, self._M1)
        # (#441) the fixed layers back to their thicknesses (regrid_mix: on the mixing step only, once a day; the moving layers' least thickness
        # move_min every step all the same, #560: kept once a day, they pinched out between in the weakly stratified Weddell Sea and ran away, #528)
        fixed = mix or not c['regrid_mix'] > 0
        if self.K and (fixed or c['move_min'] > 0):
            self.k['ocn_regrid'](*grid_dims(g.N), (i32(g.N), i32(self.L), i32(self.K), self.h, self.zfix if fixed else NULL, R(c['hmin']), self._land(), self.wx, R(c['move_min'])))
            if self._Tr is not None:                               # (#524) heat and salt by piecewise parabolas, the thickness and momentum as below
                self.k['ocn_remap'](*grid_dims(g.N), (i32(g.N), i32(self.L), self.wx, self.h, self.T, self.S, self._Tn, self._Sn))
                cp.copyto(self._Tr, self.T)
                self.core.exchange(self.wx, self.h, self.u, self.M, self._Tr, seq=True)
                cp.copyto(self.T, self._Tn)
                cp.copyto(self.S, self._Sn)
            else:
                self.k['ocn_xch_salt'](*grid_dims(g.N), (i32(g.N), i32(self.L), self.wx, self.h, self.S, i32(1)))
                self.core.exchange(self.wx, self.h, self.u, self.M, self.T, seq=True)
        self.update_cap()
        if not mix:
            return
        dt = c['mix_dt']
        # the mixing interval's rms stress at cells and mean surface flux
        self.tau_acc *= 1.0 / dt                               # in place: the tick is captured as a CUDA graph
        cp.sqrt(self.tau_acc, out=self.tau_acc)
        self.k['cell_speed'](*grid_dims(g.N), (i32(g.N), self.tau_acc, g.cellEdge, g.le, g.de, g.areaCell, self.taum))
        if c['kappa_h'] > 0:                                   # mixing along the layers (#164), over the interval
            wl = self.core.wall if self.core.wall is not None else NULL
            if self.K and c['neutral'] > 0:                    # (#524) below the mixed layers along the density surfaces
                self.k['ocn_neutral'](*grid_dims(g.N), (i32(g.N), i32(self.L), self.h, self.T, self.S, self._Tn, self._Sn, g.cellEdge, g.eI, g.eJ,
                                                        g.le, g.de, g.areaCell, wl, self.hml) + self.eos() + (R(c['kappa_h']), R(dt)))
            else:
                self.k['ocn_diffuse'](*grid_dims(g.N), (i32(g.N), i32(self.L), self.h, self.T, self.S, self._Tn, self._Sn, g.cellEdge, g.eI, g.eJ,
                                                        g.le, g.de, g.areaCell, wl, R(c['kappa_h']), R(dt)))
            cp.copyto(self.T, self._Tn)
            cp.copyto(self.S, self._Sn)
        if c['kappa_gm'] > 0:                                  # (#515) the mesoscale eddies' bolus transport (Gent & McWilliams), over the interval
            wl = self.core.wall if self.core.wall is not None else NULL
            if self.K and c['gm_full'] > 0:                    # (#526) through the fixed layers too, by the density surfaces' slope
                self.k['ocn_gm_full'](*grid_dims(g.N), (i32(g.N), i32(self.L), self.h, self.T, self.S, self._hn, self._Tn, self._Sn, self.M, g.cellEdge,
                                                        g.eI, g.eJ, g.le, g.de, g.areaCell, wl, self._land()) + self.eos()
                                      + (R(c['kappa_gm']), R(c['hmin']), R(dt)))
            else:
                self.k['ocn_gm'](*grid_dims(g.N), (i32(g.N), i32(self.L), i32(max(self.K, 1)), self.h, self.T, self.S, self._hn, self._Tn, self._Sn,
                                                   self.M, g.cellEdge, g.eI, g.eJ, g.le, g.de, g.areaCell, wl, self._land(), R(c['kappa_gm']),
                                                   R(c['hmin']), R(dt)))
            cp.copyto(self.h, self._hn)
            cp.copyto(self.T, self._Tn)
            cp.copyto(self.S, self._Sn)
        self.q_acc /= dt
        self.sun_acc /= dt
        self.fw_acc /= dt
        if self.shear is not None:
            cp.subtract(self.u[0], self.u[1], out=self._du)
            self.k['cell_speed'](*grid_dims(g.N), (i32(g.N), self._du, g.cellEdge, g.le, g.de, g.areaCell, self.shear))
        if self.K:                                             # (#441) the hybrid's mixed layer over its layers
            self.k['ocn_hmix'](*grid_dims(g.N), (i32(g.N), i32(self.L), self.h, self.T, self.S, self.hml, self.taum, self.q_acc, self.fw_acc,
                                                 self.sun_acc) + self.eos() + (R(c['S_ref']), R(ALPHA_REF), R(c['rho']), R(c['cw']),
                                                 R(c['m_kt']), R(c['n_kt']), R(c['hml_min']), R(c['hmax']), R(c['dTmin']), R(c['sw_R']),
                                                 R(c['sw_z1']), R(c['sw_z2']), R(dt), R(c['kv']), self._land(), R(c['ml_sub']), self.kvf if self.kvf is not None else NULL) + ((self.kdec,) if self.kdec is not None else ()))
            if self.Tz is not None:                            # (#441) the moving layers' water into the class of its density
                self.k['ocn_classes'](*grid_dims(g.N), (i32(g.N), i32(self.L), i32(self.K), self.h, self.T, self.S, self.Tz) + self.eos()
                                      + (R(c['S_ref']), R(c['hmin']), R(271.0), self._land(), self.wx, self._Tn, self._Sn, R(c['iso_top']), self.Sz))
                cp.copyto(self._Tsc_h, self.T)
                self.core.exchange(self.wx, self.h, self.u, self.M, self._Tsc_h)
                cp.copyto(self.T, self._Tn)
                cp.copyto(self.S, self._Sn)
            self.tau_acc.fill(0)
            self.q_acc.fill(0)
            self.sun_acc.fill(0)
            self.fw_acc.fill(0)
            self.update_cap()
            return
        self.k['ocn_column'](*grid_dims(g.N), (i32(g.N), i32(self.L), self.h, self.T, self.S, self.taum, self.q_acc, self.fw_acc,
                                               self.sun_acc) + self.eos() + (R(c['S_ref']), R(ALPHA_REF), R(c['rho']), R(c['cw']),
                                               R(c['m_kt']), R(c['n_kt']), R(c['hmin']), R(c['hmax']), R(c['dTmin']), R(c['sw_R']),
                                               R(c['sw_z1']), R(c['sw_z2']), R(dt), self.wx, self._land(), R(c['kappa_d']), R(c['dwf']),
                                               self.shear if self.shear is not None else NULL, R(c['ri_b']), R(c['reach']), R(c['h_ent']),
                                               self.Tc if (self.Tc is not None and c['det_class'] > 0) else NULL, R(c['det_class']),
                                               self.Sc if self.Sc is not None else NULL))
        seq = c['reach'] > 0
        sub = c['det_class'] >= 2 and self.Tc is None and self.L >= 3
        if sub:
            if getattr(self, '_T0s', None) is None:              # (switched on after the build)
                self._T0s, self._S0s, self._ws, self._Tss = (cp.zeros_like(self.T[0]), cp.zeros_like(self.T[0]),
                                                             cp.zeros_like(self.wx), cp.zeros_like(self.T))
            cp.copyto(self._T0s, self.T[0])
            cp.copyto(self._S0s, self.S[0])
        self.k['ocn_xch_salt'](*grid_dims(g.N), (i32(g.N), i32(self.L), self.wx, self.h, self.S, i32(1 if seq else 0)))
        self.core.exchange(self.wx, self.h, self.u, self.M, self.T, seq=seq)
        if sub:                                                 # (#319) the water left behind joins the layer of its density
            self.k['ocn_subduct'](*grid_dims(g.N), (i32(g.N), i32(self.L), self.h, self.T, self.S, self.wx[0], self._T0s, self._S0s) + self.eos()
                                  + (R(c['hmin']), self._land(), self._ws, self._Tn, self._Sn))
            cp.copyto(self._Tss, self.T)
            self.core.exchange(self._ws, self.h, self.u, self.M, self._Tss)
            cp.copyto(self.T, self._Tn)
            cp.copyto(self.S, self._Sn)
        if self.Tc is not None:                                 # (#169) water crossing into the class its density now belongs to
            self.k['ocn_classes'](*grid_dims(g.N), (i32(g.N), i32(self.L), i32(1), self.h, self.T, self.S, self.Tc) + self.eos()
                                  + (R(c['S_ref']), R(c['hmin']), R(271.0), self._land(), self._wc, self._Tn, self._Sn, R(c['classes_top']),
                                     self.Sc if self.Sc is not None else NULL))
            cp.copyto(self._Tsc, self.T)
            self.core.exchange(self._wc, self.h, self.u, self.M, self._Tsc)
            cp.copyto(self.T, self._Tn)
            cp.copyto(self.S, self._Sn)
        self.tau_acc.fill(0)
        self.q_acc.fill(0)
        self.sun_acc.fill(0)
        self.fw_acc.fill(0)
        self.update_cap()

    def enable_ice_drift(self, wind):
        """Sea-ice drift (#185) on, with wind its share of the bottom wind: per edge the turn's sine, signed by hemisphere."""
        g, dg = self.dg.host, self.dg
        self.cfg['ice_drift'] = wind
        t = math.radians(self.cfg['ice_turn'])
        self._isn = cp.asarray(math.sin(t) * np.sign(g.lat[g.eI] + g.lat[g.eJ]), dtype=dg.dtype)
        self._ics = math.cos(t)
        self._iF, self._isi = cp.zeros(dg.E), cp.zeros(dg.N)

    def drift_ice(self, ice, air_u, rho_ice):
        """Sea-ice drift over one ocean step (#185): free drift with the mixed layer's current and ice_drift of the bottom wind."""
        g, c, i32, R = self.dg, self.cfg, np.int32, self.dg.dtype.type
        wall = self.core.wall if self.core.wall is not None else NULL
        self.k['ice_flux'](*grid_dims(g.E), (i32(g.E), i32(air_u.shape[0]), air_u, self.u, g.eI, g.eJ, g.eoeStart, g.eoe, g.w, self._isn,
                                             R(self._ics), R(c['ice_drift']), wall, ice, g.le, R(rho_ice), R(c['ice_hmax']), R(c['dt']), self._iF))
        self.k['ice_limit'](*grid_dims(g.N), (i32(g.N), self._iF, g.cellEdge, g.eI, ice, g.areaCell, self._isi))
        self.k['ice_move'](*grid_dims(g.N), (i32(g.N), self._iF, self._isi, g.cellEdge, g.eI, g.eJ, g.areaCell, ice, self.ice_prev))

    def heat(self):
        """The ocean's heat content (J): ρ_w c_w Σ A h (T − 273.15 K). Relative to T_REF (v1 §18 #12), so water arriving or leaving
        with its volume (#165: rain, evaporation, rivers, sea ice; 0 K made each kilogram of melt water 1.1 MJ) carries only its
        heat above freezing; with a fixed volume it differs from the 0 K form by a constant."""
        A = cp.asarray(self.dg.host.areaCell)
        rc = self.cfg['rho'] * self.cfg['cw']
        if self.land is None:
            return float(cp.sum(A * cp.sum(self.h * (self.T - 273.15), axis=0))) * rc
        sea_h = rc * cp.sum(self.h * (self.T - 273.15), axis=0) if self.fine is None else 0.0   # (#518: the fine ocean's sea below)
        ground = self.cap * (self.T[0] - 273.15) + (self.c_deep * (self.T[1] - 273.15) if self.c_deep > 0 else 0.0)
        if self.soil is not None:                               # (#218) the land column's layers
            ground = ground + self.soil['c'] * cp.sum(self.soil_dz[:, None] * (self.Tg - 273.15), axis=0)
        return float(cp.sum(A * ((1 - self.land) * sea_h + self.land * ground))) + (self.fine.heat() if self.fine is not None else 0.0)

    def salt(self):
        """The ocean's salt (kg): ρ_w Σ A h S / 1000."""
        if self.fine is not None:
            return self.fine.salt()
        A = cp.asarray(self.dg.host.areaCell)
        if self.land is not None:
            A = A * (1 - self.land)
        return float(cp.sum(A * cp.sum(self.h * self.S, axis=0))) * self.cfg['rho'] / 1000.0

    def momentum(self):
        """ρ_w Σ_e l_e d_e Σ_k h_e,k u_k (the column momentum measure of World.totals, in mass units)."""
        g = self.dg.host
        he = 0.5 * (self.h[:, g.eI] + self.h[:, g.eJ])
        return float(cp.sum(cp.sum(he * self.u, axis=0) * cp.asarray(g.le * g.de))) * self.cfg['rho']
