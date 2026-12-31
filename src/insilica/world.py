"""A world: a stack of layers on the layered core (layers.py) carrying one tracer per layer, on the GPU.

State (all 64-bit, layer-major): h (L, N) thickness, u (L, E) normal wind, M (L, N) layer volume per cell
(h·A, moved by the same fluxes as h so the tracer budget closes exactly), psi (L, N) tracer per volume.
A tick is one time-split RK3 step of the layers followed by one FCT transport step with that step's fluxes.
Cases and their settings are in cases.py; `params` overrides a case's settings:
  dt, gprime (list, L − 1), floor (m, default 1), drag (per layer, 1/s), stress (per layer, m/s: linear stress
  coefficient, deceleration c/h), nu4 (m⁴/s) or visc4_U (m/s: ν4 = U·d³/π⁴
  with d the mean cell spacing, the grid-scale wave then damps at U/d), rotation (multiplies f), beta (transport),
  div_damp (the fast mode's divergence damping, default 0.1), nfast (fast sub-steps per step; default from √(gH)),
  thin_wind (air: the layer mass below which a layer takes its neighbours' wind, default 100 kg/m², #83; 0 = off).
  iface_U (air: the interfaces' biharmonic smoothing as a velocity scale, kap4 = U d^3 / pi^4 as visc4_U, V2-7 #279; default IFACE_U in air worlds, #280; 0 = off).
  ri_mix (air: the critical Richardson number below which adjacent layers' shear is mixed back to it, V2-7 #276; 0 = off).
"""
import hashlib
import math

import cupy as cp
import numpy as np

from . import cases
from . import grid as gridmod
from .cases import PRESETS, cosine_bell, default_dt, edge_east_north, initial_state  # noqa: F401  (re-exported)
from .gpu import DeviceGrid, dsum, grid_dims, source_hash
from .io import save as savefile
from .atmosphere import AirPhysics
from .constants import C_SOIL, GRAV, K_SOIL, P0, PLANET, air_props
from .land import LandWater
from .layers import DIV_DAMP, Layers
from .transport import BETA, Transport

IFACE_U = 20.0       # m/s: the air interfaces' biharmonic smoothing, on in every air world (#279, #280)
THIN_WIND = 100.0     # kg/m² (~1 hPa): below it an air layer takes its neighbours' wind, fully at the floor (#83)
# the gases carried as tracers (V2-6e, #217), in the k-tables' order, and their starting mole fractions where the planet gives none
GAS_TRACERS = (('co2', 400e-6), ('n2o', 0.32e-6), ('ch4', 1.8e-6))

FIELDS = ('h', 'z', 'eta', 'psi', 'speed', 'vort', 'theta', 'T', 'Ts', 'Tsurf', 'ps', 'q', 'rh', 'rain', 'evap', 'lightning', 'ice',
          'sst', 'sss', 'mld', 'tthermo', 'tdeep', 'current', 'land', 'elev', 'soil', 'pond', 'snow',
          'sla', 'tide', 'co2', 'ch4', 'n2o', 'tsoil', 'g_rain', 'g_rx1', 'g_river', 'g_ftc', 'g_weather', 'frost', 'albedo')
# (V2-6g) sla: the sea level's anomaly from its mean over the sea (m); tide: the equilibrium tide, the tidal potential over g (m);
# co2, ch4, n2o: the carried gases (ppm, by layer); tsoil: the land column's soil temperature (°C, by soil layer from the top);
# g_*: geology's accumulators as means (rain mm/day, the largest one-day rain mm, river flow m³/s, freeze-thaw cycles a year,
# weathering mm/day); frost: CO2 frost on the ground (V2-7, #236; kg/m²); albedo: the surface's for the sunlight (#238)
# z: height of the layer's top; eta: the free surface; theta, T, Ts, ps: air (potential temperature, temperature,
# surface temperature, surface pressure in hPa); q, rh, rain, evap, ice: moist air (specific humidity in g/kg, relative
# humidity, rain and evaporation in mm/day, sea ice in m, Tsurf the radiating surface: the ice skin over ice);
# sst, sss, mld, tthermo, tdeep, current: the ocean (V2-3; mixed-layer temperature in °C and salinity in psu, its depth in m, the thermocline
# layer's and the abyss's temperatures in °C, the mixed layer's current speed in m/s)


def visc4(g, U):
    """ν4 = U·d³/π⁴ (d the mean cell spacing): a wave of length 2d damps at rate U/d, the grid's shortest modes
    (the Laplacian's largest eigenvalue, about 27/d²) at about 7.5·U/d (SPEC §9 #25)."""
    d = float(np.mean(g.de))
    return U * d ** 3 / math.pi ** 4



def _hyb_ref(hyb, rd, grav):
    """(#352) The hybrid zone's reference atmosphere for its pressure force: hyb['ref'] = (T0 at ps, lapse K/m, ps Pa) -> (T0, R lapse / g,
    ps); none: off."""
    r = hyb.get('ref') if hyb else None
    return (float(r[0]), float(rd) * float(r[1]) / float(grav), float(r[2])) if r else None

class World:
    def __init__(self, n=4, preset='w5', params=None, layers=None, state=None):
        """A world on level n from case `preset`. layers=K splits a one-layer case into K equal layers with
        g' = 0 (they then move as one: test REPRO). state=(h, b, u) starts from given arrays instead."""
        self.n, self.preset = n, preset
        spec = PRESETS[preset]
        self.params = dict(params or {})
        P = self.params
        # the planet (V2-6e, #186): radius, rotation and gravity (Earth's unless the preset or params set them); the rest of its
        # settings (day, year, sun, orbit, gases) are the air physics' own
        pl = dict(spec.get('planet', {}), **P.get('planet', {}))
        self.planet = dict(PLANET, **{k: v for k, v in pl.items() if k in PLANET})
        self.grav = self.planet['grav']
        self.grid = gridmod.for_planet(gridmod.get(n), **self.planet)
        turn = P.get('grid_turn', spec.get('grid_turn'))          # (#562) (degrees, about longitude): the grid's pentagons off the poles
        if turn:
            self.grid = gridmod.turned(self.grid, *turn)
        self.dg = DeviceGrid(self.grid)
        built = state if state is not None else spec['build'](self.grid)
        h, b, u = built[:3]
        extra = built[3] if len(built) > 3 else {}
        h, u = np.asarray(h, dtype=float), np.asarray(u, dtype=float)
        self.air = spec.get('air')                       # air layers (V2-2a): h is mass per area, θ per layer
        # the dry air's gases (V2-6e, #216): by mole fraction, from the params' physics, the preset's or the planet; none, the old constants
        self.gas = air_props((P.get('physics', {}) or {}).get('gases') or ((self.air or {}).get('physics', {}) or {}).get('gases') or pl.get('gases'),
                             t_cp=pl.get('t_cp'), o3=pl.get('o3'))   # (V2-7) CO2's heat capacity at the air's temperature; ozone
        if self.air and state is None and self.grav != GRAV:
            h = h * (GRAV / self.grav)                   # (#186) the builders' pressures kept: their masses are Earth's
        if layers and layers != h.shape[0]:
            assert h.shape[0] == 1
            h, u = np.repeat(h / layers, layers, axis=0), np.repeat(u, layers, axis=0)
            P.setdefault('gprime', [0.0] * (layers - 1))
        self.L = h.shape[0]
        gp = P.get('gprime', spec.get('gprime', [0.0] * (self.L - 1)))
        gp = gp(self.grid) if callable(gp) else gp
        self.gprime = [float(x) for x in np.atleast_1d(gp)][:self.L - 1]
        dt = P.get('dt', spec['dt'](n))
        self.dt = float(dt)
        nu4 = P.get('nu4', visc4(self.grid, P['visc4_U']) if 'visc4_U' in P else visc4(self.grid, spec.get('visc4_U', 0.0)))
        self.b = cp.asarray(b, dtype=float)
        floor = P.get('floor', spec.get('floor', 10.0 if self.air else 1.0))   # (V2-7) a preset's own: a thinner air's (Mars)
        self.core = Layers(self.dg, self.L, b=self.b, grav=self.grav, gprime=self.gprime, drag=P.get('drag', spec.get('drag', 0.0)),
                           stress=P.get('stress', spec.get('stress', 0.0)),
                           nu4=nu4, floor=floor, rotation=P.get('rotation', 1.0),
                           div_damp=P.get('div_damp', DIV_DAMP),
                           air=dict(t_ref=self.air.get('t_ref', 288.0), cp=self.gas['cp'], kappa=self.gas['kappa'], rd=self.gas['rd'],
                                    hyb_n=int((P.get('hybrid', self.air.get('hybrid')) or {}).get('n', 0)),
                                    hyb_pgf=int((P.get('hybrid', self.air.get('hybrid')) or {}).get('pgf', 0)),
                                    hyb_ref=_hyb_ref((P.get('hybrid', self.air.get('hybrid')) or {}), self.gas['rd'], self.grav)) if self.air else None,
                           vmix=P.get('vmix', spec.get('vmix', 0.0)),
                           ri_mix=P.get('ri_mix', spec.get('ri_mix', 0.0)),
                           iface=visc4(self.grid, P.get('iface_U', spec.get('iface_U', IFACE_U if spec.get('air') else 0.0))),
                           thin_wind=P.get('thin_wind', spec.get('thin_wind', THIN_WIND if spec.get('air') else 0.0)), thin_skip=int(P.get('thin_skip', spec.get('thin_skip', 0))),
                           shelf=P.get('shelf', spec.get('shelf', 0.0)),
                           flux_force=P.get('flux_force', spec.get('flux_force', 0)))   # (V2-7, #253; off by default)   # (air, V2-6b: a layer squeezed below it over terrain loses its pressure force, as the sea's over its floor, #97)
        self.dynamics = P.get('dynamics', spec.get('dynamics', True))
        self.tracer = P.get('tracer', spec.get('tracer', True))   # transport the demo tracer psi (off for air: #42)
        if nu4:
            lam = self.core.lap_max()
            if nu4 * lam * lam * self.dt > 1.0:
                raise ValueError(f'nu4 {nu4:.3g} m^4/s is unstable at dt {self.dt:g} s on n = {n} (nu4*lambda^2*dt = '
                                 f'{nu4 * lam * lam * self.dt:.2f}; keep it <= 1: nu4 <= {1.0 / (lam * lam * self.dt):.3g})')
        # gas tracers (V2-6e, #217): CO2, N2O and CH4 carried by the air, per layer, with exact budgets; the k-tables read them
        self.gas_on = bool(self.air) and P.get('gas_tracers', spec.get('gas_tracers', 0)) > 0
        self.tr = Transport(self.dg, layers=self.L, beta=P.get('beta', BETA), tracers=4 + (len(GAS_TRACERS) if self.gas_on else 0))
        self.h, self.u = cp.asarray(h), cp.asarray(u)
        self.M = self.h * cp.asarray(self.grid.areaCell)[None, :]
        self.psi = cp.asarray(np.tile(cosine_bell(self.grid), (self.L, 1)))
        self.STATE = World.STATE
        if self.air:
            phys = dict(self.air.get('physics', {}), floor_=floor, **P.get('physics', {}))
            phys.update({k: v for k, v in pl.items() if k not in PLANET}, grav=self.grav)      # the planet's day, year, sun, orbit, gases (#186)
            if self.grav != GRAV:
                phys.setdefault('mu_ref', P0 / self.grav)
                phys.setdefault('mu_bl', 1.0e4 / self.grav)
            phys = {k: (v(self.grid) if callable(v) else v) for k, v in phys.items()}     # e.g. θ* from the case
            if self.gas['defs']:                                                          # (#216) the air's own constants
                phys.update(cp=self.gas['cp'], kappa=self.gas['kappa'], air_rd=self.gas['rd_col'], air_defs=list(self.gas['defs']) + list(phys.get('air_defs') or []),
                            air_cia=list(self.gas['rad']['cia']))                   # (#226) its radiation
            if self.gas_on:                                                               # (#217) the column records its moves
                phys['air_defs'] = list(phys.get('air_defs') or []) + ['-DGASX']
            hyb = P.get('hybrid', self.air.get('hybrid'))                             # (V2-7 H1, #349) terrain-following layers at the bottom
            if hyb:
                phys['hyb_n'] = float(hyb['n'])
            self.physics = AirPhysics(self.dg, self.L, phys, mean_sun=P.get('mean_sun', self.air.get('mean_sun', False)),
                                      forcing=self.air.get('forcing', 'radiation'),
                                      longwave=P.get('longwave', self.air.get('longwave', 'gray')))
            # radiation steps (V2-6a): the k-tables' longwave every rad_dt s (an hour), and on the first tick
            self.rad_every = max(1, int(round(P.get('rad_dt', self.air.get('rad_dt', 3600.0)) / self.dt)))
            self.theta = cp.asarray(np.asarray(extra['theta'], dtype=float))
            self.Ts = cp.asarray(np.asarray(extra['Ts'], dtype=float))
            self.time = cp.zeros(1)
            self.k_cmt = self.dg.kernel('cmt_edge', 'layers.cu') if self.physics.cmt else None
            self.STATE = World.STATE + ('theta', 'Ts', 'time')
            if self.gas_on:                               # (#217) each gas's mole fraction per layer, starting uniform
                self.gx = cp.stack([cp.full((self.L, self.grid.N), float(self.physics.p.get(k, v))) for k, v in GAS_TRACERS])
                self.gas_src = cp.zeros((len(GAS_TRACERS), self.grid.N))   # surface sources, mole fraction x kg/m^2/s of air
                self.k_gas = {n: self.dg.kernel(n, 'air.cu', self.physics.defs) for n in ('gas_src',)}
                self.STATE = self.STATE + ('gx',)
            if self.physics.frost is not None:            # (V2-7, #236) CO2 frost on the ground (kg/m²)
                self.frost = self.physics.frost
                if 'frost' in extra:
                    self.frost[...] = cp.asarray(np.asarray(extra['frost'], dtype=float))
                self.STATE = self.STATE + ('frost',)
            self.moist = self.physics.moist
            if self.moist:                                # vapor per layer (kg/kg) and sea ice (kg/m²): V2-2b
                self.q = cp.asarray(np.asarray(extra['q'], dtype=float))
                self.ice = cp.asarray(np.asarray(extra.get('ice', np.zeros(self.grid.N)), dtype=float))
                self.STATE = self.STATE + ('q', 'ice')
                self.cw = None
                if self.physics.p['cloud'] > 0:              # cloud water per layer (kg/kg), #95
                    self.cw = cp.zeros_like(self.q)
                    self.STATE = self.STATE + ('cw',)
            self.hyb = None
            if hyb:
                from .hybrid import Hybrid
                if self.gas_on:
                    raise ValueError('the hybrid remap does not carry the gas tracers yet (H2)')
                self.hyb = Hybrid(self.dg, self.L, hyb['n'], hyb['top'], hyb['frac'], floor, self.grav, self.gas['cp'], self.gas['kappa'])
                from .atmosphere import PAR_ORDER
                self.hyb.stars = self.physics.par[len(PAR_ORDER):len(PAR_ORDER) + self.L - 1].copy()
                self.hyb.mixing = int(hyb.get('mix', 0))
                self.hyb.sc = float(hyb.get('sc', 0.0))           # (#354) the top-down mixing from the boundary layer's top's cooling
                self.hyb.ent = float(hyb.get('ent', 0.0))         # (#354) the entrainment at its top, Lock's A
                self.hyb.sc_cloud = int(hyb.get('sc_cloud', 0))   # (#355) sc driven by the cloud top's in-cloud cooling
                self.hyb.dsc = float(hyb.get('dsc', 0.0))         # (#586) decoupled cloud layers' own cloud-top mixing, Lock's A
                self.hyb.inv = float(hyb.get('inv', 0.0))         # (#405) entrainment through the reconstructed inversion
                self.hyb.lcl = float(hyb.get('lcl', 0.0))         # (#391) a cumulus-topped layer's eddies stop at its cloud base
                self.hyb.lockcu = int(hyb.get('lockcu', 0))       # (#514) Lock's entrainment off under cumulus (with lcl)
                self.hyb.rinv = int(hyb.get('rinv', 0))           # (#409) the remap's slabs from the reconstructed inversion
                self.hyb.cg = float(hyb.get('cg', 0.0))           # (#414) the zone's non-local transport (Holtslag & Boville 1993)
                self.hyb.plm = int(hyb.get('plm', 1))             # (#473) the remap's slabs on limited linear profiles (1, #351) or upwind (0)
                self.hyb.multi = int(hyb.get('multi', 0))         # (#474) the remap's slabs past their donor from the layers beyond
                if self.hyb.mixing and (self.hyb.sc > 0 or self.hyb.inv > 0):   # (#414: inv's V_sc reads the radiative cooling too)
                    self.physics.qrk = cp.zeros((self.L, self.grid.N))
                tau = float(hyb.get('tau', 0.0))                    # (#351) the zone's top back to its share over tau (0: every step)
                self.hyb.relax = min(1.0, self.dt / tau) if tau > 0 else 1.0
        else:
            self.moist = False
            self.hyb = None
        # Land (V2-4a, #84): a mask from the preset, with a soil bucket whose capacity grows with height (v1's rule)
        land = spec['land'](self.grid) if spec.get('land') is not None else None
        self.land = self.soil = self.soilcap = self.cap = self.pond = self.snow = self.routing = self.mouth = None
        if land is not None:
            p = self.physics.p
            self.land = cp.asarray(np.asarray(land, dtype=float))
            self.soilcap = cp.asarray(p['soil_base'] + p['soil_per_m'] * np.maximum(cp.asarray(b).get(), 0.0))   # (#243: soil_per_m 0 by default, v1's height term dropped)
            self.soil = 0.5 * self.soilcap
            self.pond, self.snow = cp.zeros(self.grid.N), cp.zeros(self.grid.N)
            if p.get('snow_start', 0) > 0 and state is None and self.moist:  # (#222) an ice sheet starts under its firn, as snow
                self.snow[...] = cp.minimum(self.ice * self.land, p['rho_firn'] * p['firn'] if p['firn'] > 0 else p['snow_cover'])
            bw = None
            if P.get('route_fill', spec.get('route_fill', 0)):           # (#481) the water's terrain with its pits filled
                from .land import fill_pits
                bw = cp.asarray(fill_pits(self.b.get(), np.asarray(land), self.grid.nbr, self.grid.deg))
            self.routing = LandWater(self.dg, self.b, self.land, self.soilcap, self.pond, self.soil, self.ice, rho_ice=p['rho_ice'], bw=bw,
                                     **({} if self.grav == GRAV else dict(grav=self.grav)))   # (Earth: the ice flow's own 9.81)
            self.mouth = self.routing.mouth
            self.STATE = self.STATE + ('soil', 'pond', 'snow', 'mouth')
            self.firn = None
            if p['firn'] > 0:                                    # the firn's temperature (V2-6d, #160)
                self.firn = cp.full(self.grid.N, p['Tf'])
                self.STATE = self.STATE + ('firn',)
            self.cap = self.land * p['c_land'] + (1 - self.land) * p['c_slab']   # (the ocean's own when coupled)
            if p['cover'] > 0:                                   # land cover (V2-6b, #132)
                if spec.get('cover') is None:
                    raise ValueError('land cover (cover) needs the preset cover map (cover)')
                self.physics.cover = cp.asarray(np.asarray(spec['cover'](self.grid), dtype=float))
        # The ocean under the air (V2-3): its mixed layer's temperature is the air's surface temperature
        self.sea = None
        if spec.get('ocean') is not None:
            from .ocean import Ocean
            ocfg = dict(spec['ocean'], **P.get('ocean', {}))
            self.surface_drag = ocfg.pop('surface_drag')
            self.sea = Ocean(self.dg, ocfg, Tsurf=extra['Ts'], state=extra.get('ocean'), land=land,
                             c_land=self.physics.p['c_land'], c_deep=self.physics.p['c_deep'], grav=self.grav,
                             day_s=self.physics.p['day_s'] if self.air else 86400.0,
                             soil=dict(dz=self.physics.p.get('soil_dz') or (), c=self.physics.p.get('c_soil', C_SOIL),
                                       k=self.physics.p.get('k_soil', K_SOIL)) if self.air else None)
            ratio = self.sea.cfg['dt'] / self.dt
            if abs(ratio - round(ratio)) > 1e-9 or round(ratio) < 1:
                raise ValueError(f'the ocean step {self.sea.cfg["dt"]} s must be a whole number of air steps ({self.dt} s)')
            self.ocean_every = int(round(ratio))
            if self.routing is not None:
                self.routing.ice_prev = self.sea.ice_prev
            self.Ts = self.sea.T[0]                          # a view: the air's surface physics heats the mixed layer
            self.oh, self.ou, self.oT, self.oM, self.oS = self.sea.h, self.sea.u, self.sea.T, self.sea.M, self.sea.S
            self.STATE = tuple(k for k in self.STATE if k != 'Ts') + ('oh', 'ou', 'oT', 'oM', 'oS')
            if self.sea.soil is not None:                    # (#218) the land column's temperatures
                self.oTg = self.sea.Tg
                self.STATE = self.STATE + ('oTg',)
            if self.sea.cfg.get('fine_n'):                   # (#518) the ocean on a finer grid under this one
                from .fineocean import FineOcean
                fo = self.sea.fine = FineOcean(self, self.sea, int(self.sea.cfg['fine_n']))
                self.foh, self.fou, self.foT, self.foM, self.foS = fo.o.h, fo.o.u, fo.o.T, fo.o.M, fo.o.S
                self.STATE = self.STATE + ('foh', 'fou', 'foT', 'foM', 'foS')
            if spec.get('ocean_init') is not None and extra.get('ocean') is None:   # (#441) the layers' water from observations
                spec['ocean_init'](self)
                if self.sea.fine is not None:                # (#518) the fine ocean's too
                    from types import SimpleNamespace
                    fo = self.sea.fine
                    spec['ocean_init'](SimpleNamespace(sea=fo.o, grid=fo.g5, land=fo.o.land))
                    fo.o.update_cap()
            self._sync_sea()
        # a planet's ground without an ocean (V2-7, #238; Mars): its albedo map, and a column under the skin from its thermal inertia
        self.ground = None
        if self.air and self.sea is None and spec.get('albedo') is not None:
            self.physics.salb = cp.asarray(np.asarray(spec['albedo'](self.grid), dtype=float))
        if self.air and self.sea is None and spec.get('ground') is not None:
            from .ground import Ground
            gs = spec['ground']
            self.ground = Ground(self.dg, self.Ts, gs['ti'](self.grid), gs['dz'], rho_c=gs['rho_c'], skin=gs['skin'])
            if 'gTg' in extra:
                self.ground.Tg[...] = cp.asarray(np.asarray(extra['gTg'], dtype=float))
            self.cap, self.gTg = self.ground.cap, self.ground.Tg
            self.STATE = self.STATE + ('gTg',)
        # Moon and tides (V2-6f, #228): the tide-generating force on the ocean and the mixing its dissipation drives
        self.tides = None
        tides = P.get('tides', spec.get('tides'))
        if tides is not None and tides is not False:
            if self.sea is None or not self.air:
                raise ValueError('tides need the coupled ocean under air')
            from .tides import Tides
            fo = self.sea.fine                                # (#518) on the fine ocean, where there is one
            tg, tdg, tsea = (self.grid, self.dg, self.sea) if fo is None else (fo.g5, fo.dg5, fo.o)
            self.tides = Tides(tdg, tsea, self.physics.p, self.planet['radius'], tides,
                               rough=spec['rough'](tg) if spec.get('rough') is not None else None,
                               nbot=spec['nbot'](tg) if spec.get('nbot') is not None else None)
        # (V2-7, #241) the air's stress on the ground of a world without an ocean, the drags' kinetic energy returned as its heat (diss,
        # as the ocean's): the surface layer's rho C_D U where the world has one, else the bulk form's (bulk_c)
        self.ground_drag = (self.air and self.sea is None and self.physics.forcing == 'radiation'
                            and (self.physics.sfc or self.physics.p['bulk_c'] > 0))
        self.diss = self.sea.diss if self.sea is not None else cp.zeros(self.grid.E) if self.air else None
        if self.ground_drag and self.physics.cd is None:
            self.physics.cd = cp.zeros(self.grid.N)
        self._bare = cp.ones(self.grid.N) if self.ground is not None and self.land is None else None   # (#562) bare ground everywhere, for the surface layer
        # (#562) a world without air: what drives its flow, the winds eased toward the start's own over jet_tau s (0 = off), its waves with them;
        # uref: the wind eased toward (the preset's jet)
        self.jet = None
        jt = P.get('jet_tau', spec.get('jet_tau', 0.0))
        if not self.air and jt > 0:
            ur = spec['uref'](self.grid) if spec.get('uref') is not None else u
            self.jet = (cp.ElementwiseKernel('T r, T a', 'T u', 'u += a * (r - u)', 'jet_ease'), cp.asarray(np.asarray(ur, dtype=float)), 1.0 - np.exp(-self.dt / float(jt)))
        # the mountains' drag (V2-6b, #127): Lott & Miller (1997) from the sub-grid orography
        self.oro = None
        if self.air and self.physics.p['oro'] > 0:
            from .orodrag import OroDrag
            if spec.get('sso') is None:
                raise ValueError('the mountain drag (oro) needs the preset sub-grid orography (sso)')
            self.oro = OroDrag(self.dg, self.L, spec['sso'](self.grid), self.physics.p, self.dt)
        # the gravity waves not tied to the ground (#128): Alexander & Dunkerton (1999)
        self.gw = None
        if self.air and self.physics.p['gw'] > 0:
            from .orodrag import WaveDrag
            self.gw = WaveDrag(self.dg, self.L, self.physics.p, self.dt)
            if self.physics.p.get('gw_conv', 0.0) > 0 or self.physics.p.get('gw_kel', 0.0) > 0:   # (#188, #233) the column's convective rain
                self.gw.conv = self.physics.rainp[2]
        # (V2-7, #245) the empty-cell brake: brake_tau (s; 0 = off) relaxes an edge wind out of a nearly empty cell toward the wind of
        # the full cell it blows into (below thin_wind, fully at twice the floor)
        self.brake = None
        tau = P.get('brake_tau', spec.get('brake_tau', 0.0))
        if self.air and tau > 0 and self.L > 1 and self.core.thin_wind > 2 * self.core.floor:
            from .orodrag import EmptyBrake
            self.brake = EmptyBrake(self.dg, self.L, self.core.floor, self.core.thin_wind, float(tau))
            if self.diss is None:
                self.diss = cp.zeros(self.grid.E)
        # (V2-7c, #480) the waves' dissipation at the model's top: top_tau (days; 0 = off) relaxes the top top_k layers' winds to rest
        self.topd = None
        ttau = P.get('top_tau', spec.get('top_tau', 0.0))
        if self.air and ttau > 0 and self.L > 2:
            if int(P.get('top_mode', spec.get('top_mode', 0))) == 1:   # (#511) the lid on the eddies only (off: on the whole wind)
                from .orodrag import EddyLid
                self.topd = (None, EddyLid(self.dg, self.grid, float(ttau) * 86400.0, int(P.get('top_k', spec.get('top_k', 1)))), 0)
            else:
                self.topd = (self.dg.kernel('top_edge', 'drag.cu'), float(ttau) * 86400.0, int(P.get('top_k', spec.get('top_k', 1))))
            if self.diss is None:
                self.diss = cp.zeros(self.grid.E)
        # (V2-7, #247) the flux-consistent wind: wind_cap (0/1; 0 = off) keeps of an edge wind out of a cell whose outflow the floor's limiter
        # cut to the share s only s of itself, the speed of the air it moved (drag.cu wind_cap)
        self.wind_cap = None
        if self.air and self.dynamics and P.get('wind_cap', spec.get('wind_cap', 0)):
            # (#510) wind_cap 2: the momentum the cap takes goes to the nearest layer at the edge holding real air (compiled only then)
            self.wind_cap = self.dg.kernel('wind_cap', 'drag.cu', ('-DWCAPM',) if int(P.get('wind_cap', spec.get('wind_cap', 0))) == 2 else ())
            if self.diss is None:
                self.diss = cp.zeros(self.grid.E)
        if self.air:
            self.core.update_gfast(self.h, self.theta)
        # fast sub-steps per step: from the fastest column, with 20% room
        self.nfast = int(P.get('nfast', math.ceil(1.2 * self.core.substeps(self.h, self.dt))))
        P['nfast'] = self.nfast                         # saved with the world, so a reload continues identically
        self.tick = self._tick_start = 0
        self._Fm, self._M1 = cp.zeros_like(self.u), cp.zeros_like(self.M)
        # A blocking stream: work on it orders with the default stream, so reads after step() see the results.
        self._stream = cp.cuda.Stream(non_blocking=False)
        self._graphs, self._tick0 = {}, 0                 # one captured graph per kind of tick (air; + ocean; + mixing; + radiation)
        self._rad0 = 0                                    # the tick radiation steps count from (the first after a build or load)
        self.recorder = None
        self.geology = None                               # geology's accumulators (V2-6e, #220), off unless asked for
        if P.get('geology'):
            self._geology_on()

    STATE = ('h', 'u', 'M', 'psi')

    def _geology_on(self):
        from .geology import Geology
        if not self.moist:
            raise ValueError("geology's accumulators (geology) need moist air")
        p = self.physics.p
        self.geology = Geology(self.dg, self.dt, p['day_s'], self.Ts, p['Tf'], land=self.land)
        self.geo, self.geo_ring, self.geo_clock = self.geology.acc, self.geology.ring, self.geology.clock
        self.STATE = self.STATE + ('geo', 'geo_ring', 'geo_clock')
        if self.routing is not None:
            self.routing.geo = self.geology

    def enable_geology(self):
        """Geology's accumulators (V2-6e, #220) on in a built world, from zero; saved with it from now on, and the captured
        step graphs dropped so the sums are in them."""
        if self.geology is None:
            self.params['geology'] = 1
            self._geology_on()
            self._graphs.clear()
            self._tick0 = self.tick
        return self.geology

    def _sync_sea(self):
        """The ocean's quantities derived from the state (after creation or loading): the mixed layer's heat capacity, and
        the sea ice the fresh-water flux counts its change from."""
        self.sea.update_cap()
        if self.moist:
            cp.copyto(self.sea.ice_prev, self.ice)

    def enable_ice_drift(self, wind=0.02):
        """Sea-ice drift (V2-6e, #185) on in a built world; its captured step graphs are dropped so the drift is in them."""
        self.sea.enable_ice_drift(wind)
        self._graphs.clear()
        self._tick0 = self.tick

    def _kind(self, tick):
        """0: air only; 1: with an ocean step; 2: with an ocean step and the mixed layer's mixing."""
        if self.sea is None or (tick + 1) % self.ocean_every:
            return 0
        return 2 if (tick + 1) % (self.ocean_every * self.sea.mix_every) == 0 else 1

    def _radiates(self, tick):
        return self.air and self.physics.lw is not None and (tick - self._rad0) % self.rad_every == 0

    def _tick(self, kind=0, rad=False):
        """One tick's kernels, on fixed buffers (no allocation), so the sequence can be captured as a graph:
        the layers' dynamics, transport of the tracer (and θ), then for air the column physics and the θ* crossings."""
        rec = self.recorder                                   # the ocean's forcing being recorded (spinup.Recorder)
        if self.dynamics:
            self.core.step(self.h, self.u, self.dt, self.nfast, self._Fm, theta=self.theta if self.air else None)
            if self.jet is not None:                          # (#562)
                self.jet[0](self.jet[1], self.jet[2], self.u)
            self.tr.mass_after(self.M, self._Fm, self._M1)
            # every tracer through the same launches (V2-5)
            moved = ([self.psi] if self.tracer else []) + ([self.theta] if self.air else [])
            if self.moist:
                moved += [self.q] + ([self.cw] if self.cw is not None else [])
            if self.gas_on:
                moved += [self.gx[j] for j in range(len(GAS_TRACERS))]
            if moved:
                self.tr.step_many(self.M, self._M1, self._Fm, moved, order=3)
            cp.copyto(self.M, self._M1)
            if self.core.iface:                     # (V2-7, #279) the interfaces' smoothing, its own step, its tracers upwind
                self.core.iface_step(self.h, self.u, self.theta, self.dt, self._Fm)
                self.tr.mass_after(self.M, self._Fm, self._M1)
                if moved:
                    self.tr.step_many(self.M, self._M1, self._Fm, moved, order=1)
                cp.copyto(self.M, self._M1)
                self.core.iface_apply_heat(self.h, self.theta)
        if self.sea is not None:
            # the wind stress, exactly, with its kinetic energy back as the air's heat
            g, i32, R = self.dg, np.int32, self.dg.dtype.type
            if rec:
                rec.pre_couple()
            if self.air and self.physics.sfc:
                self.physics.surface(self.h, self.theta, self.Ts, self.u, q=self.q if self.moist else None,
                                     ice=self.ice if self.moist else None, land=self.land)
            self.sea.couple(self.h, self.u, self.surface_drag, self.dt, cd=self.physics.cd if self.air else None)
        elif self.ground_drag:                                    # (V2-7, #241) the ground's drag where there is no ocean
            g, i32, R, ph = self.dg, np.int32, self.dg.dtype.type, self.physics
            if ph.sfc:
                # (#562) a world of bare ground (a ground column and no land mask) has the land's roughness, not a sea's
                ph.surface(self.h, self.theta, self.Ts, self.u, q=self.q if self.moist else None,
                           ice=self.ice if self.moist else None, land=self.land if self.land is not None or self.ground is None else self._bare)
            else:
                ph._speed(self.u)
                ph.k['bulk_drag'](*grid_dims(g.N), (i32(g.N), i32(self.L), ph.par, ph.uabs, self.h, self.theta, self.Ts, ph.cd))
            ph.k['ground_stress'](*grid_dims(g.E), (i32(g.N), i32(g.E), i32(self.L), self.h, self.u, g.eI, g.eJ, ph.cd, R(self.dt), self.diss))
        elif self.air and (self.oro is not None or self.gw is not None or self.brake is not None or self.topd is not None or self.wind_cap is not None):
            self.diss.fill(0)
        if self.air and (self.sea is not None or self.ground_drag or self.oro is not None or self.gw is not None or self.brake is not None or self.topd is not None or self.wind_cap is not None):
            g, i32, R = self.dg, np.int32, self.dg.dtype.type
            if self.oro is not None:
                self.oro.apply(self.h, self.theta, self.u, self.dt, self.diss)
            if self.gw is not None:
                self.gw.apply(self.h, self.theta, self.u, self.dt, self.diss)
            if self.brake is not None:
                self.brake.apply(self.h, self.u, self.dt, self.diss)
            if self.topd is not None:
                kt, tt, nt = self.topd
                if kt is None:
                    tt.apply(self.h, self.u, self.dt, self.diss)
                else:
                    kt(*grid_dims(g.E), (i32(g.N), i32(g.E), i32(nt), self.h, g.eI, g.eJ, R(tt), R(self.dt), self.u, self.diss))
            if self.wind_cap is not None:
                self.wind_cap(*grid_dims(g.E), (i32(g.N), i32(g.E), i32(self.L), self.h, g.eI, g.eJ, self.core.F, self.core.scale, self.u, self.diss))
            if rec and self.sea is not None:
                rec.post_couple()
            self.core.k['vmix_heat'](*grid_dims(g.N), (i32(g.N), i32(self.L), self.h, self.diss, g.cellEdge, g.le, g.de,
                                                       g.areaCell, R(self.grav), R(self.core.cpa), R(self.core.kap), R(P0), self.theta))
        elif self.sea is not None:
            if rec:
                rec.post_couple()
        if self.air:
            if rad:
                self.physics.radiate(self.h, self.theta, self.Ts, self.time, self.rad_every * self.dt,
                                     q=self.q if self.moist else None, cw=self.cw if self.moist else None,
                                     gx=self.gx if self.gas_on else None)
            if rec:
                rec.pre_column()
            if self.sea is not None:                             # (#441) the hybrid ocean's block takes layer 0's change
                self.sea.mark_T()
            self.physics.column(self.h, self.theta, self.Ts, self.u, self.time, self.dt,
                                q=self.q if self.moist else None, ice=self.ice if self.moist else None,
                                cap=self.sea.cap if self.sea is not None else self.cap,
                                qocean=self.sea.qocean if self.sea is not None else None,
                                qsw=self.sea.qsw if self.sea is not None else None,
                                land=self.land, soilcap=self.soilcap, soil=self.soil, pond=self.pond, snow=self.snow,
                                cw=self.cw if self.moist else None, elev=self.b, firn=getattr(self, 'firn', None),
                                gx=self.gx if self.gas_on else None)
            if self.physics.frost is not None:                   # (V2-7, #236) the air CO2 frost took or gave, out of the layers
                self.physics.frost_mass(self.h, self.M, self.u, self.theta)
            if self.ground is not None:                          # (V2-7, #238) the ground column under the skin
                self.ground.step(self.Ts, self.dt)
            if rec:
                rec.post_column()
            if self.geology is not None:
                self.geology.column(self.physics.rain, self.physics.evap, ice=self.ice if self.land is not None else None)
            if self.sea is not None:
                self.sea.ground(self.dt)
                self.sea.accumulate(self.dt, self.physics.evap, self.physics.rain, self.ice, self.mouth)
            if self.L > 1:
                self.core.exchange(self.physics.wx, self.h, self.u, self.M, self.psi, theta=self.theta)
                if self.air and self.physics.cmt:          # (#596) and convection's own momentum transport, its kinetic energy to heat
                    c, g, i32, R = self.core, self.dg, np.int32, self.dg.dtype.type
                    self.k_cmt(*grid_dims(g.E), (i32(g.N), i32(g.E), i32(self.L), self.physics.wx[self.L:], self.h, self.theta, g.eI, g.eJ, R(self.physics.cmt),
                                                 R(self.grav), R(c.kap), R(P0), R(c.kap * c.cpa), self.u, self.diss))
                    c.k['vmix_heat'](*grid_dims(g.N), (i32(g.N), i32(self.L), self.h, self.diss, g.cellEdge, g.le, g.de, g.areaCell, R(self.grav), R(c.cpa), R(c.kap), R(P0), self.theta))
                if self.hyb is not None:                   # (H1, #349) the terrain-following layers' shares restored, with their air's theta,
                    self.hyb.remap(self.h, self.theta, self.q if self.moist else None, self.cw if self.moist else None)   # vapor, water, wind
                    self.core.exchange(self.hyb.wx, self.h, self.u, self.M, self.psi, theta=self.theta, visc=False, plm=self.hyb.plm > 0)
                    if self.hyb.mixing:                    # (H2, #353) the boundary layer's eddy diffusion through the zone
                        self.hyb.mix(self)
                if 'floor_theta' in self.physics.k:        # (#505) the floor-mass layers' theta within their edges again
                    self.physics.floor_theta(self.h, self.theta)
                if self.gas_on:                            # (#217) the exchange's own moves already carried them in the column; their sources
                    gN, i32, R = grid_dims(self.grid.N), np.int32, self.dg.dtype.type
                    G = i32(len(GAS_TRACERS))
                    self.k_gas['gas_src'](*gN, (i32(self.grid.N), i32(self.L), G, self.gas_src, self.h, R(self.dt), self.gx))
        if kind:
            if rec and kind == 2:
                rec.pre_mix()
            if self.tides is not None:                                     # (#228) the force at the ocean step's middle
                self.tides.force(self.time, 0.5 * self.sea.cfg['dt'])
            self.sea.step(mix=kind == 2)
            if self.tides is not None:
                self.tides.mix(self.sea.cfg['dt'])
            if self.moist and self.sea.cfg['ice_drift'] > 0:              # sea-ice drift (V2-6e, #185)
                self.sea.drift_ice(self.ice, self.u, self.physics.p['rho_ice'])
        if self.routing is not None and (kind or self.sea is None):     # on the ocean's step (1 h), or every step
            self.routing.step(self.sea.cfg['dt'] if self.sea is not None else self.dt)

    def step(self, k=1, graph=True):
        """k ticks. The first tick runs directly (and compiles the kernels); after that the tick is captured once
        as a CUDA graph and replayed with a single launch per tick (SPEC §9 #18). graph=False runs every tick
        directly; the results are bit-identical (test REPRO)."""
        for _ in range(k):
            self.launch_tick(graph)
        self._stream.synchronize()
        return self

    def launch_tick(self, graph=True):
        """Queue one tick on this world's stream without waiting for it (step() and Ensemble.step() call this)."""
        kind = (self._kind(self.tick), self._radiates(self.tick))
        gr = self._graphs.get(kind)
        if graph and gr is None and self.tick > self._tick0:
            with self._stream:
                self._stream.begin_capture()
                self._tick(*kind)
                gr = self._graphs[kind] = self._stream.end_capture()
        if graph and gr is not None:
            gr.launch(self._stream)
        else:
            with self._stream:
                self._tick(*kind)
        self.tick += 1

    def set_recorder(self, rec):
        """Record the ocean's forcing with rec (spinup.Recorder) from now on, or stop (None); the captured graphs are
        dropped, so the next ticks include (or leave out) the recording."""
        self.recorder = rec
        self._graphs.clear()
        self._tick0 = self.tick

    def track_ocean_heat_transport(self):
        """Sum the ocean currents' heat convergence per cell from now on (Ocean.track_heat_transport); the captured step
        graphs are dropped, so the next steps record the sums."""
        self.sea.track_heat_transport()
        self._graphs.clear()
        self._tick0 = self.tick

    def exchange(self, wx):
        """Move thickness wx (L − 1, N; m, positive up) between neighbouring layers with tracer and momentum."""
        with self._stream:
            self.core.exchange(cp.asarray(wx, dtype=float), self.h, self.u, self.M, self.psi)
        self._stream.synchronize()

    # ---- diagnostics ----
    def totals(self):
        """Deterministic totals per layer and summed: volume Σh·A, prognostic volume ΣM, tracer ΣM·psi; and the
        column's volume-weighted momentum Σ_e l_e d_e Σ_k h_e,k u_k."""
        A = cp.asarray(self.grid.areaCell)
        out = {}
        for k in range(self.L):
            out[f'volume{k}'] = dsum(self.h[k] * A)
            out[f'M{k}'] = dsum(self.M[k])
            out[f'tracer{k}'] = dsum(self.M[k], self.psi[k])
        g = self.grid
        he = 0.5 * (self.h[:, g.eI] + self.h[:, g.eJ])
        out['momentum'] = dsum(cp.sum(he * self.u, axis=0) * cp.asarray(g.le * g.de))
        return out

    def water(self):
        """The air's vapor and cloud water (kg): Σ A Σ_k μ_k (q_k + cw_k)."""
        return dsum(cp.sum(self.h * (self.q if self.cw is None else self.q + self.cw), axis=0), cp.asarray(self.grid.areaCell))

    def energy(self):
        """Total energy (J): kinetic + potential (+ for air the enthalpy and the slab's heat C·Ts; for moist air the
        vapor's latent energy L_v·μq and the ice's −L_f·m)."""
        if self.air:
            A = cp.asarray(self.grid.areaCell)
            e = self.core.energy(self.h, self.u, self.theta)
            if self.sea is not None:
                e += self.sea.heat()
            elif self.ground is not None:                            # (V2-7, #238) the skin and the column under it
                e += self.ground.heat(self.Ts, A)
            elif self.cap is not None:
                e += float(cp.sum(self.Ts * A * self.cap))
            else:
                e += float(cp.sum(self.Ts * A)) * self.physics.p['c_slab']
            if self.moist:
                e += (self.physics.p['Lv'] * float(cp.sum(A * cp.sum(self.h * self.q, axis=0)))
                      - self.physics.p['Lf'] * float(cp.sum(A * self.ice)))
            if self.physics.frost is not None:                       # (V2-7, #236) CO2 frost: the air's enthalpy at T_fref less its latent heat, at the ground's geopotential
                p = self.physics.p
                e += float(cp.sum(A * self.physics.frost * (p['cp'] * p['T_fref'] - p['L_co2'] + self.grav * self.b)))
            if getattr(self, 'firn', None) is not None:              # (#160)
                p = self.physics.p
                e += p['c_ice'] * p['rho_firn'] * p['firn'] * float(cp.sum(A * (self.firn - p['Tf'])))
            return e
        return self.core.energy(self.h, self.u)

    def fields(self):
        """The fields this world can show: air worlds add θ, T, the surface temperature and the surface pressure."""
        base = ['h', 'z', 'eta', 'psi', 'speed', 'vort']
        if not self.air:
            return base
        return (base + ['theta', 'T', 'Ts', 'ps'] + (['Tsurf', 'q', 'rh', 'rain', 'evap', 'ice', 'lightning'] if self.moist else [])
                + (['sst', 'sss', 'mld', 'tthermo', 'tdeep', 'current', 'sla'] if self.sea is not None else [])
                + (['tide'] if getattr(self, 'tides', None) is not None else [])
                + (['land', 'elev', 'soil', 'pond', 'snow'] if self.land is not None else [])
                + (['tsoil'] if self.sea is not None and self.sea.soil is not None else [])
                + (['co2', 'ch4', 'n2o'] if getattr(self, 'gas_on', False) else [])
                + (['g_rain', 'g_rx1', 'g_river', 'g_ftc', 'g_weather'] if getattr(self, 'geology', None) is not None else []))

    def sky(self):
        """(V2-6g, the viewer) The Sun's and the Moon's directions in the planet's frame at the model's time, as the tide kernel
        places them (kernels/tides.cu bodies): dict(t, sun, moon, ra_sun, rot, sun_r, moon_r, day_s, year_s, tilt); None without air."""
        if not self.air:
            return None
        from .tides import sky_par
        if not hasattr(self, '_sky'):
            tid = getattr(self, 'tides', None)
            self._sky = (tid.par if tid is not None else sky_par(self.physics.p, self.planet['radius']), cp.zeros(10),
                         self.dg.kernel('sky_dirs', 'tides.cu'))
        par, out, k = self._sky
        k((1,), (32,), (par, self.time, out))
        o, p = out.get(), self.physics.p
        return dict(t=float(self.time.get()[0]), sun=[float(x) for x in o[:3]], moon=[float(x) for x in o[3:6]], ra_sun=float(o[6]),
                    rot=float(o[7]), sun_r=float(o[8]), moon_r=float(o[9]), day_s=float(p['day_s']), year_s=float(p['year_s']),
                    tilt=float(p['tilt']))

    def field(self, name, layer=0):
        """A cell field (CuPy, float64) for the viewer."""
        g = self.grid
        if name == 'h':
            return self.h[layer]
        if name in ('z', 'eta'):
            top = 0 if name == 'eta' else layer
            return self.b + cp.sum(self.h[top:], axis=0)
        if name == 'psi':
            return self.psi[layer]
        if name == 'theta':
            return self.theta[layer]
        if name == 'Ts':
            return self.Ts
        if name == 'q':
            return self.q[layer] * 1000.0                          # g/kg
        if name == 'sst':
            return self.sea.T[0] - 273.15
        if name == 'land':
            return self.land
        if name == 'elev':
            return self.b
        if name == 'soil':
            return self.soil
        if name == 'pond':
            return self.pond
        if name == 'snow':
            return self.snow
        if name == 'sss':
            return self.sea.S[0]
        if name == 'tthermo':
            return self.sea.T[1] - 273.15
        if name == 'tdeep':
            return self.sea.T[-1] - 273.15
        if name == 'mld':
            return self.sea.h[0]
        if name == 'current':
            d = self.dg
            out = cp.zeros(d.N)
            self.sea.k['cell_speed'](*grid_dims(d.N), (np.int32(d.N), self.sea.u[0], d.cellEdge, d.le, d.de, d.areaCell, out))
            return out
        if name == 'sla':                                          # (V2-6g) the sea level's anomaly from its mean over the sea
            s = self.sea.h.sum(0) + self.sea.b
            wet = (self.land < 0.5) if self.land is not None else cp.ones(self.grid.N, dtype=bool)
            A = cp.asarray(g.areaCell)
            return cp.where(wet, s - cp.sum(s * A * wet) / cp.sum(A * wet), 0.0)
        if name == 'tide':
            return self.tides.V / self.grav
        if name in ('co2', 'n2o', 'ch4'):
            return self.gx[GAS_TRACERS.index(next(t for t in GAS_TRACERS if t[0] == name)), layer] * 1e6
        if name == 'tsoil':
            return self.sea.Tg[min(layer, self.sea.Tg.shape[0] - 1)] - 273.15
        if name.startswith('g_'):
            s = self.geology.summary()
            key = {'g_rain': 'rain', 'g_rx1': 'rx1day', 'g_river': 'river', 'g_ftc': 'ftc', 'g_weather': 'weathering'}[name]
            return cp.asarray(s[key])
        if name == 'Tsurf':                                        # before the first step (of a new or loaded world): the slab
            return self.physics.tsurf if self.tick > self._tick_start else self.Ts
        if name == 'rain':
            return self.physics.rain * 86400.0                      # mm/day
        if name == 'evap':
            return self.physics.evap * 86400.0
        if name == 'lightning':
            return self.physics.flash * 3.15576e13                  # flashes/km²/year
        if name == 'ice':
            return self.ice / self.physics.p['rho_ice']             # m
        if name == 'albedo':                                         # (#238) the surface's, as the shortwave last took it
            return self.physics.swalb[:g.N] if getattr(self.physics, 'swalb', None) is not None else cp.full(g.N, self.physics.p['alb'])
        if name == 'frost':
            return self.frost if getattr(self, 'frost', None) is not None else cp.zeros(g.N)   # kg/m² (V2-7, #236)
        if name == 'rh':
            T = self.field('T', layer)
            p = self.grav * cp.cumsum(self.h, axis=0)
            pt = p - self.grav * self.h
            c_, k_ = self.core.cpa, self.core.kap
            pk = c_ * (p ** (k_ + 1) - pt ** (k_ + 1)) / ((k_ + 1) * (p - pt) * P0 ** k_)
            pm = P0 * (pk[layer] / c_) ** (1 / k_)                   # the layer's pressure, as the column physics uses it
            qs = self.gas['eps'] * 611.0 * cp.exp(17.27 * (T - 273.15) / (T - 35.85)) / pm
            return self.q[layer] / qs
        if name == 'ps':
            return self.grav * cp.sum(self.h, axis=0) / 100.0          # hPa
        if name == 'T':
            p = self.grav * cp.cumsum(self.h, axis=0)
            pt = p - self.grav * self.h
            c_, k_ = self.core.cpa, self.core.kap
            pib = c_ * (p ** (k_ + 1) - pt ** (k_ + 1)) / ((k_ + 1) * (p - pt) * P0 ** k_)
            return (pib * self.theta / c_)[layer]
        if name in ('speed', 'vort'):
            uh = self.u[layer].get()
            if name == 'speed':
                ce = np.where(g.cellEdge >= 0, g.cellEdge, 0)
                ke = np.sum(np.where(g.cellEdge >= 0, g.le[ce] * g.de[ce] * 0.25 * uh[ce] ** 2, 0.0), axis=1)
                return cp.asarray(np.sqrt(2 * ke / g.areaCell))
            z = np.zeros(g.NV)
            np.add.at(z, g.ev1, g.circ1 * g.de * uh)
            np.add.at(z, g.ev2, g.circ2 * g.de * uh)
            z /= g.areaV
            cv = np.where(g.cornerV >= 0, g.cornerV, 0)
            cell = np.sum(np.where(g.cornerV >= 0, z[cv] * g.kite, 0.0), axis=1)
            return cp.asarray(cell / g.areaCell)
        raise KeyError(name)

    def state_hash(self):
        h = hashlib.sha1()
        for k in self.STATE:
            h.update(getattr(self, k).get().tobytes())
        h.update(str(self.tick).encode())
        return h.hexdigest()

    # ---- save / load ----
    def _carried(self):
        """(#438) What the physics carries from one step to the next besides the state: the clouds the next radiation step sees
        (physics.cloudo), the column's convective state and its falling rain (physics.conv, physics.rainp) and the radiation's fluxes held
        between its steps (lw.radf, lw.sub, sw.swf), the ocean's flux accumulators between its mixing steps, the
        sunlight's surface albedo, and the ocean's barotropic mode and tide; without them a loaded world's first
        steps ran on clear skies and zero fluxes, so a restart did not continue the run it was saved from."""
        out = {}
        ph = getattr(self, 'physics', None) if self.air else None
        if ph is not None:
            for nm in ('cloudo', 'conv', 'swalb'):              # (the clouds; the column's convective state; the surface's albedo the next
                v = getattr(ph, nm, None)                         # radiation step's sunlight uses; #456: where the physics has them)
                if isinstance(v, cp.ndarray): out[f'c_{nm}'] = v
            if getattr(ph, 'rainp', None) is not None: out['c_rainp'] = ph.rainp
            if getattr(ph, 'lw', None) is not None: out['c_radf'], out['c_sub'] = ph.lw.radf, ph.lw.sub
            if getattr(ph, 'sw', None) is not None and getattr(ph.sw, 'swf', None) is not None: out['c_swf'] = ph.sw.swf
        # the ocean's air-flux accumulators between its mixing steps, and the ice the last step saw
        for nm in ('fw_acc', 'q_acc', 'sun_acc', 'tau_acc', 'ice_prev', 'qocean', 'qsw', 'diss', 'hml'):   # (#441: the hybrid's mixed-layer depth)
            v = getattr(self.sea, nm, None) if self.sea is not None else None
            if isinstance(v, cp.ndarray): out[f'c_sea_{nm}'] = v
        v = getattr(getattr(self, 'routing', None), 'ice_prev', None)
        if isinstance(v, cp.ndarray): out['c_routing_ice_prev'] = v
        fo = getattr(self.sea, 'fine', None) if self.sea is not None else None
        if fo is not None:                                      # (#518) the fine ocean's
            for nm in ('fw_acc', 'q_acc', 'sun_acc', 'tau_acc', 'hml', 'taum'):
                out[f'c_fo_{nm}'] = getattr(fo.o, nm)
            for nm in ('eta', 'eta_prev', 'ub', 'ub0', 'tide'):
                v = getattr(fo.o.core, nm, None)
                if isinstance(v, cp.ndarray): out[f'c_foc_{nm}'] = v
        # the ocean's barotropic mode (its free surface and depth-mean current, their previous values) and the tide's
        oc = getattr(self.sea, 'core', None) if self.sea is not None else None
        for nm in ('eta', 'eta_prev', 'ub', 'ub0', 'tide'):
            v = getattr(oc, nm, None)
            if isinstance(v, cp.ndarray): out[f'c_oc_{nm}'] = v
        v = getattr(self.sea, 'taum', None) if self.sea is not None else None
        if isinstance(v, cp.ndarray): out['c_sea_taum'] = v
        for nm in ('V', 'dsum'):
            v = getattr(getattr(self, 'tides', None), nm, None)
            if isinstance(v, cp.ndarray): out[f'c_tides_{nm}'] = v
        return out

    def save(self, path):
        meta = dict(kind='insilica-world-v2', n=self.n, preset=self.preset, layers=self.L, dt=self.dt, tick=self.tick,
                    params=self.params, order=self.grid.order, gridHash=gridmod.generator_hash(), sourceHash=source_hash(),
                    rad0=self._rad0)
        savefile.write(path, meta, {**{k: getattr(self, k).get() for k in self.STATE}, 'b': self.b.get(),
                                    **{k: v.get() for k, v in self._carried().items()}})

    @classmethod
    def load(cls, path, physics=None, params=None):
        """physics (#451): physics settings over the saved ones, applied at the build (for switches compiled in, as rhc_top's)."""
        meta, arrays = savefile.read(path)
        if physics:
            meta['params'] = dict(meta.get('params') or {}); meta['params']['physics'] = dict(meta['params'].get('physics') or {}, **physics)
        if params:                                            # (#458: world settings over the saved ones, as thin_wind)
            P0 = dict(meta.get('params') or {})
            for k_, v_ in params.items():                     # (dicts, as 'ocean', merged key by key)
                P0[k_] = dict(P0.get(k_) or {}, **v_) if isinstance(v_, dict) else v_
            meta['params'] = P0
        if meta.get('gridHash') != gridmod.generator_hash() or meta.get('order') != gridmod.DEFAULT_ORDER:
            raise ValueError('save file was made with a different grid generator or cell order')
        extra = {k: arrays[k] for k in ('theta', 'Ts', 'q', 'ice') if k in arrays}
        if 'oT' in arrays:                                     # coupled: the mixed layer is the surface
            extra['Ts'] = arrays['oT'][0]
        w = cls(n=meta['n'], preset=meta['preset'], params=meta['params'],
                state=(arrays['h'], arrays['b'], arrays['u'], extra))
        for k in w.STATE:
            if k in ('firn', 'gx') and k not in arrays:          # (#217: a save without gas tracers starts them uniform)
                continue
            if k == 'oTg' and k not in arrays:                   # (#218: a save without the land column starts it at its deep ground's)
                w.oTg[...] = cp.asarray(arrays['oT'][1] if w.sea.land is not None else arrays['oT'][0])[None, :]
                continue
            if k == 'firn' and k not in arrays:                  # (a save from before the firn: it starts at freezing)
                continue
            a = arrays[k]
            if a.shape != getattr(w, k).shape or a.dtype != np.float64:
                raise ValueError(f'save file array {k}: shape {a.shape} {a.dtype}, expected {getattr(w, k).shape} float64')
            getattr(w, k)[...] = cp.asarray(a)          # into the existing buffers a captured graph uses
        if w.sea is not None:
            w._sync_sea()
        w.tick = w._tick0 = w._tick_start = w._rad0 = meta['tick']
        # (#438) the carried physics and the radiation's step phase, where the save has them (older saves: as before)
        for k, v in w._carried().items():
            if k in arrays and arrays[k].shape == v.shape:
                v[...] = cp.asarray(arrays[k].astype(v.dtype))
        if 'rad0' in meta and all(k in arrays for k in w._carried()):
            w._rad0 = int(meta['rad0'])
        if w.sea is not None:                                # (#487) the mixed layer's heat capacity from the restored mixed layer (c_sea_hml):
            w.sea.update_cap()                               # _sync_sea above ran before it, on the default 50 m (#476)
        return w
