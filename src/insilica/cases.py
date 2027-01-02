"""Initial states. Each case gives (h (L, N), b (N), u (L, E)) as NumPy arrays and the layer settings it needs.

Single-layer benchmarks (Williamson et al. 1992; Galewsky et al. 2004) as in v1's numerics tests, and the
stacked-layer cases of V2-1: external and internal gravity waves, two-layer solid-body flows (Phillips baroclinic
instability, a balanced ocean), and an outcrop over a ridge.
"""
import math
from pathlib import Path

import numpy as np

from .constants import CP_DRY, GRAV, KAPPA, OMEGA, P0, R_DRY, R_PLANET, SOIL_DZ
from .grid import planet_of


def edge_east_north(g):
    """Latitude, longitude and the east/north components of each edge's normal, at the Voronoi edge midpoint xm,
    where analytic winds are sampled (SPEC §9 #17; v1's edgeInfo used xe)."""
    x = g.xm
    lat = np.arcsin(np.clip(x[:, 2], -1, 1))
    lon = np.arctan2(x[:, 1], x[:, 0])
    en = -np.sin(lon) * g.ne[:, 0] + np.cos(lon) * g.ne[:, 1]
    nn = (-np.sin(lat) * np.cos(lon) * g.ne[:, 0] - np.sin(lat) * np.sin(lon) * g.ne[:, 1] + np.cos(lat) * g.ne[:, 2])
    return lat, lon, en, nn


def great_circle(g, lon_c, lat_c):
    c = np.array([math.cos(lat_c) * math.cos(lon_c), math.cos(lat_c) * math.sin(lon_c), math.sin(lat_c)])
    return R_PLANET * np.arccos(np.clip(g.pos @ c, -1, 1))


def cosine_bell(g, lon_c=3 * math.pi / 2, lat_c=0.0, radius=R_PLANET / 3, height=1000.0):
    """Williamson 1's cosine bell (v1 N6): height/2·(1 + cos(π r / R)) within great-circle distance R."""
    dist = great_circle(g, lon_c, lat_c)
    return np.where(dist < radius, 0.5 * height * (1 + np.cos(math.pi * dist / radius)), 0.0)


def default_dt(n):
    """v1's numerics-test steps: 450 s at n = 4, halved per level."""
    return 450.0 * 2.0 ** (4 - n)


def initial_state(g, preset):
    """One layer (h, b, u): Williamson 2 (steady zonal flow), Williamson 5 (zonal flow over an isolated mountain),
    Williamson 6 / 'rh4' (Rossby–Haurwitz wave 4) or the Galewsky jet (a balanced jet with a small bump)."""
    a, Om, G = planet_of(g)                 # the grid's planet (#186): Earth's unless the world sets another
    lat_e, lon_e, en, nn = edge_east_north(g)
    b = np.zeros(g.N)
    if preset == 'w2':
        u0, gh0 = 2 * math.pi * a / (12 * 86400), 2.94e4
        s = np.sin(g.lat)
        h = (gh0 - (a * Om * u0 + u0 * u0 / 2) * s * s) / G
        u = u0 * np.cos(lat_e) * en
    elif preset == 'w5':
        u0, h0, Rm, lc, pc = 20.0, 5960.0, math.pi / 9, -math.pi / 2, math.pi / 6
        s = np.sin(g.lat)
        dl = np.arctan2(np.sin(g.lon - lc), np.cos(g.lon - lc))
        b = 2000 * (1 - np.minimum(Rm, np.hypot(dl, g.lat - pc)) / Rm)
        h = h0 - (a * Om * u0 + u0 * u0 / 2) * s * s / G - b
        u = u0 * np.cos(lat_e) * en
    elif preset == 'rh4':
        om = Kk = 7.848e-6
        R, h0 = 4, 8000.0
        c = np.cos(g.lat)
        A = om / 2 * (2 * Om + om) * c * c + 0.25 * Kk * Kk * c ** (2 * R) * ((R + 1) * c * c + (2 * R * R - R - 2) - 2 * R * R / (c * c))
        B = 2 * (Om + om) * Kk / ((R + 1) * (R + 2)) * c ** R * ((R * R + 2 * R + 2) - (R + 1) ** 2 * c * c)
        C = 0.25 * Kk * Kk * c ** (2 * R) * ((R + 1) * c * c - (R + 2))
        h = h0 + a * a * (A + B * np.cos(R * g.lon) + C * np.cos(2 * R * g.lon)) / G
        ce, se = np.cos(lat_e), np.sin(lat_e)
        ue = a * om * ce + a * Kk * ce ** (R - 1) * (R * se * se - ce * ce) * np.cos(R * lon_e)
        vn = -a * Kk * R * ce ** (R - 1) * se * np.sin(R * lon_e)
        u = ue * en + vn * nn
    elif preset == 'galewsky':
        umax, p0 = 80.0, math.pi / 7
        p1 = math.pi / 2 - p0
        e_n = math.exp(-4 / (p1 - p0) ** 2)

        def ujet(phi):
            phi = np.asarray(phi, dtype=float)
            inside = (phi > p0) & (phi < p1)
            with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
                v = umax / e_n * np.exp(1 / ((phi - p0) * (phi - p1)))
            return np.where(inside, v, 0.0)

        M = 20000
        dphi = math.pi / M
        ph = -math.pi / 2 + (np.arange(1, M + 1) - 0.5) * dphi
        uu = ujet(ph)
        gh = np.concatenate([[0.0], np.cumsum(-a * uu * (2 * Om * np.sin(ph) + np.tan(ph) * uu / a) * dphi)])
        x = (g.lat + math.pi / 2) / dphi
        k = np.minimum(M - 1, np.floor(x).astype(int))
        h = (gh[k] + (x - k) * (gh[k + 1] - gh[k])) / G
        h = h + 10000 - np.sum(h * g.areaCell) / np.sum(g.areaCell)
        h = h + 120 * np.cos(g.lat) * np.exp(-((g.lon / (1 / 3)) ** 2)) * np.exp(-(((math.pi / 4 - g.lat) / (1 / 15)) ** 2))
        u = ujet(lat_e) * en
    else:
        raise ValueError(f'unknown single-layer case {preset!r}')
    return h, b, u


def gravity_wave(g, H, amp=10.0, radius=1.0e6):
    """One layer of depth H at rest with a Gaussian bump of amplitude amp (m) at (0°, 0°)."""
    r = great_circle(g, 0.0, 0.0)
    return (H + amp * np.exp(-(r / radius) ** 2))[None], np.zeros(g.N), np.zeros((1, g.E))


def internal_wave(g, h1, h2, amp=50.0, radius=1.0e6):
    """Two layers at rest, flat free surface, the interface raised by a Gaussian bump (lower layer thicker)."""
    d = amp * np.exp(-(great_circle(g, 0.0, 0.0) / radius) ** 2)
    return np.stack([h1 - d, h2 + d]), np.zeros(g.N), np.zeros((2, g.E))


def internal_wave_speed(gprime, h1, h2, grav=GRAV):
    """Exact internal-mode speed of two Boussinesq layers with a free surface."""
    H = h1 + h2
    return math.sqrt(grav * H / 2 * (1 - math.sqrt(1 - 4 * gprime * h1 * h2 / (grav * H * H))))


def layer_modes(h, gprime, grav=GRAV):
    """Gravity-wave modes of Boussinesq layers h (top first) at rest under a free surface: speeds (fastest, the external
    mode, first), thickness structures V (columns) and W = V⁻¹ (rows project thickness anomalies onto the modes)."""
    L, gg = len(h), [grav] + list(gprime)
    G = np.array([[sum(gg[i] for i in range(k + 1) if j >= i) for j in range(L)] for k in range(L)])
    lam, V = np.linalg.eig(np.diag(np.asarray(h, dtype=float)) @ G)
    o = np.argsort(lam.real)[::-1]
    V = V.real[:, o]
    return np.sqrt(lam.real[o]), V, np.linalg.inv(V)


def mode_bump(g, h, v, amp=10.0, radius=5.0e5):
    """Layers h at rest with a Gaussian bump at (0°, 0°) in the thickness structure v (scaled so that no layer changes by
    more than amp: a linear wave)."""
    d = amp * np.exp(-(great_circle(g, 0.0, 0.0) / radius) ** 2)
    v = np.asarray(v, dtype=float)
    return np.asarray(h, dtype=float)[:, None] + (v / np.abs(v).max())[:, None] * d[None, :]


def solid_body_layers(g, H, U, gprime, b=None):
    """Two layers in steady solid-body zonal rotation, u_k = U_k cos φ, each in exact gradient-wind balance:
    M_k = C_k − (a Ω U_k + U_k²/2) sin²φ, with M_0 = gη and M_1 = gη + g' z_1. Layer area means are H."""
    a, s2 = R_PLANET, np.sin(g.lat) ** 2
    b = np.zeros(g.N) if b is None else b
    m = [-(a * OMEGA * Uk + Uk * Uk / 2) * s2 for Uk in U]
    A = g.areaCell / np.sum(g.areaCell)
    eta_v, z1_v = m[0] / GRAV, (m[1] - m[0]) / gprime
    eta = eta_v + H[0] + H[1] + np.sum(A * b) - np.sum(A * eta_v)
    z1 = z1_v + H[1] + np.sum(A * b) - np.sum(A * z1_v)
    lat_e, _, en, _ = edge_east_north(g)
    return np.stack([eta - z1, z1 - b]), b, np.stack([Uk * np.cos(lat_e) * en for Uk in U])


def zonal_jet_layers(g, H, ujets, gprime, M=20000):
    """Two layers with zonal winds u_k = ujets[k](φ), each in exact gradient-wind balance, integrated from the
    south pole: dM_k/dφ = −a u_k (f + u_k tan φ / a), with M_0 = gη and M_1 = gη + g' z_1. Layer area means are H."""
    a = R_PLANET
    dphi = math.pi / M
    ph = -math.pi / 2 + (np.arange(1, M + 1) - 0.5) * dphi
    Ms = []
    for uj in ujets:
        uu = uj(ph)
        Ms.append(np.concatenate([[0.0], np.cumsum(-a * uu * (2 * OMEGA * np.sin(ph) + np.tan(ph) * uu / a) * dphi)]))
    x = (g.lat + math.pi / 2) / dphi
    k = np.minimum(M - 1, np.floor(x).astype(int))
    at = lambda m: m[k] + (x - k) * (m[k + 1] - m[k])
    m0, m1 = at(Ms[0]), at(Ms[1])
    A = g.areaCell / np.sum(g.areaCell)
    eta_v, z1_v = m0 / GRAV, (m1 - m0) / gprime
    eta = eta_v + H[0] + H[1] - np.sum(A * eta_v)
    z1 = z1_v + H[1] - np.sum(A * z1_v)
    lat_e, _, en, _ = edge_east_north(g)
    return np.stack([eta - z1, z1]), np.zeros(g.N), np.stack([uj(lat_e) * en for uj in ujets])


def phillips(g, shear_factor, H=(5000.0, 5000.0), Ld=5.0e5, width_deg=7.0, amp=0.01):
    """Phillips two-layer baroclinic instability on a jet: equal layers, the lower at rest, the upper a Gaussian
    jet at 45°N (e-folding half-width width_deg) whose core speed is shear_factor × the critical shear 2 β L_d² (β, f
    at 45°; L_d the internal deformation radius there), each layer in gradient-wind balance, plus a wavenumber-6
    interface bump of relative size amp at 45°N. Returns (h, b, u, gprime, h_unperturbed)."""
    lat0 = math.pi / 4
    f0, beta = 2 * OMEGA * math.sin(lat0), 2 * OMEGA * math.cos(lat0) / R_PLANET
    He = H[0] * H[1] / (H[0] + H[1])
    gprime = (Ld * f0) ** 2 / He
    U0 = shear_factor * 2 * beta * Ld ** 2
    sig = math.radians(width_deg)
    jet = lambda phi: U0 * np.exp(-((np.asarray(phi) - lat0) / sig) ** 2)
    h, b, u = zonal_jet_layers(g, H, (jet, lambda phi: 0.0 * np.asarray(phi)), gprime)
    bump = amp * H[1] * np.cos(6 * g.lon) * np.exp(-((g.lat - lat0) / math.radians(10)) ** 2)
    hp = h.copy()
    hp[0] -= bump
    hp[1] += bump
    return hp, b, u, gprime, h


def outcrop(g, H=(2000.0, 500.0), U=0.5, ridge=900.0, gprime=0.02):
    """Two ocean-like layers flowing at U cos φ over a meridional ridge at 0° longitude whose crest is higher than
    the lower layer is deep: over the crest the lower layer starts at the floor and the upper layer meets the ridge."""
    b = ridge * np.exp(-(np.abs(np.angle(np.exp(1j * g.lon))) / math.radians(8)) ** 2) * np.cos(g.lat) ** 2
    h, _, u = solid_body_layers(g, H, (U, U), gprime)
    lower = np.maximum(h[1] - b, 1.0)
    upper = h[0] + h[1] - b - lower
    return np.stack([upper, lower]), b, u


# Cases a World can start from: name → (layers, builder(g) → (h, b, u), settings). dt is per level n.
def _single(name):
    return lambda g: tuple(np.asarray(x)[None] if i != 1 else x for i, x in enumerate(initial_state(g, name)))


PRESETS = {
    'w2': dict(build=_single('w2'), dt=default_dt),
    'w5': dict(build=_single('w5'), dt=default_dt),
    'rh4': dict(build=_single('rh4'), dt=lambda n: 300.0 * 2.0 ** (4 - n)),
    'galewsky': dict(build=_single('galewsky'), dt=default_dt),
    'phillips': dict(build=lambda g: phillips(g, 3.0)[:3], gprime=lambda g: phillips(g, 3.0)[3], dt=lambda n: 1200.0 * 2.0 ** (5 - n),
                     visc4_U=20.0),
    'outcrop': dict(build=lambda g: outcrop(g), gprime=0.02, dt=lambda n: 3600.0, stress=[0.0, 2.5e-4], visc4_U=0.5),
}


# ---- Air (stage V2-2a) ----
MU_REF = 1.0e5 / GRAV                       # kg/m², the column mass of 1000 hPa


AQUA_P = (0.22e5, 0.60e5)                  # Pa, the starting interfaces of the three air layers (decision #45)


def aqua(g):
    """Three air layers at rest over a slab aquaplanet (decision #45): interfaces at 220 and 600 hPa, the top layer's θ
    415 K and the middle's 342.5 K (between θ*₂ = 380 and θ* = 305 K), the bottom layer's 290 − 30 sin²φ K, and v1's
    starting surface temperature 288 − 40 (sin²φ − 1/3) K, for moist air no colder than 274 K (so the run doesn't start
    under metres of ice). Vapor: 10% / 50% / 70% of saturation in the top / middle / bottom layer at its mid-pressure."""
    s2 = np.sin(g.lat) ** 2
    edges = np.array([0.0, *AQUA_P, MU_REF * GRAV])
    h = np.repeat((np.diff(edges) / GRAV)[:, None], g.N, axis=1)
    theta = np.stack([np.full(g.N, 415.0), np.full(g.N, 342.5), 290.0 - 30.0 * s2])
    Ts = np.maximum(288.0 - 40.0 * (s2 - 1.0 / 3.0), 274.0)
    pm = (0.5 * (edges[:-1] + edges[1:]))[:, None]
    T = theta * (pm / P0) ** KAPPA
    qs = 0.622 * 611.0 * np.exp(17.27 * (T - 273.15) / (T - 35.85)) / pm
    q = np.array([0.1, 0.5, 0.7])[:, None] * qs
    return h, np.zeros(g.N), np.zeros((3, g.E)), dict(theta=theta, Ts=Ts, q=q, ice=np.zeros(g.N))


def aqua_dry(g):
    """The aquaplanet's dry start: v1's surface temperature 288 − 40 (sin²φ − 1/3) K, no vapor."""
    h, b, u, x = aqua(g)
    return h, b, u, dict(theta=x['theta'], Ts=288.0 - 40.0 * (np.sin(g.lat) ** 2 - 1.0 / 3.0))


AIR = dict(t_ref=288.0)
AIR3 = dict(theta_star=305.0, theta_star2=380.0)             # the three-layer air's interfaces (decisions #45, #51)
# Surface drag on the bottom layer: Held & Suarez's k_f = 1/day over sigma > 0.7, integrated, c = 0.15 M / day ~ 0.017
# kg/m^2/s, close to an Earth-like rho C_D |U| (decision #57). No interfacial stress (#56).
SURFACE_DRAG = 0.15 * MU_REF / 86400.0
PRESETS['aqua'] = dict(build=aqua, dt=lambda n: 900.0 * 2.0 ** (5 - n), visc4_U=15.0, stress=[0.0, 0.0, SURFACE_DRAG],
                       tracer=False, air=dict(AIR, physics=dict(AIR3, moist=1.0)))
def aqua_layers(g, stars, edges, q_top=0.1, q_bot=0.7):
    """The aquaplanet's start in L = len(stars) + 1 layers (#101): stars, the interfaces' theta* from the top down; edges, their starting pressures (Pa). Each layer's theta midway between its edges, the top layer's above its edge and the bottom's the aquaplanet's; vapor rising from q_top to q_bot of saturation down the column."""
    L = len(stars) + 1
    s2 = np.sin(g.lat) ** 2
    e = np.array([0.0, *edges, MU_REF * GRAV])
    h = np.repeat((np.diff(e) / GRAV)[:, None], g.N, axis=1)
    th = [np.full(g.N, stars[0] + 35.0)] + [np.full(g.N, 0.5 * (stars[k - 1] + stars[k])) for k in range(1, L - 1)] + [290.0 - 30.0 * s2]
    theta = np.stack(th)
    Ts = np.maximum(288.0 - 40.0 * (s2 - 1.0 / 3.0), 274.0)
    pm = (0.5 * (e[:-1] + e[1:]))[:, None]
    T = theta * (pm / P0) ** KAPPA
    q = np.linspace(q_top, q_bot, L)[:, None] * (0.622 * 611.0 * np.exp(17.27 * (T - 273.15) / (T - 35.85)) / pm)
    return h, np.zeros(g.N), np.zeros((L, g.E)), dict(theta=theta, Ts=Ts, q=q, ice=np.zeros(g.N))


def _aqua_n(stars, edges):
    return dict(PRESETS['aqua'], build=lambda g: aqua_layers(g, stars, edges), stress=[0.0] * len(stars) + [SURFACE_DRAG],
                air=dict(AIR, physics=dict(moist=1.0, theta_stars=stars)))


PRESETS['aqua_dry'] = dict(PRESETS['aqua'], build=aqua_dry, air=dict(AIR, physics=AIR3))
PRESETS['aqua5'] = _aqua_n([400.0, 350.0, 325.0, 305.0], [1.0e4, 2.5e4, 4.5e4, 8.0e4])
PRESETS['aqua7'] = _aqua_n([420.0, 370.0, 345.0, 330.0, 317.0, 305.0], [0.8e4, 1.8e4, 3.0e4, 4.5e4, 6.2e4, 8.0e4])
# V2-3: the moist three-layer air over the three-layer ocean (decisions #64–#79): the air's drag on the surface is the wind
# stress on the ocean (exact, in Ocean.couple), so the air's own bottom stress is off. Air steps must divide the hour.
# Evaporation recalibrated for the ocean's surface (K_EVAP 4.8e-3 against the slab's 4e-3: 2.0 → ~2.3 mm/day; #80).
PRESETS['coupled'] = dict(PRESETS['aqua'], stress=[0.0, 0.0, 0.0], ocean=dict(surface_drag=SURFACE_DRAG),
                          air=dict(AIR, physics=dict(AIR3, moist=1.0, k_evap=4.8e-3, firn=2.0)))
# One ocean basin (decision #79): the coupled world with a thin pole-to-pole wall at 180° that the ocean cannot cross, so
# that gyres, western boundary currents and an east–west tilt of the equatorial thermocline can form; the air is unchanged.
PRESETS['basin'] = dict(PRESETS['coupled'], ocean=dict(surface_drag=SURFACE_DRAG, walls=(180.0,)))


def _over_terrain(g, b):
    """The aquaplanet's start over terrain b (m): upper interfaces flat, the bottom layer thinned so the air is at rest in
    hydrostatic balance (g b + θ π(p_s) unchanged), the surface colder by 6.5 K/km, the vapor as the aquaplanet's."""
    h, _, u, x = aqua(g)
    h = h.copy()
    ps0 = h.sum(0) * GRAV
    pi0 = (ps0 / P0) ** KAPPA
    ps = P0 * np.maximum(pi0 - GRAV * b / (CP_DRY * x['theta'][2]), 1e-3) ** (1 / KAPPA)
    h[2] -= (ps0 - ps) / GRAV
    # ground above the bottom layer's top: it keeps a thin 25 hPa, and the ground rises on through the middle layer's theta
    high = h[2] < 2500.0 / GRAV
    if high.any():
        pi_i = (AQUA_P[1] / P0) ** KAPPA
        z_i = CP_DRY * x['theta'][2] * (pi0 - pi_i) / GRAV
        pst = P0 * np.maximum(pi_i - GRAV * (b - z_i) / (CP_DRY * x['theta'][1]), 1e-3) ** (1 / KAPPA)
        ps_h = np.maximum(pst, h[0] * GRAV + 3000.0)
        h[2] = np.where(high, 2500.0 / GRAV, h[2])
        h[1] = np.where(high, (ps_h - 2500.0) / GRAV - h[0], h[1])
    return h, b, u, dict(x, Ts=x['Ts'] - 6.5e-3 * b)


def ridge_height(g):
    """v1's T3.6 ridge at 35–55° in both hemispheres: 2 km within 5° of longitude 0, 1 km out to 15° (m)."""
    lat, lon = np.degrees(g.lat), np.degrees(np.angle(np.exp(1j * g.lon)))
    band = (np.abs(lat) >= 35) & (np.abs(lat) <= 55)
    return np.where(band & (np.abs(lon) < 5), 2000.0, np.where(band & (np.abs(lon) < 15), 1000.0, 0.0))


def continent_height(g):
    """One land mass within 30° of longitude 0 and 70° of the equator, 500 m high, open sea at the poles (m)."""
    lat, lon = np.degrees(g.lat), np.degrees(np.angle(np.exp(1j * g.lon)))
    return np.where((np.abs(lat) < 70) & (np.abs(lon) < 30), 500.0, 0.0)


def relief_height(g):
    """V2-4b's land (#85): a continent falling from 1500 m in the east to 150 m at its west coast, with a closed basin near 20°N,
    and high polar land north of 68° rising to 1800 m at the pole (m)."""
    lat, lon = np.degrees(g.lat), np.degrees(np.angle(np.exp(1j * g.lon)))
    main = (np.abs(lon) < 35) & (lat > -55) & (lat < 60)
    h = np.where(main, 150.0 + 1350.0 * (lon + 35.0) / 70.0, 0.0)
    r = np.hypot(lon + 5.0, lat - 20.0)
    h = np.where(main & (r < 12.0), np.minimum(h, 100.0 + 75.0 * r), h)
    return np.where(lat > 68.0, 300.0 + 1500.0 * (lat - 68.0) / 22.0, h)


# V2-4a (#84): land. `ridge`: mountains in the westerlies on the slab aquaplanet; `continent`: one land mass in the coupled ocean.
PRESETS['ridge'] = dict(PRESETS['aqua'], build=lambda g: _over_terrain(g, ridge_height(g)), land=lambda g: ridge_height(g) > 0)
PRESETS['continent'] = dict(PRESETS['coupled'], build=lambda g: _over_terrain(g, continent_height(g)),
                            land=lambda g: continent_height(g) > 0)
PRESETS['relief'] = dict(PRESETS['coupled'], build=lambda g: _over_terrain(g, relief_height(g)), land=lambda g: relief_height(g) > 0)
# ICE's polar sheet (#162): relief with its land poleward of 68° raised 2 km, the surface of the sheet the test starts there (as on
# `earth`, whose terrain is ETOPO1's ice surface: the air does not see the ice's own height, #87)
def relief_ice_height(g):
    b = relief_height(g)
    return b + 2000.0 * ((b > 0) & (np.degrees(g.lat) > 68.0))


PRESETS['relief_ice'] = dict(PRESETS['relief'], build=lambda g: _over_terrain(g, relief_ice_height(g)))


def _fill_empty(g, near, xyz):
    """(#438) The 1-degree tables' points to grid cells: each point goes to its nearest cell (near); a cell no point is nearest to (from
    n = 6, ~1 degree, on: 2110 of n = 6's 40962 cells, 500 of them over land) takes its own nearest point as one more sample. Before, such
    a cell had no land and so became sea at sea level, a hole in the terrain (one at 35 N 87 E, 5 km below its Tibetan neighbours, sent
    n = 6 to NaN). Returns (near, src): the cell and the table index of every sample; with no empty cell, near and arange (as before)."""
    src = np.arange(len(xyz))
    empty = np.flatnonzero(np.bincount(near, minlength=g.N) == 0)
    if empty.size:
        nn = np.concatenate([np.argmax(g.pos[empty[i:i + 512]] @ xyz.T, axis=1) for i in range(0, empty.size, 512)])
        near, src = np.concatenate([near, empty]), np.concatenate([src, nn])
    return near, src


_EARTH = {}


def earth_land(g):
    """Modern Earth on grid g, from the 1-degree table of ETOPO1 (tools/make_earth_topo.py): each 1-degree cell goes to its nearest
    grid cell by area; land where over half the grid cell is land, at its land's mean height (m); the sea's mean depth elsewhere (m). Returns (land, height, depth)."""
    if g.N not in _EARTH:
        d = np.load(Path(__file__).parent / 'data' / 'earth_topo_1deg.npz')
        lat, lon = np.radians(np.arange(180) - 89.5), np.radians(np.arange(360) - 179.5)
        la, lo = np.meshgrid(lat, lon, indexing='ij')
        xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1).reshape(-1, 3)
        near = np.concatenate([np.argmax(xyz[i:i + 2000] @ g.pos.T, axis=1) for i in range(0, len(xyz), 2000)])
        near, src = _fill_empty(g, near, xyz)
        w, f = np.cos(la).ravel()[src], d['land'].astype(float).ravel()[src]
        A = np.bincount(near, w, g.N)
        fl = np.bincount(near, w * f, g.N)
        hl = np.bincount(near, w * f * d['elev'].astype(float).ravel()[src], g.N)
        land = fl > 0.5 * np.maximum(A, 1e-30)
        sea = np.bincount(near, w * (1 - f) * d['depth'].astype(float).ravel()[src], g.N)
        _EARTH[g.N] = land, np.where(land, hl / np.maximum(fl, 1e-30), 0.0), sea / np.maximum(A - fl, 1e-30)
    return _EARTH[g.N]


_SSO = {}


_ROUGH = {}


def earth_rough(g):
    """The deep sea floor's roughness h^2 (m^2) per grid cell for the internal-tide drag (V2-6f, #228; tools/make_earth_rough.py):
    each 1-degree cell's to its nearest grid cell, area-weighted, the shelves and land 0."""
    if g.N not in _ROUGH:
        d = np.load(Path(__file__).parent / 'data' / 'earth_rough_1deg.npz')
        lat, lon = np.radians(np.arange(180) - 89.5), np.radians(np.arange(360) - 179.5)
        la, lo = np.meshgrid(lat, lon, indexing='ij')
        xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1).reshape(-1, 3)
        near = np.concatenate([np.argmax(xyz[i:i + 2000] @ g.pos.T, axis=1) for i in range(0, len(xyz), 2000)])
        near, src = _fill_empty(g, near, xyz)
        w = np.cos(la).ravel()[src]
        _ROUGH[g.N] = np.bincount(near, w * d['h2'].ravel()[src].astype(float), g.N) / np.maximum(np.bincount(near, w, g.N), 1e-30)
    return _ROUGH[g.N]


_NBOT = {}


def earth_nbot(g):
    """The buoyancy frequency above the sea floor (1/s) per grid cell, from WOA23 (tools/make_earth_nbot.py), for the internal-tide
    drag (V2-6f, #228): the model's abyss is one mixed layer, so it cannot give it; each 1-degree cell's to its nearest grid cell."""
    if g.N not in _NBOT:
        d = np.load(Path(__file__).parent / 'data' / 'earth_nbot_1deg.npz')
        lat, lon = np.radians(np.arange(180) - 89.5), np.radians(np.arange(360) - 179.5)
        la, lo = np.meshgrid(lat, lon, indexing='ij')
        xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1).reshape(-1, 3)
        near = np.concatenate([np.argmax(xyz[i:i + 2000] @ g.pos.T, axis=1) for i in range(0, len(xyz), 2000)])
        near, src = _fill_empty(g, near, xyz)
        w = np.cos(la).ravel()[src] * (d['n'].ravel()[src] > 0)
        _NBOT[g.N] = np.bincount(near, w * d['n'].ravel()[src].astype(float), g.N) / np.maximum(np.bincount(near, w, g.N), 1e-30)
    return _NBOT[g.N]


def earth_sso(g):
    """The sub-grid orography of each grid cell for the mountain drag (V2-6b, #127; Lott & Miller 1997 with Baines & Palmer 1990's
    statistics), from ETOPO1's 1-arc-minute heights (the sea at its surface; tools/make_earth_sso.py), each 1-degree cell going to its
    nearest grid cell as in earth_land: mu, the standard deviation of the heights about the cell's mean (m); sigma, the mean slope
    along the principal axis; gamma, the anisotropy (1 a round hill, 0 a long ridge); theta, the principal axis's angle from east
    (radians). Returns (mu, sigma, gamma, theta), each (N,)."""
    if g.N not in _SSO:
        d = np.load(Path(__file__).parent / 'data' / 'earth_sso_1deg.npz')
        lat, lon = np.radians(np.arange(180) - 89.5), np.radians(np.arange(360) - 179.5)
        la, lo = np.meshgrid(lat, lon, indexing='ij')
        xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1).reshape(-1, 3)
        near = np.concatenate([np.argmax(xyz[i:i + 2000] @ g.pos.T, axis=1) for i in range(0, len(xyz), 2000)])
        near, src = _fill_empty(g, near, xyz)
        w = np.cos(la).ravel()[src] / np.maximum(d['n'].ravel()[src], 1)       # each point weighted by its area
        s = {k: np.bincount(near, w * d[k].ravel()[src], g.N) for k in ('n', 's1', 's2', 'gxx', 'gyy', 'gxy')}
        n = np.maximum(s['n'], 1e-30)
        mu = np.sqrt(np.maximum(s['s2'] / n - (s['s1'] / n) ** 2, 0.0))
        K, Lg, M = s['gxx'] / n, s['gyy'] / n, s['gxy'] / n
        Hp, Kp, Lp = 0.5 * (K + Lg), 0.5 * (K - Lg), M
        r = np.sqrt(Kp ** 2 + Lp ** 2)
        sigma = np.sqrt(np.maximum(Hp + r, 0.0))
        gamma = np.sqrt(np.maximum(Hp - r, 0.0) / np.maximum(Hp + r, 1e-30))
        _SSO[g.N] = mu, sigma, gamma, 0.5 * np.arctan2(Lp, Kp)
    return _SSO[g.N]


# Land cover (V2-6b, #132): Noah's values (WRF's VEGPARM.TBL, MODIFIED_IGBP_MODIS_NOAH; mean of its seasonal minimum and maximum) for
# tools/make_earth_cover.COVER's classes; CLM's plant types as Noah's classes: needleleaf evergreen (1), broadleaf evergreen (2),
# needleleaf deciduous (3), broadleaf deciduous (4), shrub (closed shrubland, 6), tundra (CLM's boreal shrub and arctic grass:
# mixed tundra, 19), grass (10), crop (12); bare ground is Noah's barren (16) for roughness and snow, its albedo the soil's own.
# Per class: snow-free albedo, roughness z0 (m), minimum stomatal resistance RS (s/m), RGL (W/m²), deep snow's albedo MAXALB.
COVER = dict(alb=[0.38, 0.12, 0.12, 0.145, 0.165, 0.275, 0.175, 0.21, 0.20],
             z0=[0.01, 0.50, 0.50, 0.50, 0.50, 0.03, 0.15, 0.11, 0.10],
             rs=[0.0, 125.0, 150.0, 150.0, 100.0, 300.0, 150.0, 40.0, 40.0],
             rgl=[0.0, 30.0, 30.0, 30.0, 30.0, 100.0, 100.0, 100.0, 100.0],
             maxalb=[0.75, 0.52, 0.35, 0.54, 0.58, 0.60, 0.60, 0.70, 0.66])
_COVER = {}


def earth_cover(g):
    """Each land cell's surface from its land cover (V2-6b, #132; tools/make_earth_cover.py, NCAR's CLM data from MODIS), each 1-degree
    cell going to its nearest grid cell as in earth_land, by land area. Returns (8, N): roughness z0 (m, the cover-weighted mean of
    log z0); the bare soil's albedo dry and wet (broadband, CLM's soil colours); the bare share; the plants' snow-free albedo (over
    the plants' share); the share of deep snow's brightening the cover shows, v = (MAXALB - alb) / (MAXALB_bare - alb) by class
    (1 bare: snow covers it; under trees the snow shows only between them); the plants' minimum stomatal resistance (s/m, their
    conductances added by share) and rs_sun = RGL / 0.55 (W/m², Noah's F1 with LAI 2, as #118). Cells with no land data take the
    land's mean."""
    if g.N not in _COVER:
        d = np.load(Path(__file__).parent / 'data' / 'earth_cover_1deg.npz')
        lat, lon = np.radians(np.arange(180) - 89.5), np.radians(np.arange(360) - 179.5)
        la, lo = np.meshgrid(lat, lon, indexing='ij')
        xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1).reshape(-1, 3)
        near = np.concatenate([np.argmax(xyz[i:i + 2000] @ g.pos.T, axis=1) for i in range(0, len(xyz), 2000)])
        near, src = _fill_empty(g, near, xyz)
        w = d['land'].astype(float).ravel()[src]                              # land area per 1-degree cell
        A = np.bincount(near, w, g.N)
        sh = np.stack([np.bincount(near, w * s.astype(float).ravel()[src], g.N) for s in d['share']])
        dry, sat = (np.bincount(near, w * d[k].astype(float).ravel()[src], g.N) for k in ('dry', 'sat'))
        tot = w.sum()
        has = A > 0
        sh = np.where(has, sh / np.maximum(A, 1e-30), (sh.sum(1) / tot)[:, None])
        dry = np.where(has, dry / np.maximum(A, 1e-30), dry.sum() / tot)
        sat = np.where(has, sat / np.maximum(A, 1e-30), sat.sum() / tot)
        c = {k: np.asarray(v)[:, None] for k, v in COVER.items()}
        fb, veg = sh[0], np.maximum(1 - sh[0], 1e-12)
        z0 = np.exp(np.sum(sh * np.log(c['z0']), 0))
        alb_veg = np.where(sh[0] < 1, np.sum(sh[1:] * c['alb'][1:], 0) / veg, COVER['alb'][7])
        v = c['maxalb'] - c['alb']
        v = v / (COVER['maxalb'][0] - c['alb'])
        snow = np.sum(sh * v, 0) / np.sum(sh, 0)
        gs = np.sum(sh[1:] / c['rs'][1:], 0)
        rs = np.where(gs > 0, veg / np.maximum(gs, 1e-30), COVER['rs'][7])
        rs_sun = np.where(sh[0] < 1, np.sum(sh[1:] * c['rgl'][1:], 0) / veg, COVER['rgl'][7]) / 0.55
        _COVER[g.N] = np.stack([z0, dry, sat, fb, alb_veg, snow, rs, rs_sun])
    return _COVER[g.N]


def earth(g, rise=5.0e-3):
    """The start over Earth's terrain with the air bent over it: the top layer as the aquaplanet's and the rest of each column's
    air shared between the middle and bottom layers as at sea level, so both thin over high ground; the bottom layer's theta rises
    by `rise` (K/m, as theta_rise; decision #96) and the surface cools by 6.5 K/km. The ice sheets lie on Greenland and Antarctica (100 m;
    their height is already in the table)."""
    land, b, _ = earth_land(g)
    h, _, u, x = aqua(g)
    h, theta = h.copy(), x['theta'].copy()
    theta[-1] += rise * b
    ps0 = h.sum(0) * GRAV
    ps = P0 * np.maximum((ps0 / P0) ** KAPPA - GRAV * b / (CP_DRY * 0.5 * (theta[-2] + theta[-1])), 1e-3) ** (1 / KAPPA)
    h[1:] = h[1:] * (ps / GRAV - h[0]) / h[1:].sum(0)
    lat, lon = np.degrees(g.lat), np.degrees(np.angle(np.exp(1j * g.lon)))
    sheet = land & ((lat < -60) | ((lat > 60) & (lon > -75) & (lon < -10)))
    return h, b, u, dict(x, theta=theta, Ts=x['Ts'] - 6.5e-3 * b, ice=np.where(sheet, 100.0 * 917.0, 0.0))


def earth_bed(g):
    """The sea floor (m below sea level; land cells, walled off, keep the mean depth)."""
    land, _, depth = earth_land(g)
    return np.where(land, 4000.0, depth)


# Modern Earth's land and sea floor over the coupled ocean. Its physics is V2-4c's and V2-4e's (#88, #91, #94, #95), the rest of the worlds still without; land_drag 8 goes with land_exch 2.
# V2-6a (#109-#112): the k-tables' radiation, and the moist physics that put its troposphere on the observed profile (owner: option C):
# the surface air's vapor (q_shape), freeze-drying, edge vapor, plumes rooted at the surface, entraining 0.1 per 100 hPa, their rain evaporating.
PRESETS['earth'] = dict(PRESETS['coupled'], build=earth, land=lambda g: earth_land(g)[0], rough=earth_rough, nbot=earth_nbot, ocean=dict(surface_drag=SURFACE_DRAG, bed=earth_bed, land_drag=8.0, ice_drift=0.02),
                        air=dict(AIR, longwave='ktables', physics=dict(AIR3, moist=1.0, k_evap=4.8e-3, firn=2.0, ecc=0.0167, lam_peri=math.radians(282.9), plume_deep=1.0, sat_prof=1.0, bl_bot=0.25, cloud=1.0, tau0=1.3, land_exch=2.0,
                                                                              q_shape=1.0, freeze_dry=1.0, edge_vap=1.0, plume_root=1.0, plume_ent=1e-5, conv_revap=0.05,
                                                                              cw_qs=0.025,     # (#206) cold clouds' water spread wider
                                                                              lw_refl=1.0)))   # (#366) the sea reflects 1 - eps_s of the longwave reaching it (Kirchhoff)
def earth4(g, rise=5.0e-3, bl=1.0e4):
    """The four-layer start (V2-6b, #113): earth's three layers with its bottom layer split, its lowest bl (Pa) the mixed
    boundary layer (theta as the bottom layer's, the air above it 4 K warmer, below 305 K); vapor 80% of saturation in the
    boundary layer, 60% above it."""
    h3, b, u3, x = earth(g, rise)
    h = np.concatenate([h3[:2], np.maximum(h3[2:] - bl / GRAV, h3[2:] * 0.3), np.minimum(np.full_like(h3[2:], bl / GRAV), h3[2:] * 0.7)])
    th = np.concatenate([x['theta'][:2], np.minimum(x['theta'][2:] + 4.0, 304.0), x['theta'][2:]])
    th[2] = np.maximum(th[2], th[3] + 1.0)
    ps = h.sum(0) * GRAV
    pt = ps - 0.5 * h[3] * GRAV
    pm = np.stack([ps - h[3] * GRAV - 0.5 * h[2] * GRAV, pt])
    T = th[2:] * (pm / P0) ** KAPPA
    qs = 0.622 * 611.0 * np.exp(17.27 * (T - 273.15) / (T - 35.85)) / pm
    q = np.concatenate([x['q'][:2], np.array([0.6, 0.8])[:, None] * qs])
    return h, b, np.concatenate([u3, u3[2:]]), dict(x, theta=th, q=q)


# V2-6b (#113): the boundary layer as a fourth air layer: its top's theta* follows its theta (bl_mix, base 200 K: wherever the
# air above is warmer), its depth set by its outflow, entrainment and night collapse; its vapor even, cloud at its top (bl_q);
# the surface layer's exchange (sfc, #114); convective downdrafts (0.3 of the plume's base mass) and the updraft's entrainment of the
# cloud layer's air (1e-4 per m), both Tiedtke (1989) (#116). The surface (#118): the ground a skin of the daily cycle's capacity,
# rho c D / 2 with D = sqrt(2 kappa / omega) = 0.12 m (rho c 2e6 J/m^3/K, kappa 5e-7 m^2/s), over the deep ground of SPEC #84's
# 2e6 (about the yearly cycle's, D 2.2 m); a surface resistance of 70 s/m in full sun (FAO's grass reference) closing to
# 5000 s/m in the dark (Jarvis 1976; Noah's F1 with LAI 2, so rs_sun 180 W/m^2); the sea's saturation 2% below fresh water's; the mixed layer
# takes in the air above it colder than itself, reaching through an emptied layer (#120), whose lower edge is then its own theta (#122);
# the 380 K edge is heated by radiation alone, the cloud layer's condensation happening far below it (#121); the mixed layer ends at its
# cloud base, its air above that leaving into the cloud layer (#124). The mountains' drag: blocked flow and gravity waves from the sub-grid
# orography (Lott & Miller 1997; #127); the gravity waves not tied to the ground (Alexander & Dunkerton 1999, as GFDL cg_drag; #128).
PRESETS['earth4'] = dict(PRESETS['earth'], build=earth4, stress=[0.0] * 4, shelf=100.0, sso=earth_sso,
                         air=dict(PRESETS['earth']['air'], physics=dict(PRESETS['earth']['air']['physics'], theta_stars=[380.0, 305.0, 200.0],
                                                                        bl_mix=1.0, bl_q=1.0, sfc=1.0, downdraft=0.3, ent_cloud=1e-4,
                                                                        c_land=1.2e5, c_deep=2.0e6, land_rs=70.0, rs_max=5000.0, rs_sun=180.0, q_sea=0.98, bl_reach=1.0, dry_edge=1.0, bl_lcl=1.0, oro=1.0, gw=1.0)))


def earth5(g, top=5000.0):
    """The five-layer start (V2-6b, #129): earth4's with its stratosphere split at 500 K, the air above it top (Pa; the 500 K surface
    lies at 46-55 hPa in the NCEP reanalysis) at 600 K, the rest at 440 K; their vapor the stratosphere's."""
    h4, b, u4, x = earth4(g)
    hu = np.minimum(np.full(g.N, top / GRAV), 0.5 * h4[0])
    h = np.concatenate([hu[None], (h4[0] - hu)[None], h4[1:]])
    th = np.concatenate([np.full((1, g.N), 600.0), np.full((1, g.N), 440.0), x['theta'][1:]])
    return h, b, np.concatenate([u4[:1], u4]), dict(x, theta=th, q=np.concatenate([x['q'][:1], x['q']]))


# V2-6b (#129): earth4 with its stratosphere in two layers, split at 500 K, so the waves can leave momentum in its lower part and its
# upper part apart; the layers above the 380 K edge (edge_k 2) are the stratosphere's: isothermal in the radiation, their vapor even.
# Land cover (#132): each land cell's roughness, snow-free albedo, snow under trees and stomata from its cover (earth_cover).
# Ice in the air (V2-6c, #134): ice saturation below freezing, snow and its freezing heat aloft, melting below, sublimation.
PRESETS['earth5'] = dict(PRESETS['earth4'], build=earth5, stress=[0.0] * 5, cover=earth_cover,
                         air=dict(PRESETS['earth4']['air'], physics=dict(PRESETS['earth4']['air']['physics'], theta_stars=[500.0, 380.0, 305.0, 200.0],
                                                                         edge_k=2.0, cover=1.0, ice_air=1.0, sfc_wind=1.0, revap=1.0, root_q=1.0, ent_det=1.0, ent_ifs=1.0, shallow=0.03)))


def earth6(g, cu=1.0e4):
    """The six-layer start (V2-6c, #142): earth5's with its cloud layer split, its lowest cu (Pa, at most 40% of it) the cumulus layer, its
    theta 2 K above the mixed layer's (half its cu_dth span) and below the cloud layer's, its vapor 75% of saturation."""
    h5, b, u5, x = earth5(g)
    th5, q5 = x['theta'], x['q']
    hc = np.minimum(np.full(g.N, cu / GRAV), 0.4 * h5[3])
    h = np.concatenate([h5[:3], (h5[3] - hc)[None], hc[None], h5[4:]])
    tc = np.minimum(th5[4] + 2.0, th5[3] - 1.0)
    ps = h.sum(0) * GRAV
    pm = ps - h[5] * GRAV - 0.5 * hc * GRAV
    T = tc * (pm / P0) ** KAPPA
    qs = 0.622 * 611.0 * np.exp(17.27 * (T - 273.15) / (T - 35.85)) / pm
    th = np.concatenate([th5[:4], tc[None], th5[4:]])
    q = np.concatenate([q5[:4], (0.75 * qs)[None], q5[4:]])
    return h, b, np.concatenate([u5[:4], u5[3:4], u5[4:]]), dict(x, theta=th, q=q)


# V2-6c (#142): earth5 with its cloud layer split: a cumulus layer above the mixed layer, its top following the mixed layer's theta plus
# cu_dth (4 K: BOMEX's cumulus layer), where the shallow plume leaves its air and the mixed layer takes air back in; the downdrafts start in
# the lower theta_e of the cumulus and cloud layers (Tiedtke's level of free sinking). theta* 204 is a placeholder: the interface follows the mixed layer.
# #144: the cumulus layer's top is where the mixed layer's air gets lifted saturated cu_dp (200 hPa, the IFS's shallow-cloud depth) above its
# cloud base, not a fixed 4 K above it: its span follows the moist adiabat (about 12 K in the tropics, 6-7 K in cold air).
# #145: the plumes' buoyancy in virtual theta (buoy_v); alone it drained the mixed layer (31-55 hPa over the sea) and warmed the planet.
# #146: the air the plumes take out of the mixed layer replaced by the cumulus layer's sinking between the clouds, up to cloud base (cu_sub).
# #148: bare soil evaporates from its drying top, as (wet / full)^2 (bare_fx, Noah's direct soil evaporation), the plants from the whole root zone.
PRESETS['earth6'] = dict(PRESETS['earth5'], build=earth6, stress=[0.0] * 6,
                         air=dict(PRESETS['earth5']['air'], physics=dict(PRESETS['earth5']['air']['physics'], theta_stars=[500.0, 380.0, 305.0, 204.0, 200.0],
                                                                         cu_dth=4.0, cu_dp=2.0e4, buoy_v=1.0, cu_sub=1.0, bare_fx=2.0)))


def earth7(g, lo=318.0, hi=350.0):
    """The seven-layer start (V2-6c, #153): earth6's with its 305-380 K layer split at 330 K, the lower part's theta lo and the upper
    part's hi, their masses so that the two keep the layer's mean theta (each at least a tenth of it), their vapor the layer's."""
    h6, b, u6, x = earth6(g)
    th6, q6 = x['theta'], x['q']
    f = np.clip((hi - th6[2]) / (hi - lo), 0.1, 0.9)
    h = np.concatenate([h6[:2], ((1 - f) * h6[2])[None], (f * h6[2])[None], h6[3:]])
    th = np.concatenate([th6[:2], np.full((1, g.N), hi), np.full((1, g.N), lo), th6[3:]])
    q = np.concatenate([q6[:3], q6[2:]])
    return h, b, np.concatenate([u6[:3], u6[2:]]), dict(x, theta=th, q=q)


# V2-6c (#153): earth6 with its 305-380 K layer split at 330 K. In the tropics that layer was the whole free troposphere above ~800 hPa
# (~700 hPa thick): one theta profile shape and one vapor amount held it ~15 K too cold in theta and at a third of its water (6.6 kg/m2
# against ~20), so the air absorbed too little sunlight (70 W/m2 against 79) and the surface evaporated the rest.
# V2-6c (#154): ice clouds with their own sunlight optics (Ebert & Curry 1992), not the drops'
# V2-6c (#155): the deep plume's IFS entrainment and detrainment through every tropospheric layer it crosses
# #218: the land column (six soil layers to 6.3 m under the skin) in place of the force-restore deep ground (c_deep, #118)
PRESETS['earth7'] = dict(PRESETS['earth6'], build=earth7, stress=[0.0] * 7,
                         air=dict(PRESETS['earth6']['air'], physics=dict(PRESETS['earth6']['air']['physics'], theta_stars=[500.0, 380.0, 330.0, 305.0, 204.0, 200.0], ice_sw=1.0, det_all=1.0, ml_clear=1.0, cu_cloud=2.0,
                                                                        c_deep=0.0, soil_dz=list(SOIL_DZ), gw_kel=2.0e-3,   # #233 (trial): convection's Kelvin waves
                                                                        ice_settle=1.0, ice_sheet=3000.0)),   # #244: ice falls from a 3 km sheet into the cloud below
                         tides=True)                                    # #229 (trial): the Moon's and the Sun's tides (#228)

# V2-6d (#165, trial): earth7 over a five-layer ocean: the mixed layer (50 m at the start), the upper thermocline (150 m, 20 °C), the
# lower thermocline (300 m, 12 °C), intermediate water (500 m, 6 °C) and the deep water (0 °C); density steps g' from the observed
# classes σθ ≈ 22.5 | 25.0 | 26.6 | 27.3 | 27.8; fresh water diluting the local salt and mixing along the layers (#164, #165)
PRESETS['earth7o5'] = dict(PRESETS['earth7'], ocean=dict(PRESETS['earth7']['ocean'], gprime=(0.024, 0.0153, 0.0067, 0.0048), h_layers=(50.0, 150.0, 300.0, 500.0),
                                                         T_layers=(293.15, 285.15, 279.15), fw_local=1.0, kappa_h=1000.0))

# V2-6d (#171, trial): earth7 over an eight-layer ocean of density classes (#169): the mixed layer, then water of 26, 22, 18, 14, 10
# and 6 °C and the deep water at 2 °C (at 35 psu), fine enough near the top that the class under the tropical mixed layer is
# close to it; the currents from each layer's own density (#166), the interfacial stress from the shear (#167), shear mixing at
# the mixed layer's base (#168), the mixed layer reaching through emptied classes (#170), interior mixing κ_d 1e-5
_C8 = (26.0, 22.0, 18.0, 14.0, 10.0, 6.0, 2.0)
# V2-6h (#214, trial): earth7 with its 305-330 K layer split at 315 K, the lower free troposphere (~800-650 hPa in the tropics) as air of
# its own: the plumes passing the cumulus layer detrain there, not into one ~390 hPa layer whose condensation heated it from above.
def earth8(g, lo=310.0, hi=322.0):
    """The eight-layer start: earth7's with its 305-330 K layer split at 315 K, the lower part's theta lo and the upper part's hi, their
    masses so that the two keep the layer's mean theta (each at least a tenth of it), their vapor the layer's."""
    h7, b, u7, x = earth7(g)
    th7, q7 = x['theta'], x['q']
    f = np.clip((th7[3] - lo) / (hi - lo), 0.1, 0.9)
    h = np.concatenate([h7[:3], (f * h7[3])[None], ((1 - f) * h7[3])[None], h7[4:]])
    th = np.concatenate([th7[:3], np.full((1, g.N), hi), np.full((1, g.N), lo), th7[4:]])
    q = np.concatenate([q7[:4], q7[3:]])
    return h, b, np.concatenate([u7[:4], u7[3:]]), dict(x, theta=th, q=q)


# (#248) Earth's preset since the split keeps the African Easterly Jet, with the flux-consistent wind (#247) that lets it run;
# (#254) with the flux-consistent force (#253) that closes its energy to ~0.3 W/m²
PRESETS['earth8'] = dict(PRESETS['earth7'], build=earth8, stress=[0.0] * 8, wind_cap=1, flux_force=1,
                         air=dict(PRESETS['earth7']['air'], physics=dict(PRESETS['earth7']['air']['physics'], theta_stars=[500.0, 380.0, 330.0, 315.0, 305.0, 204.0, 200.0],
                                                                         cl_layers=2.0)))   # (#257: the cumulus top passes 305 K when the plume wants, #251)


def earth9(g, lo=290.0, hi=300.0):
    """The nine-layer start (V2-7, #250): earth8's with its cloud layer (below 305 K) split at 295 K, the upper part's theta hi and the
    lower part's lo, their masses so that the two keep the layer's mean theta (each at least a tenth of it), their vapor the layer's."""
    h8, b, u8, x = earth8(g)
    th8, q8 = x['theta'], x['q']
    f = np.clip((th8[5] - lo) / (hi - lo), 0.1, 0.9)
    h = np.concatenate([h8[:5], (f * h8[5])[None], ((1 - f) * h8[5])[None], h8[6:]])
    th = np.concatenate([th8[:5], np.full((1, g.N), hi), np.full((1, g.N), lo), th8[6:]])
    q = np.concatenate([q8[:6], q8[5:]])
    return h, b, np.concatenate([u8[:6], u8[5:]]), dict(x, theta=th, q=q)


# V2-7 (#250, trial): earth8 with its cloud layer split at 295 K, so the extratropics' lower troposphere (the 285-300 K isentropes that
# slope 60-80 hPa per 5 degrees across 40-65 S, where the storm track draws its energy; #249) holds two winds, not one. In the tropics the
# air there is all warmer than 295 K: the lower part empties and the cumulus top rises through its edge (cl_layers 3: with the 305-315 K layer, as earth8 has since #257); the tests' Earth since #260
PRESETS['earth9'] = dict(PRESETS['earth8'], build=earth9, stress=[0.0] * 9,
                         air=dict(PRESETS['earth8']['air'], physics=dict(PRESETS['earth8']['air']['physics'], theta_stars=[500.0, 380.0, 330.0, 315.0, 305.0, 295.0, 204.0, 200.0],
                                                                         cl_layers=3.0, bl_width=0.1)))   # (#264: the thermals' statistics over the mixed layer's own spread, #261, #263)

def earth10(g, f=0.2):
    """The ten-layer start (V2-7b, #308): earth9's with its cumulus layer's lowest share f as the cloud-base layer, 1.5 K above the mixed
    layer, the rest warmer so that the two keep the layer's mean theta; both the layer's vapor and wind."""
    h9, b, u9, x = earth9(g)
    th9, q9 = x['theta'], x['q']
    lo = np.minimum(th9[8] + 1.5, th9[7] - 0.5)
    hi = (th9[7] - f * lo) / (1 - f)
    h = np.concatenate([h9[:7], ((1 - f) * h9[7])[None], (f * h9[7])[None], h9[8:]])
    th = np.concatenate([th9[:7], hi[None], lo[None], th9[8:]])
    q = np.concatenate([q9[:8], q9[7:]])
    return h, b, np.concatenate([u9[:8], u9[7:]]), dict(x, theta=th, q=q)


# V2-7b (#308, trial): earth9 with a cloud-base layer between the mixed layer and the cumulus layer, from the mixed layer's top to its air
# lifted 50 hPa (cb_dp) from there: the cloudy boundary layer's air under an inversion (stratocumulus) or at the trade cumulus's base,
# with the mixed layer mixing theta_l and q_t (ml_moist, #307)
PRESETS['earth10'] = dict(PRESETS['earth9'], build=earth10, stress=[0.0] * 10,
                          air=dict(PRESETS['earth9']['air'], physics=dict(PRESETS['earth9']['air']['physics'], theta_stars=[500.0, 380.0, 330.0, 315.0, 305.0, 295.0, 208.0, 204.0, 200.0],
                                                                          cb_dp=5.0e3, ml_moist=1.0)))
# V2-7 (#321, trial): earth10 with warm clouds' typical water content uncapped (cw_warm, #320: the tropical sea's cloud effect within
# 3 W/m^2 of CERES under the observed sea, from 6-8 too bright)
PRESETS['earth10w'] = dict(PRESETS['earth10'], air=dict(PRESETS['earth10']['air'], physics=dict(PRESETS['earth10']['air']['physics'], cw_warm=1.0)))

# V2-7b (#314, trial): earth10 over a four-layer ocean: the 700 m layer under the mixed layer (#313: warmed by the sunlight below the thin
# mixed layer and its detrainment, cooled only back through it, so at the mixed layer's annual mean everywhere) split into an upper
# thermocline to 185 m (the sunlight and the seasonal trade) and a lower thermocline to 740 m, which only deep winter mixed layers reach.
# Free temperatures (not #171's classes); the density steps g alpha dT (alpha 2e-4/K) between WOA23's global sea means over 0-35, 35-185,
# 185-740 m and below (18.2, 14.9, 8.1, 2.5 C), the layers started at the middle two; mixing across the interior interfaces kappa_d 1e-5
# m^2/s (Ledwell et al. 1993)
PRESETS['earth10o4'] = dict(PRESETS['earth10'], ocean=dict(PRESETS['earth10']['ocean'], gprime=(0.0065, 0.0133, 0.0111), h_layers=(50.0, 135.0, 555.0),
                                                           T_layers=(288.05, 281.25), kappa_d=1e-5))
# V2-7b (#316, trial): earth10o4 with the thermocline's cold supply (#315): the layers below the mixed layer as density classes at
# the temperatures their density steps came from (14.9, 8.1, 2.5 C; salinities #198's way from WOA23: the volume mean within 2 K),
# the mixed layer's water left behind joining the class of its density (subduction, #194), deep-water formation as the return of
# kappa_d's upwelling (#163), the currents' buoyancy from the layers' own density (#166), the mixed layer reaching through emptied
# classes (#170)
PRESETS['earth10o4c'] = dict(PRESETS['earth10o4'], ocean=dict(PRESETS['earth10o4']['ocean'], T_classes=(288.05, 281.25, 275.65),
                                                             S_classes=(35.63, 34.56, 34.69), det_class=1.0, dwf=1.0, eos_currents=1.0, reach=1.0))
# V2-7b (#319, trial): earth10o4 with the cold supply and free temperatures (#317: three fixed classes emptied into the mixed layer):
# the mixed layer's water left behind joins the layer of its density among the layers as they are (det_class 2, ocn_subduct), deep-water
# formation returning kappa_d's upwelling, the currents' buoyancy from the layers' own density; rivers and rain with their volume
# (fw_local, #165: the virtual salt flux took the Ganges' and Irrawaddy's mouths to -1700 psu and 250 C under formation) and the
# eddies' mixing along the layers (kappa_h, #164)
PRESETS['earth10o4s'] = dict(PRESETS['earth10o4'], ocean=dict(PRESETS['earth10o4']['ocean'], det_class=2.0, dwf=1.0, eos_currents=1.0,
                                                             fw_local=1.0, kappa_h=1000.0))

PRESETS['earth7o8'] = dict(PRESETS['earth7'], ocean=dict(PRESETS['earth7']['ocean'], gprime=(0.0096, 0.0115, 0.0099, 0.0083, 0.0067, 0.0052, 0.0036),
                                                         h_layers=(50.0, 50.0, 75.0, 100.0, 150.0, 200.0, 400.0), T_layers=tuple(273.15 + t for t in _C8[:-1]),
                                                         T_deep=273.15 + _C8[-1], T_classes=tuple(273.15 + t for t in _C8), fw_local=1.0, kappa_h=1000.0,
                                                         kappa_d=1e-5, eos_currents=1.0, interface_stress=0.0, interface_cd=1e-3, ri_b=0.65, reach=1.0,
                                                         bed_min=100.0))   # (eight layers at their 10 m floor need the shallowest sea deeper than 80 m)

PRESETS['rce'] = dict(build=aqua_dry, dt=lambda n: 3600.0, air=dict(AIR, mean_sun=True, physics=AIR3), dynamics=False)


def held_suarez(g, seed=1):
    """Held & Suarez (1994) in two air layers, started as their protocol starts: at rest and horizontally uniform (each
    layer at the area-mean equilibrium θ of its mass-mean pressure, the lower capped 1 K below θ*), with 0.1 K of
    seeded noise; the relaxation then builds the pole-to-equator gradient over weeks. (Starting from the equilibrium
    gradient itself at rest is far from balance: the adjustment swings the interface by hundreds of hPa.)"""
    from .atmosphere import held_suarez_theta
    h = np.full((2, g.N), MU_REF / 2)
    A = g.areaCell / np.sum(g.areaCell)
    p_mean = [0.25e5, 0.75e5]                                    # mass-mean pressures of the two halves (Pa), close enough
    rng = np.random.default_rng(seed)
    means = [float(np.sum(A * held_suarez_theta(p, g.lat))) for p in p_mean]
    means[1] = min(means[1], held_suarez_theta_star(g) - 1.0)
    theta = np.stack([np.full(g.N, m) for m in means]) + 0.1 * rng.standard_normal((2, g.N))
    return h, np.zeros(g.N), np.zeros((2, g.E)), dict(theta=theta, Ts=np.zeros(g.N))


def held_suarez_theta_star(g):
    from .atmosphere import held_suarez_theta
    return float(np.sum(g.areaCell * held_suarez_theta(0.5e5, g.lat)) / np.sum(g.areaCell))


# HS friction k_f = 1/day over sigma > 0.7, ramping from 0 to 1 at the ground: its column integral is k_f·0.15·M, the
# bottom stress c of the lower layer.
PRESETS['held_suarez'] = dict(build=held_suarez, dt=lambda n: 900.0 * 2.0 ** (5 - n), visc4_U=15.0,
                              stress=[0.0, SURFACE_DRAG], tracer=False,
                              air=dict(AIR, forcing='held_suarez', physics=dict(theta_star=held_suarez_theta_star)))

# ---- Mars (V2-7, SPEC #231) ----
MARS_PS = 610.0                             # Pa, the surface pressure at the MOLA datum (its 6.1 hPa)
MARS_H = 10.8e3                             # m, the scale height R T / g at 210 K: the start's surface pressure falls with height as exp(-z / H)
MARS_STARS = [2100.0, 1700.0, 1150.0, 950.0, 860.0]   # K, the interfaces' theta* (P0 = 1000 hPa): ~4, ~9, ~40, ~230 and ~480 Pa in the
                                                     # start's profile ((#242) 2100 K, the old top layer's median over its year, splits it)


def mars_profile(p, lat=0.0):
    """The start's temperature (K) at pressure p (Pa): 215 - 20 (sin^2 lat - 1/3) K at the mean surface pressure, falling 2.5 K/km
    (the observed mean lapse rate; the dry adiabat's is g / cp = 5 K/km) with a 10.5 km scale height, to 150 K at most."""
    Ts = 215.0 - 20.0 * (np.sin(lat) ** 2 - 1.0 / 3.0)
    return np.maximum(Ts - 2.5 * 10.5 * np.log(MARS_PS / np.asarray(p, float)), 150.0)


_MARS = {}
MARS_SMOOTH = 2           # (V2-7, #237) passes of the terrain's smoothing


def mars_topo(g, smooth=MARS_SMOOTH):
    """Mars's height (m above the areoid) on grid g, from the 1-degree MOLA table (tools/make_mars_topo.py): each 1-degree cell to its
    nearest grid cell, area-weighted; then `smooth` passes of an area-conserving diffusion, b += 0.1 d^2 Laplacian(b) (d the mean cell
    spacing), as climate models filter their terrain to what the grid resolves (#237: at n = 4 Olympus Mons was one 16.3 km cell beside
    2.1 km, a 14 km step, 1.3 scale heights, and the layers over it broke; two passes: the steepest step 5.9 km, the 99th percentile
    3.4 -> 2.3 km, the summit 10.0 km, the mean unchanged, 325 m rms)."""
    if (g.N, smooth) in _MARS:
        return _MARS[(g.N, smooth)]
    if g.N not in _MARS:
        d = np.load(Path(__file__).parent / 'data' / 'mars_topo_1deg.npz')
        lat, lon = np.radians(np.arange(180) - 89.5), np.radians(np.arange(360) - 179.5)
        la, lo = np.meshgrid(lat, lon, indexing='ij')
        xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1).reshape(-1, 3)
        near = np.concatenate([np.argmax(xyz[i:i + 2000] @ g.pos.T, axis=1) for i in range(0, len(xyz), 2000)])
        near, src = _fill_empty(g, near, xyz)
        w = np.cos(la).ravel()[src]
        _MARS[g.N] = np.bincount(near, w * d['elev'].astype(float).ravel()[src], g.N) / np.maximum(np.bincount(near, w, g.N), 1e-30)
    b = _MARS[g.N].copy()
    wl, d2 = g.le / g.de, float(np.mean(g.de)) ** 2
    for _ in range(smooth):
        f = wl * (b[g.eJ] - b[g.eI])
        b = b + 0.1 * d2 * (np.bincount(g.eI, f, g.N) - np.bincount(g.eJ, f, g.N)) / g.areaCell
    _MARS[(g.N, smooth)] = b
    return b


def _mars_cells(g, x):
    """A 1-degree table x (180 x 360 from 90 S and 180 W) on grid g: each 1-degree cell to its nearest grid cell, area-weighted."""
    lat, lon = np.radians(np.arange(180) - 89.5), np.radians(np.arange(360) - 179.5)
    la, lo = np.meshgrid(lat, lon, indexing='ij')
    xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1).reshape(-1, 3)
    near = np.concatenate([np.argmax(xyz[i:i + 2000] @ g.pos.T, axis=1) for i in range(0, len(xyz), 2000)])
    near, src = _fill_empty(g, near, xyz)
    w = np.cos(la).ravel()[src]
    return np.bincount(near, w * np.asarray(x, float).ravel()[src], g.N) / np.maximum(np.bincount(near, w, g.N), 1e-30)


def mars_surface(g, name):
    """(V2-7, #238) MGS TES's bolometric albedo ('albedo') or Putzig & Mellon's nightside thermal inertia ('ti', J m^-2 K^-1 s^-1/2)
    on grid g, from the 1-degree table (tools/make_mars_surface.py), area-weighted."""
    key = (g.N, name)
    if key not in _MARS:
        d = np.load(Path(__file__).parent / 'data' / 'mars_surface_1deg.npz')
        _MARS[key] = _mars_cells(g, d[name].astype(float))
    return _MARS[key]


MARS_GROUND = dict(rho_c=1.2e6, skin=0.004, dz=[0.004 * 2.0 ** k for k in range(12)])   # (#238) 4 mm of skin over 12 layers to 16 m


def mars_build(g, b=None, stars=None):
    """A dry Mars at rest (V2-7 step 1) over terrain b (m; flat if None): the layers' interfaces where the area-mean profile's theta
    crosses each theta*, flat where the ground is below them and squeezed in proportion to the surface pressure where it is not
    (the surface pressure MARS_PS exp(-b / MARS_H)); each layer's theta that of the profile at its mid-pressure (the bottom one's by
    latitude), so the air starts on the lapse rate; the ground at the air's temperature at its surface pressure. Pressures are
    Earth-gravity masses, as every builder's (World rescales them to the planet's gravity)."""
    from .constants import MARS, air_props
    stars = list(stars or MARS_STARS)
    b = np.zeros(g.N) if b is None else np.asarray(b, float)
    kap = air_props(MARS['gases'], t_cp=MARS['t_cp'])['kappa']
    p = np.geomspace(0.5, MARS_PS, 4000)
    A = g.areaCell / g.areaCell.sum()
    th = mars_profile(p) * (P0 / p) ** kap
    pe = [float(np.interp(-ts, -th, p)) for ts in stars]
    e = np.array([0.0, *pe, MARS_PS])
    L = len(stars) + 1
    ps = MARS_PS * np.exp(-b / MARS_H)
    ec = np.minimum(e[:, None], e[:, None] / MARS_PS * ps[None, :])           # (L + 1, N): squeezed where the ground is high
    ec[-1] = ps
    h = np.diff(ec, axis=0) / GRAV
    pm = 0.5 * (ec[:-1] + ec[1:])
    theta = [mars_profile(pm[k], g.lat) * (P0 / pm[k]) ** kap for k in range(L)]
    theta[0] = np.maximum(theta[0], stars[0] + 50.0)
    Ts = mars_profile(ps, g.lat)
    return h, b, np.zeros((L, g.E)), dict(theta=np.stack(theta), Ts=Ts)


def _mars_preset():
    from .constants import MARS
    mu = MARS_PS / MARS['grav']
    sc = mu / MU_REF                                        # the column's mass against Earth's: the layers' mass thresholds scale with it
    phys = dict(theta_stars=MARS_STARS, moist=0.0, alb=0.25, eps_s=0.95, mu_night=250.0 * sc,   # (the night's mixed layer, 25 hPa on Earth)
                c_slab=250.0 * math.sqrt(MARS['day_s'] / math.pi),   # the day's skin: thermal inertia 250 (J m^-2 K^-1 s^-1/2) x sqrt(P / pi)
                bulk_c=3.0e-3, bulk_gust=1.0,                         # rho C (|U| + gust): the exchange with the thin air and its drag on the ground (#241)
                bl_mix=1.0, mu_bl=0.1 * mu, mu_ref=mu,
                frost_eps=0.85, lw_refl=1.0,                          # (#240) its emissivity (seasonal caps measured 0.7-0.95), the rest reflected
                dust=dict(maps='mars_dust_my30.npz', optics='mars_dust_optics.npz'))   # (step 5, #239) Mars Year 30's dust
    return dict(build=lambda g: mars_build(g, mars_topo(g)), dt=lambda n: 225.0 * 2.0 ** (4 - n),   # (winds near 200 m/s on cells half Earth's; #237: 450 s broke at sol 261, 300 s at 259, 225 s ran on)
                visc4_U=15.0, tracer=False, planet=dict(MARS),
                albedo=lambda g: mars_surface(g, 'albedo'),             # (step 3, #238) TES's albedo, Putzig's thermal inertia under a column
                ground=dict(MARS_GROUND, ti=lambda g: mars_surface(g, 'ti')),
                floor=10.0 * sc, thin_wind=100.0 * sc, shelf=100.0 * sc,   # (the layer floor, 1 hPa's wind sharing #83, squeezed layers over terrain #97: Earth's 0.1%, 1%, 1%)
                air=dict(AIR, longwave='ktables', physics=phys))


# step 1: a dry Mars on today's physics over MOLA's terrain, a uniform ground (a slab of the day's skin), no dust; and flat
# (step 4, #236: with CO2 frost)
PRESETS['mars'] = _mars_preset()
PRESETS['mars_flat'] = dict(PRESETS['mars'], build=mars_build)


# ---- V2-7 H1 (#349; docs/v2-7-hybrid-plan.md): hybrid air layers, terrain-following at the bottom, theta layers above ----
HYB_N, HYB_TOP = 6, 0.22                            # six layers over the column's lowest 22% of its mass
HYB_FRAC = tuple(x / 220.0 for x in (55.0, 50.0, 40.0, 30.0, 25.0, 20.0))   # top to bottom: ~55 ... 20 hPa at 1000 hPa
HYBRID = dict(n=HYB_N, top=HYB_TOP, frac=HYB_FRAC, tau=0.0, pgf=0, ref=None)   # (#352: ref, the standard troposphere subtracted: (288.15, 6.5e-3, 101325.0); off)   # (#351: the zone's top restored every step; the layer-mean force)


def _hs_drag_shares(edges_sigma):
    """Held & Suarez's friction k_f max(0, (sigma - 0.7) / 0.3), integrated over each layer's sigma span [a, b]: its share of the
    whole (the column integral is 0.15 of k_f M, SURFACE_DRAG)."""
    F = lambda s: np.where(s > 0.7, (s - 0.7) ** 2 / 0.6, 0.0)
    return [float((F(b) - F(a)) / 0.15) for a, b in edges_sigma]


def held_suarez_hyb(g, seed=1):
    """Held & Suarez's start (held_suarez) made hybrid: its two theta layers over HYB_N terrain-following layers holding the lowest
    HYB_TOP of each column (hybrid.split)."""
    from .hybrid import split
    h, b, u, x = held_suarez(g, seed)
    hn, tn, _, un = split(h, x['theta'], HYB_N, HYB_TOP, HYB_FRAC, u=u, eI=g.eI)
    return hn, b, un, dict(x, theta=tn)


_HS_SIG = [(0.0, 0.5), (0.5, 1 - HYB_TOP)] + [(1 - HYB_TOP + HYB_TOP * sum(HYB_FRAC[:j]), 1 - HYB_TOP + HYB_TOP * sum(HYB_FRAC[:j + 1])) for j in range(HYB_N)]
PRESETS['held_suarez_hyb'] = dict(PRESETS['held_suarez'], build=held_suarez_hyb,
                                  stress=[SURFACE_DRAG * s for s in _hs_drag_shares(_HS_SIG)],
                                  air=dict(PRESETS['held_suarez']['air'], hybrid=HYBRID,
                                           physics=dict(theta_stars=lambda g: [held_suarez_theta_star(g)] * (1 + HYB_N))))   # (the zone's are the remap's)


def _std_theta():
    """The US Standard Atmosphere (1976) to 32 km: pressure (Pa, increasing) and potential temperature (K) on a fine grid."""
    z = np.linspace(0.0, 32.0e3, 3201)
    T = np.where(z < 11e3, 288.15 - 6.5e-3 * z, np.where(z < 20e3, 216.65, 216.65 + 1e-3 * (z - 20e3)))
    lnp = np.log(101325.0) - np.concatenate([[0.0], np.cumsum(GRAV / (R_DRY * 0.5 * (T[1:] + T[:-1])) * np.diff(z))])
    p = np.exp(lnp)
    th = T * (P0 / p) ** KAPPA
    return p[::-1], th[::-1], z[::-1], T[::-1]


REST_STARS = (500.0, 380.0, 330.0, 315.0, 305.0, 295.0)


def rest_theta(g, hybrid=True, stars=REST_STARS):
    """REST (H1, #349): the US Standard Atmosphere at rest over Earth's terrain. Theta layers between REST_STARS (the top layer from
    the top of the air, its theta above 500 K taken as the 32 km air's), each the mass-weighted theta of the standard air between its
    edges, cut at the ground (the surface pressure the standard air has at the ground's height); with `hybrid`, the lowest HYB_TOP of
    each column sliced into HYB_N terrain-following layers. Layers emptied by the cut hold the floor (10 kg/m^2), at their edge theta."""
    from .hybrid import split
    _, b, _ = earth_land(g)
    p, th, z, T = _std_theta()
    zz = np.maximum(b, 0.0)
    ps = np.interp(-zz, -z, p)                       # (the standard air's pressure at the ground's height)
    pe = [0.0] + [float(np.interp(-s, -th, p)) for s in stars]   # (the edges' pressures, theta falling with pressure)
    L = len(stars) + 1
    N = g.N
    pp = np.concatenate([[0.0], p])
    tt = np.concatenate([[th[0]], th])
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (tt[1:] + tt[:-1]) * np.diff(pp))])   # (the integral of theta over pressure)
    mean = lambda lo, hi: np.where(hi > lo + 1e-6, (np.interp(hi, pp, cum) - np.interp(lo, pp, cum)) / np.maximum(hi - lo, 1e-6), np.nan)
    floor = 10.0
    # (with `hybrid` the theta layers end at the zone's top, the column's lowest HYB_TOP; the zone's layers from the profile itself)
    bot = ps * (1 - HYB_TOP) if hybrid else ps
    h, tl = np.zeros((L, N)), np.zeros((L, N))
    for k in range(L):
        lo = np.minimum(pe[k], bot)
        hi = np.maximum(np.minimum(pe[k + 1] if k + 1 < L else 2e5, bot), lo)
        h[k] = (hi - lo) / GRAV
        tl[k] = np.where(hi > lo + 1e-6, mean(lo, hi), stars[min(k, L - 2)])
    if hybrid:
        e = [bot]
        for f in HYB_FRAC:
            e.append(e[-1] + f * HYB_TOP * ps)
        e[-1] = ps
        h = np.concatenate([h, np.stack([(e[j + 1] - e[j]) / GRAV for j in range(HYB_N)])])
        tl = np.concatenate([tl, np.stack([mean(e[j], e[j + 1]) for j in range(HYB_N)])])
    empty = h < floor
    for k in range(h.shape[0] - 2, -1, -1):                     # (an emptied layer at the theta of the air below it: no inverted floor layer)
        tl[k] = np.where(empty[k], np.maximum(tl[k], tl[k + 1]), tl[k])
    h = np.where(empty, floor, h)
    return h, b, np.zeros((h.shape[0], g.E)), dict(theta=tl, Ts=np.full(N, 288.0))


PRESETS['rest_hyb'] = dict(build=lambda g: rest_theta(g, True), dt=lambda n: 900.0 * 2.0 ** (5 - n), visc4_U=15.0, tracer=False,
                           stress=0.0, air=dict(AIR, forcing='none', physics=dict(theta_stars=list(REST_STARS) + [295.0] * HYB_N), hybrid=HYBRID))
# (the hybrid's theta layers start above the zone: no theta* below the standard air's at its top, ~305 K)
PRESETS['rest_hyb5'] = dict(PRESETS['rest_hyb'], build=lambda g: rest_theta(g, True, REST_STARS[:5]),
                            air=dict(PRESETS['rest_hyb']['air'], physics=dict(theta_stars=list(REST_STARS[:5]) + [305.0] * HYB_N)))
PRESETS['rest_theta'] = dict(build=lambda g: rest_theta(g, False), dt=lambda n: 900.0 * 2.0 ** (5 - n), visc4_U=15.0, tracer=False,
                             stress=0.0, air=dict(AIR, forcing='none', physics=dict(theta_stars=list(REST_STARS))))


HS_STARS = (330.0, 310.0, 295.0)


def held_suarez_layers(g, stars=HS_STARS, hybrid=True, seed=1):
    """(H1, #351) Held & Suarez's start in theta layers between `stars` (from the top), each the mass-weighted theta of the area-mean
    equilibrium profile between its edges, at rest and horizontally uniform with 0.1 K of seeded noise; with `hybrid`, the lowest
    HYB_TOP of the column as HYB_N terrain-following layers. A like-for-like pair for the hybrid core (plain HS has two layers)."""
    from .atmosphere import held_suarez_theta
    A = g.areaCell / np.sum(g.areaCell)
    p = np.linspace(100.0, MU_REF * GRAV, 4000)
    th = np.array([float(np.sum(A * held_suarez_theta(x, g.lat))) for x in p[::8]])
    th = np.interp(p, p[::8], th)
    th = np.minimum.accumulate(th)                                   # (theta falling with pressure)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (th[1:] + th[:-1]) * np.diff(p))])
    mean = lambda a, b: (np.interp(b, p, cum) - np.interp(a, p, cum)) / max(b - a, 1e-6)
    ps = MU_REF * GRAV
    bot = ps * (1 - HYB_TOP) if hybrid else ps
    pe = [p[0]] + [float(np.interp(-s, -th, p)) for s in stars] + [ps]
    hs, ts = [], []
    for k in range(len(stars) + 1):
        a, b_ = min(pe[k], bot), min(pe[k + 1], bot)
        hs.append(max(b_ - a, 0.0) / GRAV); ts.append(mean(a, b_) if b_ > a else stars[min(k, len(stars) - 1)])
    if hybrid:
        e = [bot]
        for f in HYB_FRAC:
            e.append(e[-1] + f * HYB_TOP * ps)
        for j in range(HYB_N):
            hs.append((e[j + 1] - e[j]) / GRAV); ts.append(mean(e[j], e[j + 1]))
    L = len(hs)
    h = np.maximum(np.array(hs)[:, None] * np.ones((1, g.N)), 10.0)
    rng = np.random.default_rng(seed)
    theta = np.array(ts)[:, None] + 0.1 * rng.standard_normal((L, g.N))
    return h, np.zeros(g.N), np.zeros((L, g.E)), dict(theta=theta, Ts=np.zeros(g.N))


def _hs_stress(hybrid):
    """Held & Suarez's friction shares for held_suarez_layers' layers (their sigma spans; horizontally uniform, so from a stand-in
    grid of latitudes)."""
    from types import SimpleNamespace
    lat = np.radians(np.linspace(-89.5, 89.5, 180))
    g = SimpleNamespace(lat=lat, areaCell=np.cos(lat), N=lat.size, E=1)
    h, _, _, _ = held_suarez_layers(g, HS_STARS, hybrid)
    m = h[:, 0]
    e = np.concatenate([[0.0], np.cumsum(m)]) / m.sum()
    return [SURFACE_DRAG * s for s in _hs_drag_shares([(e[k], e[k + 1]) for k in range(len(m))])]


PRESETS['hs_theta4'] = dict(PRESETS['held_suarez'], build=lambda g: held_suarez_layers(g, HS_STARS, False), stress=_hs_stress(False),
                            air=dict(PRESETS['held_suarez']['air'], physics=dict(theta_stars=list(HS_STARS))))
PRESETS['hs_hyb4'] = dict(PRESETS['held_suarez'], build=lambda g: held_suarez_layers(g, HS_STARS, True), stress=_hs_stress(True),
                          air=dict(PRESETS['held_suarez']['air'], hybrid=HYBRID, physics=dict(theta_stars=list(HS_STARS) + [HS_STARS[-1]] * HYB_N)))
PRESETS['rest_hyb4'] = dict(PRESETS['rest_hyb'], build=lambda g: rest_theta(g, True, REST_STARS[:4]),
                            air=dict(PRESETS['rest_hyb']['air'], physics=dict(theta_stars=list(REST_STARS[:4]) + [315.0] * HYB_N)))
PRESETS['rest_theta4'] = dict(PRESETS['rest_theta'], build=lambda g: rest_theta(g, False, REST_STARS[:4]),
                              air=dict(PRESETS['rest_theta']['air'], physics=dict(theta_stars=list(REST_STARS[:4]))))


# ---- H2 (#353): the hybrid Earth: earth10's physics and sea over HYB_N terrain-following layers, its theta layers from 305 K up ----
H2_STARS = (500.0, 380.0, 330.0, 315.0, 305.0)
# (#419) the free troposphere in finer theta layers: 330-380 K split at 350, 315-330 K at 322, 305-315 K at 310. In three layers above
# the zone the mid troposphere's temperature followed the layers' masses (#415: the 330 K surface ~50 hPa high), 3-4 K cold at 500-300 hPa
# and moist (clear-sky OLR 4% low); the decks' inversion 4.4 K short
H4_STARS = (500.0, 380.0, 350.0, 330.0, 322.0, 315.0, 310.0, 305.0)
_H4_SPLITS = ((4, 308.0, 312.0), (3, 318.0, 326.0), (2, 340.0, 360.0))   # (layer of H2_STARS' column, the lower and upper parts' theta)
# (#422) the zone in seven layers, finer toward the ground and through the boundary layer's top (~995, 975, 950, 920, 885, 840, 790 hPa edges
# at 1000 hPa): with six (55 ... 20 hPa) the decks' inversion lay across two thick layers and their cloud stayed thin (fresh screens over
# WOA23: decks -31.6 -> -47.5 W/m^2)
H4_N = 7
H4_FRAC = tuple(x / 220.0 for x in (50.0, 45.0, 35.0, 30.0, 25.0, 20.0, 15.0))


def _split_theta_layer(h, th, q, u, k, lo, hi):
    """Layer k split in two at the middle of lo and hi: the upper part's theta hi, the lower part's lo, their masses keeping the layer's
    mean theta (each at least a tenth of it), both its vapor and wind (as earth7's split, #153)."""
    f = np.clip((hi - th[k]) / (hi - lo), 0.1, 0.9)
    N = h.shape[1]
    return (np.concatenate([h[:k], ((1 - f) * h[k])[None], (f * h[k])[None], h[k + 1:]]),
            np.concatenate([th[:k], np.full((1, N), hi), np.full((1, N), lo), th[k + 1:]]),
            np.concatenate([q[:k + 1], q[k:]]), np.concatenate([u[:k + 1], u[k:]]))


def earth10h(g, fine=True):
    """earth10's start made hybrid: the column's lowest HYB_TOP sliced into HYB_N terrain-following layers (hybrid.split); of earth10's
    layers below 305 K (the 295-305 K layer, the cloud, cumulus and cloud-base layers and the mixed layer) what lies above the zone is
    merged into one transition layer (mass-weighted theta, vapor and wind), the theta layers above kept (H2_STARS); fine (#419): those
    split into H4_STARS, the zone in H4_N layers of shares H4_FRAC (#422; else HYB_N, HYB_FRAC)."""
    from .hybrid import split
    h, b, u, x = earth10(g)
    n_, fr_ = (H4_N, H4_FRAC) if fine else (HYB_N, HYB_FRAC)
    hn, tn, qn, un = split(h, x['theta'], n_, HYB_TOP, fr_, q=x['q'], u=u, eI=g.eI)
    k5, L0 = len(H2_STARS), h.shape[0]
    m = hn[k5:L0].sum(0)
    th5 = np.where(m > 0, (hn[k5:L0] * tn[k5:L0]).sum(0) / np.maximum(m, 1e-30), 300.0)
    q5 = np.where(m > 0, (hn[k5:L0] * qn[k5:L0]).sum(0) / np.maximum(m, 1e-30), 0.0)
    me = 0.5 * (m[g.eI] + m[g.eJ])
    u5 = np.where(me > 0, (0.5 * (hn[k5:L0][:, g.eI] + hn[k5:L0][:, g.eJ]) * un[k5:L0]).sum(0) / np.maximum(me, 1e-30), 0.0)
    H = np.concatenate([hn[:k5], m[None], hn[L0:]])
    T = np.concatenate([tn[:k5], th5[None], tn[L0:]])
    Q = np.concatenate([qn[:k5], q5[None], qn[L0:]])
    U = np.concatenate([un[:k5], u5[None], un[L0:]])
    empty = H < 10.0
    for k in range(H.shape[0] - 2, -1, -1):
        T[k] = np.where(empty[k], np.maximum(T[k], T[k + 1]), T[k])
    H = np.where(empty, 10.0, H)
    if fine:
        for k, lo, hi in _H4_SPLITS:
            H, T, Q, U = _split_theta_layer(H, T, Q, U, k, lo, hi)
    # (#434) the stratosphere (the layers above 380 K) starts at the vapor fd_cp's cold point lets in (~12 ppmv), not the ~40 the 380 K
    # edge's mean temperature let in: its circulation replaces that air only over years
    Q[:2] = np.minimum(Q[:2], 7.5e-6)
    return H, b, U, dict(x, theta=T, q=Q)


_H2_OFF = dict(bl_mix=0.0, bl_q=0.0, ml_clear=0.0, cu_cloud=0.0, cb_dp=0.0, cu_dth=0.0, cu_dp=0.0, cl_layers=1.0, bl_lcl=0.0,
               bl_reach=0.0, ml_moist=0.0, buoy_v=0.0, mu_bl=150.0)
# (#401, owner 2026-12-04: 'Yes, adopt') the hybrid zone's convection settings from the BOMEX / RICO / APE benchmarks (#374, #376, #383, #384,
# #390, #392): interfaces no colder than the air below them, the zone's cloud statistics' half-width 0.05 q_s, edges interpolated in
# pressure (slivers under 2000 Pa skipped and kept inside their edges), the deep root's excess diluted at 2e-3 /m below cloud base, and the
# zone's plume detraining as fast as it entrains
_H3_ON = dict(stab_edge=1.0, zone_w=0.05, edge_lin=2000.0, root_dil=2e-3, det_zone=1.0)
# (#413, owner 2026-12-07: 'Adopt D') #412's set D: #401's settings off again (on the coupled Earth they warm it to ~298 K and go NaN),
# ice crystals of 60 um for sunlight with longwave scattering and ice cover (#411), cloud-edge erosion 1e-4 /s in the free troposphere
# only (#411), in-plume rain c0_pl 1.4e-3 with its cold-cloud boost c0_bf 0.5 (#409, #411); equilibrium 292.0 K, WINDS pass, SST +2.78 K
_H4_D = dict(stab_edge=0.0, zone_w=0.0, edge_lin=0.0, root_dil=0.0, det_zone=0.0, re_sun=60.0, lw_sun=1.0, ice_cov=1.0, ero_k=1e-4,
             ero_ft=1.0, c0_pl=1.4e-3, c0_bf=0.5,
             cr_lev=1.0)   # (#418, owner 2026-12-07: 'Adopt cr_lev') the plumes' rain evaporates in each layer it falls through (#416)
PRESETS['earth10h'] = dict(PRESETS['earth10w'], build=earth10h, stress=[0.0] * (len(H4_STARS) + 1 + H4_N),   # (#419: H4_STARS' finer layers; #422: H4_N)
                           air=dict(PRESETS['earth10w']['air'], hybrid=dict(HYBRID, n=H4_N, frac=H4_FRAC, mix=1, sc=0.0, ent=0.0),   # (#354: sc, Lock's top-down mixing, and ent, its entrainment: options, off)
                                    physics=dict(PRESETS['earth10w']['air']['physics'], theta_stars=list(H4_STARS) + [305.0] * H4_N, **_H2_OFF, **_H4_D,
                                                 sw_mro=1.0,     # (#422, owner 2026-12-08: 'Yes, adopt and continue') the shortwave's clouds at maximum-random overlap
                                                 # (#425, owner 2026-12-08: 'do it all, make it work') the plumes' detrained condensate evaporating into 0.3 of its air's
                                                 # mass of the layer's air (#423), marine stratus from the inversion's strength at 1.6 times Klein & Hartmann's (#424),
                                                 # cloud liquid to -40 C (Hu et al. 2010's supercooled liquid; #201)
                                                 det_ev=0.3, st_kh=0.8, liq_cold=40.0,   # (#437: st_kh 1.6 -> 0.8 with #436's plume_ent=0)
                                                 fd_cp=1.0,     # (#434, owner 2026-12-11: 'keep working, fix these things') freeze-drying at the column's cold point
                                                 # (#436, owner 2026-12-11: 'fix the cold free troposphere') the deep plume entrains at the IFS's rate alone:
                                                 # #103's per-Pa mixing on top of it diluted the upper plume the IFS leaves near undiluted
                                                 plume_ent=0.0)))
# V2-7 (#439, trial): earth10h over #319's four-layer ocean (earth10o4s: subduction with free temperatures, deep-water formation, the
# currents' own density, fresh water's volume, mixing along the layers): the 3-layer ocean's 700 m layer holds 11 C water at 50-70 N
# (WOA23 ~4-8 C) and 8.6 C south of 60 S, which winter mixing brings up (the Arctic ice-free, the subpolar seas 5-7 K warm in winter)
PRESETS['earth10h4'] = dict(PRESETS['earth10h'], ocean=dict(PRESETS['earth10o4s']['ocean']))


def earth10h_n(g, n, frac):
    """earth10h with n terrain-following layers of shares frac (probe of the zone's resolution, #354)."""
    global HYB_N, HYB_FRAC
    keep = HYB_N, HYB_FRAC
    HYB_N, HYB_FRAC = n, tuple(frac)
    try:
        return earth10h(g, fine=False)          # (#419: the probe keeps H2_STARS' layers; with H4_STARS' 9 zone layers would pass the limit of 16)
    finally:
        HYB_N, HYB_FRAC = keep


_F9 = tuple(x / 220.0 for x in (30.0, 30.0, 25.0, 25.0, 25.0, 25.0, 20.0, 20.0, 20.0))
PRESETS['earth10h9'] = dict(PRESETS['earth10h'], build=lambda g: earth10h_n(g, 9, _F9), stress=[0.0] * (len(H2_STARS) + 1 + 9),
                            air=dict(PRESETS['earth10h']['air'], hybrid=dict(PRESETS['earth10h']['air']['hybrid'], n=9, frac=_F9),
                                     physics=dict(PRESETS['earth10h']['air']['physics'], theta_stars=list(H2_STARS) + [305.0] * 9)))


# ---- V2-7c (#441): the hybrid ocean ----
def _woa_columns(g, T, S, LA, LO):
    """(#524) (depth, N) WOA23 columns for the grid's cells: at each depth the area-weighted mean of the 1-degree columns lying in the cell (each in
    the cell nearest it) that have water there; where none has, the mean of the neighbouring cells' water at that depth, outward ring by ring."""
    import cupy as cp
    unit = lambda la, lo: np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)
    P, C, W = unit(LA, LO).reshape(-1, 3), cp.asarray(unit(g.lat, g.lon)), np.cos(LA).ravel()
    own = np.concatenate([cp.asnumpy(cp.argmax(cp.asarray(P[a:a + 4096]) @ C.T, axis=1)) for a in range(0, len(P), 4096)])
    eI, eJ, out = np.asarray(g.eI), np.asarray(g.eJ), []
    for X in (T, S):
        X = X.reshape(X.shape[0], -1); Y = np.full((X.shape[0], g.N), np.nan)
        for k in range(X.shape[0]):
            m = np.isfinite(X[k])
            wt = np.bincount(own[m], W[m], g.N); y = np.bincount(own[m], W[m] * X[k, m], g.N) / np.where(wt > 0, wt, np.nan)
            for _ in range(g.N):
                bad = ~np.isfinite(y)
                if not bad.any() or bad.all():
                    break
                f, v = (~bad).astype(float), np.where(bad, 0.0, y)
                n = np.bincount(eI, f[eJ], g.N) + np.bincount(eJ, f[eI], g.N); q = np.bincount(eI, v[eJ], g.N) + np.bincount(eJ, v[eI], g.N)
                y = np.where(bad & (n > 0), q / np.maximum(n, 1), y)
            Y[k] = y if np.isfinite(y).any() else Y[k - 1]
        out.append(Y)
    return out


def woa_ocean_mean(w):
    """(#524) woa_ocean from the cells' mean columns (_woa_columns), not the nearest 1-degree one's sample with its deepest value below it."""
    woa_ocean(w, mean_columns=True)


def woa_ocean(w, mean_columns=False):
    """Start the ocean's layers from WOA23's annual 1991-2020 temperature and salinity (cache/woa23): each sea cell takes the nearest
    1-degree column with water at the surface, each layer the mean over its depth range (deeper than the column's data, its deepest
    value), on the layers' starting thicknesses; layer 0 (the surface) included; land cells keep their ground."""
    import cupy as cp
    import h5py
    from .grid import CACHE_DIR
    sea = w.sea
    ft, fs = h5py.File(CACHE_DIR / 'woa23' / 'woa23_decav91C0_t00_01.nc', 'r'), h5py.File(CACHE_DIR / 'woa23' / 'woa23_decav91C0_s00_01.nc', 'r')
    z = ft['depth'][:].astype(float)
    T, S = ft['t_an'][0].astype(float), fs['s_an'][0].astype(float)              # (depth, lat, lon)
    T[T > 1e3] = np.nan; S[S > 1e3] = np.nan
    la, lo = np.radians(ft['lat'][:]), np.radians(ft['lon'][:])
    LA, LO = np.meshgrid(la, lo, indexing='ij')
    ok = np.isfinite(T[0]) & np.isfinite(S[0])
    pts = np.stack([np.cos(LA) * np.cos(LO), np.cos(LA) * np.sin(LO), np.sin(LA)], -1)[ok]
    g = w.grid
    xyz = np.stack([np.cos(g.lat) * np.cos(g.lon), np.cos(g.lat) * np.sin(g.lon), np.sin(g.lat)], 1)
    P = cp.asarray(pts)
    near = np.concatenate([cp.asnumpy(cp.argmax(cp.asarray(xyz[a:a + 2048]) @ P.T, axis=1)) for a in range(0, g.N, 2048)])
    cols_T, cols_S = T[:, ok][:, near], S[:, ok][:, near]                         # (depth, N)
    for k in range(1, len(z)):                                                   # below the data: the deepest value
        m = ~np.isfinite(cols_T[k]); cols_T[k, m] = cols_T[k - 1, m]
        m = ~np.isfinite(cols_S[k]); cols_S[k, m] = cols_S[k - 1, m]
    if mean_columns:
        cols_T, cols_S = _woa_columns(g, T, S, LA, LO)
    h = sea.h.get(); L = h.shape[0]
    top = np.concatenate([np.zeros((1, g.N)), np.cumsum(h, 0)[:-1]]); bot = top + h
    zz = np.concatenate([z, [z[-1] + 1e4]]); cT = np.concatenate([cols_T, cols_T[-1:]]); cS = np.concatenate([cols_S, cols_S[-1:]])
    def mean(c, a, b):                                                           # the profile's mean over [a, b] (linear between levels)
        out = np.zeros(g.N)
        n = 64
        for j in range(n):
            d = a + (b - a) * (j + 0.5) / n
            i = np.clip(np.searchsorted(zz, d) - 1, 0, len(zz) - 2)
            f = np.clip((d - zz[i]) / (zz[i + 1] - zz[i]), 0, 1)
            out += (c[i, np.arange(g.N)] * (1 - f) + c[i + 1, np.arange(g.N)] * f) / n
        return out
    land = w.land.get() > 0.5 if w.land is not None else np.zeros(g.N, bool)
    Tn, Sn = sea.T.get(), sea.S.get()
    for k in range(L):
        Tn[k, ~land] = mean(cT, top[k], bot[k])[~land] + 273.15
        Sn[k, ~land] = mean(cS, top[k], bot[k])[~land]
    sea.T[...] = cp.asarray(Tn); sea.S[...] = cp.asarray(Sn)


# the hybrid ocean's layers: ten fixed in the top 230 m (10 m at the surface to 45 m), six moving below, and the abyss
HZ_FIX = (10.0, 10.0, 10.0, 15.0, 15.0, 20.0, 25.0, 30.0, 40.0, 55.0)
HZ_MOVE = (150.0, 200.0, 300.0, 400.0, 600.0, 800.0)
# V2-7c (#441, trial): earth10h over the hybrid ocean, started from WOA23; the currents from each layer's own density (eos_currents),
# fresh water with its volume (fw_local), mixing along the layers (kappa_h), the interior's diffusion 1e-5 m^2/s (Ledwell et al. 1993);
# the layers' g' (used only for the fast mode's estimate) 0.004
PRESETS['earth10hz'] = dict(PRESETS['earth10h'], ocean_init=woa_ocean,
                            ocean=dict(PRESETS['earth10h']['ocean'], zfix=HZ_FIX, h_layers=HZ_FIX + HZ_MOVE, gprime=(0.004,) * (len(HZ_FIX) + len(HZ_MOVE)),
                                       kv=1e-5, hml0=50.0, hml_min=10.0, hmin=1.0, shelf=50.0, fw_floor=1.0, eos_currents=1.0, fw_local=1.0, kappa_h=1000.0,
                                       kappa_d=0.0, dwf=0.0, det_class=0.0, reach=0.0, h_ent=0.0, ri_b=0.0, ek_depth=0.0))
# (#441, trial) the moving layers and the abyss as density classes at their WOA23 start's volume means (water joining the class of its
# density, #169's sorting from layer 10), the first moving layer's lighter water passing up into the fixed layers (iso_top)
HZ_ISO_T = tuple(273.15 + t for t in (10.05, 7.79, 5.79, 4.18, 3.00, 2.15, 1.53))
HZ_ISO_S = (34.839, 34.684, 34.595, 34.618, 34.698, 34.733, 34.732)
PRESETS['earth10hzc'] = dict(PRESETS['earth10hz'], ocean=dict(PRESETS['earth10hz']['ocean'], iso_T=HZ_ISO_T, iso_S=HZ_ISO_S, iso_top=1.0))


# V2-7c (#442): the air's free troposphere resolved: the terrain-following zone deepened from the column's lowest 22% of its mass to
# HD_TOP, in HD_N layers (top to bottom, ~600 hPa at 1000 hPa: 60 hPa aloft to 20 hPa at the ground); earth10h's theta layers above it
HD_N, HD_TOP = 14, 0.6
HD_FRAC = tuple(x / 600.0 for x in (60.0, 60.0, 55.0, 55.0, 50.0, 50.0, 45.0, 45.0, 40.0, 40.0, 35.0, 25.0, 20.0, 20.0))


def earth10h_z(g, n=HD_N, frac=HD_FRAC, top=HD_TOP):
    """earth10h's start with its terrain-following zone n layers of shares frac over the column's lowest `top` of its mass."""
    global HYB_TOP, H4_N, H4_FRAC
    keep = HYB_TOP, H4_N, H4_FRAC
    HYB_TOP, H4_N, H4_FRAC = top, n, tuple(frac)
    try:
        return earth10h(g, fine=True)
    finally:
        HYB_TOP, H4_N, H4_FRAC = keep


def _deep_air(base, n=HD_N, frac=HD_FRAC, top=HD_TOP):
    """A preset `base` (an earth10h) with the deep zone's start, hybrid settings, theta* list and stresses."""
    air = base['air']
    return dict(base, build=lambda g: earth10h_z(g, n, frac, top), stress=[0.0] * (len(H4_STARS) + 1 + n),
                air=dict(air, hybrid=dict(air['hybrid'], n=n, frac=tuple(frac), top=top),
                         physics=dict(air['physics'], theta_stars=list(H4_STARS) + [305.0] * n)))


PRESETS['earth10hd'] = _deep_air(PRESETS['earth10h'])                  # (#442, trial) 23 air layers over the 3-layer ocean
PRESETS['earth10hdz'] = _deep_air(PRESETS['earth10hz'])                # (#442, trial) 23 air layers over the hybrid ocean


# V2-7c (#445, trial): the stratosphere in two: earth10h's top layer (above 500 K, ~0-40 hPa, one mean temperature for the ozone-heated
# upper stratosphere and the cold lower one; #433: ~14 K colder than AFGL's mass mean, 2.6 W/m2 of the clear-sky OLR gap) split at 800 K
def earth10hs_build(g, top_split=(650.0, 950.0)):
    H, b, U, x = earth10h(g)
    H, T, Q, U = _split_theta_layer(H, x['theta'], x['q'], U, 0, *top_split)
    return H, b, U, dict(x, theta=T, q=Q)


def _strat_split(base, star=800.0):
    air = base['air']
    return dict(base, build=earth10hs_build, stress=[0.0] + list(base['stress']),
                air=dict(air, physics=dict(air['physics'], theta_stars=[star] + list(air['physics']['theta_stars']))))


PRESETS['earth10hs'] = _strat_split(PRESETS['earth10h'])
PRESETS['earth10hzs'] = _strat_split(PRESETS['earth10hz'])


# V2-7c (#447, trial): the free troposphere's cold air in more theta layers instead of a deeper terrain-following zone (#446: the zone's
# layers remap the free troposphere's vertical motion across their interfaces and moisten its upper part; theta layers do not): earth10h's
# transition layer (the air under 305 K above the zone, one layer from ~800 to ~300 hPa at high latitudes) split at 295 and 285 K; in the
# tropics those layers hold almost nothing
def earth10hi_build(g):
    H, b, U, x = earth10h(g)
    k = len(H4_STARS)                                  # the transition layer, under the 305 K interface
    H, T, Q, U = _split_theta_layer(H, x['theta'], x['q'], U, k, 290.0, 300.0)
    H, T, Q, U = _split_theta_layer(H, T, Q, U, k + 1, 280.0, 290.0)
    return H, b, U, dict(x, theta=T, q=Q)


PRESETS['earth10hi'] = dict(PRESETS['earth10h'], build=earth10hi_build, stress=[0.0] * (len(H4_STARS) + 3 + H4_N),
                            air=dict(PRESETS['earth10h']['air'], physics=dict(PRESETS['earth10h']['air']['physics'],
                                                                             theta_stars=list(H4_STARS) + [295.0, 285.0] + [305.0] * H4_N)))
PRESETS['earth10hzi'] = dict(PRESETS['earth10hi'], ocean_init=woa_ocean, ocean=dict(PRESETS['earth10hz']['ocean']))   # (#447, trial) 18 air layers over the hybrid ocean


# V2-7c (#448, trial): the cold free troposphere filled evenly: theta layers every 10 K from 305 down to 265 K (295, 285, 275, 265), so a
# polar winter column (theta ~250-300 K) gets about as many free-tropospheric layers as a tropical one (21 layers)
def _theta_classes(H, T, Q, U, k, stars, floor=10.0):
    """Layer k (the air under the lowest theta* above the zone) spread into len(stars) + 1 theta classes under it (stars descending): each
    column's air in the class its theta lies in, the others at the floor's mass (taken from it), their theta the class's middle and no colder
    than the layer under them (an empty class sits stably on the air below), the vapor and wind the layer's."""
    n = len(stars) + 1; N = H.shape[1]
    edges = [stars[0] + 10.0] + list(stars) + [stars[-1] - 10.0]
    mids = np.array([0.5 * (edges[j] + edges[j + 1]) for j in range(n)])
    j = np.clip(np.searchsorted(-np.array(stars), -T[k], side='right'), 0, n - 1)   # (the class: how many stars lie above its theta)
    m = H[k]; Hn = np.full((n, N), floor); Tn = np.repeat(mids[:, None], N, 1)
    Hn[j, np.arange(N)] = np.maximum(m - floor * (n - 1), floor); Tn[j, np.arange(N)] = T[k]
    below = T[k + 1] if k + 1 < H.shape[0] else T[k]
    for c in range(n - 1, -1, -1):
        Tn[c] = np.maximum(Tn[c], below); below = Tn[c]
    H2 = np.concatenate([H[:k], Hn, H[k + 1:]]); T2 = np.concatenate([T[:k], Tn, T[k + 1:]])
    return H2, T2, np.concatenate([Q[:k]] + [Q[k:k + 1]] * n + [Q[k + 1:]]), np.concatenate([U[:k]] + [U[k:k + 1]] * n + [U[k + 1:]])


def earth10hj_build(g):
    H, b, U, x = earth10h(g)
    H, T, Q, U = _theta_classes(H, x['theta'], x['q'], U, len(H4_STARS), (295.0, 285.0, 275.0, 265.0))
    return H, b, U, dict(x, theta=T, q=Q)


PRESETS['earth10hj'] = dict(PRESETS['earth10h'], build=earth10hj_build, stress=[0.0] * (len(H4_STARS) + 5 + H4_N),
                            air=dict(PRESETS['earth10h']['air'], physics=dict(PRESETS['earth10h']['air']['physics'],
                                                                             theta_stars=list(H4_STARS) + [295.0, 285.0, 275.0, 265.0] + [305.0] * H4_N)))
PRESETS['earth10hzj'] = dict(PRESETS['earth10hj'], ocean_init=woa_ocean, ocean=dict(PRESETS['earth10hz']['ocean']),
                             # (#479, owner: 'Adopt the package') thin layers share wind with the nearest massive ones (#467: the n = 6 Altiplano
                             # runaway, #474), and dry thermals move at most 0.1 rho w* across the zone (#476: the closure's hot spots)
                             # (#480) the waves dissipate at the model's top: its top layer's winds relax to rest over 20 days
                             top_tau=20.0,
                             thin_skip=1, air=dict(PRESETS['earth10hj']['air'], physics=dict(PRESETS['earth10hj']['air']['physics'],
                                                   revap_rhl=0.9,   # (#484) rain evaporates over land up to RH 0.9, as over the sea (0.7: land rain +57%)
                                                   air_defs=list(PRESETS['earth10hj']['air']['physics'].get('air_defs') or []) + ['-DDRYW=0.1'])))


# V2-7c (#449, trial): the free troposphere's theta finely resolved. AIRS (2003-2015) against earth10h over the observed sea: 850 hPa within
# 0.05 but 300-700 hPa 1.5-2x too moist (the tropics at 300 hPa 0.77-0.84 against 0.36-0.41, 50-60 S at 500 hPa 1.04 against 0.52): in a thick
# theta layer moist air gliding up does not reach saturation on the layer's mean pressure and temperature, so it keeps its vapor; 295 and 285
# K layers (#448) took 50-60 S's 1.04 to 0.76. Theta* every 5 K from 340 down to 265 K, then 350, 360, 380, 420, 500, 700 K.
HT_STARS = (700.0, 500.0, 420.0, 380.0, 360.0, 350.0) + tuple(float(x) for x in range(340, 260, -5))


def _rebin_theta(H, T, Q, U, k_lo, stars_old, stars_new, floor=10.0):
    """The theta layers 0..k_lo (above the zone; layer k between stars_old[k] under it and stars_old[k - 1] over it, the top one up to twice
    its lower star, the last, k_lo, from the zone's top theta up to stars_old[k_lo - 1]) re-binned into the classes of stars_new: each old
    layer's mass spread evenly over its theta range, each class taking the overlap's mass, mass-weighted theta, vapor and wind; empty classes
    at the floor (their mass taken from the fullest class), no colder than the class under them."""
    N = H.shape[1]; n = len(stars_new) + 1
    top_new = [2 * stars_new[0]] + list(stars_new); bot_new = list(stars_new) + [0.0]
    Hn = np.zeros((n, N)); Tn = np.zeros((n, N)); Qn = np.zeros((n, N))
    zone_theta = T[k_lo + 1]
    W = np.zeros((n, k_lo + 1, N))                                 # (old layer k's mass share into class j)
    for k in range(k_lo + 1):
        hi = 2 * stars_old[0] if k == 0 else stars_old[k - 1]
        lo = stars_old[k] if k < k_lo else np.minimum(zone_theta, stars_old[k_lo - 1] - 1.0)
        hi = np.broadcast_to(hi, (N,)).astype(float); lo = np.broadcast_to(lo, (N,)).astype(float)
        span = np.maximum(hi - lo, 1e-6)
        for j in range(n):
            ov = np.clip(np.minimum(hi, top_new[j]) - np.maximum(lo, bot_new[j]), 0, None) / span
            W[j, k] = ov
    W /= np.maximum(W.sum(0, keepdims=True), 1e-12)
    for j in range(n):
        m = (W[j] * H[:k_lo + 1]).sum(0); Hn[j] = m
        Tn[j] = np.where(m > 0, (W[j] * H[:k_lo + 1] * T[:k_lo + 1]).sum(0) / np.maximum(m, 1e-30), 0.5 * (top_new[j] + bot_new[j]) if j else 1.5 * stars_new[0])
        Qn[j] = np.where(m > 0, (W[j] * H[:k_lo + 1] * Q[:k_lo + 1]).sum(0) / np.maximum(m, 1e-30), Q[k_lo])
    # the floor: empty classes take floor mass from the fullest class of the column
    for c in range(N):
        need = Hn[:, c] < floor
        if need.any():
            give = float((floor - Hn[need, c]).sum()); jf = int(np.argmax(Hn[:, c])); Hn[jf, c] -= give; Hn[need, c] = floor
    below = T[k_lo + 1]
    for j in range(n - 1, -1, -1):
        Tn[j] = np.maximum(Tn[j], below); below = Tn[j]
    # winds: the old layers' winds by the same shares, at the edges (mass-weighted by the cells' shares)
    Un = np.zeros((n, U.shape[1]))
    return Hn, Tn, Qn, W


def earth10ht_build(g, stars=HT_STARS):
    H, b, U, x = earth10h(g)
    k_lo = len(H4_STARS)
    Hn, Tn, Qn, W = _rebin_theta(H, x['theta'], x['q'], U, k_lo, list(H4_STARS), list(stars))
    We = 0.5 * (W[:, :, g.eI] * H[None, :k_lo + 1, g.eI] + W[:, :, g.eJ] * H[None, :k_lo + 1, g.eJ])
    Un = (We * U[None, :k_lo + 1]).sum(1) / np.maximum(We.sum(1), 1e-30)
    H2 = np.concatenate([Hn, H[k_lo + 1:]]); T2 = np.concatenate([Tn, x['theta'][k_lo + 1:]]); Q2 = np.concatenate([Qn, x['q'][k_lo + 1:]])
    U2 = np.concatenate([Un, U[k_lo + 1:]])
    Q2[:2] = np.minimum(Q2[:2], 7.5e-6)
    return H2, b, U2, dict(x, theta=T2, q=Q2)


def _fine_theta(base, stars=HT_STARS):
    air = base['air']
    return dict(base, build=lambda g: earth10ht_build(g, stars), stress=[0.0] * (len(stars) + 1 + H4_N),
                air=dict(air, physics=dict(air['physics'], theta_stars=list(stars) + [305.0] * H4_N)))


PRESETS['earth10ht'] = _fine_theta(PRESETS['earth10h'])                # (#449, trial) 30 air layers over the 3-layer ocean
PRESETS['earth10hzt'] = _fine_theta(PRESETS['earth10hz'])              # (#449, trial) over the hybrid ocean
# (#449) the 30-layer set's 5 K cold classes failed in days (their winds ran away where they thin to nothing between polar and tropical air,
# the empty-cell brake only slowing it); 10 K below 305 K (earth10hj's, stable) and the tropics' upper troposphere split instead
HU_STARS = (500.0, 380.0, 360.0, 350.0, 340.0, 330.0, 322.0, 315.0, 310.0, 305.0, 295.0, 285.0, 275.0, 265.0)
PRESETS['earth10hu'] = _fine_theta(PRESETS['earth10h'], HU_STARS)      # (#449, trial) 23 air layers
PRESETS['earth10hzu'] = _fine_theta(PRESETS['earth10hz'], HU_STARS)
# (#452, trial) the tropics' convective outflow resolved: the tropical upper troposphere's water budget (utbudget.py, 200-450 hPa, 10S-10N)
# is the deep plume's top detrainment, +0.87 mm/day, into the 330-350 K layer spanning ~180-350 hPa, against -0.26 by the large-scale
# motion; cloud erosion only -0.05: theta every 5 K from 330 to 360 K, and 370 K, over the 21 layers' cold classes (26 layers)
HO_STARS = (500.0, 380.0, 370.0, 360.0, 355.0, 350.0, 345.0, 340.0, 335.0, 330.0, 322.0, 315.0, 310.0, 305.0, 295.0, 285.0, 275.0, 265.0)
PRESETS['earth10ho'] = _fine_theta(PRESETS['earth10h'], HO_STARS)      # (#452, trial) 26 air layers
PRESETS['earth10hzo'] = _fine_theta(PRESETS['earth10hz'], HO_STARS)
# (#454, trial) earth10hj's (20 layers) stratosphere in four: 700 and 420 K added over its 500 and 380 K (22 layers); the 20 layers' WINDS
# failure is the stratosphere's (above 380 K, 41.4 / 32.0 against 26.5 / 9.9 m/s), its 380-500 K layer higher and colder over the poles
HK_STARS = (700.0, 500.0, 420.0, 380.0, 350.0, 330.0, 322.0, 315.0, 310.0, 305.0, 295.0, 285.0, 275.0, 265.0)
PRESETS['earth10hk'] = _fine_theta(PRESETS['earth10h'], HK_STARS)      # (#454, trial) 22 air layers
PRESETS['earth10hzk'] = _fine_theta(PRESETS['earth10hz'], HK_STARS)
# (#460, trial) both moist free-tropospheric regions against AIRS resolved: the subtropical plumes stop just above the zone and their vapor
# spreads through the 295-305 K layer (~660-775 hPa, 114 hPa thick at 20-40 deg), and the tropics' outflow through the 330-350 K layer
# (#452): 300 K and 340 K added to the 20 layers' (22 layers)
HP_STARS = (500.0, 380.0, 350.0, 340.0, 330.0, 322.0, 315.0, 310.0, 305.0, 300.0, 295.0, 285.0, 275.0, 265.0)
PRESETS['earth10hp'] = _fine_theta(PRESETS['earth10h'], HP_STARS)      # (#460, trial) 22 air layers over the 3-layer ocean
PRESETS['earth10hzp'] = dict(PRESETS['earth10hp'], ocean_init=woa_ocean, ocean=dict(PRESETS['earth10hz']['ocean']))   # (#460, trial) over the hybrid ocean
# (#467, trial) earth10hzj with the IFS's deep updraft (deep_dp, #362: a plume is deep only over 200 hPa of cloud; the deep plume fired in every
# sea column and moved more mass over the trade seas, 0.022 kg/m2/s at 10-30 deg, than in the deep tropics, #465) and the thin layers' shared wind
# with the nearest layers holding mass (thin_skip: with deep_dp the 275-305 K classes' stacked 1 hPa floors over the Iranian plateau shared
# only among themselves and ran away, 85 -> 3500 m/s in 15 ticks; thin_wind 300 kg/m2 only postponed it to the fourth year)
PRESETS['earth10hzd'] = dict(PRESETS['earth10hzj'], thin_skip=1,
                             air=dict(PRESETS['earth10hzj']['air'], physics=dict(PRESETS['earth10hzj']['air']['physics'], deep_dp=20000.0)))
# (#468, trial) earth10hzd with ECHAM5's critical humidity falling with height (rhc_top 0.7, #451; Lohmann & Roeckner 1996): cirrus forms at a
# lower mean humidity aloft and its ice falls out; over 120 days from earth10hzd's third year the net 7.8 -> 4.6 W/m2, the clouds' -19.4 (CERES -17.9)
PRESETS['earth10hzr'] = dict(PRESETS['earth10hzd'],
                             air=dict(PRESETS['earth10hzd']['air'], physics=dict(PRESETS['earth10hzd']['air']['physics'], rhc_top=0.7)))
# (#469, trial) earth10hzd with the tropics' outflow resolved (#452's HO_STARS: theta every 5 K from 330 to 360 K and 370 K; 26 layers): over
# earth10hzd the tropics' 300 hPa sits at 0.79-0.82 against AIRS's 0.36-0.41, the plumes' outflow spread through a 330-350 K layer ~211 hPa deep
PRESETS['earth10hzdo'] = _fine_theta(PRESETS['earth10hzd'], HO_STARS)


def woa_ocean_ice(w, north=(45.0, 3.0, 1.0, 0.0, 2.0), south=(-60.0, -1.5, 0.6), snow=None, cold=None, mean_columns=False):
    """(#470) woa_ocean, and the sea ice of the March equinox the run starts at: where WOA23's annual surface water is colder than a threshold
    poleward of a latitude, ice of a thickness (m): the north poleward of 45N under 3 C 1 m, under 0 C 2 m (13.3 Mkm2 at n = 4; NSIDC's March
    ~15), the south poleward of 60S under -1.5 C 0.6 m (3.8 Mkm2; NSIDC's March ~3). Started ice-free at the equinox, the Arctic spent its first summer open and its autumn cooling mixed the
    halocline down to ~110 m (31.3 -> 32.6 psu at 5 m), and its ice never recovered."""
    import cupy as cp
    import h5py
    from .grid import CACHE_DIR
    woa_ocean(w, mean_columns=mean_columns)
    ft = h5py.File(CACHE_DIR / 'woa23' / 'woa23_decav91C0_t00_01.nc', 'r')
    T0 = ft['t_an'][0, 0].astype(float); T0[T0 > 1e3] = np.nan
    la, lo = np.radians(ft['lat'][:]), np.radians(ft['lon'][:]); LA, LO = np.meshgrid(la, lo, indexing='ij'); ok = np.isfinite(T0)
    pts = np.stack([np.cos(LA) * np.cos(LO), np.cos(LA) * np.sin(LO), np.sin(LA)], -1)[ok]
    g = w.grid
    xyz = np.stack([np.cos(g.lat) * np.cos(g.lon), np.cos(g.lat) * np.sin(g.lon), np.sin(g.lat)], 1)
    near = np.concatenate([cp.asnumpy(cp.argmax(cp.asarray(xyz[a:a + 2048]) @ cp.asarray(pts).T, axis=1)) for a in range(0, g.N, 2048)])
    sst = w.sea.T[0].get() - 273.15 if mean_columns else T0[ok][near]; lat = np.degrees(g.lat); sea = w.land.get() < 0.5 if w.land is not None else np.ones(g.N, bool)
    th = np.zeros(g.N)
    th[sea & (lat > north[0]) & (sst < north[1])] = north[2]
    th[sea & (lat > north[0]) & (sst < north[3])] = north[4]
    th[sea & (lat < south[0]) & (sst < south[1])] = south[2]
    w.ice[...] = cp.asarray(th * float(w.physics.p['rho_ice']))
    if cold is not None:                                       # (the water under it at its freezing point to `cold[1]` m: WOA23's annual surface
        sea_ = w.sea; hh = sea_.h.get(); T = sea_.T.get(); top = np.cumsum(hh, 0) - hh   # holds the summer's, 0.8 K over freezing under the Arctic's ice)
        for k in range(hh.shape[0]):
            sel = (th > 0) & (top[k] < cold[1])
            T[k, sel] = np.minimum(T[k, sel], cold[0])
        sea_.T[...] = cp.asarray(T)
    if snow and getattr(w, 'snow', None) is not None:          # (and its snow, kg/m^2 inside the ice's mass: March's ~30 cm in the north, ~10 cm south)
        sn = np.where(th > 0, np.where(lat > 0, snow[0], snow[1]), 0.0)
        w.snow[...] = cp.asarray(np.minimum(sn, th * float(w.physics.p['rho_ice'])))


# (#470, trials) earth10hzj started with March's sea ice (woa_ocean_ice), and with it the sea freezing at seawater's point (-DTFSEA=271.35)
PRESETS['earth10hzji'] = dict(PRESETS['earth10hzj'], ocean_init=woa_ocean_ice)
PRESETS['earth10hzjs'] = dict(PRESETS['earth10hzji'], air=dict(PRESETS['earth10hzj']['air'],
                              physics=dict(PRESETS['earth10hzj']['air']['physics'], air_defs=PRESETS['earth10hzj']['air']['physics']['air_defs'] + ['-DTFSEA=271.35'])))
# (#470, trial) and the snow on it (sea_snow, #439; 100 / 30 kg/m^2 at the start), and the sea ice darkening only within 1 K of melting (-DICERAMP)
PRESETS['earth10hzjw'] = dict(PRESETS['earth10hzjs'], ocean_init=lambda w: woa_ocean_ice(w, snow=(100.0, 30.0), cold=(271.35, 50.0)),
                              air=dict(PRESETS['earth10hzjs']['air'], physics=dict(PRESETS['earth10hzjs']['air']['physics'], sea_snow=1.0,
                                                                                   air_defs=PRESETS['earth10hzj']['air']['physics']['air_defs'] + ['-DTFSEA=271.35', '-DICERAMP=1.0'])))


# (#473, trial) the tests' Earth with its terrain-following zone in 12 layers of ~15-22 hPa (7 of 15-50 before) over the same lowest 22% of the mass:
# over the decks the zone's top layers (809 / 856 / 897 hPa, 50 / 45 / 35 hPa thick) smeared the inversion over ~150 hPa (theta 292.3 -> 299.1 K from the
# surface to 809 hPa, RH at most 0.80), and a deck's cloud lies in the ~200-300 m under it
HF_N = 12
HF_FRAC = tuple(x / 220.0 for x in (22.0, 21.0, 20.0, 19.0, 19.0, 18.0, 18.0, 18.0, 17.0, 17.0, 16.0, 15.0))


def earth10hjz_build(g, n=HF_N, frac=HF_FRAC, top=HYB_TOP):
    """earth10hj's start (its cold theta classes) with its terrain-following zone n layers of shares frac over the column's lowest `top` of its mass."""
    global H4_N, H4_FRAC
    keep = H4_N, H4_FRAC
    H4_N, H4_FRAC = n, tuple(frac)
    try:
        return earth10hj_build(g)
    finally:
        H4_N, H4_FRAC = keep


def _fine_zone(base, n=HF_N, frac=HF_FRAC):
    air = base['air']
    return dict(base, build=lambda g: earth10hjz_build(g, n, frac), stress=[0.0] * (len(H4_STARS) + 5 + n),
                air=dict(air, hybrid=dict(air['hybrid'], n=n, frac=tuple(frac), multi=1),   # (#474: slabs past their donor; the remap's Courant number reached 2.6 under the Amazon's plume)
                         physics=dict(air['physics'], theta_stars=list(H4_STARS) + [295.0, 285.0, 275.0, 265.0] + [305.0] * n, hyb_n=float(n))))


PRESETS['earth10hzf'] = _fine_zone(PRESETS['earth10hzj'])

# (#475) trial: the closure's buoyancy from cloud base (CBA): the well-mixed zones' dry thermals no longer move ~600 kg/m^2 a step across its top
PRESETS['earth10hzjc'] = dict(PRESETS['earth10hzj'], air=dict(PRESETS['earth10hzj']['air'],
                              physics=dict(PRESETS['earth10hzj']['air']['physics'], air_defs=PRESETS['earth10hzj']['air']['physics']['air_defs'] + ['-DCBA'])))

# (#476) trial: dry plumes capped at 0.1 rho w* dt (DRYW)
PRESETS['earth10hzjy'] = dict(PRESETS['earth10hzj'], air=dict(PRESETS['earth10hzj']['air'],
                              physics=dict(PRESETS['earth10hzj']['air']['physics'], air_defs=PRESETS['earth10hzj']['air']['physics']['air_defs'])))   # (#479: since then the tests' Earth itself)

# (#480) trials: the waves' dissipation at the model's top (top_tau, days, on the top layer)
PRESETS['earth10hzjt'] = dict(PRESETS['earth10hzj'], top_tau=10.0)
PRESETS['earth10hzjt20'] = dict(PRESETS['earth10hzj'], top_tau=20.0)   # (#480: since then the tests' Earth itself)
# (#481) trial: the water's terrain with its pits filled (route_fill)
PRESETS['earth10hzjr'] = dict(PRESETS['earth10hzj'], route_fill=1)
PRESETS['earth10hzjtr'] = dict(PRESETS['earth10hzj'], top_tau=20.0, route_fill=1)
# (#483) trials: warm clouds' autoconversion threshold (Sundqvist's l_crit) 0.6 / 0.5 g/kg
PRESETS['earth10hzjq'] = dict(PRESETS['earth10hzj'], air=dict(PRESETS['earth10hzj']['air'], physics=dict(PRESETS['earth10hzj']['air']['physics'], q_auto=0.6e-3)))
PRESETS['earth10hzjq5'] = dict(PRESETS['earth10hzj'], air=dict(PRESETS['earth10hzj']['air'], physics=dict(PRESETS['earth10hzj']['air']['physics'], q_auto=0.5e-3)))
# (#484) trial: rain evaporates over land up to RH 0.9, as over the sea (revap_rhl 0.7 -> 0.9)
PRESETS['earth10hzje'] = dict(   # (#484: since then the tests' Earth itself)
    PRESETS['earth10hzj'], air=dict(PRESETS['earth10hzj']['air'], physics=dict(PRESETS['earth10hzj']['air']['physics'], revap_rhl=0.9)))
PRESETS['earth10hzje95'] = dict(PRESETS['earth10hzj'], air=dict(PRESETS['earth10hzj']['air'], physics=dict(PRESETS['earth10hzj']['air']['physics'], revap_rhl=0.95)))

# (#488) the stratosphere resolved: theta* 850, 650, 520, 440 K over 380 K (~8, 20, 40, 70 hPa): four layers between 380 and 850 K where
# the planetary waves break and are radiatively damped, and a thin lid above 850 K (0-8 hPa); edge_k marks the 305-380 K layer under them
# (#454's 22-layer trial left edge_k at 2, treating two stratospheric layers as troposphere). 23 air layers. No wave damping (top_tau 0)
HS_STARS = (850.0, 650.0, 520.0, 440.0, 380.0, 350.0, 330.0, 322.0, 315.0, 310.0, 305.0, 295.0, 285.0, 275.0, 265.0)


def earth10hst_build(g, stars=HS_STARS, built=None):
    """(#488) earth10hj's layers with its two stratospheric ones (over 500 K, 380-500 K) replaced by the classes of `stars` above 380 K,
    from a stratosphere built per column: the temperature at its old 380 K surface (p380) held to 50 hPa, then warming 40 K per ln(50/1)
    toward 1 hPa (the ozone-heated upper stratosphere); each theta* interface where theta(p) crosses it, each layer's theta its mass mean;
    winds and vapour from the old layer the new one lies in."""
    H, b, U, x = built if built is not None else earth10hj_build(g)
    T, Q, G = x['theta'], x['q'], 9.80616
    ns = stars.index(380.0) + 1                                 # the new layers above 380 K (the last over the 380 K interface)
    p380 = (H[0] + H[1]) * G                                    # Pa
    T380 = 380.0 * (p380 / 1e5) ** 0.2857
    pp = np.geomspace(5.0, 1.0e5, 4000)                         # Pa, top down
    th = np.empty((len(pp), g.N))
    for i, p in enumerate(pp):
        Tp = T380 + (40.0 * np.log(5000.0 / p) / np.log(50.0) if p < 5000.0 else 0.0)
        th[i] = Tp * (1e5 / p) ** 0.2857
    edges = [np.zeros(g.N)]
    for s_ in stars[:ns - 1]:                                   # the interfaces' pressures above 380 K (theta falls with p)
        j = np.argmax(th < s_, axis=0)
        edges.append(np.minimum(pp[j], p380 - 50.0 * (ns - len(edges))))
    edges.append(p380)
    edges = np.maximum.accumulate(np.array(edges), axis=0)
    Hn, Tn, Qn, Un = [], [], [], []
    for k in range(ns):
        lo, hi = edges[k], edges[k + 1]
        hi = np.maximum(hi, lo + 50.0)
        m = (pp[:, None] >= lo[None]) & (pp[:, None] < hi[None])
        w = m * np.gradient(pp)[:, None]
        Hn.append((hi - lo) / G); Tn.append((th * w).sum(0) / np.maximum(w.sum(0), 1e-30))
        old = 0 if stars[k] >= 500.0 else 1
        Qn.append(Q[old]); Un.append(U[old])
    Hn = np.array(Hn); Hn *= (p380 / G) / Hn.sum(0)             # the column's stratospheric mass kept
    Tn = np.array(Tn)
    for k in range(ns):                                         # each layer's theta inside its class
        top = stars[k - 1] if k > 0 else 1e9
        Tn[k] = np.clip(Tn[k], stars[k] + 1.0, top - 1.0)
    H2 = np.concatenate([Hn, H[2:]]); T2 = np.concatenate([Tn, T[2:]]); Q2 = np.concatenate([np.array(Qn), Q[2:]]); U2 = np.concatenate([np.array(Un), U[2:]])
    return H2, b, U2, dict(x, theta=T2, q=Q2)


def _strat(base, stars=HS_STARS, top_tau=0.0):
    air = base['air']
    ns = stars.index(380.0) + 1                                # (the base's two stratospheric layers become ns)
    st = list(stars[:ns - 1]) + list(air['physics']['theta_stars'])[1:]
    p = dict(base, build=lambda g: earth10hst_build(g, stars), stress=[0.0] * (len(st) + 1),
             air=dict(air, physics=dict(air['physics'], theta_stars=st)))
    return dict(p, top_tau=top_tau, air=dict(p['air'], physics=dict(p['air']['physics'], edge_k=float(ns))))


PRESETS['earth10hzv'] = _strat(PRESETS['earth10hzj'])
PRESETS['earth10hzvs'] = _strat(PRESETS['earth10hzj'], top_tau=5.0)   # (#488) and an absorbing lid: the layer over 850 K (~0-15 hPa) only
# (#488, owner 2026-12-17: 'fix it properly') the tests' Earth: the stratosphere resolved (23 layers) with an absorbing lid over 850 K,
# in place of #480's 20-day drag on the whole two-layer stratosphere. Presets defined above from 'earth10hzj' keep the 20-layer one
PRESETS['earth10hzj20'] = PRESETS['earth10hzj']
PRESETS['earth10hzj'] = PRESETS['earth10hzvs']

# (#491) the convective outflow resolved: theta* 360 and 340 K added (25 layers). In the tropics the 330-350 K layer spanned 168-393 hPa and
# took 0.0052 kg/m^2/s of the plume's saturated outflow through all of it (renewed every ~5 days, against ~2 weeks of radiative sinking):
# real outflow concentrates near 200 hPa and the 300-400 hPa air below it is dried by sinking (#452's finding, on the resolved stratosphere)
HW_TROP = (500.0, 380.0, 360.0, 350.0, 340.0, 330.0, 322.0, 315.0, 310.0, 305.0, 295.0, 285.0, 275.0, 265.0)


def earth10hsw_build(g, strat=HS_STARS, trop=HW_TROP):
    return earth10hst_build(g, strat, built=earth10ht_build(g, trop))


def _strat_trop(base, strat=HS_STARS, trop=HW_TROP, top_tau=5.0):
    air = base['air']
    ns = strat.index(380.0) + 1
    st = list(strat[:ns - 1]) + list(trop[1:]) + [305.0] * H4_N
    return dict(base, build=lambda g: earth10hsw_build(g, strat, trop), stress=[0.0] * (len(st) + 1), top_tau=top_tau,
                air=dict(air, physics=dict(air['physics'], theta_stars=st, edge_k=float(ns))))


PRESETS['earth10hzw'] = _strat_trop(PRESETS['earth10hzj20'])
# (#493) trial: a spectrum of plumes (#327, #329): a core (30% of the closure mass at 0.3x the IFS's entrainment), a congestus (30% at
# 2x) and the rest at the rate that keeps the mass-weighted mean the IFS's (0.775x): detrainment peaks near the outflow and mid-levels
PRESETS['earth10hzj3'] = dict(PRESETS['earth10hzj'], air=dict(PRESETS['earth10hzj']['air'], physics=dict(PRESETS['earth10hzj']['air']['physics'], core=0.3, core_ent=0.3, cong=0.3, cong_ent=2.0)))
PRESETS['earth10hzw3'] = dict(PRESETS['earth10hzw'], air=dict(PRESETS['earth10hzw']['air'], physics=dict(PRESETS['earth10hzw']['air']['physics'], core=0.3, core_ent=0.3, cong=0.3, cong_ent=2.0)))
# (#494) trials: the IFS's deep updraft (deep only with 200 hPa of cloud, #362, #465) with the spectrum on 25 layers, and alone
PRESETS['earth10hzw3d'] = dict(PRESETS['earth10hzw3'], air=dict(PRESETS['earth10hzw3']['air'], physics=dict(PRESETS['earth10hzw3']['air']['physics'], deep_dp=20000.0)))
PRESETS['earth10hzjd'] = dict(PRESETS['earth10hzj'], air=dict(PRESETS['earth10hzj']['air'], physics=dict(PRESETS['earth10hzj']['air']['physics'], deep_dp=20000.0)))
# (#494) trial: and the stratocumulus-topped boundary layer's cloud-top cooling driving its mixing from above, with entrainment at its top
# (Lock et al. 2000: #354's sc, #355's sc_cloud, Lock's A = 0.23)
PRESETS['earth10hzw3dl'] = dict(PRESETS['earth10hzw3d'], air=dict(PRESETS['earth10hzw3d']['air'], hybrid=dict(PRESETS['earth10hzw3d']['air']['hybrid'], sc=1.0, sc_cloud=1, ent=0.23)))
PRESETS['earth10hzwdl'] = dict(PRESETS['earth10hzw'], air=dict(PRESETS['earth10hzw']['air'], physics=dict(PRESETS['earth10hzw']['air']['physics'], deep_dp=20000.0),
                                                              hybrid=dict(PRESETS['earth10hzw']['air']['hybrid'], sc=1.0, sc_cloud=1, ent=0.23)))


# (#496) trial: #495's physical state with the zone in 12 layers (#474's fine zone): Lock's cloud-top mixing on a resolved inversion
def earth10hswz_build(g, n=HF_N, frac=HF_FRAC):
    global H4_N, H4_FRAC
    keep = H4_N, H4_FRAC
    H4_N, H4_FRAC = n, tuple(frac)
    try:
        return earth10hsw_build(g)
    finally:
        H4_N, H4_FRAC = keep


def _fine_zone2(base, n=HF_N, frac=HF_FRAC):
    air = base['air']
    st = [s for s in air['physics']['theta_stars'] if True]
    st = st[:len(st) - H4_N] + [305.0] * n
    return dict(base, build=lambda g: earth10hswz_build(g, n, frac), stress=[0.0] * (len(st) + 1),
                air=dict(air, hybrid=dict(air['hybrid'], n=n, frac=tuple(frac), multi=1), physics=dict(air['physics'], theta_stars=st, hyb_n=float(n))))


PRESETS['earth10hzwdlf'] = _fine_zone2(PRESETS['earth10hzwdl'])


# trial: the tropical upper troposphere resolved further: theta* every 5 K from 330 to 360 K and 370 K added (29 layers), on #495's physical
# state. #491 found the outflow's humidity set by how thick the layer it detrains into is (RH ~ (D + S RH_above) / (D + S)); 25 layers
# still put 400-200 hPa in 2-3 layers, across which the vapour falls tenfold
HU_TROP = (500.0, 380.0, 370.0, 360.0, 355.0, 350.0, 345.0, 340.0, 335.0, 330.0, 322.0, 315.0, 310.0, 305.0, 295.0, 285.0, 275.0, 265.0)
PRESETS['earth10hzwu'] = dict(_strat_trop(PRESETS['earth10hzj20'], trop=HU_TROP))
PRESETS['earth10hzwu'] = dict(PRESETS['earth10hzwu'], air=dict(PRESETS['earth10hzwu']['air'],
                              physics=dict(PRESETS['earth10hzwu']['air']['physics'], deep_dp=20000.0),
                              hybrid=dict(PRESETS['earth10hzwu']['air']['hybrid'], sc=1.0, sc_cloud=1, ent=0.23)))
# trial: #495's physical state with ozone by latitude (#498: AFGL tropical / US standard / subarctic winter, -DO3LAT) and the surface's
# measured broadband emissivity (sea ~0.98-0.99, snow 0.99, land 0.92-0.98: ~0.98 by area; Konda et al. 1994, Wilber et al. 1999) in place
# of the grey 0.95
PRESETS['earth10hzwdo'] = dict(PRESETS['earth10hzwdl'], air=dict(PRESETS['earth10hzwdl']['air'],
                               physics=dict(PRESETS['earth10hzwdl']['air']['physics'], eps_s=0.98,
                                            air_defs=list(PRESETS['earth10hzwdl']['air']['physics'].get('air_defs') or []) + ['-DO3LAT'])))
# measurement (not for adoption without the owner): earth10hzwdo with the interfaces' smoothing at 40 m/s (#279's IFACE_U 20): at n = 4 the
# southern westerlies rise with it over the observed sea (#499: 5 / 20 / 40 m/s give 0.7 / 2.6 / 3.8 m/s at 55S), the grid-scale thickness
# noise of the condensation-driven crossings (#270) spoiling the eddies' momentum flux
PRESETS['earth10hzwdoi'] = dict(PRESETS['earth10hzwdo'], iface_U=40.0)
# trial: earth10hzwdo with the cloud-top cooling's mixing weighted by its cover (#500, sc_cloud 2): the in-cloud cooling stirs only the air
# under the cloud, so a deck is unchanged and scattered cumulus tops no longer mix the whole cell (the tropical boundary layer had dried to
# a 2 m humidity of 0.74)
PRESETS['earth10hzwds'] = dict(PRESETS['earth10hzwdo'], air=dict(PRESETS['earth10hzwdo']['air'],
                               hybrid=dict(PRESETS['earth10hzwdo']['air']['hybrid'], sc_cloud=2)))
# trial: the tests' Earth (#488) with #498's physics: ozone by latitude and the surface's measured emissivity
PRESETS['earth10hzvso'] = dict(PRESETS['earth10hzvs'], air=dict(PRESETS['earth10hzvs']['air'],
                               physics=dict(PRESETS['earth10hzvs']['air']['physics'], eps_s=0.98,
                                            air_defs=list(PRESETS['earth10hzvs']['air']['physics'].get('air_defs') or []) + ['-DO3LAT'])))


# (#504) the moist aquaplanet and the ridge world on the current physics (owner 2026-12-18: no known failures; RIDGE's rain shadow and
# WEATHER's rain were measured on `aqua`, the three-layer air of V2-4 that the Earth retired): the tests' Earth's air (23 layers, its
# k-tables, plumes and hybrid zone) over a 100 m slab sea, no land (aqua_m) or #84's ridge (ridge_m), started from Earth's sea columns'
# zonal means at rest; over the ridge the zone's layers thinned in proportion so the column stands in hydrostatic balance on the ground
def aquam_build(g, terrain=None, base='earth10hzj'):
    H, b, U, x = PRESETS[base]['build'](g)   # (#521: base, the preset whose layers it takes)
    land = np.asarray(earth_land(g)[0], dtype=bool)
    latd = np.degrees(g.lat); band = np.clip(((latd + 90) // 5).astype(int), 0, 35)
    h, T, Q, Ts = H.copy(), x['theta'].copy(), x['q'].copy(), np.array(x['Ts'], dtype=float).copy()
    for j in range(36):
        sea = (band == j) & ~land & (b <= 0)
        src = sea if sea.any() else (band == j)
        cells = band == j
        h[:, cells] = H[:, src].mean(1)[:, None]
        T[:, cells] = (H[:, src] * x['theta'][:, src]).sum(1)[:, None] / np.maximum(H[:, src].sum(1), 1e-30)[:, None]
        Q[:, cells] = (H[:, src] * x['q'][:, src]).sum(1)[:, None] / np.maximum(H[:, src].sum(1), 1e-30)[:, None]
        Ts[cells] = Ts[src].mean()
    bt = np.zeros(g.N) if terrain is None else np.asarray(terrain(g), dtype=float)
    if terrain is not None:                                      # the zone (the bottom H4_N layers) thinned over the ground
        ps0 = h.sum(0) * GRAV
        ps = ps0 * np.exp(-GRAV * bt / (287.04 * (Ts - 0.0065 * bt / 2)))
        zone = slice(h.shape[0] - H4_N, h.shape[0])
        zm = h[zone].sum(0)
        f = np.clip(1 - (ps0 - ps) / GRAV / zm, 0.05, 1)
        h[zone] *= f[None]
        Ts = Ts - 0.0065 * bt
    keep = {k: v for k, v in x.items() if k not in ('ocean', 'ice', 'theta', 'q', 'Ts')}
    return h, bt, np.zeros_like(U), dict(keep, theta=T, q=Q, Ts=Ts)


PRESETS['aqua_m'] = dict(PRESETS['earth10hzj'], build=aquam_build, land=None, ocean=None, ocean_init=None, tides=False, rough=None,
                         sso=None, cover=None, nbot=None, shelf=0.0,
                         air=dict(PRESETS['earth10hzj']['air'], physics=dict(PRESETS['earth10hzj']['air']['physics'], oro=0.0, cover=0.0)))
PRESETS['ridge_m'] = dict(PRESETS['aqua_m'], build=lambda g: aquam_build(g, ridge_height), land=lambda g: ridge_height(g) > 0)
# trial: earth10hzvso with near-empty layers transparent to the radiation (#460's LWSLIV at 3 hPa; #505: the floor-mass classes at the zone's
# top, at stale thetas far outside their class, radiated as hot or cold sheets at 400-1000 K/day and held cloud)
PRESETS['earth10hzvsl'] = dict(PRESETS['earth10hzvso'], air=dict(PRESETS['earth10hzvso']['air'],
                               physics=dict(PRESETS['earth10hzvso']['air']['physics'],
                                            air_defs=list(PRESETS['earth10hzvso']['air']['physics']['air_defs']) + ['-DLWSLIV=300'])))
# trial: #505's transparent slivers with the floor-mass layers held within their edges after the exchanges too
PRESETS['earth10hzvsf'] = dict(PRESETS['earth10hzvsl'], air=dict(PRESETS['earth10hzvsl']['air'],
                               physics=dict(PRESETS['earth10hzvsl']['air']['physics'], floor_th=1.0)))
# trial: earth10hzvsf with the gusts of rain's downdrafts in the surface exchange (#506, Redelsperger et al. 2000, -DGUSTR)
PRESETS['earth10hzvsg'] = dict(PRESETS['earth10hzvsf'], air=dict(PRESETS['earth10hzvsf']['air'],
                               physics=dict(PRESETS['earth10hzvsf']['air']['physics'],
                                            air_defs=list(PRESETS['earth10hzvsf']['air']['physics']['air_defs']) + ['-DGUSTR'])))
# (#508, owner 2026-12-18/19: 'fix it all with real physics', 'fix any and all misses') the tests' Earth: #488's 23 layers with ozone by latitude
# and the surface's measured emissivity (#498), the floor-mass classes transparent to the radiation and held within their edges (#505), and
# rain's gusts in the surface exchange (#506). Its Earth test: EARTH, RAIN, SST, OBSERVED SEA pass; WINDS fails on the southern westerlies and
# jet, as #488's does since #502 counts the jet's position
PRESETS['earth10hzj'] = PRESETS['earth10hzvsg']

# (#510, trials) the many-class fault (#509): Held & Suarez's forcing on the tests' Earth's layers loses its eddy-driven jet where the cold
# classes (305-265 K) meet the 22% zone's top, and keeps it with them merged or the zone shallow. earth10hzvm: the tests' Earth with the
# classes under 310 K merged into one (18 layers); earth10hzvc: two cold classes 15-20 K wide (310 / 295 / 275 K, 20 layers); earth10hzvz:
# the zone's top at 15% of the column
TM_TROP = (500.0, 380.0, 350.0, 330.0, 322.0, 315.0, 310.0)
TC_TROP = (500.0, 380.0, 350.0, 330.0, 322.0, 315.0, 310.0, 295.0, 275.0)
PRESETS['earth10hzvm'] = _strat_trop(PRESETS['earth10hzvsg'], trop=TM_TROP)
PRESETS['earth10hzvc'] = _strat_trop(PRESETS['earth10hzvsg'], trop=TC_TROP)
PRESETS['earth10hzvz'] = dict(PRESETS['earth10hzvsg'], air=dict(PRESETS['earth10hzvsg']['air'],
                              hybrid=dict(PRESETS['earth10hzvsg']['air']['hybrid'], top=0.15)))
# (#510, trials) the flux-consistent wind (#247) destroys the momentum it takes, a sink where the cold classes meet the zone's top; Held & Suarez
# on the tests' Earth's layers keeps its jet with the cap off or momentum-conserving. earth10hzvw: the cap's momentum to the nearest layer
# with air (wind_cap 2); earth10hzvw0: no cap
PRESETS['earth10hzvw'] = dict(PRESETS['earth10hzvsg'], wind_cap=2)
PRESETS['earth10hzvw0'] = dict(PRESETS['earth10hzvsg'], wind_cap=0)
# (#511, trial) and the lid on the eddies only (top_mode 1): Shepherd, Semeniuk & Koshyk's (1996) sponge, the zonal-mean flow free of it
PRESETS['earth10hzvwe'] = dict(PRESETS['earth10hzvw'], top_mode=1)
# (#512, trials) the stratosphere raised: two classes over 850 K (1150, 1600 K; ~6 and ~3 hPa), the 5-day lid on the layer over 1600 K only, so its
# drag sits above the polar vortex (100 hPa at 60 S: 15-18 m/s against NCEP's 25, #511); with the momentum-conserving cap (vwt) and without (vst)
HT_STRAT = (1600.0, 1150.0, 850.0, 650.0, 520.0, 440.0, 380.0)
HT_TROP = (500.0, 380.0, 350.0, 330.0, 322.0, 315.0, 310.0, 305.0, 295.0, 285.0, 275.0, 265.0)
PRESETS['earth10hzvst'] = _strat_trop(PRESETS['earth10hzvsg'], strat=HT_STRAT, trop=HT_TROP)
PRESETS['earth10hzvwt'] = _strat_trop(PRESETS['earth10hzvw'], strat=HT_STRAT, trop=HT_TROP)
# (#512, trials) with the lid off the zonal-mean flow (top_mode 1), #233's Kelvin-wave flux (2 mPa, chosen under #480's whole-wind drag) overshoots
# the equatorial stratosphere (+8.9 against -4.9 m/s); the flux re-fitted at 1.0 and 0.5 mPa
_KV = PRESETS['earth10hzvwe']
PRESETS['earth10hzvwk1'] = dict(_KV, air=dict(_KV['air'], physics=dict(_KV['air']['physics'], gw_kel=1.0e-3)))
PRESETS['earth10hzvwk05'] = dict(_KV, air=dict(_KV['air'], physics=dict(_KV['air']['physics'], gw_kel=0.5e-3)))
# (#513, trials) #512's momentum fixes (vwk05) with the IFS's deep criterion (#362, #465: a plume deep only when its cloud is 200 hPa deep):
# the tests' Earth runs its deep plume in every sea column at every step (#491: 0.018 kg/m2/s at 10S-10N, 0.022 in the trade seas), drying the
# subcloud air (warm pool's bottom layer 14.9 g/kg against NCEP's 18.7 at 1000 hPa, December-February over a seasonal observed sea); and with
# Lock's cloud-top mixing weighted by its cover (#495, #500)
_KD = PRESETS['earth10hzvwk05']
PRESETS['earth10hzvwkd'] = dict(_KD, air=dict(_KD['air'], physics=dict(_KD['air']['physics'], deep_dp=20000.0)))
PRESETS['earth10hzvwkdl'] = dict(PRESETS['earth10hzvwkd'], air=dict(PRESETS['earth10hzvwkd']['air'],
                                 hybrid=dict(PRESETS['earth10hzvwkd']['air']['hybrid'], sc=1.0, sc_cloud=2, ent=0.23)))
# (#513, trial) with Lock's cloud-top mixing over the whole cell (sc_cloud 1), as #495's state that passed EARTH (surface sunlight +3.4%)
PRESETS['earth10hzvwkdl1'] = dict(PRESETS['earth10hzvwkdl'], air=dict(PRESETS['earth10hzvwkdl']['air'],
                                  hybrid=dict(PRESETS['earth10hzvwkdl']['air']['hybrid'], sc_cloud=1)))
# (#513, trial) the same physics on #495's 25 layers (theta* 360 and 340 K added: the tropical outflow resolved), whose state passed EARTH:
# #498's ozone and emissivity (earth10hzwdo), #505's slivers and floor thetas, #506's rain gusts, #510-#512's momentum fixes
_W25 = PRESETS['earth10hzwdo']
PRESETS['earth10hzvwkd25'] = dict(_W25, wind_cap=2, top_mode=1, air=dict(_W25['air'], physics=dict(_W25['air']['physics'], gw_kel=0.5e-3, floor_th=1.0,
                                  air_defs=list(_W25['air']['physics']['air_defs']) + ['-DLWSLIV=300', '-DGUSTR'])))
# (#514, trials) Lock's mixing by regime: under cumulus the surface-driven eddies stop at cloud base (#391's lcl, 200 m) and no entrainment closes
# the subcloud layer there (LOCKCU, Lock et al. 2000's cumulus-capped types); the decks and clear layers keep Lock's mixing
for _nm, _b in (('earth10hzvwkdc', 'earth10hzvwkdl'), ('earth10hzvwkdc1', 'earth10hzvwkdl1')):
    PRESETS[_nm] = dict(PRESETS[_b], air=dict(PRESETS[_b]['air'], hybrid=dict(PRESETS[_b]['air']['hybrid'], lcl=200.0, lockcu=1)))
# (#515, trials) the ocean's mesoscale eddies' bolus transport (Gent & McWilliams 1990, kappa_gm 1000 m^2/s on the moving layers' interfaces):
# #512's momentum fixes (vwk05), the tests' Earth (vsg), #513's Lock combination (vwkdl1)
for _nm, _b in (('earth10hzvwkg', 'earth10hzvwk05'), ('earth10hzvsgg', 'earth10hzvsg'), ('earth10hzvwkdlg', 'earth10hzvwkdl1')):
    PRESETS[_nm] = dict(PRESETS[_b], ocean=dict(PRESETS[_b]['ocean'], kappa_gm=1000.0))
# (#516, trials) the Isthmus of Panama closed to the ocean (ocean.PANAMA, a barrier along Central America): at n = 4 its cells were sea,
# 1,400-2,300 m deep, and ~47 Sv ran from the Pacific into the Atlantic and south through it
from .ocean import PANAMA as _PANAMA
for _nm, _b in (('earth10hzvsgp', 'earth10hzvsg'), ('earth10hzvwkp', 'earth10hzvwk05'), ('earth10hzvwkdlp', 'earth10hzvwkdl1')):
    PRESETS[_nm] = dict(PRESETS[_b], ocean=dict(PRESETS[_b]['ocean'], barriers=(_PANAMA,)))
# (#517, trial) #513's deep criterion with the shallow plumes it rejects kept as shallow cumulus (ent_sh 2: twice the deep entrainment, the IFS's)
PRESETS['earth10hzvwkds'] = dict(PRESETS['earth10hzvwkd'], air=dict(PRESETS['earth10hzvwkd']['air'], physics=dict(PRESETS['earth10hzvwkd']['air']['physics'], ent_sh=2.0)))
PRESETS['earth10hzvwkdls'] = dict(PRESETS['earth10hzvwkdl1'], air=dict(PRESETS['earth10hzvwkdl1']['air'], physics=dict(PRESETS['earth10hzvwkdl1']['air']['physics'], ent_sh=2.0)))
# (#518, trials) the ocean on the n = 5 grid under the n = 4 air (fineocean.py): #513's Lock combination (vwkdl1) and with #517's shallow
# cumulus (vwkdls)
for _nm, _b in (('earth10hzvwkdlf', 'earth10hzvwkdl1'), ('earth10hzvwkdlsf', 'earth10hzvwkdls')):
    PRESETS[_nm] = dict(PRESETS[_b], ocean=dict(PRESETS[_b]['ocean'], fine_n=5))
# (#519, trial) #517's package with Lock's cloud-top mixing weighted by the cloud's cover (#500, sc_cloud 2): the tropical sea's 2 m air 0.732 -> 0.750
PRESETS['earth10hzvwkdls2'] = dict(PRESETS['earth10hzvwkdls'], air=dict(PRESETS['earth10hzvwkdls']['air'], hybrid=dict(PRESETS['earth10hzvwkdls']['air']['hybrid'], sc_cloud=2)))
# (#519, trial) RIDGE's world (ridge_m) on earth10hzvwkdls2's physics
_D2 = PRESETS['earth10hzvwkdls2']
PRESETS['ridge_dls2'] = dict(_D2, build=lambda g: aquam_build(g, ridge_height), land=lambda g: ridge_height(g) > 0, ocean=None, ocean_init=None,
                             tides=False, rough=None, sso=None, cover=None, nbot=None, shelf=0.0,
                             air=dict(_D2['air'], physics=dict(_D2['air']['physics'], oro=0.0, cover=0.0)))
# (diagnostic) earth10hzvwkdls2 without the ocean currents' own density (eos_currents 0; #515: the Southern Ocean's excess heat transport)
PRESETS['earth10hzvwkdls2e'] = dict(PRESETS['earth10hzvwkdls2'], ocean=dict(PRESETS['earth10hzvwkdls2']['ocean'], eos_currents=0.0))
# (#519, trials) and the shallow cumulus raining none of their condensate (cu_norain at the deep criterion's 200 hPa, #369): trade cumulus drizzle
for _nm, _b in (('earth10hzvwkdls2n', 'earth10hzvwkdls2'), ('ridge_dls2n', 'ridge_dls2')):
    PRESETS[_nm] = dict(PRESETS[_b], air=dict(PRESETS[_b]['air'], physics=dict(PRESETS[_b]['air']['physics'], cu_norain=20000.0,
                        air_defs=list(PRESETS[_b]['air']['physics']['air_defs']) + ['-DSHNORAIN'])))
# (#520, trials) RIDGE's rain shadow under ridge_dls2's parts: without Lock's mixing (L), without the deep criterion and its shallow plumes (D),
# without the shallow plumes only (S), without both (LD)
def _rv(b, hyb=None, phy=None):
    a = PRESETS[b]['air']
    return dict(PRESETS[b], air=dict(a, hybrid=dict(a['hybrid'], **(hyb or {})), physics=dict(a['physics'], **(phy or {}))))
_LOFF, _DOFF = dict(sc=0.0, ent=0.0, sc_cloud=0), dict(deep_dp=0.0, ent_sh=0.0)
PRESETS['ridge_dls2L'] = _rv('ridge_dls2', hyb=_LOFF)
PRESETS['ridge_dls2D'] = _rv('ridge_dls2', phy=_DOFF)
PRESETS['ridge_dls2S'] = _rv('ridge_dls2', phy=dict(ent_sh=0.0))
PRESETS['ridge_dls2LD'] = _rv('ridge_dls2', hyb=_LOFF, phy=_DOFF)
PRESETS['earth10hzvwkdls2p'] = dict(PRESETS['earth10hzvwkdls2'], ocean=dict(PRESETS['earth10hzvwkdls2']['ocean'], barriers=(_PANAMA,)))   # (#520, trial) with #516's Panama
PRESETS['ridge_wk'] = dict(PRESETS['ridge_m'], wind_cap=2, top_mode=1)   # (#520, trial) #512's RIDGE run (ridge_m with wind_cap 2, top_mode 1)
# (#520, trial) the ocean's viscosity resolving its western boundary layer better (visc4_U 5: Munk width (nu4 / beta)^(1/5) ~190 km against ~120)
PRESETS['earth10hzvwkdls2v'] = dict(PRESETS['earth10hzvwkdls2'], ocean=dict(PRESETS['earth10hzvwkdls2']['ocean'], visc4_U=5.0))
# (#520, trials) the rest of ridge_dls2's base against ridge_wk: the Kelvin-wave flux (G), the rain's gusts (R), the radiation's settings (O)
PRESETS['ridge_dls2G'] = _rv('ridge_dls2', phy=dict(gw_kel=0.002))
PRESETS['ridge_dls2R'] = _rv('ridge_dls2', phy=dict(air_defs=['-DDRYW=0.1', '-DO3LAT', '-DLWSLIV=300']))
PRESETS['ridge_dls2O'] = _rv('ridge_dls2', phy=dict(air_defs=['-DDRYW=0.1', '-DGUSTR'], eps_s=0.95))
# (#521, trials) #519's package with the tropical upper troposphere resolved under the resolved stratosphere: theta* every 5 K from 330 to
# 360 K and 370 K (#452's outflow classes, 28 layers; earth10hzdo's tropics within ~1 K of NCEP over the observed sea, the package's 3-5 K
# cold at 300-400 hPa) and 360, 340 K only (#491, 25 layers)
PRESETS['earth10hzvwkdls2o'] = _strat_trop(PRESETS['earth10hzvwkdls2'], HS_STARS, HO_STARS)
PRESETS['earth10hzvwkdls2w'] = _strat_trop(PRESETS['earth10hzvwkdls2'], HS_STARS, HW_TROP)
# (#521, trials) RIDGE's world on those layers and physics
for _nm, _b in (('ridge_dls2o', 'earth10hzvwkdls2o'), ('ridge_dls2w', 'earth10hzvwkdls2w')):
    _B = PRESETS[_b]
    PRESETS[_nm] = dict(_B, build=(lambda bb: lambda g: aquam_build(g, ridge_height, bb))(_b), land=lambda g: ridge_height(g) > 0, ocean=None,
                        ocean_init=None, tides=False, rough=None, sso=None, cover=None, nbot=None, shelf=0.0,
                        air=dict(_B['air'], physics=dict(_B['air']['physics'], oro=0.0, cover=0.0)))
# (diagnostics, #521) the same with thin_wind 30 kg/m^2 (#83's 100 put the 330-370 K classes at 60-40 S, 10-13 hPa each, under it)
PRESETS['earth10hzvwkdls2ot'] = dict(PRESETS['earth10hzvwkdls2o'], thin_wind=30.0)
PRESETS['earth10hzvwkdls2wt'] = dict(PRESETS['earth10hzvwkdls2w'], thin_wind=30.0)
PRESETS['earth10hzvwkdls2t'] = dict(PRESETS['earth10hzvwkdls2'], thin_wind=30.0)   # (diagnostic, #521)
# (#522, trials) Bleck's hybrid generalized coordinate in the upper troposphere (Bleck & Benjamin 1993; Bleck et al. 2010, NOAA's FIM):
# on #521's finer 330-380 K classes, each of those layers keeps at least `dp` hPa: where the classes crowd into the mid-latitude tropopause
# (10-13 hPa each at 60-40 S) they follow pressure; in the tropics, where they are thick, they stay isentropic


def _hybup(base, dp, lo=330.0, hi=380.0):
    ph = base['air']['physics']
    defs = list(ph.get('air_defs') or ()) + [f'-DHYBUP={dp * 100.0:.1f}', f'-DHU_TLO={lo:.1f}', f'-DHU_THI={hi:.1f}']
    return dict(base, air=dict(base['air'], physics=dict(ph, air_defs=defs)))


for _dp in (15, 20, 25, 30):
    PRESETS[f'earth10hzvwkdls2wh{_dp}'] = _hybup(PRESETS['earth10hzvwkdls2w'], _dp)
    PRESETS[f'earth10hzvwkdls2oh{_dp}'] = _hybup(PRESETS['earth10hzvwkdls2o'], _dp)
PRESETS['earth10hzvwkdls2wh40'] = _hybup(PRESETS['earth10hzvwkdls2w'], 40)
PRESETS['ridge_dls2wh30'] = _hybup(PRESETS['ridge_dls2w'], 30)
# (#522, trial) and the grid's unresolved wind (n = 6 resolves 5.5 m/s over the tropical sea where n = 4 has 4.1): background gusts 3 m/s
PRESETS['earth10hzvwkdls2wh30g'] = dict(PRESETS['earth10hzvwkdls2wh30'], air=dict(PRESETS['earth10hzvwkdls2wh30']['air'], physics=dict(PRESETS['earth10hzvwkdls2wh30']['air']['physics'], bulk_gust=3.0)))
# (#524, trials) the fixed ocean layers' regridding by piecewise parabolas (remap_ppm), its first-order remap's false mixing removed
for _nm in ('earth10hzj', 'earth10hzvwkdls2', 'earth10hzvwkdls2wh30'):
    PRESETS[_nm + 'r'] = dict(PRESETS[_nm], ocean=dict(PRESETS[_nm]['ocean'], remap_ppm=1.0))
# (#524, trials) and the eddies' stirring along the density surfaces (neutral)
for _nm in ('earth10hzvwkdls2r', 'earth10hzvwkdls2wh30r'):
    PRESETS[_nm + 'n'] = dict(PRESETS[_nm], ocean=dict(PRESETS[_nm]['ocean'], neutral=1.0))
PRESETS['earth10hzvwkdls2rng'] = dict(PRESETS['earth10hzvwkdls2rn'], ocean=dict(PRESETS['earth10hzvwkdls2rn']['ocean'], kappa_gm=1000.0))   # (#524, trial) and #515's bolus transport, its usual partner
# (#524, trials) and the ocean started from the cells' mean WOA23 columns
for _nm in ('earth10hzj', 'earth10hzvwkdls2r', 'earth10hzvwkdls2rn', 'earth10hzvwkdls2wh30r', 'earth10hzvwkdls2wh30rn'):
    PRESETS[_nm + 'm'] = dict(PRESETS[_nm], ocean_init=woa_ocean_mean)
# (#525, trials) the ocean's western boundary currents wide enough for the grid (munk), alone and with the eddies' bolus transport
PRESETS['earth10hzvwkdls2rmk'] = dict(PRESETS['earth10hzvwkdls2rm'], ocean=dict(PRESETS['earth10hzvwkdls2rm']['ocean'], munk=1.0))
PRESETS['earth10hzvwkdls2rmkg'] = dict(PRESETS['earth10hzvwkdls2rmk'], ocean=dict(PRESETS['earth10hzvwkdls2rmk']['ocean'], kappa_gm=1000.0))
# (#525, trials) the squeezed-layer handling only on the sea floor (#174's shelf_bed): the hybrid ocean never had it on, so every fixed layer thinner than
# shelf (50 m: the top nine, 175 m) lost up to 83% of its pressure force and was stopped within ~7 h all over the open sea
for _nm in ('earth10hzj', 'earth10hzvwkdls2rm', 'earth10hzvwkdls2rmk', 'earth10hzvwkdls2wh30rm'):
    PRESETS[_nm + 'b'] = dict(PRESETS[_nm], ocean=dict(PRESETS[_nm]['ocean'], shelf_bed=1.0))
PRESETS['earth10hzvwkdls2wh30rmkb'] = dict(PRESETS['earth10hzvwkdls2wh30rmb'], ocean=dict(PRESETS['earth10hzvwkdls2wh30rmb']['ocean'], munk=1.0))
# (#526, trials) and the mesoscale eddies through the whole column: the bolus transport by the density surfaces' slope (gm_full), stirring along them (neutral)
for _nm in ('earth10hzvwkdls2rmkb', 'earth10hzvwkdls2wh30rmkb'):
    PRESETS[_nm + 'e'] = dict(PRESETS[_nm], ocean=dict(PRESETS[_nm]['ocean'], kappa_gm=1000.0, gm_full=1.0, neutral=1.0))
# (#527, trials) and the mixed layer's base inside a layer: only newly entrained water mixed (ml_sub)
for _nm in ('earth10hzvwkdls2rmkbe', 'earth10hzvwkdls2wh30rmkbe'):
    PRESETS[_nm + 's'] = dict(PRESETS[_nm], ocean=dict(PRESETS[_nm]['ocean'], ml_sub=1.0))
# (#528, trials) and the moving layers at least 50 m (the solver's thin-layer limit, `shelf`) over deep water
for _nm in ('earth10hzvwkdls2rmkbes', 'earth10hzvwkdls2wh30rmkbes'):
    PRESETS[_nm + 't'] = dict(PRESETS[_nm], ocean=dict(PRESETS[_nm]['ocean'], move_min=50.0))
# (#528, trial) the tests' Earth (earth10hzj) over the ocean with every fix of #524-#528
PRESETS['earth10hzjo'] = dict(PRESETS['earth10hzj'], ocean_init=woa_ocean_mean, ocean=dict(PRESETS['earth10hzvwkdls2rmkbest']['ocean']))
# (#529, trial) #512's combination (momentum-conserving wind_cap 2, the lid on the eddies only, the Kelvin waves re-fitted; RIDGE passes with it) over the mended ocean
PRESETS['earth10hzvwk05o'] = dict(PRESETS['earth10hzvwk05'], ocean_init=woa_ocean_mean, ocean=dict(PRESETS['earth10hzjo']['ocean']))
PRESETS['ridge_k05'] = _rv('ridge_wk', phy=dict(gw_kel=0.5e-3))   # (#531, trial) RIDGE with earth10hzvwk05o's wind_cap, lid and Kelvin waves
PRESETS['ridge_k05u'] = _rv('ridge_k05', phy=dict(air_defs=list(PRESETS['ridge_k05']['air']['physics'].get('air_defs') or ()) + ['-DSWFSD=5.101e8']))   # and #530's cloud unevenness
# (#530, trials) the shortwave's cloud unevenness by the cloud's cover (Boutle et al. 2014; SWFSD the Earth's area in km^2)
for _nm in ('earth10hzjo', 'earth10hzvwk05o', 'earth10hzvwkdls2rmkbest'):
    _ph = PRESETS[_nm]['air']['physics']
    PRESETS[_nm + 'u'] = dict(PRESETS[_nm], air=dict(PRESETS[_nm]['air'], physics=dict(_ph, air_defs=list(_ph['air_defs']) + ['-DSWFSD=5.101e8'])))
# (#535, #536, trials) and the cloud water's sources and rain-out solved together over the step, the falling rain collecting cloud droplets
for _nm in ('earth10hzvwk05ou', 'ridge_k05u'):
    PRESETS[_nm + 'q'] = _rv(_nm, phy=dict(air_defs=list(PRESETS[_nm]['air']['physics']['air_defs']) + ['-DCLINT', '-DACCR=100']))
# (#537, trials) and the Bergeron-Findeisen process in supercooled cloud, the rain-out's base rate refitted to CERES' global cloud effect
for _nm in ('earth10hzvwk05ouq', 'ridge_k05uq'):
    PRESETS[_nm + 'b'] = _rv(_nm, phy=dict(air_defs=list(PRESETS[_nm]['air']['physics']['air_defs']) + ['-DBERGF=0.5'], c_auto=8.5e-4))
# (#538, trial) the base rate for the coupled run's absorbed sunlight (242.4 W/m2 at 8.5e-4 against 240)
PRESETS['earth10hzvwk05ouqc'] = _rv('earth10hzvwk05ouqb', phy=dict(c_auto=7.5e-4))
# (#538, trials) and the decks' own engine, Lock's mixing driven by the cloud top's cooling, by the cloud's cover (#354, #500's sc_cloud 2)
PRESETS['earth10hzvwk05ouqcl'] = _rv('earth10hzvwk05ouqc', hyb=dict(sc=1.0, ent=0.23, sc_cloud=2))
PRESETS['ridge_k05uqcl'] = _rv('ridge_k05uqb', hyb=dict(sc=1.0, ent=0.23, sc_cloud=2), phy=dict(c_auto=7.5e-4))
# (#538, trials) and Slingo (1989)'s absorption by the drops, the rain-out's base rate set again to the absorbed sunlight
for _nm in ('earth10hzvwk05ouqcl', 'ridge_k05uqcl'):
    PRESETS[_nm + 's'] = _rv(_nm, phy=dict(air_defs=list(PRESETS[_nm]['air']['physics']['air_defs']) + ['-DSLINGO'], c_auto=6.5e-4))
# (#541, trials) and #522's 25 layers, theta* 360 and 340 K added, each 330-380 K layer keeping at least 30 hPa (the tropical outflow resolved, the southern jet held)
for _nm in ('earth10hzvwk05ouqcls', 'ridge_k05uqcls'):
    _W = _strat_trop(PRESETS[_nm], HS_STARS, HW_TROP)
    PRESETS[_nm + 'w'] = _hybup(_W if _nm.startswith('earth') else dict(_W, build=(lambda bb: lambda g: aquam_build(g, ridge_height, bb))('earth10hzvwk05ouqclsw')), 30)
# (#542, trial) and the marine stratus' cover by the estimated inversion strength (Wood & Bretherton 2006), not the whole stability
PRESETS['earth10hzvwk05ouqclswe'] = _rv('earth10hzvwk05ouqclsw', phy=dict(air_defs=list(PRESETS['earth10hzvwk05ouqclsw']['air']['physics']['air_defs']) + ['-DSTEIS']))
# (#543, trial) the clouds' published settings back: Tiedtke's edge erosion in the zone too (ero_ft 0), Klein & Hartmann's stratus cover whole (st_kh 1); c_auto 7.5e-4 for CERES' two seasons
for _a in ('earth10hzvwk05ouqclsw', 'ridge_k05uqclsw'):
    PRESETS[_a + 'k'] = _rv(_a, phy=dict(ero_ft=0.0, st_kh=1.0, c_auto=7.5e-4))
    # (#544, trial) and supercooled cloud without the Bergeron-Findeisen rain-out (the Southern Ocean's air is poor in ice nuclei), c_auto 1.15e-3 for CERES' two seasons at n = 5
    PRESETS[_a + 'm'] = _rv(_a, phy=dict(ero_ft=0.0, st_kh=1.0, c_auto=1.15e-3, air_defs=[_d for _d in PRESETS[_a]['air']['physics']['air_defs'] if not _d.startswith('-DBERGF')]))
    # (#546, trial) and the open sea's skin: Fairall et al. (1996)'s cool skin and Zeng & Beljaars (2005)'s warm layer in the IFS's present form
    PRESETS[_a + 'ms'] = _rv(_a + 'm', phy=dict(air_defs=PRESETS[_a + 'm']['air']['physics']['air_defs'] + ['-DCSKIN']))
# (#548, trials) and 27 layers: theta* 300 and 290 K, splitting the 295-305 K class (183-212 hPa thick at 40-57 S in March, at 520-700 hPa) and the 285-295 K one (up to 208 hPa at 52-65 S)
HV_TROP = (500.0, 380.0, 360.0, 350.0, 340.0, 330.0, 322.0, 315.0, 310.0, 305.0, 300.0, 295.0, 290.0, 285.0, 275.0, 265.0)
PRESETS['earth10hzvwk05ouqclswmsv'] = _strat_trop(PRESETS['earth10hzvwk05ouqclswms'], HS_STARS, HV_TROP)
PRESETS['ridge_k05uqclswmsv'] = dict(_strat_trop(PRESETS['ridge_k05uqclswms'], HS_STARS, HV_TROP), build=lambda g: aquam_build(g, ridge_height, 'earth10hzvwk05ouqclswmsv'))
# (#550, trials) and the bottom layer's wind and theta read as its means (the log profile at D / e), not as the air at a tenth of its depth
for _a in ('earth10hzvwk05ouqclswms', 'ridge_k05uqclswms', 'earth10hzvwk05ouqclswmsv', 'ridge_k05uqclswmsv'):
    PRESETS[_a + 'z'] = _rv(_a, phy=dict(air_defs=PRESETS[_a]['air']['physics']['air_defs'] + ['-DZRFV']))
# (#551, trials) and vapor's own roughness over the sea (0.62 nu/u* to heat's 0.40)
for _a in ('earth10hzvwk05ouqclswmsz', 'ridge_k05uqclswmsz', 'earth10hzvwk05ouqclswmsvz', 'ridge_k05uqclswmsvz'):
    PRESETS[_a + 'q'] = _rv(_a, phy=dict(air_defs=PRESETS[_a]['air']['physics']['air_defs'] + ['-DZQB']))
# (#554, trials) and the ocean's background mixing by latitude (kv_lat: the breaking internal waves', weak at the equator), its fixed layers restored once a day, not every step
for _a in ('earth10hzvwk05ouqclswms', 'earth10hzvwk05ouqclswmsz', 'earth10hzvwk05ouqclswmsvz', 'earth10hzvwk05ouqclswmsvzq'):
    PRESETS[_a + 'o'] = dict(PRESETS[_a], ocean=dict(PRESETS[_a]['ocean'], kv_lat=1.0, regrid_mix=1.0))
# (#555, trials) ... and the tidal mixing's energy spent once over the column, 0.3 of the internal tide's where it is made
for _a in ('earth10hzvwk05ouqclswms', 'earth10hzvwk05ouqclswmso', 'earth10hzvwk05ouqclswmszo', 'earth10hzvwk05ouqclswmsv', 'earth10hzvwk05ouqclswmsvzo', 'earth10hzvwk05ouqclswmsvzqo'):
    PRESETS[_a + 't'] = dict(PRESETS[_a], tides=dict(q_it=0.3))
# (#559, trial) with the cloud droplets' number by the wind over the sea (NWIND, the IFS's), after #560's fix of the moving layers
_a = 'earth10hzvwk05ouqclswmsvzqot'
PRESETS[_a + 'n'] = _rv(_a, phy=dict(air_defs=PRESETS[_a]['air']['physics']['air_defs'] + ['-DNWIND']))
# (#561, trials) with the IFS's deep criterion (200 hPa of cloud) and the shallower plumes as shallow cumulus (#513, #517)
for _a in ('earth10hzvwk05ouqclswmsvzqot', 'earth10hzvwk05ouqclswmsvzqotn', 'ridge_k05uqclswmsvzq'):
    PRESETS[_a + 'd'] = _rv(_a, phy=dict(deep_dp=20000.0, ent_sh=2.0))
# (#529, trials) and the cloud droplets' radius from their water and number (#421's re_nd; Martin et al. 1994), 100 / 300 per cm^3 over sea / land, not 10 um everywhere
for _nm in ('earth10hzvwkdls2rmkbest', 'earth10hzvwkdls2wh30rmkbest', 'earth10hzjo'):
    _ph = PRESETS[_nm]['air']['physics']
    PRESETS[_nm + 'd'] = dict(PRESETS[_nm], air=dict(PRESETS[_nm]['air'], physics=dict(_ph, re_nd=100.0, re_ndl=300.0)))
# (#526, trials) and #470's sea ice over the mended ocean: March's ice and its snow at the start, the sea freezing at seawater's point, the ice darkening only near melting
for _nm in ('earth10hzvwkdls2rmkbe', 'earth10hzvwkdls2wh30rmkbe'):
    _ph = PRESETS[_nm]['air']['physics']
    PRESETS[_nm + 'i'] = dict(PRESETS[_nm], ocean_init=lambda w: woa_ocean_ice(w, snow=(100.0, 30.0), cold=(271.35, 50.0), mean_columns=True),
                              air=dict(PRESETS[_nm]['air'], physics=dict(_ph, sea_snow=1.0, air_defs=list(_ph['air_defs']) + ['-DTFSEA=271.35', '-DICERAMP=1.0'])))


# ---- Mars on the hybrid Earth's layers (#562, trial) ----
# Terrain-following layers through the column's lowest 45% of its mass (Mars's day-time boundary layer is 5-10 km deep, about half a scale
# height, where Earth's zone of 22% holds its 2 km), nine of them, finest at the ground (~160 m), and nine theta layers above
MARS_H_FRAC = tuple(x / 0.45 for x in (0.095, 0.085, 0.07, 0.06, 0.045, 0.035, 0.025, 0.02, 0.015))   # top to bottom
MARS_H_PE = (4.0, 9.0, 20.0, 40.0, 75.0, 125.0, 190.0, 270.0)       # Pa, the theta layers' edges in the start's profile


# Pa, all of Mars's CO2 air, in the air and in the seasonal caps, as a global mean (the start has no frost). MARS_PS's 663 Pa left Viking's
# pressure 11% low once the caps held what is measured (103 Pa of frost at Ls 0, the bulk-exchange Mars 25): the total is a start value every
# Mars GCM sets by the landers' pressure; MarsMPAS starts with 2.85e16 kg for it (arXiv 2210.17430), 735 Pa over the planet
MARS_H_CO2 = 735.0


def _mars_stars():
    from .constants import MARS, air_props
    kap = air_props(MARS['gases'], t_cp=MARS['t_cp'])['kappa']
    return [float(round(float(mars_profile(p)) * (P0 / p) ** kap)) for p in MARS_H_PE]


def mars_h_build(g):
    """mars_build with the finer theta layers, its lowest 45% sliced into the terrain-following layers, each at the profile's own theta
    (mars_build's lowest layer is one theta deep: sliced as it is, the zone would start mixed)."""
    from .constants import MARS, air_props
    from .hybrid import split
    kap = air_props(MARS['gases'], t_cp=MARS['t_cp'])['kappa']
    n = len(MARS_H_FRAC)
    h, b, _, x = mars_build(g, mars_topo(g), _mars_stars())
    h = h * (MARS_H_CO2 / float(np.sum(h.sum(0) * GRAV * g.areaCell) / np.sum(g.areaCell)))
    H, T, _, _ = split(h, x['theta'], n, 0.45, MARS_H_FRAC)
    p = np.cumsum(H, 0) * GRAV
    pm = p - 0.5 * H * GRAV
    L = H.shape[0]
    for k in range(L - n - 1, L):
        T[k] = mars_profile(np.maximum(pm[k], 0.5), g.lat) * (P0 / np.maximum(pm[k], 0.5)) ** kap
    fl = 10.0 * MARS_PS / MARS['grav'] / MU_REF * MARS['grav'] / GRAV   # (the layer floor, in the builders' Earth-gravity masses)
    e = H < fl
    for k in range(L - 2, -1, -1):                                   # (an emptied layer at the theta of the air below it)
        T[k] = np.where(e[k], np.maximum(T[k], T[k + 1]), T[k])
    return np.where(e, fl, H), b, np.zeros((L, g.E)), dict(x, theta=T)


def _mars_h():
    m = PRESETS['mars']
    st, n = _mars_stars(), len(MARS_H_FRAC)
    ph = {k: v for k, v in m['air']['physics'].items() if k not in ('theta_stars', 'bl_mix')}
    return dict(m, build=mars_h_build, wind_cap=2, flux_force=1, thin_skip=1, top_tau=5.0, top_mode=1,
                air=dict(m['air'], hybrid=dict(n=n, top=0.45, frac=MARS_H_FRAC, tau=0.0, pgf=0, ref=None, mix=1),
                         physics=dict(ph, theta_stars=st + [st[-1]] * n, bl_mix=0.0, sfc=1.0, z0_land=0.01, air_defs=['-DZRFV'])))


PRESETS['mars_h'] = _mars_h()

# ---- Saturn's polar hexagon, idealized (#562): one dry shallow-water layer with an eastward jet round the north pole ----
SATURN_JET = dict(U=100.0, lat=78.0, width=1.5, Ld=2.5e6)    # m/s, degrees, degrees (Gaussian sigma), m (the deformation radius at the jet)


def polar_jet(g, U, lat, width, Ld, noise=1e-3, seed=1, M=200000):
    """One layer, u = U exp(-((phi - lat) / width)^2 / 2) in gradient balance: g dh/dphi = -u (f a + u tan phi), the mean depth outside the
    jet (Ld f0)^2 / g. noise: white noise in the depth, a share of it, poleward of 60 degrees (its mean removed). Linear theory for the
    default jet: wave 6 fastest, e-folding in 6.5 Saturn days (wave 7 in 6.9, wave 5 in 7.5)."""
    a, Om, G = planet_of(g)
    p0, w = math.radians(lat), math.radians(width)
    H = (Ld * 2 * Om * math.sin(p0)) ** 2 / G
    jet = lambda p: U * np.exp(-0.5 * ((np.asarray(p) - p0) / w) ** 2)
    ph = np.linspace(-math.pi / 2, math.pi / 2 - 1e-6, M)
    uu = jet(ph)
    sl = -uu * (2 * Om * np.sin(ph) * a + np.tan(ph) * uu) / G
    hz = H + np.concatenate([[0.0], np.cumsum(0.5 * (sl[1:] + sl[:-1]) * np.diff(ph))])
    if hz.min() <= 0:
        raise ValueError(f'the jet empties the layer ({hz.min():.0f} m at the pole): a larger Ld or a weaker, narrower jet')
    h = np.interp(g.lat, ph, hz)
    r = np.random.default_rng(seed).standard_normal(g.N) * (g.lat > math.pi / 3)
    h = h + noise * H * (r - (g.lat > math.pi / 3) * np.sum(r * g.areaCell) / np.sum(g.areaCell * (g.lat > math.pi / 3)))
    lat_e, _, en, _ = edge_east_north(g)
    return h[None], np.zeros(g.N), (jet(lat_e) * en)[None]


def _saturn_hex(**jet):
    from .constants import SATURN
    # (gravity waves near 800 m/s on cells of 550 km at n = 7: 225 s, halved per level)
    return dict(build=lambda g: polar_jet(g, **dict(SATURN_JET, **jet)), dt=lambda n: 225.0 * 2.0 ** (7 - n), planet=dict(SATURN), visc4_U=5.0, tracer=False,
                grid_turn=(25.0, 20.0))   # (the pole on ordinary cells, off every symmetry of the grid: no wavenumber favoured)


PRESETS['saturn_hex'] = _saturn_hex()
# (#563, trials) and the deep updraft's own vertical speed (pw0, #356: Simpson & Wiggert 1969, the IFS's), 1 m/s at its cloud base: a plume passes the
# thin cool layers above cloud base on its momentum, where it had stopped at the first and left the central Pacific's rain to whole saturated cells
for _a in ('earth10hzvwk05ouqclswmsvzqotd', 'ridge_k05uqclswmsvzqd'):
    PRESETS[_a + 'w'] = _rv(_a, phy=dict(pw0=1.0))
# (#580, trial) `a`: MACv2's aerosols (Kinne 2019) by place, month and height in place of the uniform haze; day 0 is the March equinox, day 79 of
# the year. Earth's alone: the ridge's planet keeps the haze
_a = 'earth10hzvwk05ouqclswmsvzqotd'
PRESETS[_a + 'a'] = _rv(_a, phy=dict(aero=lambda g: dict(zs=earth_land(g)[1]), air_defs=list(PRESETS[_a]['air']['physics']['air_defs']) + ['-DAERO=0.21644']))
# (#581, trials) `m`: the unstable surface layer by Monin & Obukhov's similarity with the mixed layer's own gusts (-DMOST), without and with the aerosols
for _a in ('earth10hzvwk05ouqclswmsvzqotd', 'earth10hzvwk05ouqclswmsvzqotda', 'ridge_k05uqclswmsvzqd'):
    PRESETS[_a + 'm'] = _rv(_a, phy=dict(air_defs=list(PRESETS[_a]['air']['physics']['air_defs']) + ['-DMOST']))
    PRESETS[_a + 'mx'] = _rv(_a, phy=dict(air_defs=list(PRESETS[_a]['air']['physics']['air_defs']) + ['-DMOST', '-DEXCZI']))   # and the thermals' moisture excess by the boundary layer's depth
# (#586, #587, trials) `h`: the ice's fall speed by its content (Heymsfield & Donner 1990, -DICEHD); `k`: and decoupled cloud layers' own mixing (dsc 0.23, Lock's A)
for _a in ('earth10hzvwk05ouqclswmsvzqotd', 'earth10hzvwk05ouqclswmsvzqotda', 'ridge_k05uqclswmsvzqd'):
    PRESETS[_a + 'h'] = _rv(_a, phy=dict(air_defs=list(PRESETS[_a]['air']['physics']['air_defs']) + ['-DICEHD=1.0']))
    PRESETS[_a + 'hk'] = _rv(_a + 'h', hyb=dict(dsc=0.23))
    PRESETS[_a + 'hkw'] = _rv(_a + 'hk', phy=dict(pw0=1.0))   # and the deep updraft's own vertical speed (#563)
    PRESETS[_a + 'hkc'] = _rv(_a + 'hk', hyb=dict(lcl=300.0, lockcu=1))   # (#591) and under cumulus the eddies stop at cloud base, with no cloud-top entrainment there (#391, #514)
PRESETS['earth10hzvwk05ouqclswmsvzqotdamhkc'] = _rv('earth10hzvwk05ouqclswmsvzqotdahkc', phy=dict(air_defs=list(PRESETS['earth10hzvwk05ouqclswmsvzqotdahkc']['air']['physics']['air_defs']) + ['-DMOST']))
# (#597, trials) `g`: shallow cumulus' base mass at most Grant (2001)'s 0.03 rho w* (-DSHCAP, cb_cap), none over a surface that does not heat the air
for _a in ('earth10hzvwk05ouqclswmsvzqotdahkc', 'ridge_k05uqclswmsvzqdhkc'):
    PRESETS[_a + 'g'] = _rv(_a, phy=dict(cb_cap=0.03, air_defs=list(PRESETS[_a]['air']['physics']['air_defs']) + ['-DSHCAP']))
# (#595, trials) and the poles' ice: March's sea ice and its snow at the start, the sea freezing at seawater's point, sea ice darkening only near melting (#470,
# #526), the ice sheets started under their firn's snow (#222); `ia` with the land's snow darkening within 1 K of freezing too, not over 10 K
_ph = PRESETS['earth10hzvwk05ouqclswmsvzqotdahkc']['air']['physics']
for _s, _k in (('i', {}), ('ia', dict(alb_ramp=1.0))):
    PRESETS['earth10hzvwk05ouqclswmsvzqotdahkc' + _s] = dict(_rv('earth10hzvwk05ouqclswmsvzqotdahkc', phy=dict(sea_snow=1.0, snow_start=1.0, air_defs=list(_ph['air_defs']) + ['-DTFSEA=271.35', '-DICERAMP=1.0'], **_k)),
                                                            ocean_init=lambda w: woa_ocean_ice(w, snow=(100.0, 30.0), cold=(271.35, 50.0), mean_columns=True))
PRESETS['earth10hzvwk05ouqclswmsvzqotdahkciag'] = _rv('earth10hzvwk05ouqclswmsvzqotdahkcia', phy=dict(cb_cap=0.03, air_defs=list(PRESETS['earth10hzvwk05ouqclswmsvzqotdahkcia']['air']['physics']['air_defs']) + ['-DSHCAP']))   # (#597) both
# (#599) and the clouds' liquid share as satellite lidar finds it (-DHUPH, Hu et al. 2010); its RIDGE
PRESETS['earth10hzvwk05ouqclswmsvzqotdahkciagu'] = _rv('earth10hzvwk05ouqclswmsvzqotdahkciag', phy=dict(air_defs=list(PRESETS['earth10hzvwk05ouqclswmsvzqotdahkciag']['air']['physics']['air_defs']) + ['-DHUPH']))
PRESETS['ridge_k05uqclswmsvzqdhkcgu'] = _rv('ridge_k05uqclswmsvzqdhkcg', phy=dict(air_defs=list(PRESETS['ridge_k05uqclswmsvzqdhkcg']['air']['physics']['air_defs']) + ['-DHUPH']))
# (#600) and the rain-out rate refitted to CERES' global cloud effect (c_auto 1.15e-3 -> 1.5e-3); its RIDGE
PRESETS['earth10hzvwk05ouqclswmsvzqotdahkciaguk'] = _rv('earth10hzvwk05ouqclswmsvzqotdahkciagu', phy=dict(c_auto=1.5e-3))
PRESETS['ridge_k05uqclswmsvzqdhkcguk'] = _rv('ridge_k05uqclswmsvzqdhkcgu', phy=dict(c_auto=1.5e-3))
# (#601) and the sea's exchange by Obukhov's profiles (-DMOST, #577) with COARE 3.0's roughness for heat and vapor (-DCOARE); its RIDGE
for _a in ('earth10hzvwk05ouqclswmsvzqotdahkciaguk', 'ridge_k05uqclswmsvzqdhkcguk'):
    PRESETS[_a + 'c'] = _rv(_a, phy=dict(air_defs=list(PRESETS[_a]['air']['physics']['air_defs']) + ['-DMOST', '-DCOARE']))
    # (#601) the longwave's clouds overlap as the shortwave's (lw_mro, #442), and snow as white as measured: 0.83 cold (Dome C and the South Pole's
    # summers), 0.70 melting (CICE's 0.10 visible and 0.15 near-infrared less), where 0.80 and 0.55 stood
    PRESETS[_a + 'cw'] = _rv(_a + 'c', phy=dict(lw_mro=1.0, alb_snow=0.83, alb_snow_melt=0.70))
    # (#602) the wind's stirring of the mixed layer at Niiler & Kraus's m = 1.25 (Kato & Phillips's tank; #67 took Gaspar's 0.5 in the two-layer
    # ocean, where 1.25 changed little): at 0.5 the summer's mixed layers were 11 m at 50-60 N (WOA23 ~17) and 19 m at 60-50 S (~58)
    if PRESETS[_a].get('ocean'):
        PRESETS[_a + 'cwk'] = dict(PRESETS[_a + 'cw'], ocean=dict(PRESETS[_a + 'cw']['ocean'], m_kt=1.25))
    # (#604) the surface exchange meets the bottom layer's own vapor (QSEVEN), and a plume meets no interface colder than the air under it (stab_edge, #374):
    # over the zone lie classes of 265-300 K at their floor mass, whose edges let every plume through the zone's top, its vapor left in one layer at ~760 hPa
    _k = _a + ('cwk' if PRESETS[_a].get('ocean') else 'cw')
    PRESETS[_k + 'e'] = _rv(_k, phy=dict(stab_edge=1.0, air_defs=list(PRESETS[_k]['air']['physics']['air_defs']) + ['-DQSEVEN']))
