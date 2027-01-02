"""(#368; #388: case=rico runs RICO the same way; #370: also the deep plume's trace at hours 1, 2, 3, 6, 12, 24 to out_tr.npz) BOMEX (Siebesma et al. 2003, JAS 60, 1201) in the model's columns: earth10h's state (relaxed45.iw2) with the dynamics off; in the
sea cells within 5-30 deg of the equator the layers below 700 hPa set to BOMEX's initial thl/qt (mass means over each layer, hydrostatic
from 1015 hPa), the wind held at BOMEX's u(z), SST held at 300.4 K, the model's radiation off there and BOMEX's large-scale forcing
applied every step: subsidence w(z) (upwind between layers), -2 K/day radiative cooling below 1500 m (to 0 at 2500 m), -1.2e-8 /s of
moisture advection below 300 m (to 0 at 500 m). Every step each process's change of each layer's theta, q and mass (driftbud4's hooks);
hourly profiles. Args: state out.npz hours [k=v ...]"""
import sys, numpy as np, cupy as cp
from insilica.world import World
from insilica.atmosphere import PAR_ORDER as PO_
DEFS_ = [d for a in sys.argv[4:] if a.startswith('defs=') for d in a[5:].split(',')]   # (defs=-DX,-DY, #603: compile-time switches added to the state's preset)
XD_ = None
if DEFS_:
    from insilica.world import savefile; from insilica.cases import PRESETS
    XD_ = dict(physics=dict(air_defs=list(PRESETS[savefile.read(sys.argv[1])[0]['preset']]['air']['physics'].get('air_defs') or []) + DEFS_))
w = World(n=4, preset=sys.argv[1][7:]) if sys.argv[1].startswith('preset:') else World.load(sys.argv[1], params=XD_);   # (#394: preset:<name> builds a fresh world, e.g. earth10h9's finer zone)
g = w.grid; L = w.L; ph = w.physics; w.dynamics = False
w.core.nu4dt = 0.0                                              # (no dynamics: no viscous smoothing in the exchange)
HOURS = float(sys.argv[3])
PTOP = 7e4                                                      # (ptop=Pa: the layers set to BOMEX, by their mean pressure)
CASE = 'bomex'                                                  # (case=rico, #388: RICO's GCSS setup, vanZanten et al. 2011, as MicroHH's cases/rico)
SAVESTEP = -1                                                   # (savestep=n with nandump: the world saved before step n)
NANDUMP = ''                                                    # (nandump=path: on the first NaN, the cell's column before the step to path, then stop)
WSC = 1.0                                                       # (wscale=x: the subsidence times x, for diagnosis)
SUBS = 'up'                                                     # (subs=mc, #394: subsidence as hyb_remap moves air, monotonized-central slabs; up: upwind between layer means)
SFX = 0                                                         # (sfx=1, #383: BOMEX's prescribed surface fluxes, as the LES's)
for kv in sys.argv[4:]:
    if kv.startswith('defs='): continue
    if kv.startswith('ptop='): PTOP = float(kv[5:]); continue
    if kv.startswith('sfx='): SFX = float(kv[4:]); continue
    if kv.startswith('subs='): SUBS = kv[5:]; continue
    if kv.startswith('wscale='): WSC = float(kv[7:]); continue
    if kv.startswith('nandump='): NANDUMP = kv[8:]; continue
    if kv.startswith('savestep='): SAVESTEP = int(kv[9:]); continue
    if kv.startswith('case='): CASE = kv[5:]; continue
    if kv.startswith('hyb_'): setattr(w.hyb, kv[4:].split('=')[0], float(kv.split('=')[1])); print('set hyb', kv); continue   # (#391: the zone's mixing, e.g. hyb_lcl=500)
    k_, v_ = kv.split('='); ph.par[PO_.index(k_)] = float(v_); ph.p[k_] = float(v_); print('set', k_, v_)
G, RD, CP, KAP = 9.80665, 287.04, 1004.64, 0.2857
land = w.land.get().astype(bool); lat = np.degrees(g.lat)
sel = ~land & (np.abs(lat) >= 5) & (np.abs(lat) < 30); SEL = cp.asarray(sel); A = g.areaCell * sel; WA = cp.asarray(A / A.sum())
print('cells', sel.sum(), 'dt', w.dt, flush=True)
# --- BOMEX's profiles on z (m)
z = np.arange(0.0, 6001.0, 5.0)
thl = np.interp(z, [0, 520, 1480, 2000, 3000], [298.7, 298.7, 302.4, 308.2, 311.85]); thl[z > 3000] = 311.85 + 3.65e-3 * (z[z > 3000] - 3000)
qt = np.interp(z, [0, 520, 1480, 2000, 3000], [17.0, 16.3, 10.7, 4.2, 3.0]) / 1e3; qt[z > 3000] = np.maximum(3.0 - 1.2e-3 * (z[z > 3000] - 3000), 0.2) / 1e3
p = np.empty_like(z); p[0] = 101500.0
for i in range(1, len(z)):
    T = thl[i - 1] * (p[i - 1] / 1e5) ** KAP
    p[i] = p[i - 1] * np.exp(-G * (z[i] - z[i - 1]) / (RD * T * (1 + 0.608 * qt[i - 1])))
uz = lambda zz: np.where(zz <= 700, -8.75, -8.75 + 1.8e-3 * (zz - 700))
wz = lambda zz: np.where(zz <= 1500, -0.65e-2 * zz / 1500, np.where(zz <= 2100, -0.65e-2 * (2100 - zz) / 600, 0.0))
radz = lambda zz: np.where(zz <= 1500, -2.0, np.where(zz <= 2500, -2.0 * (2500 - zz) / 1000, 0.0)) / 86400
qadz = lambda zz: np.where(zz <= 300, -1.2e-8, np.where(zz <= 500, -1.2e-8 * (500 - zz) / 200, 0.0))
SST = 300.4
if CASE == 'rico':                                              # (RICO: thl 297.9 K to 740 m then +5.86 K/km; qt 16 -> 13.8 -> 2.4 g/kg; w to -5 mm/s
    thl = np.where(z < 740, 297.9, 297.9 + (317.0 - 297.9) / 3260 * (z - 740))       # at 2260 m; -2.5 K/day; qt advection -1 g/kg/day at the
    qt = np.where(z < 740, 16.0 - 2.2 * z / 740, np.where(z < 3260, 13.8 - 11.4 * (z - 740) / 2520, np.maximum(2.4 - 0.6 * (z - 3260) / 740, 0.2))) / 1e3
    p = np.empty_like(z); p[0] = 101540.0                       # surface to +0.3456 at 2980 m; SST 299.8 K; the wind's speed, |(-9.9 + 2e-3 z, -3.8)|)
    for i in range(1, len(z)):
        T = thl[i - 1] * (p[i - 1] / 1e5) ** KAP
        p[i] = p[i - 1] * np.exp(-G * (z[i] - z[i - 1]) / (RD * T * (1 + 0.608 * qt[i - 1])))
    uz = lambda zz: -np.hypot(-9.9 + 2.0e-3 * zz, 3.8)
    wz = lambda zz: np.where(zz < 2260, -0.005 * zz / 2260, np.where(zz < 4000, -0.005, 0.0))   # (the forcing only in the LES's 4 km domain:
    # above it every layer maps to the profiles' top, 1 m apart, and -5 mm/s of subsidence across the stratosphere's theta blew up)
    radz = lambda zz: np.where(np.asarray(zz) < 4000, -2.5 / 86400, 0.0)
    qadz = lambda zz: np.where(zz < 2980, (-1.0 + 1.3456 * zz / 2980) / 86400 / 1e3, np.where(zz < 4000, 4e-9, 0.0))
    SST = 299.8
FX = {'bomex': (8e-3, 5.2e-5, 1.16), 'rico': (5.7e-3, 5.1e-5, 1.171), 'dycoms': (0.012438, 2.90625e-5, 1.22)}[CASE]   # (#394: sfx's w'thl', w'qt', rho: the LES's)
GCSS = CASE == 'dycoms'
if CASE == 'dycoms':                                            # (#394, DYCOMS-II RF01, Stevens et al. 2005, as MicroHH's cases/dycoms: a nocturnal
    thl = np.where(z <= 840, 289.0, 297.5 + np.maximum(z - 840, 0) ** (1 / 3))     # stratocumulus under an 8.5 K, 7.5 g/kg inversion at 840 m;
    qt = np.where(z <= 840, 9.0, 1.5) / 1e3                                        # w = -3.75e-6 z; the GCSS longwave forcing from the cloud water
    p = np.empty_like(z); p[0] = 101780.0                                           # (F0 70, F1 22 W/m2, kappa 85 m2/kg, above zi rho_i cp D
    for i in range(1, len(z)):                                                     # (0.25 (z-zi)^4/3 + zi (z-zi)^1/3), zi where qt = 8 g/kg);
        T = thl[i - 1] * (p[i - 1] / 1e5) ** KAP                                   # surface fluxes 15 and ~90 W/m2 (sfx); SST 292.5 K; the
        p[i] = p[i - 1] * np.exp(-G * (z[i] - z[i - 1]) / (RD * T * (1 + 0.608 * qt[i - 1])))   # wind's speed |(6, -4.25)|; all forcing
    uz = lambda zz: -np.hypot(6.0, 4.25) + 0 * zz                                  # in the LES's 1.6 km only)
    wz = lambda zz: np.where(zz < 1600, -3.75e-6 * zz, 0.0)
    radz = lambda zz: 0.0 * zz
    qadz = lambda zz: 0.0 * zz
    SST = 292.5
wz0 = wz; wz = lambda zz: WSC * wz0(zz)
zp = lambda pp: np.interp(-pp, -p, z)                               # (z of a pressure scaled to the 1015 hPa column)
# --- the start: each layer below 700 hPa (by its mean pressure) gets BOMEX's mass mean over its pressure range
h = w.h.get(); ps = h.sum(0) * G; pb = np.cumsum(h, 0) * G; pt = pb - h * G; pm = pt + h * G / 2
th, q = w.theta.get(), w.q.get(); cw = w.cw.get()
sc = 101500.0 / ps
pin = p[::-1]
cum = lambda X: np.concatenate([[0], np.cumsum(0.5 * (X[1:] + X[:-1]) * np.diff(pin))])  # (integrals over increasing pressure)
Cth, Cq = cum(thl[::-1]), cum(qt[::-1])
KB = [k for k in range(L) if np.any(pm[k, sel] > PTOP)]
print('layers set to BOMEX', KB, 'mean hPa', [round(float((pm[k] * A).sum() / A.sum()) / 100) for k in KB], flush=True)
for k in KB:
    m_ = sel & (pm[k] > PTOP)                                     # (the cells where this layer is below ptop)
    a, b = pt[k, m_] * sc[m_], pb[k, m_] * sc[m_]
    th[k, m_] = (np.interp(b, pin, Cth) - np.interp(a, pin, Cth)) / (b - a)
    q[k, m_] = (np.interp(b, pin, Cq) - np.interp(a, pin, Cq)) / (b - a)
    cw[k, m_] = 0.0
w.theta[...] = cp.asarray(th); w.q[...] = cp.asarray(q); w.cw[...] = cp.asarray(cw)
# the wind: BOMEX's u (easterly) at each set layer's mean height, on every edge (the dynamics are off; only the cells' speed matters)
xm = g.xm; east = np.stack([-xm[:, 1], xm[:, 0], np.zeros(len(xm))], 1); east /= np.linalg.norm(east, axis=1)[:, None]
proj = (east * g.ne).sum(1)
u0 = w.u.copy()
for k in [k for k in KB if np.all(pm[k, sel] > 7e4)]:   # (the wind in the layers below 700 hPa)
    u0[k] = cp.asarray(float(uz(zp(float((pm[k] * A).sum() / A.sum()) * 101500.0 / float((ps * A).sum() / A.sum())))) * proj)
w.u[...] = u0
def hold():
    w.u[...] = u0
    w.sea.T[0][...] = cp.where(SEL, SST, w.sea.T[0]); w.Ts[...] = cp.where(SEL, SST, w.Ts)
hold()
# --- the model's radiation off in the BOMEX columns
frad = ph.radiate
def nrad(*a, **kw):
    r_ = frad(*a, **kw)
    ph.lw.radf[:, SEL] = 0; ph.sw.swf[:, SEL] = 0
    return r_
ph.radiate = nrad
# --- BOMEX's large-scale forcing
ZP = cp.asarray
def forcing():
    hh = w.h; pb_ = cp.cumsum(hh, 0) * G; pm_ = pb_ - hh * G / 2; ps_ = pb_[-1]
    zk = cp.asarray(zp((pm_ * (101500.0 / ps_)).get().ravel()).reshape(L, g.N))
    zn = zk.get()
    W_, R_, Q_ = ZP(wz(zn)), ZP(radz(zn)), ZP(qadz(zn))
    dth = cp.zeros_like(w.theta); dq = cp.zeros_like(w.q)
    if SUBS == 'mc':                                            # (#394) the air crossing each interface down in a step is the slab at the bottom of
        pe_ = cp.concatenate([cp.zeros((1, g.N)), pb_], 0)       # the layer above, its mean from that layer's monotonized-central limited linear
        ze_ = cp.asarray(zp((pe_ * (101500.0 / ps_)).get().ravel()).reshape(L + 1, g.N))   # profile, as hyb_remap moves air (#351): upwind
        Te_ = w.theta * ((pb_ - hh * G / 2) / 1e5) ** KAP          # between layer means carried DYCOMS's inversion-layer mean (293-295 K)
        rho_i = pe_[1:-1] / (RD * 0.5 * (Te_[:-1] + Te_[1:]))     # into its 289 K mixed layer, ~2.8 K/day
        m_ = cp.maximum(-ZP(wz(ze_[1:-1].get())), 0.0) * rho_i * w.dt   # (kg/m2 down through interface j, below layer j, a step)
        for X, D in ((w.theta, dth), (w.q, dq)):
            a_ = X[:-2] - X[1:-1]; b_ = X[1:-1] - X[2:]
            c_ = 0.5 * (a_ + b_); mm = cp.minimum(cp.abs(c_), 2 * cp.minimum(cp.abs(a_), cp.abs(b_)))
            sl = cp.concatenate([cp.zeros((1, g.N)), cp.where(a_ * b_ > 0, cp.sign(c_) * mm, 0.0), cp.zeros((1, g.N))], 0)   # (top minus bottom)
            fj = cp.minimum(m_ / hh[:-1], 1.0)
            xs = X[:-1] - sl[:-1] * (1 - fj) / 2                 # (the slab's mean leaving layer j through its bottom)
            inn = cp.concatenate([cp.zeros((1, g.N)), m_ * (xs - X[1:])], 0)
            # (advective form: layer k gains the slab from above minus its own outgoing slab, each relative to its mean)
            outk = cp.concatenate([m_ * ((X[:-1] - sl[:-1] * (1 - fj) / 2) - X[:-1]), cp.zeros((1, g.N))], 0)
            D += (inn - outk) / hh / w.dt
    else:
        zu, tu, qu = zk[0].copy(), w.theta[0].copy(), w.q[0].copy()   # (subsidence: w < 0, upwind from the nearest layer above that holds air:
        for k in range(1, L):                                   # #603: the many-layer presets keep theta classes of 265-300 K at their ~1 hPa floor mass
            full = hh[k] * G > 500.0                            # right above the zone, and taking those as the air above chilled the cloud layer 5-9 K)
            dz = cp.maximum(zu - zk[k], 1.0)
            dth[k] = cp.where(full, -W_[k] * (tu - w.theta[k]) / dz, 0.0); dq[k] = cp.where(full, -W_[k] * (qu - w.q[k]) / dz, 0.0)
            zu, tu, qu = cp.where(full, zk[k], zu), cp.where(full, w.theta[k], tu), cp.where(full, w.q[k], qu)
    dth += R_                                                   # (BOMEX's cooling is of thl, applied to theta)
    dq += Q_
    if GCSS:                                                    # (#394) the GCSS longwave: net upward flux at each interface from the cloud water
        pe = cp.concatenate([cp.zeros((1, g.N)), pb_], 0)       # above and below it, kappa 85; the free troposphere's term above zi
        ze = cp.asarray(zp((pe * (101500.0 / ps_)).get().ravel()).reshape(L + 1, g.N))
        lw = w.cw * hh
        above = cp.concatenate([cp.zeros((1, g.N)), cp.cumsum(lw, 0)], 0); below = above[-1] - above
        qtk = w.q + w.cw                                        # (zi: qt = 8 g/kg between the layers' mid-heights, from below)
        zi = cp.full(g.N, 0.0)
        for k in range(L - 1, 0, -1):
            hit = (qtk[k] >= 8e-3) & (qtk[k - 1] < 8e-3) & (zi == 0)
            fz = (qtk[k] - 8e-3) / cp.maximum(qtk[k] - qtk[k - 1], 1e-12)
            zi = cp.where(hit, zk[k] + fz * (zk[k - 1] - zk[k]), zi)
        dz_ = cp.maximum(ze - zi[None, :], 0.0)
        F = 70.0 * cp.exp(-85.0 * above) + 22.0 * cp.exp(-85.0 * below) + cp.where(ze > zi[None, :], 1.12 * CP * 3.75e-6 * (0.25 * dz_ ** (4 / 3) + zi[None, :] * dz_ ** (1 / 3)), 0.0)
        Pk = ((pb_ - hh * G / 2) / 1e5) ** KAP
        dth += cp.where(zk < 1600, -(F[:-1] - F[1:]) / (CP * hh * Pk), 0.0)
        QG[...] = cp.where(zk < 1600, -(F[:-1] - F[1:]), 0.0)    # (W/m2, for the zone's top-down mixing, sc: as the model's radiation's qrk)
    w.theta[...] = cp.where(SEL, w.theta + w.dt * dth, w.theta); w.q[...] = cp.where(SEL, cp.maximum(w.q + w.dt * dq, 0), w.q)
    # sfx (#383): the model's own surface fluxes (last step's) brought to BOMEX's prescribed ones (w'thl' 8e-3 K m/s, w'qt' 5.2e-5 m/s at
    # rho 1.16: 9.3 and 151 W/m2), the difference put into the bottom layer, so the column gets the LES's surface forcing
    if SFX > 0 and ph.ch is not None:
        rho0 = FX[2]; tb = w.theta[-1] * ((pb_[-1] - hh[-1] * G / 2) / 1e5) ** KAP
        Hm = ph.ch * CP * (SST - tb); Ht = rho0 * CP * FX[0]
        Et = rho0 * FX[1]
        w.q[-1] = cp.where(SEL, w.q[-1] + w.dt * (Et - ph.evap) / hh[-1], w.q[-1])
        w.theta[-1] = cp.where(SEL, w.theta[-1] + w.dt * (Ht - Hm) / (CP * hh[-1] * ((pb_[-1] - hh[-1] * G / 2) / 1e5) ** KAP), w.theta[-1])
# --- the per-process books (driftbud4's), one region
ph.k['air_column'] = w.dg.kernel('air_column', 'air.cu', tuple(ph.defs) + ('-DVAPDIAG', '-DHEATDIAG'))   # (#603: with the preset's own air_defs, left out before)
ph.dgo = cp.zeros((53 * L + 48, g.N))
ST = ['forcing', 'surface', 'radiate', 'col 0-1 pre-heat', 'col 1-2 heat+cond', 'col 2-3 cross/ML', 'col 3-7 deep plume', 'col 7-8 shallow',
      'col 8-9 rain evap', 'col 9-end + exchange', 'remap+exchange', 'mix', 'other']
acc = cp.zeros((len(ST), 3, L)); cur = {}
def state():
    return w.h * w.theta, w.h * w.q, w.h.copy()
def book(si, a, b):
    ma, mb_ = cp.maximum(a[2], 1e-9), cp.maximum(b[2], 1e-9)
    acc[si, 0] += ((b[0] / mb_ - a[0] / ma) * b[2]) @ WA; acc[si, 1] += ((b[1] / mb_ - a[1] / ma) * b[2]) @ WA; acc[si, 2] += (b[2] - a[2]) @ WA
calls = {'exchange': 0}
def pre_post(obj, name, si_pre, si):
    f = getattr(obj, name)
    def gg(*a, **kw):
        s = state(); book(si_pre, cur['s'], s)
        r_ = f(*a, **kw)
        s2 = state(); book(si, s, s2); cur['s'] = s2
        return r_
    setattr(obj, name, gg)
pre_post(ph, 'surface', 12, 1)
pre_post(ph, 'radiate', 12, 2)
fcol = ph.column
def gcol(*a, **kw):
    s = state(); book(12, cur['s'], s)
    env_ = (w.theta[:, SEL].get(), w.q[:, SEL].get(), w.h[:, SEL].get())
    r_ = fcol(*a, **kw)
    d = ph.dgo
    if TR['on']:
        TR['rec'].append(dict(th=env_[0], q=env_[1], h=env_[2], kd=d[48 * L + 40, SEL].get(), thp=d[48 * L + 41, SEL].get(), A=d[48 * L + 42, SEL].get(),
                              ptd=d[48 * L + 43, SEL].get(), q0=d[48 * L + 44, SEL].get(), mc=d[48 * L + 45, SEL].get(),
                              tp=d[48 * L + 46: 49 * L + 46, SEL].get(), qp=d[49 * L + 46: 50 * L + 46, SEL].get(), Mp=d[50 * L + 46: 51 * L + 46, SEL].get()))
    def snap(n):
        return d[15 * L - 2 + n * L: 15 * L - 2 + (n + 1) * L], d[5 * L - 2 + n * L: 5 * L - 2 + (n + 1) * L], d[25 * L + 2 + n * L: 25 * L + 2 + (n + 1) * L]
    seq = [0, 1, 2, 3, 7, 8, 9]
    book(12, s, snap(0))
    for j in range(len(seq) - 1):
        book(3 + j, snap(seq[j]), snap(seq[j + 1]))
    cur['s'] = snap(9)
    return r_
ph.column = gcol
fx = w.core.exchange
def gx(*a, **kw):
    r_ = fx(*a, **kw)
    calls['exchange'] += 1
    s = state(); book(9 if calls['exchange'] == 1 else 10, cur['s'], s); cur['s'] = s
    return r_
w.core.exchange = gx
pre_post(w.hyb, 'remap', 12, 10)
QG = cp.zeros((L, g.N))
if GCSS:                                                        # (#394: the GCSS cooling, not the model's radiation (off here), drives sc)
    if ph.qrk is None: ph.qrk = cp.zeros((L, g.N))
    fmx = w.hyb.mix
    def gmx(*a, **kw):
        ph.qrk[...] = cp.where(SEL, QG, ph.qrk); return fmx(*a, **kw)
    w.hyb.mix = gmx
pre_post(w.hyb, 'mix', 12, 11)
# --- the run
nstep = int(round(HOURS * 3600 / w.dt)); hr = int(round(3600 / w.dt))
prof = []; books = []; fl = []
TR = dict(on=False, rec=[], hr=[]); THR = [1, 2, 3, 6, 12, 24]
def snapshot():
    hh = w.h; pb_ = cp.cumsum(hh, 0) * G; pm_ = pb_ - hh * G / 2
    cov = ph.cloudo[:L]
    return np.stack([(x @ WA).get() for x in (pm_, w.theta, w.q, w.cw, cov, hh)])
prof.append(snapshot())
for s_ in range(nstep):
    calls['exchange'] = 0
    hold()
    cur['s'] = state(); forcing(); s1 = state(); book(0, cur['s'], s1); cur['s'] = s1
    TR['on'] = ((s_ // hr) + 1) in THR and s_ % hr == hr - 1
    if TR['on']: TR['hr'].append(s_ // hr + 1)
    if NANDUMP: prev_ = [x.copy() for x in (w.theta, w.q, w.h, w.cw)]
    if SAVESTEP == s_: w.save(NANDUMP[:-4] + '.iw2'); print('saved before step', s_, flush=True)
    w.step(1, graph=False)
    if NANDUMP and not bool(cp.isfinite(w.theta).all()):
        bi = int(cp.where(~cp.isfinite(w.theta).all(0))[0][0])
        np.savez(NANDUMP, i=bi, step=s_, th=prev_[0][:, bi].get(), q=prev_[1][:, bi].get(), h=prev_[2][:, bi].get(), cw=prev_[3][:, bi].get(),
                 th1=w.theta[:, bi].get(), q1=w.q[:, bi].get(), h1=w.h[:, bi].get(), dgo=ph.dgo[:, bi].get(), lat=lat[bi], insel=bool(sel[bi]))
        print('NaN at step', s_, 'cell', bi, 'lat', lat[bi], 'in BOMEX set', bool(sel[bi]), flush=True); break
    book(12, cur['s'], state())
    if (s_ + 1) % hr == 0:
        prof.append(snapshot()); books.append(acc.get() / hr); acc[...] = 0
        th0 = w.h[-1] * 0
        ev = float((ph.evap @ WA).get()); rn = float((ph.rain @ WA).get())
        ch = ph.ch; tb = w.theta[-1] * ((cp.cumsum(w.h, 0)[-1] * G - w.h[-1] * G / 2) / 1e5) ** KAP
        sh = float(((ch * CP * (SST - tb)) @ WA).get()) if ch is not None else np.nan
        rp = [float((ph.rainp[j] @ WA).get()) * 86400 for j in range(3)]
        fl.append((ev * 2.5e6, sh, rn * 86400, *rp))
        P_ = prof[-1]
        print(f'h {(s_ + 1) // hr:3d}  LH {ev * 2.5e6:6.1f} SH~{sh:5.1f} W/m2 rain {rn * 86400:5.2f} mm/d (above bottom {rp[0]:.2f}, bottom {rp[1]:.2f}, plumes {rp[2]:.2f}) | q g/kg (bottom up) '
              + ' '.join(f'{P_[2, k] * 1e3:5.2f}' for k in range(L - 1, L - 9, -1)) + ' | cover ' + ' '.join(f'{P_[4, k]:.3f}' for k in range(L - 1, L - 9, -1)), flush=True)
np.savez(sys.argv[2][:-4] + '_tr.npz', hr=np.array(TR['hr']), lat=lat[sel], **{f'{k}_{i}': v for i, r in enumerate(TR['rec']) for k, v in r.items()})
np.savez(sys.argv[2], prof=np.array(prof), books=np.array(books), flux=np.array(fl), stages=np.array(ST), dt=w.dt,
         z=z, p=p, thl=thl, qt=qt)
