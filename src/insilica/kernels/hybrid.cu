// Hybrid air layers (V2-7 H1, SPEC #349; docs/v2-7-hybrid-plan.md): the bottom n layers follow the terrain. They hold fixed shares of
// the column's lowest air (a fraction `top` of its mass, so their top is at a fixed fraction of the surface pressure), the theta layers
// above keep their theta* edges and crossings. After each step the remap moves air across the terrain-following interfaces and the one
// at the zone's top so the shares hold again: theta, vapor and cloud water move upwind with the air (each conserved), the column's
// enthalpy sum mu pibar theta is kept exactly (the remap's rounding of theta between layers, put back evenly over the zone's layers),
// and wx (the mass moved up across the interface below each layer, kg/m^2) is returned for Layers.exchange, which moves the mass and
// the momentum (and books the kinetic energy the mixing removes as heat).
#ifndef REAL
#define REAL double
#endif
typedef REAL real;
#define LMAX 32

// (#351) the monotonized-central limited slope (top minus bottom) of layer k's x from the layers above (k - 1) and below (k + 1);
// 0 at the column's ends. A slab of mass share f leaving through the layer's top has mean x + s (1 - f) / 2, through its bottom x - s (1 - f) / 2
__device__ __forceinline__ real hyb_slope(int k, int L, const real* x) {
  if (k <= 0 || k >= L - 1) return 0;
  const real a = x[k - 1] - x[k], b = x[k] - x[k + 1];
  if (a * b <= 0) return 0;
  const real c = (real)0.5 * (a + b), m = fmin(fabs(c), (real)2 * fmin(fabs(a), fabs(b)));
  return c > 0 ? m : -m;
}

__device__ __forceinline__ void hyb_exner(int L, const real* mu, real grav, real cp, real kappa, real p0, real* pib) {
  real pt = 0;
  for (int k = 0; k < L; k++) {
    const real pb = pt + grav * mu[k];
    const real xt = pt > 0 ? pow(pt / p0, kappa) : (real)0, xb = pow(pb / p0, kappa);
    pib[k] = pb > pt ? cp * (pb * xb - pt * xt) / ((kappa + 1) * (pb - pt)) : cp * xb;
    pt = pb;
  }
}

extern "C" __global__ void hyb_remap(int N, int L, int n, real top, const real* frac, real floor_, real grav, real cp, real kappa,
                                     real p0, const real* h, real* theta, real* q, real* cw, real* wx, int efix, real relax, const real* stars, int plm,
                                     int rinv, int multi) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  real mu[LMAX], F[LMAX], hn[LMAX], th[LMAX], X[LMAX], Xq[LMAX], Xw[LMAX], pib[LMAX];
  real M = 0;
  for (int k = 0; k < L; k++) { mu[k] = h[(size_t)k * N + i]; th[k] = theta[(size_t)k * N + i]; M += mu[k]; F[k] = 0; }
  const int k0 = L - n;                                      // (the zone's top layer)
  // across the zone's interfaces and its top: the mass below each minus its share
  // (#351) the zone's top moves with the air and goes back to its share of the column only over time (relax: the share of the way
  // each step; 1: all): the column's mass swings with the gravity waves, and a top held at a fixed share traded air across the jump in
  // theta above it at every swing, mixing the two. Inside the zone the shares hold exactly every step, of what the zone now holds
  real Z = 0;
  for (int k = k0; k < L; k++) Z += mu[k];
  F[k0 - 1] = relax * (Z - top * M);
  const real Zn = Z - F[k0 - 1];
  real c = 0, C = 0;
  for (int j = L - 2; j >= k0; j--) { c += mu[j + 1]; C += frac[j + 1 - k0] * Zn; F[j] = c - C; }
  // each interface's air carries its donor's theta, vapor and cloud water (upwind), unless set below: ct, cq, cw_ (-1: upwind)
  real ct[LMAX], cq[LMAX], cwc[LMAX];
  for (int j = 0; j < L; j++) { ct[j] = -1; cq[j] = 0; cwc[j] = 0; }
  const real s_up = F[k0 - 1];
  if (s_up > 0 && stars) {
    // (#349) the zone's surplus air rises to the theta layer its theta belongs in (the lowest whose top edge is above it), passing
    // through the layers below that one unchanged: put in the layer above whatever its theta, it had made inversions over steep ground
    const real tz = th[k0], qz = q ? q[(size_t)k0 * N + i] : (real)0, wz = cw ? cw[(size_t)k0 * N + i] : (real)0;
    int t = k0 - 1;
    while (t > 0 && stars[t - 1] <= tz && mu[t] <= floor_ * (real)1.001) t--;
    for (int j = t; j <= k0 - 1; j++) { F[j] = s_up; ct[j] = tz; cq[j] = qz; cwc[j] = wz; }
  } else if (s_up < 0) {
    // what the zone needs comes from the theta layers above it, each down to its floor, from the lowest up; the air passing down
    // through a layer is the air of the layers above that gave it (their theta, vapor and water), not the layer's own
    real need = -s_up, gm = 0, gt = 0, gq = 0, gw = 0;
    real give[LMAX];
    int top_ = k0 - 1;
    for (int k = k0 - 1; k >= 0 && need > 0; k--) {
      const real g_ = fmin(need, fmax((real)0, mu[k] - floor_));
      give[k] = g_; need -= g_; top_ = k;
    }
    for (int k = top_; k <= k0 - 1; k++) {                    // interface k (below layer k) carries all given at or above it
      gm += give[k]; gt += give[k] * th[k];
      if (q) gq += give[k] * q[(size_t)k * N + i];
      if (cw) gw += give[k] * cw[(size_t)k * N + i];
      F[k] = -gm;
      if (gm > 0) { ct[k] = gt / gm; cq[k] = gq / gm; cwc[k] = gw / gm; }
    }
  }
  real qv[LMAX], wv[LMAX];
  for (int k = 0; k < L; k++) {
    qv[k] = q ? q[(size_t)k * N + i] : (real)0;
    wv[k] = cw ? cw[(size_t)k * N + i] : (real)0;
    hn[k] = mu[k]; X[k] = mu[k] * th[k];
    Xq[k] = mu[k] * qv[k];
    Xw[k] = mu[k] * wv[k];
  }
  // rinv (#409): an inversion inside a zone layer reconstructed as in hyb_mix's inv (#405; Grenier & Bretherton 2001): the lowest zone
  // layer ri at least 1 K warmer than the one below (and no warmer than the one above) holds boundary-layer air (the layer below's theta,
  // vapor and water) under free air (the layer above's vapor; its theta and water what make up the means), the boundary layer's share
  // phi from the vapor. A slab leaving ri through its bottom is its boundary-layer part first, through its top its free part first:
  // the sinking that restores the shares moves the inversion down through ri instead of carrying ri's mean (half free air) into the
  // cloud layer below. Mixed between the layer means, the decks' top layers were dried ~6 g/kg/day and warmed ~5 K/day (#409)
  int ri = -1; real rphi = 0, rbt = 0, rbq = 0, rbw = 0, rft = 0, rfq = 0, rfw = 0;
  if (rinv && q) {
    for (int k = L - 2; k > k0; k--)
      if (th[k] - th[k + 1] > 1 && th[k - 1] >= th[k]) { ri = k; break; }
    if (ri > 0) {
      const real qb = q[(size_t)(ri + 1) * N + i], qk = q[(size_t)ri * N + i], qf = q[(size_t)(ri - 1) * N + i];
      rphi = qb - qf > (real)1e-4 ? fmin((real)0.95, fmax((real)0, (qk - qf) / (qb - qf))) : (real)0;
      rbt = th[ri + 1]; rbq = qb; rft = (th[ri] - rphi * rbt) / (1 - rphi); rfq = (qk - rphi * qb) / (1 - rphi);
      const real wk = cw ? cw[(size_t)ri * N + i] : (real)0;
      rbw = rphi > 0 ? fmin(cw ? cw[(size_t)(ri + 1) * N + i] : (real)0, wk / rphi) : (real)0; rfw = fmax((real)0, (wk - rphi * rbw) / (1 - rphi));
      if (!(rft > rbt + (real)0.5) || !(rphi > 0)) ri = -1;
    }
  }
  for (int j = 0; j + 1 < L; j++) {
    const real v = F[j];
    if (v == 0) continue;
    const int d = v > 0 ? j + 1 : j;
    const bool set = ct[j] >= 0;
    if (ri > 0 && d == ri && !set) {                            // (rinv) the slab from the reconstructed layer: its near part first
      const real m = fabs(v), mb = rphi * mu[ri], mf = mu[ri] - mb;
      const bool down = v < 0;                                  // (down: through ri's bottom, its boundary-layer part first)
      const real m1 = fmin(m, down ? mb : mf), m2 = m - m1;
      const real xt = (m1 * (down ? rbt : rft) + m2 * (down ? rft : rbt)) / m, xq = (m1 * (down ? rbq : rfq) + m2 * (down ? rfq : rbq)) / m,
                 xw = (m1 * (down ? rbw : rfw) + m2 * (down ? rfw : rbw)) / m;
      hn[j] += v; hn[j + 1] -= v;
      X[j] += v * xt; X[j + 1] -= v * xt;
      Xq[j] += v * xq; Xq[j + 1] -= v * xq;
      Xw[j] += v * xw; Xw[j + 1] -= v * xw;
      continue;
    }
    // (#351, plm) the slab the donor gives is the part of it next to the interface: its mean on the donor's limited linear profile (up:
    // the donor's top part, down: its bottom part), not the donor's mean: upwind's back-and-forth each step had mixed the layers
    const real f = fmin((real)1, fabs(v) / fmax(mu[d], (real)1e-30)), sg = (v > 0 ? (real)0.5 : (real)-0.5) * (1 - f);
    real xt = set ? ct[j] : th[d] + (plm ? sg * hyb_slope(d, L, th) : (real)0),
         xq = set ? cq[j] : fmax((real)0, qv[d] + (plm ? sg * hyb_slope(d, L, qv) : (real)0)),
         xw = set ? cwc[j] : fmax((real)0, wv[d] + (plm ? sg * hyb_slope(d, L, wv) : (real)0));
    // multi (#474): a slab larger than its donor (Courant number over 1: thin zone layers under a deep plume's compensating sinking, up
    // to 58 hPa a step through 15-20 hPa layers) is the air between the interface's old and new places, whatever layers it spans: the
    // donor whole, the layers beyond it whole, the last one's part next to them on its limited linear profile (the exact Lagrangian
    // remap). Taken from the donor alone, its mean stood for air it does not hold, and a checkerboard grew in the zone. Air from above
    // the zone's top that the top's own rule set (ct) is that air
    if (multi && !set && fabs(v) > mu[d]) {
      const int stp = v > 0 ? 1 : -1;
      real m = fabs(v), sx = 0, sq = 0, sw = 0;
      int dd = d;
      while (m > 0) {
        if (dd < 0 || dd > L - 1) { const int e_ = dd < 0 ? 0 : L - 1; sx += m * th[e_]; sq += m * qv[e_]; sw += m * wv[e_]; break; }
        if (stp < 0 && dd == k0 - 1 && j >= k0 && ct[k0 - 1] >= 0) { sx += m * ct[k0 - 1]; sq += m * cq[k0 - 1]; sw += m * cwc[k0 - 1]; break; }
        const real tk = fmin(m, mu[dd]);
        real at = th[dd], aq = qv[dd], aw = wv[dd];
        if (tk < mu[dd] && plm) {
          const real g_ = (v > 0 ? (real)0.5 : (real)-0.5) * (1 - tk / mu[dd]);
          at += g_ * hyb_slope(dd, L, th); aq = fmax((real)0, aq + g_ * hyb_slope(dd, L, qv)); aw = fmax((real)0, aw + g_ * hyb_slope(dd, L, wv));
        }
        sx += tk * at; sq += tk * aq; sw += tk * aw; m -= tk; dd += stp;
      }
      xt = sx / fabs(v); xq = sq / fabs(v); xw = sw / fabs(v);
    }
    hn[j] += v; hn[j + 1] -= v;
    X[j] += v * xt; X[j + 1] -= v * xt;
    Xq[j] += v * xq; Xq[j + 1] -= v * xq;
    Xw[j] += v * xw; Xw[j + 1] -= v * xw;
  }
  // the column's enthalpy kept: its change put back evenly in theta over the zone and the layer above it
  hyb_exner(L, mu, grav, cp, kappa, p0, pib);
  real E0 = 0;
  for (int k = 0; k < L; k++) E0 += mu[k] * pib[k] * th[k];
  real thn[LMAX];
  for (int k = 0; k < L; k++) thn[k] = X[k] / hn[k];
  hyb_exner(L, hn, grav, cp, kappa, p0, pib);
  real E1 = 0, W = 0;
  for (int k = 0; k < L; k++) { E1 += hn[k] * pib[k] * thn[k]; if (k >= k0 - 1) W += hn[k] * pib[k]; }
  const real dth = W > 0 && efix ? (E0 - E1) / W : (real)0;
  for (int k = 0; k < L; k++) {
    const size_t o = (size_t)k * N + i;
    theta[o] = thn[k] + (k >= k0 - 1 ? dth : (real)0);
    if (q) q[o] = Xq[k] / hn[k];
    if (cw) cw[o] = Xw[k] / hn[k];
  }
  for (int j = 0; j + 1 < L; j++) wx[(size_t)j * N + i] = F[j];
}

// ---- H2 (#353): the boundary layer's eddy diffusion through the hybrid zone (EDMF's ED part; Holtslag & Boville 1993) ----
// Per column: the surface layer's friction velocity u* = sqrt(cd |U| / rho) and buoyancy flux B = g / theta (H / (rho cp) + 0.61 theta
// E / rho) (H from the surface exchange rho C_H U (Ts - T_air), E the evaporation); the boundary layer's depth h where the bulk
// Richardson number of the air above the surface layer, Ri_b(z) = g z (theta_v(z) - theta_vs) / (theta_vs |U(z)|^2 + 100 u*^2), first
// reaches 0.25 (theta_vs the surface layer's, with the thermals' excess 8.5 B / w_m in convection), interpolated between the layers'
// mid-heights, within the zone; K(z) = kappa w_s z (1 - z / h)^2 below h, w_s = (u*^3 + 0.6 w*^3 z / h)^(1/3) (w* = (B h)^(1/3), B > 0)
// or u* / (1 + 5 z / L) (stable), and a floor kmin above it. Theta, vapor and cloud water are mixed between the zone's layers
// implicitly (one tridiagonal per column, mass-conserving: mu_k dx_k = dt [c_k (x_k+1 - x_k) + c_k-1 (x_k-1 - x_k)], c = rho^2 g K / dp
// at each interface), the column's enthalpy sum mu pibar theta kept (its change put back evenly over the zone). The interfaces'
// exchange coefficients c go to cx (L, N) for the winds' solve on the edges (hyb_mix_u).
extern "C" __global__ void hyb_mix(int N, int L, int n, real grav, real cp, real kappa, real p0, real rd, real dt, real kmin,
                                   const real* h, real* theta, real* q, real* cw, const real* Ts, const real* ch, const real* cd,
                                   const real* uabs, const real* evap, real* cx, real* hbl, const real* qrk, real sc, real ent, const real* cov, real lcl, real inv,
                                   real cg) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const int k0 = L - n, bot = L - 1;
  real mu[LMAX], th[LMAX], pe[LMAX + 1], pib[LMAX], z[LMAX], zi[LMAX + 1], rho_i[LMAX];
  pe[0] = 0;
  for (int k = 0; k < L; k++) { mu[k] = h[(size_t)k * N + i]; th[k] = theta[(size_t)k * N + i]; pe[k + 1] = pe[k] + grav * mu[k]; }
  hyb_exner(L, mu, grav, cp, kappa, p0, pib);
  // heights above the ground: each layer's thickness from its mean temperature (dz = R T dp / (g p))
  zi[L] = 0;
  for (int k = bot; k >= 0; k--) {
    const real T = th[k] * pib[k] / cp, pm = (real)0.5 * (pe[k] + pe[k + 1]);
    const real dz = pe[k] > 0 ? rd * T / grav * log(pe[k + 1] / pe[k]) : rd * T / grav * (real)10;
    zi[k] = zi[k + 1] + dz;
    z[k] = zi[k + 1] + (real)0.5 * dz;
    (void)pm;
  }
  // the surface layer's air and fluxes
  const real qb = q ? q[(size_t)bot * N + i] : (real)0;
  const real Tb = th[bot] * pib[bot] / cp, rhob = pe[L] / (rd * Tb * (1 + (real)0.61 * qb));
  const real Ts_th = Ts[i] * pow(p0 / pe[L], kappa);                 // (the surface's theta)
  const real H = ch ? ch[i] * cp * (Ts_th - th[bot]) * pib[bot] / cp : (real)0;   // W/m^2
  const real E = evap ? evap[i] : (real)0;
  const real B = grav / th[bot] * (H / (rhob * cp) + (real)0.61 * th[bot] * E / rhob);
  const real U = uabs ? fmax(uabs[i], (real)0.5) : (real)1;
  const real us = fmax((real)0.01, cd ? sqrt(cd[i] * U / rhob) : (real)0.1);
  const real Lmo = B != 0 ? -us * us * us / ((real)0.4 * B) : (real)1e9;
  // the boundary layer's depth: bulk Richardson number 0.25
  const real tvs0 = th[bot] * (1 + (real)0.61 * qb);
  real hb = zi[k0], wm = us;
  for (int pass = 0; pass < 2; pass++) {
    const real ws_ = B > 0 ? cbrt(us * us * us + (real)0.6 * B * hb) : us;
    wm = ws_;
    const real tvs = tvs0 + (B > 0 ? (real)8.5 * B / (grav / th[bot]) / ws_ : (real)0);
    real rp = 0, zp = z[bot];
    hb = zi[k0];
    for (int k = bot - 1; k >= k0; k--) {
      const real qk = q ? q[(size_t)k * N + i] : (real)0;
      const real tv = th[k] * (1 + (real)0.61 * qk);
      const real ri = grav * z[k] * (tv - tvs) / (tvs * (U * U + 100 * us * us));
      if (ri >= (real)0.25) { hb = zp + (z[k] - zp) * ((real)0.25 - rp) / fmax(ri - rp, (real)1e-9); break; }
      rp = ri; zp = z[k];
    }
    hb = fmax(hb, z[bot]);
  }
  // lcl (#391): a cumulus-topped boundary layer's eddy diffusion stops at its cloud base, the surface layer's air's condensation level (EDMF:
  // the dry eddies fill the subcloud mixed layer, the clouds' mass flux carries the cloud layer; Siebesma et al. 2007, the IFS's Koehler et
  // al. 2011). Over BOMEX's near-neutral cloud layer the bulk Richardson number reached 0.25 only near the inversion, and the eddies moved
  // 4-5 g/kg/day of the subcloud air's vapor into the 0.7-1.5 km layers, which the LES's clouds do (Siebesma et al. 2003). A layer reaching
  // under lcl (m) above its condensation level is taken as a stratocumulus-topped one, mixed to its top as before
  bool cu = false;                                   // (#514) cumulus-topped: the eddies stopped at cloud base
  if (lcl > 0 && q) {
    real pc = pe[L], zc = 0;
    for (int s_ = 1; s_ <= 400; s_++) {
      const real p_ = pe[L] - 250 * s_, T_ = th[bot] * pow(p_ / p0, kappa), Tc_ = T_ - (real)273.15;
      const real es_ = (real)611.2 * exp((real)17.67 * Tc_ / (Tc_ + (real)243.5)), qs_ = (real)0.622 * es_ / (p_ - (real)0.378 * es_);
      if (qb >= qs_ || p_ < pe[k0]) { pc = p_; break; }
    }
    zc = rd * th[bot] * pow((real)0.5 * (pc + pe[L]) / p0, kappa) / grav * log(pe[L] / pc);
    if (hb > zc + lcl) { hb = fmax(zc, z[bot]); cu = true; }
  }
  const real ws = B > 0 ? cbrt(B * hb) : (real)0;
  if (hbl) hbl[i] = hb;
  // (#354, sc) the boundary layer's top layer cooled by its radiation drives mixing from the top down (Lock et al. 2000): a stratocumulus
  // deck's turbulence comes from its cloud top's longwave cooling, not the surface; with the surface-driven profile alone K fell to nothing
  // at the top and the decks' layers stayed at 0.7-0.8 of saturation. V_sc = (g / theta dF / (rho cp) z_ml)^(1/3), dF the top layer's
  // radiative cooling (W/m^2), z_ml its top's height; K_sc = 0.85 kappa V_sc z^2 / z_ml (1 - z / z_ml)^(1/2) below it
  real vsc = 0, zml = 0, fsc = 1;
  int kt = bot;
  for (int k = bot; k >= k0; k--) if (zi[k + 1] <= hb) kt = k;
  if (sc > 0 && qrk) {
    real dF = fmax((real)0, -qrk[(size_t)kt * N + i]);
    // (#355, sc_cloud) the cloud layer's form: its cloud top's cooling, the layer's cooling over its cloud cover (the clear part's is small),
    // where it holds cloud; the grid-mean cooling of a thin deck had been too weak to drive the deck's own turbulence
    if (cov) {
      const real f = cov[(size_t)kt * N + i];
      dF = f > (real)0.02 ? fmin((real)100, dF / fmax(f, (real)0.1)) : (real)0;
#ifdef SC_AREA
      // (#500, sc_cloud 2) the in-cloud cooling stirs the air under the cloud only: the cell's mean exchange and entrainment from it are its
      // cover's share of the in-cloud ones (a full deck unchanged; scattered cumulus tops no longer mix the whole cell)
      fsc = fmin((real)1, f);
#endif
    }
    zml = zi[kt];
    const real rt = pe[kt + 1] / (rd * th[kt] * pib[kt] / cp);
    vsc = cbrt(grav / th[kt] * dF / (rt * cp) * zml);
  }
  // the interfaces' exchange coefficients (the interface below layer k, k0 <= k < bot)
  real c[LMAX], kl[LMAX];
  for (int k = 0; k < L; k++) { c[k] = 0; kl[k] = 0; }
  for (int k = k0; k < bot; k++) {
    const real zz = zi[k + 1];
    real K = kmin;
    if (zz < hb) {
      const real f = 1 - zz / hb;
      const real wsz = B > 0 ? cbrt(us * us * us + (real)0.6 * ws * ws * ws * zz / hb) : us / (1 + 5 * zz / fmax(Lmo, (real)1));
      K = fmax(kmin, (real)0.4 * wsz * zz * f * f);
      kl[k] = (real)0.4 * wsz * zz * f * f;
    }
    if (vsc > 0 && zz < zml) K += fsc * sc * (real)0.85 * (real)0.4 * vsc * zz * zz / zml * sqrt(1 - zz / zml);
    const real Ti = (real)0.5 * (th[k] * pib[k] + th[k + 1] * pib[k + 1]) / cp, rho = pe[k + 1] / (rd * Ti);
    const real dp = (real)0.5 * (pe[k + 2] - pe[k]);
    c[k] = rho * rho * grav * K / dp;
    rho_i[k] = rho;
    kl[k] *= rho;
  }
  // (#354, ent) entrainment at the boundary layer's top (Lock et al. 2000): w_e = A (w_m^3 + V_sc^3) / (z_i g dtheta_v / theta_v), A 0.23, the
  // inversion's jump dtheta_v between the top layer and the one above (at least 0.5 K); as an exchange across that interface, rho w_e;
  // the surface-driven K vanishes at the top, so the layer deepened only by the profile's own spread and stayed under its condensation level
#ifdef LOCKCU
  // (#514, compiled only when on) Lock et al. (2000)'s cumulus-capped types (their III, V, VI): the surface-driven eddies fill the subcloud
  // layer (lcl), and no entrainment closes it at cloud base, where the cumulus mass flux carries the cloud layer (the plumes, #353); taken at
  // the layer at cloud base with the jump's 0.5 K floor, Lock's w_e = A w_m^3 / (z_i g dtheta_v / theta_v) entrained the free air into the hot
  // land's boundary layer as into a deck's: northern Australia's December-February rain 1.0-1.4 mm/day with it, 5.0 without (GPCP 5.3)
  if (cu) (void)0; else
#endif
  if (ent > 0 && kt - 1 >= k0 - 1 && kt >= 1) {
    const real qa = q ? q[(size_t)(kt - 1) * N + i] : (real)0, qt_ = q ? q[(size_t)kt * N + i] : (real)0;
    const real dtv = fmax((real)0.5, th[kt - 1] * (1 + (real)0.61 * qa) - th[kt] * (1 + (real)0.61 * qt_));
    const real we = ent * (wm * wm * wm + fsc * vsc * vsc * vsc) / (fmax(hb, (real)50) * grav * dtv / (th[kt] * (1 + (real)0.61 * qt_)));
    const real rho = pe[kt] / (rd * (real)0.5 * (th[kt - 1] * pib[kt - 1] + th[kt] * pib[kt]) / cp);
    if (kt - 1 >= k0) c[kt - 1] += rho * fmin(we, (real)0.05);
  }
  // inv (#405): an inversion inside a zone layer, reconstructed (Grenier & Bretherton 2001): the lowest zone layer ki at least 1 K warmer than
  // the one below holds boundary-layer air (the layer below's) under free air (the layer above's vapor; its theta what makes up the mean), the
  // boundary layer's share phi from the vapor, so the inversion sits at zi = its bottom + phi of its depth. The eddies do not mix across it:
  // the boundary layer takes in free air at Lock et al. (2000)'s rate w_e = inv (w*^3 + V_sc^3) / (zi g dtheta_v / theta_v) with that jump,
  // its heat and vapor moved from ki into the layer below. Mixed between layer means, DYCOMS-II's deck exchanged with a layer that was
  // half its own air (4.4-4.8 g/kg) and its water grew 6-fold where the LES's entrainment of 7.5 g/kg drier air held it (#394)
  int ki = -1; real phi_ = 0, thf_ = 0, qf_ = 0, zi_ = 0;
  if (inv > 0 && q) {
    for (int k = bot - 1; k > k0; k--) {
      if (th[k] - th[k + 1] > 1 && th[k - 1] >= th[k]) { ki = k; break; }
    }
    if (ki > 0) {
      const real qb = q[(size_t)(ki + 1) * N + i], qk = q[(size_t)ki * N + i];
      qf_ = q[(size_t)(ki - 1) * N + i];
      phi_ = qb - qf_ > (real)1e-4 ? fmin((real)0.95, fmax((real)0, (qk - qf_) / (qb - qf_))) : (real)0;
      thf_ = (th[ki] - phi_ * th[ki + 1]) / (1 - phi_);
      zi_ = zi[ki + 1] + phi_ * (zi[ki] - zi[ki + 1]);
      if (!(thf_ > th[ki + 1] + (real)0.5) || !(phi_ > 0)) ki = -1;
      else c[ki] = 0;                                           // (no eddy mixing across the inversion)
    }
  }
  for (int k = 0; k < L; k++) cx[(size_t)k * N + i] = c[k];
  // implicit diffusion over the zone: (mu_k + dt (c_k + c_k-1)) x_k' - dt c_k x_k+1' - dt c_k-1 x_k-1' = mu_k x_k
  real E0 = 0;
  for (int k = 0; k < L; k++) E0 += mu[k] * pib[k] * th[k];
  for (int f = 0; f < 3; f++) {
    real* X = f == 0 ? theta : f == 1 ? q : cw;
    if (!X) continue;
    real a[LMAX], bb[LMAX], cc[LMAX], d[LMAX];
    for (int k = k0; k <= bot; k++) {
      const real up = k > k0 ? c[k - 1] : (real)0, dn = k < bot ? c[k] : (real)0;
      a[k] = -dt * up; cc[k] = -dt * dn; bb[k] = mu[k] + dt * (up + dn); d[k] = mu[k] * X[(size_t)k * N + i];
    }
    // cg (#414): Holtslag & Boville (1993)'s non-local transport, the counter-gradient term of the K-profile this mixing follows (CAM3/4's
    // boundary layer): in a convective boundary layer the surface's thermals carry heat and vapor to its top whatever the local gradient,
    // flux -K (dX/dz - gamma), gamma = 8.5 (w'X')_0 / (w_m h); with the local term alone the surface's vapor flux needed a gradient, and the
    // decks' layers fell ~1.6 g/kg from the surface to the boundary layer's top, under their condensation level (rho K gamma across each
    // interface below h, explicit, in flux form: what leaves the layer below arrives in the one above)
    if (cg > 0 && B > 0 && f < 2 && hb > z[bot]) {
      const real fx0 = f == 0 ? H / (rhob * cp) * th[bot] / Tb : E / rhob;
      const real gam = cg * (real)8.5 * fx0 / (wm * hb);
      for (int k = k0; k < bot; k++) if (kl[k] > 0) { const real F = dt * kl[k] * gam; d[k] += F; d[k + 1] -= F; }
    }
    for (int k = k0 + 1; k <= bot; k++) { const real m = a[k] / bb[k - 1]; bb[k] -= m * cc[k - 1]; d[k] -= m * d[k - 1]; }
    real xn[LMAX];
    xn[bot] = d[bot] / bb[bot];
    for (int k = bot - 1; k >= k0; k--) xn[k] = (d[k] - cc[k] * xn[k + 1]) / bb[k];
    for (int k = k0; k <= bot; k++) { X[(size_t)k * N + i] = f == 0 ? xn[k] : fmax((real)0, xn[k]); if (f == 0) th[k] = xn[k]; }
  }
  if (ki > 0) {
    const real qb = q[(size_t)(ki + 1) * N + i], tb = th[ki + 1];
    const real tvb = tb * (1 + (real)0.61 * qb), tvf = thf_ * (1 + (real)0.61 * qf_);
    const real db = grav * fmax((real)0.5, tvf - tvb) / tvb;
    real v3 = B > 0 ? B * zi_ : (real)0;                       // (w*^3 over the boundary layer up to zi)
    if (qrk) {                                                 // (V_sc^3 from the boundary layer's top layer's radiative cooling)
      const real dF = fmax((real)0, -qrk[(size_t)(ki + 1) * N + i]);
      const real rt = pe[ki + 2] / (rd * tb * pib[ki + 1] / cp);
      v3 += grav / tb * dF / (rt * cp) * zi_;
    }
    const real we = fmin((real)0.02, inv * v3 / (fmax(zi_, (real)50) * db));
    const real rho = pe[ki + 1] / (rd * th[ki] * pib[ki] / cp);
    const real me = fmin(rho * we * dt, (1 - phi_) * mu[ki]);
    const real dT = me * (thf_ - tb), dQ = me * (qf_ - qb);
    th[ki + 1] += dT / mu[ki + 1]; th[ki] -= dT / mu[ki];
    theta[(size_t)(ki + 1) * N + i] = th[ki + 1]; theta[(size_t)ki * N + i] = th[ki];
    q[(size_t)(ki + 1) * N + i] = fmax((real)0, qb + dQ / mu[ki + 1]); q[(size_t)ki * N + i] = fmax((real)0, q[(size_t)ki * N + i] - dQ / mu[ki]);
  }
  real E1 = 0, W = 0;
  for (int k = 0; k < L; k++) { E1 += mu[k] * pib[k] * th[k]; if (k >= k0) W += mu[k] * pib[k]; }
  const real dth = W > 0 ? (E0 - E1) / W : (real)0;
  for (int k = k0; k <= bot; k++) theta[(size_t)k * N + i] = th[k] + dth;
}

// (#586, dsc) Decoupled cloud layers' own mixing (Lock et al. 2000's types II and IV): a liquid cloud layer above the surface-driven boundary
// layer cools from its top, and that stirs it and takes in the air above, wherever it lies. hyb_mix does this only for the boundary layer's top
// layer inside the zone, so the trades' cumulus-fed sheets just above the zone (#584) got neither. For every layer j holding liquid cloud (cover f
// > 0.02), its base above hbl (or the zone's top layer, whose upper interface hyb_mix leaves closed): the in-cloud cooling dF = -qrk / max(f, 0.1), at
// most 100 W/m^2 (#355's); a parcel of its air at theta_l, cooled by dF / (rho cp V), sinks through the layers below while it is the denser; over that
// depth z_ml V^3 = g / theta dF / (rho cp) z_ml and K = 0.85 kappa V z^2 / z_ml (1 - z / z_ml)^(1/2); at its top w_e = dsc V^3 / (z_ml g dtheta_v / theta_v),
// Lock's A 0.23; both times f (#500). Theta, vapor and cloud water, implicit and conserved, between the layers holding more than `thin` kg/m^2
// (the floored ones between them are passed over); the column's enthalpy kept over the layers mixed. The winds are not mixed here
extern "C" __global__ void hyb_dsc(int N, int L, int n, real grav, real cp, real kappa, real p0, real rd, real dt, real thin, real dsc,
                                   const real* h, real* theta, real* q, real* cw, const real* hbl, const real* qrk, const real* cov, real* wes) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  real mu[LMAX], th[LMAX], pib[LMAX], zi[LMAX + 1], pe[LMAX + 1], tv[LMAX], c[LMAX];
  int t[LMAX], m = 0;                                                       // (the layers with mass, from the top)
  pe[0] = 0;
  for (int k = 0; k < L; k++) { mu[k] = h[(size_t)k * N + i]; th[k] = theta[(size_t)k * N + i]; pe[k + 1] = pe[k] + grav * mu[k]; }
  hyb_exner(L, mu, grav, cp, kappa, p0, pib);
  zi[L] = 0;
  for (int k = L - 1; k >= 0; k--) {
    const real T = th[k] * pib[k] / cp;
    zi[k] = zi[k + 1] + (pe[k] > 0 ? rd * T / grav * log(pe[k + 1] / pe[k]) : rd * T / grav * (real)10);
    tv[k] = th[k] * (1 + (real)0.61 * q[(size_t)k * N + i]);
  }
  for (int k = 0; k < L; k++) if (mu[k] > thin) { t[m] = k; c[m] = 0; m++; }
  bool any = false; real wmax = 0;
  for (int a = 1; a < m; a++) {
    const int j = t[a];
    const real f = cov[(size_t)j * N + i], liq = cov[(size_t)(3 * L + 3 + j) * N + i], cool = -qrk[(size_t)j * N + i];
    const bool own = zi[j + 1] > hbl[i];
    if (!(f > (real)0.02) || !(liq > (real)0.5) || !(cool > 0) || !(own || j == L - n)) continue;
    const real dF = fmin((real)100, cool / fmax(f, (real)0.1)), fs = fmin((real)1, f);
    const real rho = (real)0.5 * (pe[j] + pe[j + 1]) / (rd * th[j] * pib[j] / cp), w3 = grav / th[j] * dF / (rho * cp);   // (V^3 / z_ml)
    const real qv = q[(size_t)j * N + i], ql = cw[(size_t)j * N + i] / fmax(f, (real)0.1);
    if (own) {
      const real V0 = cbrt(w3 * (zi[j] - zi[j + 1]));
      const real tp = (th[j] - (real)2.5e6 * ql / pib[j]) * (1 + (real)0.61 * (qv + ql)) - dF / (rho * cp * V0);
      int b = a;
      while (b + 1 < m && tp < tv[t[b + 1]]) b++;
      const real zb = zi[t[b] + 1], zml = zi[j] - zb, V = cbrt(w3 * zml);
      for (int e = a; e < b; e++) {                                         // (the interface between t[e] and t[e + 1])
        const real zz = zi[t[e] + 1] - zb, K = (real)0.85 * (real)0.4 * V * zz * zz / zml * sqrt(fmax((real)0, 1 - zz / zml));
        c[e] += fs * rho * rho * K / ((real)0.5 * (mu[t[e]] + mu[t[e + 1]]));
      }
    }
    const real dtv = fmax((real)0.5, tv[t[a - 1]] - tv[j]), we = fmin((real)0.05, dsc * w3 * th[j] / (grav * dtv));
    c[a - 1] += fs * rho * we; wmax = fmax(wmax, fs * we); any = true;
  }
  if (wes) wes[i] = wmax;
  if (!any) return;
  c[m - 1] = 0;
  real E0 = 0, E1 = 0, W = 0;
  for (int a = 0; a < m; a++) E0 += mu[t[a]] * pib[t[a]] * th[t[a]];
  for (int v = 0; v < 3; v++) {
    real* X = v == 0 ? theta : v == 1 ? q : cw;
    real bb[LMAX], d[LMAX];
    for (int a = 0; a < m; a++) {
      const real up = a > 0 ? dt * c[a - 1] : (real)0;
      bb[a] = mu[t[a]] + up + dt * c[a]; d[a] = mu[t[a]] * X[(size_t)t[a] * N + i];
      if (a > 0) { const real r = up / bb[a - 1]; bb[a] -= r * up; d[a] += r * d[a - 1]; }
    }
    real x = 0;
    for (int a = m - 1; a >= 0; a--) {
      x = (d[a] + dt * c[a] * x) / bb[a];
      if (c[a] > 0 || (a > 0 && c[a - 1] > 0)) { X[(size_t)t[a] * N + i] = x; if (v == 0) th[t[a]] = x; }
    }
  }
  for (int a = 0; a < m; a++) { const real y = mu[t[a]] * pib[t[a]]; E1 += y * th[t[a]]; if (c[a] > 0 || (a > 0 && c[a - 1] > 0)) W += y; }
  for (int a = 0; a < m; a++) if (c[a] > 0 || (a > 0 && c[a - 1] > 0)) theta[(size_t)t[a] * N + i] = th[t[a]] + (E0 - E1) / W;
}

// The winds' eddy diffusion on the edges with the cells' exchange coefficients (their mean), implicit, momentum conserving; the kinetic
// energy it removes to diss (J/m^2 at the edge, booked as heat by vmix_heat)
extern "C" __global__ void hyb_mix_u(int N, int E, int L, int n, real dt, const real* h, const real* cx, const int* eI, const int* eJ,
                                     real* u, real* diss) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= E) return;
  const int k0 = L - n, bot = L - 1;
  real a[LMAX], bb[LMAX], cc[LMAX], d[LMAX], he[LMAX], c[LMAX];
  real k0e = 0;
  for (int k = k0; k <= bot; k++) {
    he[k] = (real)0.5 * (h[(size_t)k * N + eI[e]] + h[(size_t)k * N + eJ[e]]);
    c[k] = (real)0.5 * (cx[(size_t)k * N + eI[e]] + cx[(size_t)k * N + eJ[e]]);
    const real uk = u[(size_t)k * E + e];
    k0e += he[k] * uk * uk;
  }
  for (int k = k0; k <= bot; k++) {
    const real up = k > k0 ? c[k - 1] : (real)0, dn = k < bot ? c[k] : (real)0;
    a[k] = -dt * up; cc[k] = -dt * dn; bb[k] = he[k] + dt * (up + dn); d[k] = he[k] * u[(size_t)k * E + e];
  }
  for (int k = k0 + 1; k <= bot; k++) { const real m = a[k] / bb[k - 1]; bb[k] -= m * cc[k - 1]; d[k] -= m * d[k - 1]; }
  real un[LMAX];
  un[bot] = d[bot] / bb[bot];
  for (int k = bot - 1; k >= k0; k--) un[k] = (d[k] - cc[k] * un[k + 1]) / bb[k];
  real k1e = 0;
  for (int k = k0; k <= bot; k++) { u[(size_t)k * E + e] = un[k]; k1e += he[k] * un[k] * un[k]; }
  diss[e] = (real)0.5 * (k0e - k1e);
}
