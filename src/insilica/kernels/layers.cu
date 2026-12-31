// Stacked-layer shallow water with a split-explicit fast mode (SPEC section 3, decisions #24-#27).
//
// Layers k = 0 (top) .. L-1 (bottom), Boussinesq, thickness h_k, normal wind u_k. The Montgomery potential of
// layer k is M_k = g eta + M'_k, with eta = b + sum_j h_j the free surface and
//   M'_0 = 0,  M'_k = M'_{k-1} + g'_{k-1} z_k,   z_k = b + sum_{j>=k} h_j (the top of layer k),
// g'_{k-1} the reduced gravity across the interface between layers k-1 and k. The g eta part drives the fast
// external mode, sub-stepped at its true speed; everything else is slow (time-split RK3, Wicker & Skamarock
// 2002, as MPAS-Atmosphere). Thicknesses stay the prognostic truth: eta is diagnosed from them.
//
// Layer-major arrays x[k * n + i]. Kernels that need the whole column loop over layers in one thread
// (LMAX layers at most); the others take the layer from blockIdx.y.

typedef REAL real;
#define LMAX 32
// Division by a fixed grid quantity (cell area, edge spacing, vertex area): mixed precision passes its stored reciprocal
// and multiplies, one 64-bit operation for a division's many (#106); the 64-bit reference divides as before.
#if defined(MIXED)
#define DIVBY(x, r) ((x) * (r))
#else
#define DIVBY(x, r) ((x) / (r))
#endif
#if defined(MIXED)
typedef float fast;                                  // (SPEC #106: lay_slow's PV flux from 32-bit stored neighbour data)
#else
typedef real fast;
#endif

#define LOOP1(i, n) const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= (n)) return;
#define LOOP(i, n) const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= (n)) return; const int l = blockIdx.y;

// The free surface eta = b + sum_k h_k (summed bottom up), and the column's barotropic wind
// ubar = sum_k h_e,k u_k / H_e on edges (h_e,k the mean of the edge's two cells).
extern "C" __global__ void lay_eta(int N, int L, const real* h, const real* b, real* eta) {
  LOOP1(i, N)
  real z = b[i];
  for (int k = L - 1; k >= 0; k--) z += h[(size_t)k * N + i];
  eta[i] = z;
}

// A layer's thickness at an edge (decision #97): the mean of its two cells; where a rising sea floor has squeezed it below `shelf` on one side,
// the thinner: the rest of the thick side's water faces the floor's step, and cannot cross.
__device__ __forceinline__ real edge_h(real a, real b, real shelf) {
  const real m = a < b ? a : b;
  return shelf > 0 && m < shelf ? m : (real)0.5 * (a + b);
}

// (V2-6d, #174) Which layers count as squeezed (ob = 1): layer k of cell i rests on the sea floor (every layer below it within
// twice its floor), or it and the layer below are both emptied to within twice the floor (a stack of empty layers, as on a shelf
// whose water is all in the abyss), so the squeezed-layer handling (#97) never reaches a thin mixed layer over water below.
// ob NULL (off): every thin layer counts as squeezed, as before.
extern "C" __global__ void lay_onbed(int N, int L, const real* h, real floor_, real* ob) {
  LOOP1(i, N)
  real below = 0;
  for (int k = L - 1; k >= 0; k--) {
    const bool stack = k + 1 < L && h[(size_t)k * N + i] < 2 * floor_ && h[(size_t)(k + 1) * N + i] < 2 * floor_;
    ob[(size_t)k * N + i] = below <= (L - 1 - k) * 2 * floor_ || stack ? (real)1 : (real)0;
    below += h[(size_t)k * N + i];
  }
}
__device__ __forceinline__ real shelf_at(const real* ob, int N, int k, int i, int j, real shelf) {
  return !ob || ob[(size_t)k * N + i] > 0 || ob[(size_t)k * N + j] > 0 ? shelf : (real)0;
}

extern "C" __global__ void lay_ubar(int N, int E, int L, const real* h, const real* u, const int* eI, const int* eJ, real shelf, real* ubar,
                                    const real* ob) {
  LOOP1(e, E)
  real H = 0, U = 0;
  for (int k = 0; k < L; k++) {
    const real he = edge_h(h[(size_t)k * N + eI[e]], h[(size_t)k * N + eJ[e]], shelf_at(ob, N, k, eI[e], eJ[e], shelf));
    H += he;
    U += he * u[(size_t)k * E + e];
  }
  ubar[e] = U / H;
}

// Slow Bernoulli function B_k = M'_k + K_k at cells (the g eta part is the fast mode's).
// sig (V2-6d, #166; else NULL): each layer's own buoyancy sigma_k = g (rho_k - rho_0) / rho_0 per cell, from its T and S.
// Hydrostatic pressure in layer k at height z: p / rho_0 = g (eta - z) + P_k + sigma_k (z_k - z), P_k = sum_{m<k} sigma_m h_m
// at its top z_k. Its layer-mean horizontal force is -grad M_k + zm_k grad sigma_k (Ripa 1993; the ocean's form of the
// air's -grad M + pibar grad theta), M_k = P_k + sigma_k z_k (the g eta part in the fast mode) and zm_k = z_k - h_k / 2 the
// layer's mid-height (written here for lay_slow). With sigma constant in each layer it is the fixed-g' form above.
// tide (V2-6f, #228; else NULL): the tide-generating potential V (m^2/s^2), the same force grad V on every layer: B_k - V.
extern "C" __global__ void lay_bern(int N, int E, int L, const real* h, const real* u, const real* b, const real* gp,
                                    const int* cellEdge, const real* le, const real* de, const real* areaCell, real* B,
                                    const real* sig, real* zm, const real* tide) {
  LOOP1(i, N)
  real z[LMAX];
  real s = b[i];
  for (int k = L - 1; k >= 0; k--) { s += h[(size_t)k * N + i]; z[k] = s; }
  real Mp = 0, P = 0;
  for (int k = 0; k < L; k++) {
    if (sig) {
      const real sk = sig[(size_t)k * N + i], hk = h[(size_t)k * N + i];
      Mp = P + sk * z[k];
      P += sk * hk;
      zm[(size_t)k * N + i] = z[k] - (real)0.5 * hk;
    } else if (k > 0) Mp += gp[k - 1] * z[k];
    const real* ul = u + (size_t)k * E;
    real ke = 0;
    for (int m = 0; m < 6; m++) {
      const int e = cellEdge[i * 6 + m];
      if (e < 0) break;
      ke += le[e] * de[e] * (real)0.25 * ul[e] * ul[e];
    }
    real Bk = Mp + ke / areaCell[i];
    if (tide) Bk -= tide[i];
    B[(size_t)k * N + i] = Bk;
  }
}

// Air layers (decision #32): h_k is the layer's mass per area (kg/m^2), theta_k its mean potential temperature.
// Hydrostatics from p = 0 at the top: interface pressures p_k (bottom of layer k) = g sum_{j<=k} h_j; Exner
// pi(p) = cp (p/p0)^kappa. Montgomery potential M = theta pi + Phi: M_{L-1} = g b + theta_{L-1} pi(p_s) and
// M_k = M_{k+1} + (theta_k - theta_{k+1}) pi(p_k) (Hsu & Arakawa). The pressure force in a layer is
// -grad M_k + pibar_k grad theta_k (pibar_k the layer's mass-mean Exner function; the second term is in
// lay_slow). The fast substeps take the linear part Phi_k = sum_{m>=k} S_m P_m of every layer's M (air_stiff; P_m the mass
// above interface m), so B_k = M_k - Phi_k + K_k (decision #55).
extern "C" __global__ void air_bern(int N, int E, int L, const real* h, const real* u, const real* theta, const real* b,
                                    real grav, real cp, real kappa, real p0, const real* S, const int* cellEdge, const real* le,
                                    const real* de, const real* areaCell, real* B, real* pibar, int nh, int pz,
                                    real rT0, real rgam, real rps, real* thg) {
  LOOP1(i, N)
  // one pow per interface: x_k = (p_k / p0)^kappa; then pi_k = cp x_k and p^(kappa+1) / p0^kappa = p x
  real xb[LMAX], pbk[LMAX];
  real p = 0, mu = 0, xt = 0;
  for (int k = 0; k < L; k++) {
    const real hk = h[(size_t)k * N + i];
    const real pt = p;
    p = p + grav * hk;
    mu += hk;
    const real x = pow(p / p0, kappa);
    xb[k] = x; pbk[k] = p;
    // mass-mean Exner over [pt, p]: cp (p x_p - pt x_pt) / ((kappa+1)(p - pt))
    pibar[(size_t)k * N + i] = cp * (p * x - pt * xt) / ((kappa + 1) * (p - pt));
    xt = x;
  }
  real M = grav * b[i] + theta[(size_t)(L - 1) * N + i] * cp * xb[L - 1];
  real Mk[LMAX];
  Mk[L - 1] = M;
  int k1 = L - 2;
  if (nh > 0) {
    // (H1, #349) the terrain-following layers: their air's theta varies through each (the layers sit at different heights over the
    // ground), so the hydrostatic height is integrated with theta linear in Exner between the interfaces (each the mean of the layers
    // beside it; the ground's and the zone top's the layer's own), and the force taken at the layer's mass-mean Exner pibar:
    // -grad Phi_m - theta grad pibar, as -grad M_k + pibar grad theta with M_k = Phi_m + theta_k pibar_k. The theta layer just above
    // the zone too: its lower edge is the zone's top, not an isentrope, so its air spans theta from there to its upper edge
    real Phi = grav * b[i];
    const int kl = L - nh - 1 >= 1 ? L - nh - 1 : L - nh;           // (the lowest layer done so: the transition layer where one is above it)
    for (int k = L - 1; k >= kl; k--) {
      const real tk = theta[(size_t)k * N + i];
      const real tb = k == L - 1 ? tk : (real)0.5 * (tk + theta[(size_t)(k + 1) * N + i]);
      const real tt = k == 0 ? tk : (real)0.5 * (tk + theta[(size_t)(k - 1) * N + i]);
      const real pib = cp * xb[k], pit = k > 0 ? cp * xb[k - 1] : (real)0, pim = pibar[(size_t)k * N + i];
      const real Pm = Phi + (real)0.5 * (tb + tk) * (pib - pim);
      Mk[k] = Pm + tk * pim;
      Phi = Pm + (real)0.5 * (tk + tt) * (pim - pit);
    }
    if (thg) for (int k = 0; k < L; k++) thg[(size_t)k * N + i] = theta[(size_t)k * N + i];
    if (rT0 > 0 && thg) {
      // (#352) a reference atmosphere's force subtracted: theta_ref(p) = T0 (p / ps)^gam (p0 / p)^kappa (a troposphere of constant lapse,
      // gam = R lapse / g), each layer's mass mean over its own pressures in this column, through the same hydrostatics: its exact force is
      // nil, so what the layers' discrete form makes of it over steep ground (the terrain-following layers' error) is taken off; the
      // force is then -grad (M - M_ref) + pibar grad (theta - theta_ref) (thg, for lay_slow's term)
      const real a1 = rgam - kappa + 1, Cr = rT0 * pow(p0, kappa) / pow(rps, rgam);
      real tr[LMAX];
      for (int k = kl - 1 >= 0 ? kl - 1 : kl; k < L; k++) {
        const real pt = k > 0 ? pbk[k - 1] : (real)0, pb = pbk[k];
        tr[k] = pb > pt ? Cr * (pow(pb, a1) - pow(pt, a1)) / (a1 * (pb - pt)) : Cr * pow(pb, a1 - 1);
      }
      real Pr = grav * b[i];
      for (int k = L - 1; k >= kl; k--) {
        const real tk = tr[k];
        const real tb = k == L - 1 ? tk : (real)0.5 * (tk + tr[k + 1]);
        const real tt = k == 0 ? tk : (real)0.5 * (tk + tr[k - 1]);
        const real pib = cp * xb[k], pit = k > 0 ? cp * xb[k - 1] : (real)0, pim = pibar[(size_t)k * N + i];
        const real Pm = Pr + (real)0.5 * (tb + tk) * (pib - pim);
        // (and its exact force put back: its height at the layer's mid pressure p_m (where Exner is pibar) from the column's own ground
        // and surface pressure, g b + R T0 / (gam ps0^gam) (p_s^gam - p_m^gam), and its theta there; exact for any surface pressure)
        const real pm_ = p0 * pow(pim / cp, (real)1 / kappa), ps_ = pbk[L - 1];
        const real Pe = grav * b[i] + cp * kappa * rT0 / (rgam * pow(rps, rgam)) * (pow(ps_, rgam) - pow(pm_, rgam));
        const real te = Cr * pow(pm_, rgam - kappa);
        Mk[k] += -(Pm + tk * pim) + (Pe + te * pim);
        Pr = Pm + (real)0.5 * (tk + tt) * (pim - pit);
        thg[(size_t)k * N + i] = theta[(size_t)k * N + i] - tk + te;
      }
    }
    // (#349) their pressure force is hyb_pgf's, on pressure surfaces: here only the fast mode's linear part stays in B (M 0, pibar 0)
    if (pz) for (int k = kl; k < L; k++) { Mk[k] = 0; pibar[(size_t)k * N + i] = 0; }
    // the theta layers above from there: Montgomery's at the lowest one's bottom, then as before
    const int kz = kl - 1;
    if (kz >= 0) M = Phi + theta[(size_t)kz * N + i] * cp * xb[kz];
    if (kz >= 0) Mk[kz] = M;
    k1 = kz - 1;
  }
  for (int k = k1; k >= 0; k--) {
    M = M + (theta[(size_t)k * N + i] - theta[(size_t)(k + 1) * N + i]) * cp * xb[k];
    Mk[k] = M;
  }
  real P[LMAX], Phi[LMAX];
  real a = 0;
  for (int k = 0; k < L; k++) { a += h[(size_t)k * N + i]; P[k] = a; }
  real ph = 0;
  for (int k = L - 1; k >= 0; k--) { ph += S[(size_t)k * N + i] * P[k]; Phi[k] = ph; }
  for (int k = 0; k < L; k++) {
    const real* ul = u + (size_t)k * E;
    real ke = 0;
    for (int m = 0; m < 6; m++) {
      const int e = cellEdge[i * 6 + m];
      if (e < 0) break;
      ke += le[e] * de[e] * (real)0.25 * ul[e] * ul[e];
    }
    B[(size_t)k * N + i] = Mk[k] - Phi[k] + DIVBY(ke, areaCell[i]);
  }
}

// The air column's linear stiffness for the fast substeps (decision #55): d M_k / d mu_j = sum_{m >= max(k, j)} S_m with
// S_m = (theta_m - theta_m+1) g d pi / dp at interface m (the bottom's term theta_L-1 g d pi / dp at the surface), so the
// linear Montgomery potential is Phi_k = sum_{m >= k} S_m P_m, P_m the mass above interface m. A statically unstable
// interface (theta_m < theta_m+1) contributes nothing (its waves would grow; the slow step keeps that part). Computed from
// the step's starting state and held through its stages.
extern "C" __global__ void air_stiff(int N, int L, const real* h, const real* theta, real grav, real cp, real kappa, real p0,
                                     real* S) {
  LOOP1(i, N)
  real p = 0;
  for (int k = 0; k < L; k++) {
    p += grav * h[(size_t)k * N + i];
    const real dth = theta[(size_t)k * N + i] - (k + 1 < L ? theta[(size_t)(k + 1) * N + i] : (real)0);
    const real dpi = kappa * cp * pow(p / p0, kappa) / p;
    S[(size_t)k * N + i] = dth > 0 ? dth * grav * dpi : (real)0;
  }
}

// ---- Air fast substeps (decision #55): every layer's mass and wind, forward-backward, from t^n over the stage. ----
// mu_k <- mu_k - tau div(h_e,k u_k), h_e,k the stage's edge thickness; then u_k <- u_k + tau (-grad Phi*_k + T_k), with
// Phi* from the forward-weighted masses mu + gamma (mu - mu_prev) (divergence damping of every layer, #28) and T_k the
// stage's full slow tendency T'_k + G. acc sums the winds the mass steps used.
// The mass step of every layer, then the forward-weighted linear potential Phi*, one thread per column (V2-5: one pass).
extern "C" __global__ void af_muphi(int N, int E, int L, const real* hedge, const real* uf, const int* cellEdge, const signed char* cellSign,
                                    const real* le, const real* areaCell, real tau, real* mu, real* mu_prev, real gamma, const real* S,
                                    real* phi) {
  LOOP1(i, N)
  real P[LMAX];
  real a = 0;
  for (int k = 0; k < L; k++) {
    const real* hl = hedge + (size_t)k * E;
    const real* ul = uf + (size_t)k * E;
    const size_t o = (size_t)k * N + i;
    const real m0 = mu[o];
    mu_prev[o] = m0;
    real div = 0;
    for (int m = 0; m < 6; m++) {
      const int e = cellEdge[i * 6 + m];
      if (e < 0) break;
      div += (real)cellSign[i * 6 + m] * le[e] * hl[e] * ul[e];
    }
    const real m1 = m0 - DIVBY(tau * div, areaCell[i]);
    mu[o] = m1;
    a += m1 + gamma * (m1 - m0);
    P[k] = a;
  }
  real ph = 0;
  for (int k = L - 1; k >= 0; k--) { ph += S[(size_t)k * N + i] * P[k]; phi[(size_t)k * N + i] = ph; }
}

extern "C" __global__ void af_u(int N, int E, const real* phi, const real* Tp, const real* G, const int* eI, const int* eJ,
                                const real* de, real tau, real* uf, real* acc, const real* rk) {
  LOOP(e, E)
  const size_t o = (size_t)l * E + e;
  const real v = uf[o];
  acc[o] += v;
  const real* pl = phi + (size_t)l * N;
  if (rk) uf[o] = v + tau * (rk[o] * DIVBY(-(pl[eJ[e]] - pl[eI[e]]), de[e]) + Tp[o] + G[e]);
  else uf[o] = v + tau * (DIVBY(-(pl[eJ[e]] - pl[eI[e]]), de[e]) + Tp[o] + G[e]);
}

// The stage's layer fluxes: the stage's edge thickness times the mean wind of the substeps.
extern "C" __global__ void af_flux(int E, const real* hedge, const real* acc, real inv_n, real* F) {
  LOOP(e, E)
  const size_t o = (size_t)l * E + e;
  F[o] = hedge[o] * acc[o] * inv_n;
}

// The fast mode's coefficient per cell for air (decisions #37, #43): the column's external stiffness, the mass-weighted
// change of the layers' Montgomery potential per unit column mass when every layer's mass changes in proportion (the
// external mode), at fixed theta. The bottom gives R T_s / mu (T_s from the lowest layer holding real air, above twice
// the floor); each interface j below layer j adds (theta_j - theta_j+1) R (p_j / p0)^kappa P_j / mu^2, P_j the mass
// above it. With the bottom term alone (#37) the interfaces' share of the external restoring force stayed in the slow
// step, where RK3 cannot follow a wave turning ~3 radians per step: a 2-dt column-mass mode grew at the pentagons once
// the air was warm. With the full stiffness the barotropic slow forcing holds no external stiffness, and what is left
// in the slow step is second order. Computed from the step's starting state and held through its stages.
extern "C" __global__ void air_gfast(int N, int L, const real* h, const real* theta, real grav, real kappa, real p0, real rgas,
                                     real floor_, real* Gc) {
  LOOP1(i, N)
  real mu = 0;
  for (int k = 0; k < L; k++) mu += h[(size_t)k * N + i];
  int kb = L - 1;
  while (kb > 0 && h[(size_t)kb * N + i] < 2 * floor_) kb--;
  const real Ts = theta[(size_t)kb * N + i] * pow(grav * mu / p0, kappa);
  real gc = rgas * Ts / mu;
  real above = 0;
  for (int j = 0; j < L - 1; j++) {
    above += h[(size_t)j * N + i];
    const real dth = theta[(size_t)j * N + i] - theta[(size_t)(j + 1) * N + i];
    if (dth > 0) gc += dth * rgas * pow(grav * above / p0, kappa) * above / (mu * mu);
  }
  Gc[i] = gc;
}

// Per stage: each edge's layer thickness h_e and potential vorticity q_e (the mean of its two vertices), read by
// lay_slow for every neighbour instead of being recomputed from cells and vertices there: packed with the edge's wind.
extern "C" __global__ void lay_edge_hq(int N, int E, int NV, const real* h, const real* q, const int* eI, const int* eJ,
                                       const int* ev1, const int* ev2, real shelf, const real* u, real* he, fast* pk, const real* ob, real* rk) {
  LOOP(e, E)
  const size_t o = (size_t)l * E + e;
  const real hv = edge_h(h[(size_t)l * N + eI[e]], h[(size_t)l * N + eJ[e]], shelf_at(ob, N, l, eI[e], eJ[e], shelf));
  const real qv = (real)0.5 * (q[(size_t)l * NV + ev1[e]] + q[(size_t)l * NV + ev2[e]]);
  he[o] = hv;
  if (rk) { const real hm = (real)0.5 * (h[(size_t)l * N + eI[e]] + h[(size_t)l * N + eJ[e]]); rk[o] = hm > 0 ? hv / hm : (real)1; }
  fast* pp = pk + ((size_t)e * gridDim.y + l) * 3;   // for lay_slow's gathers: [edge][layer][h_e, u, q_e]
  pp[0] = (fast)hv; pp[1] = (fast)u[o]; pp[2] = (fast)qv;
}

// Slow momentum tendencies T_k = PV flux - grad(B_k) - (r_k + c_k / h_e,k) u_k - nu4 del4 u_k, their thickness-
// weighted column mean G (the barotropic forcing), T'_k = T_k - G, and the stage input's edge thickness H_e and
// barotropic wind. r_k is a drag rate (1/s); c_k a linear stress coefficient (m/s): a stress acting on the layer
// decelerates it in proportion to 1/h, so a layer thinning toward the floor is braked hard (decision #29).
extern "C" __global__ void lay_slow(int N, int E, int L, const fast* pk, const fast* wf, const real* hedge, const real* u, const real* B,
                                    const int* eoeStart, const int* eoe, const int* eI, const int* eJ,
                                    const real* de, const real* drag, const real* stress,
                                    real floor_, real nu4, const real* lap4, const real* theta, const real* pibar,
                                    real dts, real thin, real shelf, real* Tp, real* G, real* He, real* ubs,
                                    const real* sig, const real* zm, const real* ob, real cd_bot, const real* cbot, const real* rk, const real* Fp) {
  LOOP1(e, E)
  real T[LMAX], hev[LMAX], sqk[LMAX];
  real H = 0, U = 0, GT = 0;
  for (int k = 0; k < L; k++) {
    const real* hl = hedge + (size_t)k * E;
    const real* ul = u + (size_t)k * E;
    const real* Bl = B + (size_t)k * N;
    const real he = hl[e];
    // PV flux. Where a layer thins out (an outcrop front), a neighbour's thickness counts for at most `thin` times
    // this edge's own: otherwise a floor-thin vertex's q = (zeta + f) / h_v times a thick neighbour's flux amplifies
    // the Coriolis force on the thin layer by their thickness ratio (decision #38). Smooth layers never reach the cap.
    // Its neighbours' (h_e, u, q_e) come packed together, 32-bit when mixed (V2-5: the sum is bound by 64-bit arithmetic).
    const fast cap = (fast)(thin * he), qf = pk[((size_t)e * L + k) * 3 + 2];
    fast Q = 0;
    for (int m = eoeStart[e]; m < eoeStart[e + 1]; m++) {
      const fast* pp = pk + ((size_t)eoe[m] * L + k) * 3;
      fast h2 = pp[0];
      if (h2 > cap) h2 = cap;
      const fast F2 = h2 * pp[1];
      Q += wf[m] * F2 * (fast)0.5 * (qf + pp[2]);
    }
    // a squeezed layer's interfaces there are the floor's slope, not a pressure force: it fades with the layer, gone at twice the floor, and the
    // floor's step stops the water that is left within hours
    const real shk = shelf_at(ob, N, k, eI[e], eJ[e], shelf);
    const real sq0 = shk > 0 && he < shk ? (he - 2 * floor_ > 0 ? (he - 2 * floor_) / (shk - 2 * floor_) : (real)0) : (real)1;
    // (air, V2-6b: a layer squeezed against the ground keeps its own forces here and takes its neighbours' below)
    const real sq = theta ? (real)1 : sq0;
    sqk[k] = sq0;
    // (V2-7, #253, flux_force: rk given) rr, the flux's edge thickness (the thinner side's below shelf) over the mean of the two cells,
    // which the kinetic energy is measured with, on the conservative forces (the PV flux, grad B, pibar grad theta; and the fast
    // substeps' grad phi): their work is then the energy the flux converts. Without it a thin layer's edge gained kinetic energy at the
    // mean's rate for the thinner side's conversion: earth8 made ~0.5 W/m^2 of energy so. 1 unless flux_force
    const real rr = rk ? rk[(size_t)k * E + e] : (real)1;
    real d = rk ? rr * (Q - DIVBY(sq * (Bl[eJ[e]] - Bl[eI[e]]), de[e])) - (drag[k] + (1 - sq) / (real)21600) * ul[e]
                : Q - DIVBY(sq * (Bl[eJ[e]] - Bl[eI[e]]), de[e]) - (drag[k] + (1 - sq) / (real)21600) * ul[e];
    if (Fp) d += rr * Fp[(size_t)k * E + e];          // (H1, #349) the terrain-following layers' pressure force on pressure surfaces
    real ck = stress[k];
    if (k == L - 1 && (cd_bot > 0 || cbot)) {
      // (V2-6f, #228, with tides) the bottom layer's quadratic stress cd |u| (|u| from its normal and TRiSK tangential
      // components) and the internal tide's drag (cbot, m/s per edge; Jayne & St Laurent 2001)
      if (cd_bot > 0) {
        fast vt = 0;
        for (int m = eoeStart[e]; m < eoeStart[e + 1]; m++) vt += wf[m] * pk[((size_t)eoe[m] * L + k) * 3 + 1];
        ck += cd_bot * sqrt(ul[e] * ul[e] + (real)vt * (real)vt);
      }
      if (cbot) ck += cbot[e];
    }
    if (ck != 0) {
      // exact exponential decay over the stage (rate r = c / h): the effective rate (1 - e^(-r dts)) / dts is r for
      // weak friction and never exceeds 1/dts, so a nearly massless layer is stopped, not overshot (decision #36)
      const real r = ck / (he > floor_ ? he : floor_);
      d = d - ((r * dts > (real)1e-8) ? (1 - exp(-r * dts)) / dts : r) * ul[e];
    }
    if (theta) {                       // air: + pibar grad(theta), the pressure force of theta varying in a layer
      const real* tl = theta + (size_t)k * N;
      const real* pl = pibar + (size_t)k * N;
      if (rk) d = d + rr * DIVBY((real)0.5 * (pl[eI[e]] + pl[eJ[e]]) * (tl[eJ[e]] - tl[eI[e]]), de[e]);
      else d = d + DIVBY((real)0.5 * (pl[eI[e]] + pl[eJ[e]]) * (tl[eJ[e]] - tl[eI[e]]), de[e]);
    }
    if (sig) {                         // ocean (#166): + zm grad(sigma), the pressure force of the density varying in a layer
      const real* sl = sig + (size_t)k * N;
      const real* zl = zm + (size_t)k * N;
      d = d + sq * DIVBY((real)0.5 * (zl[eI[e]] + zl[eJ[e]]) * (sl[eJ[e]] - sl[eI[e]]), de[e]);
    }
    if (nu4 != 0) d = d - nu4 * lap4[(size_t)k * E + e];
    T[k] = d;
    hev[k] = he;
    H += he;
    U += he * ul[e];
  }
  // Air squeezed against the ground over terrain (V2-6b): an emptied layer's own pressure force there is meaningless, while the column's
  // barotropic force (the surface pressure's gradient, g times the ground's slope) reaches every layer alike and is balanced only in
  // the layers with mass. The scrap of air is embedded in its neighbours and feels their pressure gradient: its slow tendency
  // blends to the thickness-weighted tendency of the nearest unsqueezed layers above and below, all the way at twice the floor.
  // (V2-7, #253: not with flux_force. The blend drives the thin layer's wind with forces its own mass flux does not convert: on
  // earth8, where 30% of the cumulus layer's and 13% of the cloud layer's edges are this thin, it made ~1.2 W/m^2 of energy; the
  // thinner side's thickness over the mean, rr, scales the layer's own forces down there instead)
  if (theta && shelf > 0 && !rk) {
    real Tn[LMAX];
    for (int k = 0; k < L; k++) {
      Tn[k] = T[k];
      if (sqk[k] >= 1) continue;
      real w = 0, s = 0;
      for (int j = k - 1; j >= 0; j--) if (sqk[j] >= 1) { w += hev[j]; s += hev[j] * T[j]; break; }
      for (int j = k + 1; j < L; j++) if (sqk[j] >= 1) { w += hev[j]; s += hev[j] * T[j]; break; }
      if (w > 0) Tn[k] = sqk[k] * T[k] + (1 - sqk[k]) * s / w;
    }
    for (int k = 0; k < L; k++) T[k] = Tn[k];
  }
  for (int k = 0; k < L; k++) GT += hev[k] * T[k];
  const real g = GT / H;
  for (int k = 0; k < L; k++) Tp[(size_t)k * E + e] = T[k] - g;
  G[e] = g;
  He[e] = H;
  ubs[e] = U / H;
}

// Fast mode, forward-backward: eta <- eta - tau div(H_e ubar); then ubar <- ubar + tau (-g grad eta* + G), with
// eta* = eta + gamma (eta - eta_prev) the forward-weighted surface: divergence damping (Skamarock & Klemp 1992;
// MPAS-Atmosphere, WRF; decision #28), which damps the fast divergent waves and leaves rotational flow untouched.
// acc sums the ubar values the eta steps used: their mean is the stage's barotropic transport velocity, so layer
// thicknesses sum to the sub-stepped surface.
extern "C" __global__ void bt_eta(int N, const real* He, const real* ub, const int* cellEdge, const signed char* cellSign,
                                  const real* le, const real* areaCell, real tau, real* eta, real* eta_prev) {
  LOOP1(i, N)
  eta_prev[i] = eta[i];
  real div = 0;
  for (int m = 0; m < 6; m++) {
    const int e = cellEdge[i * 6 + m];
    if (e < 0) break;
    div += (real)cellSign[i * 6 + m] * le[e] * He[e] * ub[e];
  }
  eta[i] = eta[i] - DIVBY(tau * div, areaCell[i]);
}

extern "C" __global__ void bt_u(int E, const real* eta, const real* eta_prev, real gamma, const real* G, const int* eI,
                                const int* eJ, const real* de, const real* Gc, real tau, real* ub, real* acc) {
  LOOP1(e, E)
  const real v = ub[e];
  acc[e] += v;
  const int i = eI[e], j = eJ[e];
  const real ej = Gc[j] * (eta[j] + gamma * (eta[j] - eta_prev[j]));
  const real ei = Gc[i] * (eta[i] + gamma * (eta[i] - eta_prev[i]));
  ub[e] = v + tau * (DIVBY(-(ej - ei), de[e]) + G[e]);
}

// Layer thickness fluxes for the stage: each layer's baroclinic flux plus its share of the barotropic transport,
// F_k = h_e,k (u_k - ubar*) + h_e,k ubar_avg, so sum_k F_k = H_e ubar_avg, the transport the fast mode moved.
extern "C" __global__ void lay_flux(int N, int E, const real* h, const real* u, const real* ubs, const real* acc, real inv_n,
                                    const int* eI, const int* eJ, real shelf, real* F, const real* ob) {
  LOOP(e, E)
  const real he = edge_h(h[(size_t)l * N + eI[e]], h[(size_t)l * N + eJ[e]], shelf_at(ob, N, l, eI[e], eJ[e], shelf));
  F[(size_t)l * E + e] = he * (u[(size_t)l * E + e] - ubs[e]) + he * (acc[e] * inv_n);
}

// Thickness floor (#26): a layer may send out at most what it holds above the floor at the step's start, so no
// layer drops below the floor in any stage. Limiting fluxes adds no mass.
extern "C" __global__ void lay_scale(int N, int E, const real* h0, const real* F, const int* cellEdgeAsc, const int* eI,
                                     const real* le, const real* areaCell, real dts, real floor_, real* scale) {
  LOOP(i, N)
  const real* Fl = F + (size_t)l * E;
  real out = 0;
  for (int m = 0; m < 6; m++) {
    const int e = cellEdgeAsc[i * 6 + m];
    if (e < 0) break;
    const real f = Fl[e] * le[e] * dts;
    if (eI[e] == i) { if (f > 0) out += f; }
    else if (!(f > 0)) out -= f;
  }
  const real avail = h0[(size_t)l * N + i] - floor_;
  const real cap = (avail > 0 ? avail : (real)0) * areaCell[i];
  scale[(size_t)l * N + i] = out > cap ? cap / out : (real)1;
}

extern "C" __global__ void lay_limit(int N, int E, const int* eI, const int* eJ, const real* scale, const real* le, real dt,
                                     real* F, real* Fm) {
  LOOP(e, E)
  const size_t o = (size_t)l * E + e;
  real f = F[o];
  f *= f > 0 ? scale[(size_t)l * N + eI[e]] : scale[(size_t)l * N + eJ[e]];
  F[o] = f;
  if (Fm) Fm[o] = f * le[e] * dt;
}

// The stage's new layers: h_k = h0_k - c dt div F_k; u_k = u0_k + c dt T'_k + (ubar_end - ubar0).
extern "C" __global__ void lay_h(int N, int E, const real* h0, const real* F, const int* cellEdge, const signed char* cellSign,
                                 const real* le, const real* areaCell, real cdt, real* hn) {
  LOOP(i, N)
  const real* Fl = F + (size_t)l * E;
  real div = 0;
  for (int m = 0; m < 6; m++) {
    const int e = cellEdge[i * 6 + m];
    if (e < 0) break;
    div += (real)cellSign[i * 6 + m] * le[e] * Fl[e];
  }
  const size_t o = (size_t)l * N + i;
  hn[o] = h0[o] - DIVBY(cdt * div, areaCell[i]);
}

extern "C" __global__ void lay_u(int E, const real* u0, const real* Tp, const real* ub_end, const real* ub0, real cdt, real* un) {
  LOOP(e, E)
  const size_t o = (size_t)l * E + e;
  un[o] = u0[o] + cdt * Tp[o] + (ub_end[e] - ub0[e]);
}

// ---- Exchange between layers (#27): the hook convection, entrainment and overturning will use. ----
// wx[k * N + i] (m) is the thickness moved up across the interface below layer k (from layer k+1 into layer k);
// negative moves down. Mass, tracer (upwind: the donor's value) and momentum (upwind, on edges) move together,
// so every total is conserved. The caller keeps each donor above the floor.

extern "C" __global__ void xch_cell(int N, int L, const real* wx, const real* areaCell, real* h, real* M, real* psi, int seq) {
  LOOP1(i, N)
  real tr[LMAX], dm[LMAX];
  for (int k = 0; k < L; k++) { tr[k] = 0; dm[k] = 0; }
  if (seq) {                                // (#170) in the order water passes through (as xch_edge), each donor's tracer as it stands then
    real m[LMAX], t[LMAX];
    for (int k = 0; k < L; k++) { const size_t o = (size_t)k * N + i; m[k] = M[o]; t[k] = M[o] * psi[o]; }
    for (int pass = 0; pass < 2; pass++)
      for (int n = 0; n + 1 < L; n++) {
        const int k = pass == 0 ? L - 2 - n : n;
        const real v = wx[(size_t)k * N + i];
        if (pass == 0 ? !(v > 0) : !(v < 0)) continue;
        const int d = v > 0 ? k + 1 : k;
        const real vol = v * areaCell[i], p = t[d] / m[d];
        m[k] += vol; m[k + 1] -= vol; t[k] += vol * p; t[k + 1] -= vol * p;
      }
    for (int k = 0; k < L; k++) {
      const size_t o = (size_t)k * N + i;
      h[o] = h[o] + (m[k] - M[o]) / areaCell[i];
      M[o] = m[k];
      psi[o] = t[k] / m[k];
    }
    return;
  }
  for (int k = 0; k + 1 < L; k++) {
    const real v = wx[(size_t)k * N + i];
    const real p = v > 0 ? psi[(size_t)(k + 1) * N + i] : psi[(size_t)k * N + i];
    const real vol = v * areaCell[i];
    dm[k] += vol; dm[k + 1] -= vol;
    tr[k] += vol * p; tr[k + 1] -= vol * p;
  }
  for (int k = 0; k < L; k++) {
    const size_t o = (size_t)k * N + i;
    const real m1 = M[o] + dm[k];
    psi[o] = (M[o] * psi[o] + tr[k]) / m1;
    M[o] = m1;
    h[o] = h[o] + dm[k] / areaCell[i];
  }
}

// Thin walls (decision #79): zero the normal velocity or flux of L rows of an edge field where mask is 0.
extern "C" __global__ void lay_mask(int E, int L, const real* mask, real* a) {
  LOOP1(e, E)
  if (mask[e] == 0)
    for (int k = 0; k < L; k++) a[(size_t)k * E + e] = 0;
}

// Momentum, given the edge thicknesses before (h_e from hold) and the exchange: h_e,k u_k is conserved column-wise.
// Mixing momentum between layers removes kinetic energy; diss, if given, receives it per unit area at the edge
// (0.5 sum_k h_e,k u_k^2 before minus after, the energy measure's own form; J/m^2 for air), for the caller to book as heat.
// With lap4 given (air, decision #81) diss also takes the step's del^4 viscosity loss, nu4 dt sum_k h_e,k u_k del^4 u_k
// (its tendency -nu4 del^4 u, from the step's start, against the energy measure 0.5 h_e u^2), here to save a launch.
// A nearly empty layer takes its neighbours' wind (air, decision #83): with hthin > 0, where the thinner of an edge's two
// cells holds less than hthin, the layer's wind there moves toward the mass-weighted wind of the layers above and below
// by w = (hthin - h_min) / (hthin - floor), all the way at the floor; the momentum it gains comes from those neighbours
// (column momentum exact) and the kinetic energy removed joins diss. A layer near empty has no mass to resist its
// kinetic-energy gradient, which otherwise runs away cell by cell (n = 6). Thicker layers are untouched.
extern "C" __global__ void xch_edge(int N, int E, int L, const real* wx, const real* hold, const int* eI, const int* eJ, real* u,
                                    real* diss, const real* lap4, real nu4dt, real hthin, real floor_, int plm) {
  LOOP1(e, E)
  real mom[LMAX], hn[LMAX], u0[LMAX], h0[LMAX];
  real k0 = 0, v4 = 0;
  for (int k = 0; k < L; k++) {
    const real he = (real)0.5 * (hold[(size_t)k * N + eI[e]] + hold[(size_t)k * N + eJ[e]]);
    const real uk = u[(size_t)k * E + e];
    mom[k] = he * uk;
    hn[k] = he;
    u0[k] = uk; h0[k] = he;
    k0 += he * uk * uk;
    if (lap4) v4 += he * uk * lap4[(size_t)k * E + e];
  }
  // Air moving up is taken from the bottom interface up, air moving down from the top down, each at its donor's wind as it stands
  // (V2-6b): air passing through a layer in one step (the boundary layer's air through an emptied layer above it, a plume through
  // the middle) carries the wind it has on the way, not the passed layer's own; taken in one order with the donors' old winds, a
  // nearly empty layer that gave up 400 kg/m^2 before receiving 400 was left with 40 times their wind difference
  for (int pass = 0; pass < 2; pass++)
    for (int n = 0; n + 1 < L; n++) {
      const int k = pass == 0 ? L - 2 - n : n;
      const real v = (real)0.5 * (wx[(size_t)k * N + eI[e]] + wx[(size_t)k * N + eJ[e]]);
      if (pass == 0 ? !(v > 0) : !(v < 0)) continue;
      const int d = v > 0 ? k + 1 : k;
      real ud = hn[d] > floor_ ? mom[d] / hn[d] : u[(size_t)d * E + e];
      if (plm && d > 0 && d < L - 1) {
        // (#351, the hybrid remap's) the slab next to the interface, on the donor's limited linear profile of the winds as they stood
        const real a = u0[d - 1] - u0[d], b = u0[d] - u0[d + 1];
        real s = 0;
        if (a * b > 0) { const real c = (real)0.5 * (a + b), m = fmin(fabs(c), (real)2 * fmin(fabs(a), fabs(b))); s = c > 0 ? m : -m; }
        const real f = fmin((real)1, fabs(v) / fmax(h0[d], (real)1e-30));
        ud += (v > 0 ? (real)0.5 : (real)-0.5) * (1 - f) * s;
      }
      mom[k] += v * ud; mom[k + 1] -= v * ud;
      hn[k] += v; hn[k + 1] -= v;
    }
  real un[LMAX];
  for (int k = 0; k < L; k++) un[k] = mom[k] / hn[k];
  if (hthin > 0)
    for (int k = 0; k < L; k++) {
      const real hm = fmin(hold[(size_t)k * N + eI[e]], hold[(size_t)k * N + eJ[e]]);
      if (hm >= hthin) continue;
      real w = (hthin - hm) / (hthin - floor_);
      if (w > 1) w = 1;
      int ka = k - 1, kb = k + 1;
#ifdef THINSKIP
      // (#467, compiled only when on) the nearest layers above and below holding hthin or more, not the next ones: over the Iranian plateau
      // three stacked floor-mass classes (275-305 K, 0.98 hPa each) shared only among themselves and ran away, 85 -> 3500 m/s in 15 ticks
      while (ka > 0 && hn[ka] < hthin) ka--;
      while (kb < L - 1 && hn[kb] < hthin) kb++;
#endif
      real hs = 0, ms = 0;
      if (ka >= 0) { hs += hn[ka]; ms += hn[ka] * un[ka]; }
      if (kb < L) { hs += hn[kb]; ms += hn[kb] * un[kb]; }
      if (hs <= 0) continue;
      // at most to the joint mean of the layer and its neighbours (V2-6b): a layer thin in one cell but heavy at the edge (the boundary
      // layer at a coast, 1,232 against 17 kg/m^2) otherwise paid its momentum change out of a nearly empty neighbour, 245 m/s in one step
      w = fmin(w, hs / (hn[k] + hs));
      const real du = w * (ms / hs - un[k]);
      un[k] += du;
      const real dn = hn[k] * du / hs;
      if (ka >= 0) un[ka] -= dn;
      if (kb < L) un[kb] -= dn;
    }
  real k1 = 0;
  for (int k = 0; k < L; k++) {
    u[(size_t)k * E + e] = un[k];
    k1 += hn[k] * un[k] * un[k];
  }
  if (diss) diss[e] = (real)0.5 * (k0 - k1) + nu4dt * v4;
}

// (#596) Convection's momentum transport (Gregory, Kershaw & Inness 1997; in CAM3 Richter & Rasch 2008): the plumes carry the wind of the air
// they took in, the air sinking between them the wind above, so the flux across an interface beyond the net mass's (xch_edge's) is
// M (u_c - u), u the layer's above it (the upstream one of the sinking air). mc: the plumes' mass through each interface this step (kg/m^2, L - 1 x N;
// at an edge its cells' mean). Upward through each layer the plume mixes with it: the mass it gains, and Tiedtke's turbulent exchange,
// 0.75e-4 /m; across each interface the pressure field about it turns its wind by cu of the change in u (0.7 in Gregory et al.). The sinking air's
// wind implicit, from the top down: any M is stable. Column momentum exact; the kinetic energy it takes goes to diss (J/m^2) for vmix_heat.
extern "C" __global__ void cmt_edge(int N, int E, int L, const real* mc, const real* h, const real* theta, const int* eI, const int* eJ, real cu,
                                    real grav, real kappa, real p0, real rd, real* u, real* diss) {
  LOOP1(e, E)
  real he[LMAX], uk[LMAX], M[LMAX], F[LMAX], pm[LMAX];
  real p = 0, k0 = 0, any = 0;
  for (int k = 0; k < L; k++) {
    he[k] = (real)0.5 * (h[(size_t)k * N + eI[e]] + h[(size_t)k * N + eJ[e]]);
    uk[k] = u[(size_t)k * E + e];
    M[k] = k + 1 < L ? (real)0.5 * (mc[(size_t)k * N + eI[e]] + mc[(size_t)k * N + eJ[e]]) : (real)0;   // through the layer's lower interface
    any += M[k];
    pm[k] = p + (real)0.5 * grav * he[k];
    p += grav * he[k];
    k0 += he[k] * uk[k] * uk[k];
  }
  if (!(any > 0)) { diss[e] = 0; return; }
  real uc = uk[L - 1];
  for (int k = L - 1; k > 0; k--) {               // up through layer k, then across its upper interface into k - 1
    const real up = M[k - 1], in = M[k];
    F[k - 1] = 0;
    if (!(up > 0)) { uc = uk[k - 1]; continue; }
    if (up > in) uc = (in * uc + (up - in) * uk[k]) / up;
    const real T = (real)0.5 * (theta[(size_t)k * N + eI[e]] + theta[(size_t)k * N + eJ[e]]) * pow(pm[k] / p0, kappa);
    uc += (1 - exp((real)-0.75e-4 * he[k] * rd * T / pm[k])) * (uk[k] - uc);
    uc += cu * (uk[k - 1] - uk[k]);
    F[k - 1] = up * uc;
  }
  F[L - 1] = 0;
  real k1 = 0, ab = 0, fb = 0;                     // (the interface above's sinking mass times the wind it brings, and the plumes' flux there)
  for (int k = 0; k < L; k++) {
    const real un = (he[k] * uk[k] + F[k] - fb + ab) / (he[k] + M[k]);
    u[(size_t)k * E + e] = un;
    k1 += he[k] * un * un;
    ab = M[k] * un; fb = F[k];
  }
  diss[e] = (real)0.5 * (k0 - k1);
}

// ---- Interfacial stress (decision #39): turbulent momentum exchange between neighbouring layers. ----
// The stress across the interface below layer k is tau = c (u_k - u_{k+1}); it decelerates each layer as tau / h,
// so a thick layer barely feels it while a layer thinning toward its floor is locked to the layer next to it. Over a
// step the pair's difference decays exactly as exp(-c (1/h_k + 1/h_{k+1}) dt) and their thickness-weighted mean
// (the column's momentum) is unchanged. Quadratic (cd > 0; V2-6d, #167): c = cd |u_k - u_{k+1}|, the stress of the
// shear itself (a drag law across the interface), whose exact decay is du / (1 + cd |du| (1/h_k + 1/h_{k+1}) dt); a deep
// interface with little shear then passes little momentum. Interfaces are taken from the top down. The kinetic energy removed,
// 0.5 h_k h_{k+1} / (h_k + h_{k+1}) (du0^2 - du1^2) per unit area at the edge, is returned in diss (J/m^2).
extern "C" __global__ void lay_vmix(int N, int E, int L, const real* h, const int* eI, const int* eJ, real c, real dt,
                                    real* u, real* diss, real cd) {
  LOOP1(e, E)
  real d = 0;
  for (int k = 0; k + 1 < L; k++) {
    const real ha = (real)0.5 * (h[(size_t)k * N + eI[e]] + h[(size_t)k * N + eJ[e]]);
    const real hb = (real)0.5 * (h[(size_t)(k + 1) * N + eI[e]] + h[(size_t)(k + 1) * N + eJ[e]]);
    real* ua = u + (size_t)k * E + e;
    real* ub = u + (size_t)(k + 1) * E + e;
    const real mean = (ha * *ua + hb * *ub) / (ha + hb);
    const real du0 = *ua - *ub;
    real du1 = du0 * exp(-c * (1 / ha + 1 / hb) * dt);
    if (cd > 0) du1 = du1 / (1 + cd * fabs(du0) * (1 / ha + 1 / hb) * dt);
    *ua = mean + hb / (ha + hb) * du1;
    *ub = mean - ha / (ha + hb) * du1;
    d += (real)0.5 * ha * hb / (ha + hb) * (du0 * du0 - du1 * du1);
  }
  diss[e] = d;
}

// (V2-7, #276) Shear instability's momentum mixing between air layers (ri_mix = the critical Richardson number Ri_c; 0 = off):
// stratified air whose shear drives the gradient Richardson number Ri = N^2 dz^2 / |dV|^2 below Ri_c overturns (Kelvin-Helmholtz)
// within minutes and mixes its momentum until the shear is marginal (Price, Weller & Pinkel 1986's gradient-Ri adjustment). Each
// edge's adjacent pair of layers (top down, as lay_vmix): N^2 = g dtheta / (theta dz), dz the distance between the layers' mid-heights
// (their masses over the hydrostatic density at their mid-pressures), dV = (du_n, dv_t) with v_t the TRiSK tangential wind (read
// from u0, the winds before the mixing); where Ri < Ri_c the normal difference is scaled by |dV|_c / |dV|, |dV|_c = sqrt(N^2 / Ri_c) dz
// (statically unstable or neutral pairs, N^2 <= 0, mix fully). The pair's mass-weighted momentum is unchanged and the kinetic energy
// removed, 0.5 h_a h_b / (h_a + h_b) (du0^2 - du1^2), is added to diss (J/m^2) for vmix_heat.
extern "C" __global__ void lay_rimix(int N, int E, int L, const real* h, const real* theta, const int* eI, const int* eJ,
                                     const int* eoeStart, const int* eoe, const real* w, const real* u0, real grav, real kappa,
                                     real p0, real rd, real ric, real* u, real* diss, int add) {
  LOOP1(e, E)
  real d = 0, p = 0;
  real hk[LMAX], pm[LMAX], dz[LMAX], th[LMAX];
  for (int k = 0; k < L; k++) {
    hk[k] = (real)0.5 * (h[(size_t)k * N + eI[e]] + h[(size_t)k * N + eJ[e]]);
    th[k] = (real)0.5 * (theta[(size_t)k * N + eI[e]] + theta[(size_t)k * N + eJ[e]]);
    pm[k] = p + (real)0.5 * grav * hk[k];
    p += grav * hk[k];
    const real T = th[k] * pow(pm[k] / p0, kappa);
    dz[k] = hk[k] * rd * T / pm[k];               // h / rho
  }
  for (int k = 0; k + 1 < L; k++) {
    const real ha = hk[k], hb = hk[k + 1];
    real* ua = u + (size_t)k * E + e;
    real* ub = u + (size_t)(k + 1) * E + e;
    real va = 0, vb = 0;
    for (int m = eoeStart[e]; m < eoeStart[e + 1]; m++) {
      va += w[m] * u0[(size_t)k * E + eoe[m]];
      vb += w[m] * u0[(size_t)(k + 1) * E + eoe[m]];
    }
    const real du0 = *ua - *ub, dv = va - vb, s2 = du0 * du0 + dv * dv;
    if (!(s2 > 0)) continue;
    const real Dz = (real)0.5 * (dz[k] + dz[k + 1]);
    const real N2 = grav * (th[k] - th[k + 1]) / ((real)0.5 * (th[k] + th[k + 1]) * Dz);
    const real c2 = N2 > 0 ? N2 / ric * Dz * Dz : (real)0;    // |dV|_c^2
    if (s2 <= c2) continue;
    const real du1 = du0 * sqrt(c2 / s2);
    const real mean = (ha * *ua + hb * *ub) / (ha + hb);
    *ua = mean + hb / (ha + hb) * du1;
    *ub = mean - ha / (ha + hb) * du1;
    d += (real)0.5 * ha * hb / (ha + hb) * (du0 * du0 - du1 * du1);
  }
  diss[e] = add ? diss[e] + d : d;
}

// The kinetic energy the interfacial stress, the wind stress or the crossings' momentum mixing removed, back as heat
// (air; decisions #39, #65, #73): each edge's loss
// l_e d_e diss_e (J) goes half to each of its cells, spread over the column's layers in proportion to their mass, so
// every layer warms by the same amount per kilogram: d theta_k = Q / (mu_col pibar_k).
extern "C" __global__ void vmix_heat(int N, int L, const real* h, const real* diss, const int* cellEdge, const real* le,
                                     const real* de, const real* areaCell, real grav, real cp, real kappa, real p0, real* theta) {
  LOOP1(i, N)
  real q = 0;
  for (int m = 0; m < 6; m++) {
    const int e = cellEdge[i * 6 + m];
    if (e < 0) break;
    q += (real)0.5 * le[e] * de[e] * diss[e];
  }
  if (q == 0) return;
  q /= areaCell[i];
  real mu = 0;
  for (int k = 0; k < L; k++) mu += h[(size_t)k * N + i];
  real p = 0, xt = 0;
  for (int k = 0; k < L; k++) {
    const real pt = p;
    p = p + grav * h[(size_t)k * N + i];
    const real x = pow(p / p0, kappa);
    const real pib = cp * (p * x - pt * xt) / ((kappa + 1) * (p - pt));
    theta[(size_t)k * N + i] += q / (mu * pib);
    xt = x;
  }
}

// (V2-7, #279) Interface smoothing of air layers (iface_U; 0 = off): each interior interface's pressure p_k (the mass above it times g) is
// smoothed biharmonically, dp_k/dt = -kap4 del^4 p_k, as isentropic-coordinate models do (Bleck & Benjamin 1993) to stop the layers'
// interfaces collapsing to grid-scale folds (#278). The move is a pair of opposite mass fluxes in the two layers either side of the
// interface (a bolus flux, as Gent & McWilliams'), G_k = +kap4 grad(del^2 p_k) / g (dp/dt = -div(kap4 grad del^2 p)), so layer k's flux gains G_k - G_{k-1}: every
// column's mass is kept, the surface pressure untouched. iface_lap: D_k = del^2 p_k at cells (k < L - 1), from the step's start.
extern "C" __global__ void iface_lap(int N, int L, const real* h, const int* cellEdge, const int* eI, const int* eJ, const real* le,
                                     const real* de, const real* areaCell, real grav, real* D) {
  LOOP1(i, N)
  real Di[LMAX];
  for (int k = 0; k < L; k++) Di[k] = 0;
  for (int m = 0; m < 6; m++) {
    const int e = cellEdge[i * 6 + m];
    if (e < 0) break;
    const int j = eI[e] == i ? eJ[e] : eI[e];
    const real w = le[e] / de[e];
    real pi = 0, pj = 0;
    for (int k = 0; k + 1 < L; k++) {
      pi += grav * h[(size_t)k * N + i];
      pj += grav * h[(size_t)k * N + j];
      Di[k] += w * (pj - pi);
    }
  }
  for (int k = 0; k + 1 < L; k++) D[(size_t)k * N + i] = Di[k] / areaCell[i];
}

// The layers' fluxes added to the final stage's F (kg/m/s, before the floor's limiter: the move keeps every layer above its floor and
// carries theta, vapour and the tracers with the mass through the transport); Fi keeps the added part for iface_heat. Only where the
// interface is free: both its layers hold more than twice the floor in both cells (an interface that meets the ground, its layers
// squeezed against the terrain, is the ground's shape, not a fold to smooth).
extern "C" __global__ void iface_flux(int N, int E, int L, const real* D, const int* eI, const int* eJ, const real* de, real kap4,
                                      real grav, real* F, real* Fi, const real* h, real floor_, int nh) {
  LOOP1(e, E)
  real Gp = 0;
  for (int k = 0; k < L; k++) {
    // (#352) the hybrid zone's interfaces and its top follow the ground: not smoothed (smoothing them pushed air across the grid's 3 km
    // steps every step: REST 24 m/s on day 1 against 2.5 without)
    bool fr = k + 1 < L && !(nh > 0 && k >= L - 1 - nh);
    for (int s = 0; s < 2 && fr; s++)
      for (int j = k; j <= k + 1 && fr; j++) fr = h[(size_t)j * N + (s ? eJ[e] : eI[e])] > 2 * floor_;
    const real G = fr ? kap4 * (D[(size_t)k * N + eJ[e]] - D[(size_t)k * N + eI[e]]) / (de[e] * grav) : (real)0;   // dp/dt = -div(kap4 grad D)
    F[(size_t)k * E + e] += G - Gp;
    Fi[(size_t)k * E + e] = G - Gp;
    Gp = G;
  }
}

// After the limiter: the energy the move makes, back as heat through vmix_heat. A column's energy per area changes by M_k per kg of
// layer k at fixed theta, and by cp pibar_k h_k per kelvin of theta_k, so a mass dm moved from the donor to the receiver makes
// dm (M_r - M_d + cp pibar_r (theta_c - theta_r) + K_r - K_d) (K the cell's kinetic energy per kg, the winds staying), theta_c the theta it carries (the donor's weighted by wd with the receiver's:
// wd = 1 upwind); its negative over dt / d_e is the edge's heat (J/m^2 at the edge; M and pibar from the step's start). The moved
// part is the added flux Fi times the limiter's factor on the edge's whole flux (F after / Fu before).
extern "C" __global__ void iface_heat(int N, int E, int L, const real* Fi, const real* Fu, const real* F, const real* h, const real* theta,
                                      const real* b, const int* eI, const int* eJ, const real* de, real grav, real cp, real kappa,
                                      real p0, real dt, real wd, const real* u, const int* cellEdge, const real* le,
                                      const real* areaCell, real* diss) {
  LOOP1(e, E)
  const int c2[2] = {eI[e], eJ[e]};
  real M[2][LMAX], pib[2][LMAX], Kc[2][LMAX];
  for (int s = 0; s < 2; s++) {
    const int i = c2[s];
    real xb[LMAX], p = 0, xt = 0;
    for (int k = 0; k < L; k++) {
      const real pt = p;
      p += grav * h[(size_t)k * N + i]; xb[k] = pow(p / p0, kappa);
      pib[s][k] = p > pt ? cp * (p * xb[k] - pt * xt) / ((kappa + 1) * (p - pt)) : cp * xb[k];
      xt = xb[k];
      real ke = 0;
      for (int m = 0; m < 6; m++) {
        const int f = cellEdge[i * 6 + m];
        if (f < 0) break;
        const real uf = u[(size_t)k * E + f];
        ke += le[f] * de[f] * (real)0.25 * uf * uf;
      }
      Kc[s][k] = ke / areaCell[i];
    }
    real Mk = grav * b[i] + theta[(size_t)(L - 1) * N + i] * cp * xb[L - 1];
    M[s][L - 1] = Mk;
    for (int k = L - 2; k >= 0; k--) { Mk += (theta[(size_t)k * N + i] - theta[(size_t)(k + 1) * N + i]) * cp * xb[k]; M[s][k] = Mk; }
  }
  real d = 0;
  for (int k = 0; k < L; k++) {
    const size_t o = (size_t)k * E + e;
    const real dF = Fi[o] * (Fu[o] != 0 ? F[o] / Fu[o] : (real)1);
    const int dn = dF >= 0 ? 0 : 1, rc = 1 - dn;
    const real th_r = theta[(size_t)k * N + c2[rc]], th_c = wd * theta[(size_t)k * N + c2[dn]] + (1 - wd) * th_r;
    d -= fabs(dF) * (M[rc][k] - M[dn][k] + pib[rc][k] * (th_c - th_r) + Kc[rc][k] - Kc[dn][k]);
  }
  diss[e] = d * dt / de[e];
}


// (V2-7 H1, #349) The terrain-following layers' pressure force on pressure surfaces. A layer that follows the ground sits at different
// heights in neighbouring columns; its layer-mean force -grad M + pibar grad theta then leaves the difference of two large terms that
// do not cancel over steep ground (REST: 24 m/s a day over the n = 4 grid's 3 km steps). Here each column's height is rebuilt as a
// function of Exner at its layers' mass-mean Exner levels (the zone and the transition layer above it, theta linear in Exner between the
// levels, as air_bern's hydrostatics; constant below the lowest level and above the highest), and the force on layer k at an edge is
// -(Phi_J - Phi_I) / de at the pressure p* halfway between the layer's two levels: -grad_p Phi, the hydrostatic pressure force, exact
// for air at rest. Fp (L, E) receives it for the layers from the transition layer down, 0 above.
__device__ void hyb_column(int i, int N, int L, int kl, const real* h, const real* theta, const real* b, real grav, real cp, real kappa,
                           real p0, real* pim, real* phm, real* thk) {
  real xb[LMAX];
  real p = 0, xt = 0;
  for (int k = 0; k < L; k++) {
    const real pt = p;
    p = p + grav * h[(size_t)k * N + i];
    const real x = pow(p / p0, kappa);
    xb[k] = x;
    pim[k] = cp * (p * x - pt * xt) / ((kappa + 1) * (p - pt));
    thk[k] = theta[(size_t)k * N + i];
    xt = x;
  }
  real Phi = grav * b[i];
  for (int k = L - 1; k >= kl; k--) {
    const real tk = thk[k];
    const real tb = k == L - 1 ? tk : (real)0.5 * (tk + thk[k + 1]);
    const real tt = k == 0 ? tk : (real)0.5 * (tk + thk[k - 1]);
    const real pib = cp * xb[k], pit = k > 0 ? cp * xb[k - 1] : (real)0;
    const real Pm = Phi + (real)0.5 * (tb + tk) * (pib - pim[k]);
    phm[k] = Pm;
    Phi = Pm + (real)0.5 * (tk + tt) * (pim[k] - pit);
  }
  // (the theta layer above, constant theta through it: its level's height from the transition layer's top)
  if (kl >= 1) phm[kl - 1] = Phi + thk[kl - 1] * (cp * xb[kl - 1] - pim[kl - 1]);
}

__device__ real hyb_phi_at(real pis, int L, int kl, const real* pim, const real* phm, const real* thk) {
  if (pis >= pim[L - 1]) return phm[L - 1] - thk[L - 1] * (pis - pim[L - 1]);   // (below the lowest level: its theta; on the column's own slope was worse)
  const int top = kl >= 1 ? kl - 1 : kl;
  if (pis <= pim[top]) return phm[top] + thk[top] * (pim[top] - pis);
  int k = L - 1;
  while (k > top + 1 && pim[k - 1] > pis) k--;
  const real w = (pim[k] - pis) / (pim[k] - pim[k - 1]);
  const real ts = thk[k] + w * (thk[k - 1] - thk[k]);
  return phm[k] + (real)0.5 * (thk[k] + ts) * (pim[k] - pis);
}

extern "C" __global__ void hyb_pgf(int N, int E, int L, int nh, const real* h, const real* theta, const real* b, real grav, real cp,
                                   real kappa, real p0, const int* eI, const int* eJ, const real* de, real* Fp) {
  LOOP1(e, E)
  const int kl = L - nh - 1 >= 1 ? L - nh - 1 : L - nh;
  real pa[LMAX], fa[LMAX], ta[LMAX], pc[LMAX], fc[LMAX], tc[LMAX];
  const int i = eI[e], j = eJ[e];
  hyb_column(i, N, L, kl, h, theta, b, grav, cp, kappa, p0, pa, fa, ta);
  hyb_column(j, N, L, kl, h, theta, b, grav, cp, kappa, p0, pc, fc, tc);
  for (int k = 0; k < L; k++) {
    real f = 0;
    if (k >= kl) {
      // p* halfway (in pressure) between the layer's mass-mean Exner levels of the two columns
      const real p1 = p0 * pow(pa[k] / cp, (real)1 / kappa), p2 = p0 * pow(pc[k] / cp, (real)1 / kappa);
      const real pis = cp * pow((real)0.5 * (p1 + p2) / p0, kappa);
      f = -(hyb_phi_at(pis, L, kl, pc, fc, tc) - hyb_phi_at(pis, L, kl, pa, fa, ta)) / de[e];
    }
    Fp[(size_t)k * E + e] = f;
  }
}
