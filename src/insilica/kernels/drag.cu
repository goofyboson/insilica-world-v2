// The mountains' drag on the air (V2-6b, decision #127): Lott & Miller (1997), the scheme of ECMWF's model and LMDZ's
// (orografi.f90), on the isentropic layers. A cell's sub-grid orography is its heights' standard deviation mu about the cell's
// mean, the slope sigma along its principal axis, the anisotropy gamma and the axis's angle theta from east (Baines & Palmer
// 1990). Over the mountains' height H = 2 mu:
//  - the low-level flow, density and stability are the mass-weighted means between mu and 2 mu;
//  - the flow is blocked below Z_blk, where the integral of N / U_p down from H reaches H_nc (U_p, the wind along the drag's
//    direction): the air below goes around the hills, and each layer there feels the form drag per unit mass
//      Cd max(2 - 1/r, 0) (sigma / 4 mu) sqrt((Z_blk - z) / (z + mu)) (B cos^2 psi + C sin^2 psi) |U| U,
//    r the hills' aspect ratio seen by the wind (cos^2 psi + gamma sin^2 psi) / (gamma cos^2 psi + sin^2 psi), psi the angle
//    between the wind and the axis, B = 1 - 0.18 gamma - 0.04 gamma^2, C = 0.48 gamma + 0.3 gamma^2; taken implicitly, its
//    height profile averaged over each layer's part below Z_blk;
//  - the air above Z_blk flows over and launches gravity waves at H with stress
//      tau = G rho N U_p (sigma |D| / 4 mu) (H - Z_blk)^2,  D = (B - (B - C) sin^2 psi, (B - C) sin psi cos psi);
//    going up, a layer where the wave's Richardson number Ri (1 - a) / (1 + a sqrt(Ri))^2 (a = N dh / U_p, dh its
//    amplitude) falls below Ri_c keeps only the stress that leaves it at Ri_c (Lindzen's saturation); a layer whose U_p is not
//    positive (a critical level) takes all of it; the top layer takes what is left (no momentum leaves through the top). The
//    force on a layer is its stress divergence along the drag's direction, times |U_low| / U_p,low (as LMDZ).
// The reaction is on the ground: the air loses that momentum to the solid Earth; the kinetic energy removed is the air's heat
// (added to diss, booked as the wind stress's).

typedef REAL real;
#define LMAX 32
#define LOOP1(i, n) const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= (n)) return;
#if defined(MIXED)
typedef float fast;                                              // the waves' spectrum arithmetic (#106; the deposits stay real)
#define FEXP(x) expf(x)
#else
typedef real fast;
#define FEXP(x) exp(x)
#endif

struct Oro { real grav, p0, kappa, rd, G, cd, hnc, ric, dt, mu_min; };

__device__ __forceinline__ real blk_int(real t, real A) {       // F(t) with F' = sqrt((A - t) / t), 0 <= t <= A
  t = fmin(fmax(t, (real)0), A);
  return sqrt(t * (A - t)) + A * asin(sqrt(t / A));
}

// Per cell: each layer's implicit blocked-drag factor beta (dt x rate) and the waves' force per area (N/m^2; east, north).
// op: the cell's wind (east, north) from its edges' normal winds, 2 coefficients per edge slot (Perot's reconstruction).
extern "C" __global__ void oro_cell(int N, int E, int L, const real* mu, const real* theta, const real* u, const int* cellEdge,
                                   const real* op, const real* sso, const real* par, real* beta, real* F) {
  LOOP1(i, N)
  const Oro P = {par[0], par[1], par[2], par[3], par[4], par[5], par[6], par[7], par[8], par[9]};
  for (int k = 0; k < L; k++) { beta[(size_t)k * N + i] = 0; F[(size_t)(2 * k) * N + i] = 0; F[(size_t)(2 * k + 1) * N + i] = 0; }
  const real ms = sso[i], sig = sso[N + i], gam = fmax(sso[2 * N + i], (real)1e-7), tho = sso[3 * N + i];
  if (!(ms > P.mu_min) || !(sig > 0)) return;
  real U[LMAX], V[LMAX], zb[LMAX], zt[LMAX], zm[LMAX], rho[LMAX], nn[LMAX], ri[LMAX];
  for (int k = 0; k < L; k++) {
    real a = 0, b = 0;
    for (int m = 0; m < 6; m++) {
      const int e = cellEdge[i * 6 + m];
      if (e < 0) break;
      const real ue = u[(size_t)k * E + e];
      a += op[(size_t)(i * 6 + m) * 2] * ue; b += op[(size_t)(i * 6 + m) * 2 + 1] * ue;
    }
    U[k] = a; V[k] = b;
  }
  // the layers' heights above the ground (bottom up), densities, stability and Richardson numbers
  real pt[LMAX], pb[LMAX], T[LMAX], p = 0;
  for (int k = 0; k < L; k++) { pt[k] = p; p += P.grav * mu[(size_t)k * N + i]; pb[k] = p; }
  real z = 0;
  for (int k = L - 1; k >= 0; k--) {
    const real pm = (real)0.5 * (pt[k] + pb[k]);
    T[k] = theta[(size_t)k * N + i] * pow(pm / P.p0, P.kappa);
    rho[k] = pm / (P.rd * T[k]);
    const real H = P.rd * T[k] / P.grav;
    zb[k] = z; zm[k] = z + H * log(pb[k] / pm);
    zt[k] = k > 0 ? z + H * log(pb[k] / fmax(pt[k], (real)1e-3 * pb[k])) : (real)1e30;
    z = zt[k];
  }
  for (int k = 0; k < L; k++) {
    real s2 = 0, nsum = 0, ssum = 0;
    int c = 0;
    for (int j = k; j <= k + 1; j++) {                      // the interfaces above (j = k) and below (j = k + 1) layer k
      if (j < 1 || j > L - 1) continue;
      const real dz = fmax(zm[j - 1] - zm[j], (real)1);
      const real th0 = theta[(size_t)(j - 1) * N + i], th1 = theta[(size_t)j * N + i];
      nsum += P.grav * (th0 - th1) / ((real)0.5 * (th0 + th1) * dz);
      const real du = U[j - 1] - U[j], dv = V[j - 1] - V[j];
      ssum += (du * du + dv * dv) / (dz * dz);
      c++;
    }
    s2 = ssum / c;
    const real n2 = fmax(nsum / c, (real)1e-6);
    nn[k] = sqrt(n2);
    ri[k] = fmax(n2 / fmax(s2, (real)1e-12), P.ric);
  }
  // the low-level flow between mu and 2 mu
  const real H = 2 * ms;
  real wsum = 0, ul = 0, vl = 0, nl = 0, rl = 0;
  for (int k = L - 1; k >= 0; k--) {
    const real ov = fmin(zt[k], H) - fmax(zb[k], ms);
    if (ov <= 0) continue;
    const real w = rho[k] * ov;
    wsum += w; ul += w * U[k]; vl += w * V[k]; nl += w * nn[k]; rl += w * rho[k];
  }
  if (wsum <= 0) return;
  ul /= wsum; vl /= wsum; nl /= wsum; rl /= wsum;
  const real sl = sqrt(ul * ul + vl * vl);
  if (sl < (real)0.1) return;
  const real B = 1 - (real)0.18 * gam - (real)0.04 * gam * gam, C = (real)0.48 * gam + (real)0.3 * gam * gam;
  const real psi = tho - atan2(vl, ul), sp = sin(psi), cs = cos(psi);
  const real d1 = B - (B - C) * sp * sp, d2 = (B - C) * sp * cs, dm = sqrt(d1 * d1 + d2 * d2);
  const real ex = (ul * d1 - vl * d2) / (sl * dm), ey = (vl * d1 + ul * d2) / (sl * dm);   // the drag's direction (unit)
  real up[LMAX];
  for (int k = 0; k < L; k++) up[k] = U[k] * ex + V[k] * ey;
  const real upl = ul * ex + vl * ey;
  // the blocked layer's top: N / U_p integrated down from H reaches H_nc
  real acc = 0, zblk = 0;
  for (int k = 0; k < L; k++) {
    const real top = fmin(zt[k], H), bot = zb[k];
    if (top <= bot) continue;
    if (up[k] <= (real)1e-3) { zblk = top; break; }
    const real rate = nn[k] / up[k];
    if (acc + rate * (top - bot) >= P.hnc) { zblk = top - (P.hnc - acc) / rate; break; }
    acc += rate * (top - bot);
  }
  zblk = fmin(fmax(zblk, (real)0), H);
  // the blocked flow's form drag, implicit (beta = dt x rate)
  if (zblk > 0) {
    const real A = zblk + ms;
    for (int k = L - 1; k >= 0; k--) {
      if (zb[k] >= zblk) break;
      const real s = sqrt(U[k] * U[k] + V[k] * V[k]);
      if (s <= 0) continue;
      const real pk = tho - atan2(V[k], U[k]), c2 = cos(pk) * cos(pk), s2 = 1 - c2;
      const real r = (c2 + gam * s2) / (gam * c2 + s2);
      const real fac = fmax(2 - 1 / r, (real)0) * (B * c2 + C * s2);
      const real I = blk_int(fmin(zt[k], zblk) + ms, A) - blk_int(zb[k] + ms, A);
      const real dz = (k > 0 ? zt[k] : zblk) - zb[k];                // the layer's own depth
      beta[(size_t)k * N + i] = P.dt * P.cd * fac * sig / (4 * ms) * s * I / fmax(dz, (real)1);
    }
  }
  // the gravity waves launched at H, deposited going up
  if (upl <= 0) return;
  const real heff = H - zblk, q = sig * dm / (4 * ms);
  real tau = P.G * rl * nl * upl * q * heff * heff;
  int kh = 0;
  for (int k = L - 1; k >= 0; k--) if (zt[k] > H) { kh = k; break; }
  const real scale = sl / upl;
  // (#130) a wave brings the wind along its direction at most to its phase speed, 0: a layer takes no more than stops its U_p in a step,
  // and one whose U_p is not positive (past the critical level) takes nothing, the wave ending in the layer below it; stress no layer
  // can take is not exerted (the ground's reaction smaller by as much)
  real fk[LMAX];
  for (int k = 0; k < L; k++) fk[k] = 0;
  int prev = -1;
  for (int k = kh; k >= 0 && tau > 0; k--) {
    const real room = up[k] > 0 ? mu[(size_t)k * N + i] * up[k] / P.dt : (real)0;      // N/m^2 the layer can take
    if (up[k] <= 0) {                                                  // the critical level lies below this layer
      if (prev >= 0) fk[prev] = fmin(fk[prev] + tau * scale, mu[(size_t)prev * N + i] * up[prev] / P.dt);
      tau = 0;
      break;
    }
    real out;
    if (k == 0) out = 0;
    else {
      const real norm = P.G * rho[k] * nn[k] * up[k] * q;
      const real dh2 = tau / norm, a = nn[k] * sqrt(dh2) / up[k], sq = sqrt(ri[k]);
      const real riw = ri[k] * (1 - a) / ((1 + a * sq) * (1 + a * sq));
      out = tau;
      if (riw < P.ric) {
        const real del = 4 / sq / P.ric + 1 / (P.ric * P.ric) + 4 / P.ric, bb = 1 / P.ric + 2 / sq;
        const real ac = (real)0.5 * (-bb + sqrt(del));
        out = fmin(tau, norm * (up[k] * ac / nn[k]) * (up[k] * ac / nn[k]));
      }
    }
    const real f = fmin((tau - out) * scale, room);                    // N/m^2 against the drag's direction
    fk[k] = f;
    tau = k == 0 ? (real)0 : tau - f / scale;                          // (what the layer could not take goes on up)
    prev = k;
  }
  for (int k = 0; k < L; k++) { F[(size_t)(2 * k) * N + i] = -fk[k] * ex; F[(size_t)(2 * k + 1) * N + i] = -fk[k] * ey; }
}

// Per edge and layer: the blocked drag (implicit) and the waves' force (along the edge's normal), the kinetic energy removed
// added to diss (J/m^2 per edge, as the wind stress's). nrm: the edge's normal (east, north) at its two cells.
extern "C" __global__ void oro_edge(int N, int E, int L, const real* mu, const int* eI, const int* eJ, const real* nrm,
                                   const real* beta, const real* F, real dt, real* u, real* diss) {
  LOOP1(e, E)
  const int a = eI[e], b = eJ[e];
  real d = 0;
  for (int k = 0; k < L; k++) {
    const real m = (real)0.5 * (mu[(size_t)k * N + a] + mu[(size_t)k * N + b]);
    const real fn = (real)0.5 * (F[(size_t)(2 * k) * N + a] * nrm[4 * e] + F[(size_t)(2 * k + 1) * N + a] * nrm[4 * e + 1]
                               + F[(size_t)(2 * k) * N + b] * nrm[4 * e + 2] + F[(size_t)(2 * k + 1) * N + b] * nrm[4 * e + 3]);
    const real bt = (real)0.5 * (beta[(size_t)k * N + a] + beta[(size_t)k * N + b]);
    if (fn == 0 && bt == 0) continue;
    real* pu = u + (size_t)k * E + e;
    const real u0 = *pu, u1 = (u0 + dt * fn / m) / (1 + bt);
    *pu = u1;
    d += (real)0.5 * m * (u0 * u0 - u1 * u1);
  }
  diss[e] += d;
}

// Gravity waves not tied to the ground (V2-6b, decision #128): Alexander & Dunkerton (1999) as GFDL's cg_drag (MiMA; Cohen
// et al. 2013): a spectrum of eastward and westward waves, phase speeds c from -cmax to cmax by dc, one horizontal wavelength,
// launched at p_src with flux B0(c) = sign(c - u_src) Bw exp(-ln 2 ((c - u_src) / cw)^2), centred on the source's wind (#130: so
// the waves leave with no net momentum, as GFDL's within the tropics), scaled so the absolute fluxes add up to Bt (Pa). A wave that
// would be reflected (|c - u_src| k at least N k / sqrt(k^2 + 1 / (4 H^2))) is not launched. Going up, a wave breaks where
// B0 / (c - u)^3 >= (rho / rho_src) k / (2 N) at a layer's top, or ends at its critical level, in the last layer whose wind is
// still short of its phase speed; the top layer takes the rest. A layer takes no more of a wave than brings its wind to the
// wave's phase speed in a step (#130); what none could take stays with the source layer, so each column's momentum is exact.
// Zonal: the force is eastward. Out: F (as oro_cell's; its north part 0).
extern "C" __global__ void gw_cell(int N, int E, int L, const real* mu, const real* theta, const real* u, const int* cellEdge,
                                  const real* op, const real* lat, const real* par, const real* conv, const real* cmean, real* F) {
  LOOP1(i, N)
  for (int k = 0; k < L; k++) { F[(size_t)(2 * k) * N + i] = 0; F[(size_t)(2 * k + 1) * N + i] = 0; }
  const real grav = par[0], p0 = par[1], kappa = par[2], rd = par[3], bt = par[4], cw = par[5], kw = par[6], psrc = par[7],
             cmax = par[8], dc = par[9], dt = par[10];
  const real LN2 = (real)0.69314718055994531;
  real U[LMAX], pt[LMAX], pb[LMAX], T[LMAX], nn[LMAX], p = 0;
  for (int k = 0; k < L; k++) {
    real a = 0;
    for (int m = 0; m < 6; m++) {
      const int e = cellEdge[i * 6 + m];
      if (e < 0) break;
      a += op[(size_t)(i * 6 + m) * 2] * u[(size_t)k * E + e];
    }
    U[k] = a;
    pt[k] = p; p += grav * mu[(size_t)k * N + i]; pb[k] = p;
    T[k] = theta[(size_t)k * N + i] * pow((real)0.5 * (pt[k] + pb[k]) / p0, kappa);
  }
  for (int k = 0; k < L; k++) {                                // the stability across each layer's edges
    real s = 0;
    int c = 0;
    for (int j = k; j <= k + 1; j++) {
      if (j < 1 || j > L - 1) continue;
      const real th0 = theta[(size_t)(j - 1) * N + i], th1 = theta[(size_t)j * N + i];
      const real pm0 = (real)0.5 * (pt[j - 1] + pb[j - 1]), pm1 = (real)0.5 * (pt[j] + pb[j]);
      const real dz = fmax(rd * (real)0.5 * (T[j - 1] + T[j]) / grav * log(pm1 / fmax(pm0, (real)1)), (real)1);
      s += grav * (th0 - th1) / ((real)0.5 * (th0 + th1) * dz);
      c++;
    }
    nn[k] = sqrt(fmax(s / c, (real)1e-6));
  }
  int ks = -1;
  for (int k = 0; k < L; k++) if (pt[k] < psrc && psrc <= pb[k]) { ks = k; break; }
  if (ks <= 0) return;                                         // (the source must lie under the top layer)
  const real us = U[ks], rhos = psrc / (rd * T[ks]), Hs = rd * T[ks] / grav;
  const real wc = nn[ks] * kw / sqrt(kw * kw + (real)0.25 / (Hs * Hs));
  const int nc = (int)round(2 * cmax / dc) + 1;
  const fast usf = (fast)us, cwf = (fast)cw, cmf = (fast)cmax, dcf = (fast)dc, ln2 = (fast)LN2, kwf = (fast)kw, wcf = (fast)wc;
  fast Uf[LMAX], thr[LMAX];                                    // each layer's wind and its saturation threshold
  for (int k = 0; k < L; k++) {
    Uf[k] = (fast)U[k];
    const real rho = fmax(pt[k], (real)1) / (rd * T[k]);       // at the layer's top
    thr[k] = (fast)((real)0.5 * (rho / rhos) * kw / nn[k]);
  }
  real bsum = 0;
  for (int n = 0; n < nc; n++) {
    const fast c = -cmf + n * dcf, x = (c - usf) / cwf;
    if (c != usf) bsum += FEXP(-ln2 * x * x);
  }
  if (bsum <= 0) return;
  // (#188) the convective share fc of the launched flux goes where the storms are: each column's convective rain against
  // the planet's mean (the global flux unchanged); the rest stays uniform
  const real fc = par[11];
  const real amp = (conv != NULL && fc > 0 ? bt * ((1 - fc) + fc * conv[i] / fmax(cmean[0], (real)1e-30)) : bt) / bsum;
  real dep[LMAX];
  for (int k = 0; k < L; k++) dep[k] = 0;
  for (int n = 0; n < nc; n++) {
    const fast c = -cmf + n * dcf, cs = c - usf;
    if (cs == 0 || fabs(cs) * kwf >= wcf) continue;           // (no wave, or reflected)
    const fast x = cs / cwf, sf = cs > 0 ? (fast)1 : (fast)-1;
    const fast b0 = sf * FEXP(-ln2 * x * x);                   // m^2/s^2, before scaling
    int kd = 0;
#ifdef GWTHIN
    // gw_thin (V2-7c, #454): a nearly empty layer (under gw_thin kg/m^2: a theta class where the column's air does not reach) is passed
    // through, its wind no critical level and its edges no breaking: an empty class's wind ended the waves in the troposphere
    int kp = ks;
    for (int k = ks; k >= 1; k--) {
      if (k < ks && mu[(size_t)k * N + i] < par[16]) continue;
      const fast cu = c - Uf[k];
      if (cs * cu <= 0) { kd = kp; break; }
      if (b0 / (cu * cu * cu) >= thr[k]) { kd = k; break; }
      kp = k;
    }
#else
    for (int k = ks; k >= 1; k--) {
      const fast cu = c - Uf[k];
      if (cs * cu <= 0) { kd = k + 1; break; }                 // past its critical level: it ended in the layer below
      if (b0 / (cu * cu * cu) >= thr[k]) { kd = k; break; }
    }
#endif
    if (kd == 0 && sf * (c - Uf[0]) <= 0) kd = 1;              // (the top layer already past c)
    const real s = sf;
    const real room = fmax((real)0, s * (c - U[kd]) * mu[(size_t)kd * N + i] / dt - s * dep[kd]);
    dep[kd] += s * fmin(fabs(amp * (real)b0), room);
  }
  // (V2-7, #233) Kelvin waves: convection's eastward-only planetary waves, a flux gw_kel (Pa) where the column's convective rain
  // equals the planet's mean, trapped at the equator (exp(-(lat / kel_lat)^2)), over ground-relative phase speeds 0 to cmax
  // shaped exp(-ln 2 ((c - kel_c) / kel_cw)^2); launched where c exceeds the source's wind; planetary in scale, they do not
  // break as the gravity waves do but end at their critical level (the last layer whose wind is still short of c), the top layer
  // taking the rest, each layer at most what brings its wind to c in a step
  const real kel = par[12];
  if (kel > 0 && conv != NULL) {
    const real kc = par[13], kcw = par[14], kl = par[15];
    const real trap = exp(-(lat[i] / kl) * (lat[i] / kl));
    real ksum = 0;
    for (int n = 0; n < nc; n++) {
      const real c = -cmax + n * dc, x = (c - kc) / kcw;
      if (c > 0) ksum += exp(-LN2 * x * x);
    }
    const real ampk = ksum > 0 ? kel * trap * conv[i] / fmax(cmean[0], (real)1e-30) / ksum : (real)0;
    for (int n = 0; n < nc && ampk > 0; n++) {
      const real c = -cmax + n * dc;
      if (!(c > 0) || !(c > us)) continue;
      const real x = (c - kc) / kcw, b0 = exp(-LN2 * x * x);
      int kd = 0;
#ifdef GWTHIN
      { int kp = ks; for (int k = ks; k >= 1; k--) { if (k < ks && mu[(size_t)k * N + i] < par[16]) continue; if (!(c > U[k])) { kd = kp; break; } kp = k; } }
#else
      for (int k = ks; k >= 1; k--) if (!(c > U[k])) { kd = k + 1; break; }
#endif
      if (kd == 0 && !(c > U[0])) kd = 1;
      const real room = fmax((real)0, (c - U[kd]) * mu[(size_t)kd * N + i] / dt - dep[kd]);
      dep[kd] += fmin(ampk * b0, room);
    }
  }
  real net = 0;
  for (int k = 0; k < L; k++) net += dep[k];
  dep[ks] -= net;                                              // (what no layer could take)
  for (int k = 0; k < L; k++) F[(size_t)(2 * k) * N + i] = dep[k];
}

// (#188) the planet's area-mean convective rain, for gw_cell's convective source: one block
extern "C" __global__ void gw_mean(int N, const real* conv, const real* area, real* out) {
  __shared__ double sa[256], sb[256];
  double a = 0, b = 0;
  for (int i = threadIdx.x; i < N; i += blockDim.x) { a += (double)area[i] * (double)conv[i]; b += (double)area[i]; }
  sa[threadIdx.x] = a; sb[threadIdx.x] = b; __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (threadIdx.x < s) { sa[threadIdx.x] += sa[threadIdx.x + s]; sb[threadIdx.x] += sb[threadIdx.x + s]; } __syncthreads(); }
  if (threadIdx.x == 0) out[0] = (real)(sa[0] / sb[0]);
}

// The empty-cell brake (V2-7, #245): an edge wind blowing out of a cell whose layer is nearly empty moves no air (the floor's
// limiter, lay_scale, stops the flux), so no pressure answers it and the kinetic energy and Coriolis terms can drive it without
// bound (earth8's Yakutian break). Such an edge's wind relaxes over tau toward the wind of the cell it blows into (that cell's
// Perot wind along the edge's normal), in full where the upwind cell is at twice the floor and the downwind one holds twice
// thin; none where the upwind cell holds thin or the downwind one under thin (there #83's sharing applies). Exact
// exponential; the kinetic energy removed (or taken) goes to diss for vmix_heat.
// First the cells' Perot winds (east, north) per layer: W (2 L, N).
extern "C" __global__ void brake_cell(int N, int L, const real* u, const int* cellEdge, const real* op, int E, real* W) {
  LOOP1(i, N)
  for (int k = 0; k < L; k++) {
    real ue = 0, un = 0;
    for (int m = 0; m < 6; m++) {
      const int e = cellEdge[i * 6 + m];
      if (e < 0) break;
      const real v = u[(size_t)k * E + e];
      ue += op[(i * 6 + m) * 2] * v;
      un += op[(i * 6 + m) * 2 + 1] * v;
    }
    W[(size_t)(2 * k) * N + i] = ue;
    W[(size_t)(2 * k + 1) * N + i] = un;
  }
}

extern "C" __global__ void brake_edge(int N, int E, int L, const real* h, const int* eI, const int* eJ, const real* nrm, const real* W,
                                      real floor_, real thin, real tau, real dt, real* u, real* diss) {
  LOOP1(e, E)
  const int ci = eI[e], cj = eJ[e];
  real d = 0;
  for (int k = 0; k < L; k++) {
    real* pa = u + (size_t)k * E + e;
    const real a0 = *pa;
    const bool fromI = a0 > 0;
    const int cu = fromI ? ci : cj, cd = fromI ? cj : ci, s = fromI ? 2 : 0;
    const real hu = h[(size_t)k * N + cu], hd = h[(size_t)k * N + cd];
    const real fu = fmin((real)1, fmax((real)0, (thin - hu) / (thin - 2 * floor_)));
    const real fd = fmin((real)1, fmax((real)0, (hd - thin) / thin));
    const real f = fu * fd;
    if (!(f > 0)) continue;
    const real tg = W[(size_t)(2 * k) * N + cd] * nrm[e * 4 + s] + W[(size_t)(2 * k + 1) * N + cd] * nrm[e * 4 + s + 1];
    const real a1 = tg + (a0 - tg) * exp(-f * dt / tau);
    *pa = a1;
    d += (real)0.5 * (real)0.5 * (hu + hd) * (a0 * a0 - a1 * a1);
  }
  diss[e] += d;
}

// top_tau (V2-7c, #480): the waves that reach the model's top dissipate there (radiative damping and breaking above ~10 hPa); with
// no dissipation they reflect and, steady and conservative, exert no drag, and the winter vortices stayed at radiative equilibrium
// (75 S 175.5 K at 11 hPa in July, 75 N 181.6 K at 12 hPa in January, ~190 / ~205 K observed) despite 270-440 m of wave 1 at 30 hPa.
// The top ntop layers' winds relax to rest over tau (s), as low-top models' upper drag (the drag drives the poleward drift and the polar
// sinking that warm the winter pole); the kinetic energy removed is added to diss (J/m^2 per edge), returned as heat
extern "C" __global__ void top_edge(int N, int E, int ntop, const real* h, const int* eI, const int* eJ, real tau, real dt, real* u,
                                    real* diss) {
  LOOP1(e, E)
  const real f = exp(-dt / tau);
  real d = 0;
  for (int k = 0; k < ntop; k++) {
    real* pa = u + (size_t)k * E + e;
    const real a0 = *pa, a1 = a0 * f;
    *pa = a1;
    d += (real)0.5 * (real)0.5 * (h[(size_t)k * N + eI[e]] + h[(size_t)k * N + eJ[e]]) * (a0 * a0 - a1 * a1);
  }
  diss[e] += d;
}

// (#511) The lid on the eddies only (top_mode 1): the top ntop layers' edge winds relax over tau toward tgt, the zonally symmetric wind
// fitted to them by latitude (orodrag.EddyLid), so the waves reaching the lid are absorbed while the zonal-mean flow keeps its momentum:
// a drag on the zonal-mean flow at the lid acts on the whole column below by downward control (Shepherd, Semeniuk & Koshyk 1996) and
// held the southern eddy-driven jet equatorward. The kinetic energy removed goes to diss.
// eddy_fit: one thread per (layer, band): the band's zonally symmetric U, V from its edges (off, idx: the bands' edge lists) by the
// precomputed inverse of the least-squares normal matrix (ixx, ixy, iyy); into UV[(k nbin + b) 2 + 0/1]
extern "C" __global__ void eddy_fit(int nbin, int ntop, int E, const int* off, const int* idx, const real* wx, const real* wy,
                                    const real* ixx, const real* ixy, const real* iyy, const real* u, real* UV) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nbin * ntop) return;
  const int k = t / nbin, b = t % nbin;
  real rx = 0, ry = 0;
  for (int j = off[b]; j < off[b + 1]; j++) { const int e = idx[j]; const real a = u[(size_t)k * E + e]; rx += wx[e] * a; ry += wy[e] * a; }
  UV[2 * t] = ixx[b] * rx + ixy[b] * ry;
  UV[2 * t + 1] = ixy[b] * rx + iyy[b] * ry;
}

extern "C" __global__ void top_eddy(int N, int E, int ntop, int nbin, const real* h, const int* eI, const int* eJ, real tau, real dt, real* u,
                                    const int* bin, const real* ex, const real* ey, const real* UV, real* diss) {
  LOOP1(e, E)
  const real f = exp(-dt / tau);
  real d = 0;
  for (int k = 0; k < ntop; k++) {
    real* pa = u + (size_t)k * E + e;
    const size_t o = 2 * ((size_t)k * nbin + bin[e]);
    const real t = UV[o] * ex[e] + UV[o + 1] * ey[e], a0 = *pa, a1 = t + (a0 - t) * f;
    *pa = a1;
    d += (real)0.5 * (real)0.5 * (h[(size_t)k * N + eI[e]] + h[(size_t)k * N + eJ[e]]) * (a0 * a0 - a1 * a1);
  }
  diss[e] += d;
}

// The flux-consistent wind (V2-7, #247): the floor's limiter (lay_scale) lets a cell send out only the share s of its layer's outflow
// that it holds above the floor, but the dynamics' edge wind keeps its full speed, a wind that moved no air (earth8's Yakutian break:
// nothing answers it, and the kinetic energy and Coriolis terms drive it without bound). After the step, an edge wind blowing the way
// its layer's flux went, out of a cell whose outflow was cut to s < 1, keeps s of itself: the speed the air it moved had. F and scale
// are the step's last stage's (Layers.F, Layers.scale); the kinetic energy removed goes to diss (J/m² per edge) for vmix_heat.
#ifndef WCAPM_MU
#define WCAPM_MU 200.0
#endif
extern "C" __global__ void wind_cap(int N, int E, int L, const real* h, const int* eI, const int* eJ, const real* F, const real* scale,
                                    real* u, real* diss) {
  LOOP1(e, E)
  const int ci = eI[e], cj = eJ[e];
  real d = 0;
  for (int k = 0; k < L; k++) {
    const real f = F[(size_t)k * E + e];
    real* pa = u + (size_t)k * E + e;
    const real a0 = *pa;
    if (!(f * a0 > 0)) continue;
    const real s = scale[(size_t)k * N + (f > 0 ? ci : cj)];
    if (!(s < 1)) continue;
    const real a1 = s * a0;
    *pa = a1;
    d += (real)0.5 * (real)0.5 * (h[(size_t)k * N + ci] + h[(size_t)k * N + cj]) * (a0 * a0 - a1 * a1);
#ifdef WCAPM
    // (#510) the momentum the cap takes is not destroyed: it goes to the nearest layer at this edge holding real air (edge mass at least
    // WCAPM_MU kg/m^2, searched below and above alternately), its kinetic energy change booked with the rest. Destroyed, it drained the
    // lower troposphere wherever the cold classes meet the zone's top: there the floor's limiter acts on most steps, and the thin layers'
    // winds the cap cut were refilled from their neighbours (thin_wind) each step, a steady sink of the westerlies' momentum
    {
      const real mk = (real)0.5 * (h[(size_t)k * N + ci] + h[(size_t)k * N + cj]);
      const real dp = mk * (a0 - a1);
      for (int r = 1; r < L; r++) {
        int j = -1;
        for (int sgn = 0; sgn < 2 && j < 0; sgn++) {
          const int jj = sgn == 0 ? k + r : k - r;
          if (jj < 0 || jj >= L) continue;
          if ((real)0.5 * (h[(size_t)jj * N + ci] + h[(size_t)jj * N + cj]) >= (real)WCAPM_MU) j = jj;
        }
        if (j < 0) continue;
        const real mj = (real)0.5 * (h[(size_t)j * N + ci] + h[(size_t)j * N + cj]);
        real* pj = u + (size_t)j * E + e;
        const real b0 = *pj, b1 = b0 + dp / mj;
        *pj = b1;
        d += (real)0.5 * mj * (b0 * b0 - b1 * b1);
        break;
      }
    }
#endif
  }
  diss[e] += d;
}
