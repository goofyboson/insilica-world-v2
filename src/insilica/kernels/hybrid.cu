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
#define LMAX 16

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
                                     real p0, const real* h, real* theta, real* q, real* cw, real* wx, int efix, real relax, const real* stars) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  real mu[LMAX], F[LMAX], hn[LMAX], th[LMAX], X[LMAX], Xq[LMAX], Xw[LMAX], pib[LMAX];
  real M = 0;
  for (int k = 0; k < L; k++) { mu[k] = h[(size_t)k * N + i]; th[k] = theta[(size_t)k * N + i]; M += mu[k]; F[k] = 0; }
  const int k0 = L - n;                                      // (the zone's top layer)
  // across the zone's interfaces and its top: the mass below each minus its share
  real c = 0, C = 0;
  for (int j = L - 2; j >= k0 - 1; j--) { c += mu[j + 1]; C += frac[j + 1 - k0] * top * M; F[j] = c - C; }
  // (relax < 1: a share of the way back each step, so the layers' quick swings are not mixed through upwind every step)
  if (relax < 1) for (int j = L - 2; j >= k0 - 1; j--) F[j] *= relax;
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
  for (int k = 0; k < L; k++) {
    hn[k] = mu[k]; X[k] = mu[k] * th[k];
    Xq[k] = q ? mu[k] * q[(size_t)k * N + i] : (real)0;
    Xw[k] = cw ? mu[k] * cw[(size_t)k * N + i] : (real)0;
  }
  for (int j = 0; j + 1 < L; j++) {
    const real v = F[j];
    if (v == 0) continue;
    const int d = v > 0 ? j + 1 : j;
    const bool set = ct[j] >= 0;
    const real xt = set ? ct[j] : th[d], xq = set ? cq[j] : (q ? q[(size_t)d * N + i] : (real)0),
               xw = set ? cwc[j] : (cw ? cw[(size_t)d * N + i] : (real)0);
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
