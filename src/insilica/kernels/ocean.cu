// The ocean's coupling to the air and its mixed layer (stage V2-3, decisions #64-#71).
//
// Ocean layers k = 0 (the mixed layer) to L - 1 (the abyss), thickness h (m), temperature T (K) and salinity S (psu): the
// layers' density steps g' are fixed (decision #64); T and S set the column's convection and mixing (decision #76). On the
// same grid as the air (layer-major arrays, one thread per cell or edge).

typedef REAL real;
#define LMAX 20

#define LOOP1(i, n) const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= (n)) return;

// Wind stress (decision #65): the air's bottom layer (mass per area ma) and the ocean's mixed layer (mo = rho_w h) are
// pulled toward each other by the stress tau = c (u_air - u_ocean), integrated exactly over the step: their difference
// decays as exp(-c (1/ma + 1/mo) dt) and their mass-weighted mean (the column's momentum) is unchanged. The kinetic
// energy removed, 0.5 ma mo / (ma + mo) (du0^2 - du1^2) per unit area at the edge, goes to diss (J/m^2; booked as the
// air's heat); the stress the ocean received (N/m^2) is added to tau_acc as tau^2 dt (for the mixed layer's u*).
extern "C" __global__ void couple_stress(int N, int E, int La, const real* ha, real* ua, const real* ho, real* uo, const int* eI,
                                         const int* eJ, real c, real rho_w, real dt, real* diss, real* tau_acc, const real* wall, real land_drag, const real* cd) {
  LOOP1(e, E)
  const int b = La - 1;
  // the surface layer's drag (V2-6b, #114): rho C_D U at the edge from its two cells, over land and sea alike
  if (cd) { c = (real)0.5 * (cd[eI[e]] + cd[eJ[e]]); land_drag = 1; }
  const real ma = (real)0.5 * (ha[(size_t)b * N + eI[e]] + ha[(size_t)b * N + eJ[e]]);
  real* pa = ua + (size_t)b * E + e;
  real* po = uo + e;
  const real a0 = *pa;
  if (wall && wall[e] == 0) {                     // a wall (#79): the water cannot move across it, the air drags on it
    const real du1 = a0 * exp(-land_drag * c / ma * dt);
    *pa = du1;
    diss[e] = (real)0.5 * ma * (a0 * a0 - du1 * du1);
  } else {
    const real mo = rho_w * (real)0.5 * (ho[eI[e]] + ho[eJ[e]]);
    const real mean = (ma * *pa + mo * *po) / (ma + mo);
    const real du0 = *pa - *po;
    const real du1 = du0 * exp(-c * (1 / ma + 1 / mo) * dt);
    *pa = mean + mo / (ma + mo) * du1;
    *po = mean - ma / (ma + mo) * du1;
    diss[e] = (real)0.5 * ma * mo / (ma + mo) * (du0 * du0 - du1 * du1);
  }
  const real tau = ma * (a0 - *pa) / dt;
  tau_acc[e] += tau * tau * dt;
}

// The column physics' buoyancy (decision #76): b / g = alpha theta + alpha2 theta^2 / 2 - beta S (theta = T - 273.15 K,
// S in psu), so the expansion coefficient alpha + alpha2 theta falls toward freezing, where salt rules the density; the
// layers' density steps g' for the currents stay fixed (decision #64).
struct Eos { real g, a, a2, beta; };
__device__ __forceinline__ real buoy(real T, real S, const Eos& q) {
  const real th = T - (real)273.15;
  return q.g * (q.a * th + (real)0.5 * q.a2 * th * th - q.beta * S);
}
__device__ __forceinline__ real expand(real T, const Eos& q) { return q.a + q.a2 * (T - (real)273.15); }

// Convective adjustment (decisions #66, #71, #76): wherever a layer is denser than the one below, the two mix their heat
// and salt completely (both conserved, interfaces unmoved: the layers' g' is fixed, so convection moves heat and salt, not
// water); repeated until the column is stable (a mixed pair is merged into a block that is mixed again with the next).
__device__ void adjust(int N, int L, int i, const real* h, real* T, real* S, const Eos& q) {
  real hb[LMAX], Tb[LMAX], Sb[LMAX];
  int first[LMAX], nb = 0;
  for (int k = 0; k < L; k++) {                                 // blocks of mixed layers, top down
    hb[nb] = h[(size_t)k * N + i]; Tb[nb] = T[(size_t)k * N + i]; Sb[nb] = S[(size_t)k * N + i]; first[nb] = k; nb++;
    while (nb > 1 && buoy(Tb[nb - 2], Sb[nb - 2], q) < buoy(Tb[nb - 1], Sb[nb - 1], q)) {   // the block above is denser
      const real hs = hb[nb - 2] + hb[nb - 1];
      Tb[nb - 2] = (hb[nb - 2] * Tb[nb - 2] + hb[nb - 1] * Tb[nb - 1]) / hs;
      Sb[nb - 2] = (hb[nb - 2] * Sb[nb - 2] + hb[nb - 1] * Sb[nb - 1]) / hs;
      hb[nb - 2] = hs;
      nb--;
    }
  }
  for (int j = 0; j < nb; j++) {
    const int k1 = j + 1 < nb ? first[j + 1] : L;
    for (int k = first[j]; k < k1; k++) { T[(size_t)k * N + i] = Tb[j]; S[(size_t)k * N + i] = Sb[j]; }
  }
}

// Sunlight passing depth z (Paulson & Simpson 1977, clear water; decision #70) and its integral from the surface.
__device__ __forceinline__ real sun_f(real z, real R, real z1, real z2) { return R * exp(-z / z1) + (1 - R) * exp(-z / z2); }
__device__ __forceinline__ real sun_int(real z, real R, real z1, real z2) {
  return -(R * z1 * expm1(-z / z1) + (1 - R) * z2 * expm1(-z / z2));
}

// The surface buoyancy flux that a mixed layer of depth h must work against (decision #74): heat absorbed at depth z
// takes (h/2 - z) per unit buoyancy to mix through the layer against h/2 at the surface, so the sunlight counts with
// 1 + f(h) - (2/h) int_0^h f dz (the light passing the base not at all), the other fluxes in full. Heating > 0.
__device__ __forceinline__ real kt_buoy(real h, real Bns, real Bsw, real R, real z1, real z2) {
  return Bns + Bsw * (1 + sun_f(h, R, z1, z2) - 2 * sun_int(h, R, z1, z2) / h);
}

// The turbulent energy left at the base of a layer of depth h (Kraus-Turner): wind stirring 2 m u*^3 less the work
// against heating (all of it, h B) or plus a share n of the convection's (n h |B|, cooling) (decision #74).
__device__ __forceinline__ real kt_energy(real h, real us3, real B, real m_kt, real n_kt) {
  return 2 * m_kt * us3 - (real)0.5 * h * ((1 + n_kt) * B + (1 - n_kt) * fabs(B));
}

// The mixed layer over one mixing interval (decisions #66, #67, #71, #74, #76), per column:
// 1. Convective adjustment (above).
// 2. Entrainment (Kraus-Turner, as simplified by Gaspar 1988): the turbulent energy available at the layer's base,
//    P(h) = kt_energy (above) with the interval's mean buoyancy flux B(h) (kt_buoy, from qns, the non-solar heat flux,
//    qfw, the fresh water in (rain - evaporation - freezing, kg/m^2/s, as salt's buoyancy beta S_ref), and qsun, the
//    sunlight entering the water), deepens the layer at w_e = P / (h db) (db: the buoyancy jump at its base) when P > 0;
//    when P <= 0 the layer shoals to the depth where P = 0 (the Monin-Obukhov depth, by bisection since B depends on h),
//    detraining its own water. u*^3 = (tau / rho_w)^(3/2) from the interval's rms stress.
// The mixed layer trades water with the thermocline layer below it only; the deeper interfaces move with the dynamics
// (and the adjustment mixes their temperatures). wx (L - 1 rows, m, > 0 up into the layer above) is then applied with
// Layers.exchange (mass, temperature and momentum together); each layer keeps at least hmin.
// Entrainment needs a stratified base: below a jump of g alpha_ref dTmin the layers are effectively mixed already (the
// adjustment did it, by mixing T and S without moving the interface) and entraining would only move thickness; the mixed layer stays at most
// hmax deep (Earth's deepest winter mixed layers) (decision #68).
// 3. The interior interfaces (V2-6d, #163), below layers k >= 1: water crosses them, which the fixed density steps (#64) alone never
//    let it. Deep-water formation (dwf > 0): where the surface is losing buoyancy (convection driven from the top; not sunlight
//    reaching through thin layers and lightening the one below, #167) and convection has made layer k as dense as the layer below it (the adjustment
//    mixed them into one block), its water above hmin is that layer's water, and joins it. Mixing across the interface
//    (kappa_d, m^2/s; Munk 1966): the diffusion of density across it, carried in fixed classes as the lower layer's water rising
//    into the upper one at w = 2 kappa_d / (h_k + h_k+1) (the interface's step over the distance between the layers' middles),
//    the overturning's return. Both go with the mixed layer's trade in wx (moved with heat, salt and momentum by Layers.exchange).
extern "C" __global__ void ocn_column(int N, int L, const real* h, real* T, real* S, const real* taum, const real* qns,
                                      const real* qfw, const real* qsun, real grav, real alpha, real alpha2, real beta, real S_ref,
                                      real alpha_ref, real rho_w, real cw, real m_kt, real n_kt, real hmin, real hmax, real dTmin,
                                      real R, real z1, real z2, real dt, real* wx, const real* land, real kappa_d, real dwf,
                                      const real* shear, real ri_b, real reach, real h_ent, const real* Tc, real det_class, const real* Sc) {
  LOOP1(i, N)
  if (land && land[i] > (real)0.5) {                            // no water here (decision #84)
    for (int k = 0; k < L - 1; k++) wx[(size_t)k * N + i] = 0;
    return;
  }
  const Eos q = {grav, alpha, alpha2, beta};
  adjust(N, L, i, h, T, S, q);
  const real h0 = h[i], h1 = h[(size_t)N + i];
  // reach (V2-6d, #170): the mixed layer's base meets the first layer below it with water above the floor; layers emptied to
  // their floor between them are passed through (a real mixed layer deepening into the thermocline does not stop at a
  // class that is absent there). Without it, it trades with layer 1 alone, and an emptied layer 1 cut it off from the cold water.
  int kb = 1;
  if (reach > 0) while (kb < L - 1 && h[(size_t)kb * N + i] - hmin < 1) kb++;
  const real T0 = T[i], T1 = T[(size_t)kb * N + i];
  const real us = sqrt(taum[i] / rho_w);                        // u* from the interval's rms stress (N/m^2)
  const real us3 = us * us * us;
  const real ga = grav * expand(T0, q);
  const real Bns = ga * qns[i] / (rho_w * cw) + grav * beta * S_ref * qfw[i] / rho_w, Bsw = ga * qsun[i] / (rho_w * cw);
  const real P = kt_energy(h0, us3, kt_buoy(h0, Bns, Bsw, R, z1, z2), m_kt, n_kt);
  const real db = buoy(T0, S[i], q) - buoy(T1, S[(size_t)kb * N + i], q);
  real dm = 0;
  if (P > 0) {
    if (db > grav * alpha_ref * dTmin) dm = P / (h0 * db) * dt;
  } else {
    // shoal to the depth in [hmin, h0] where the energy balances (P(h0) <= 0), or to hmin if it is short there too
    real lo = hmin, hi = h0;
    if (kt_energy(lo, us3, kt_buoy(lo, Bns, Bsw, R, z1, z2), m_kt, n_kt) > 0)
      for (int it = 0; it < 50; it++) {
        const real mid = (real)0.5 * (lo + hi);
        if (kt_energy(mid, us3, kt_buoy(mid, Bns, Bsw, R, z1, z2), m_kt, n_kt) > 0) lo = mid; else hi = mid;
      }
    dm = lo - h0;
  }
  // Shear instability at the base (V2-6d, #168; Price, Weller & Pinkel 1986): with the velocity jump du = |u_0 - u_1| the
  // bulk Richardson number db h0 / du^2 below ri_b mixes the layer below in until it is ri_b again. Taking in d of the layer
  // below scales the jumps of buoyancy and velocity alike by h0 / (h0 + d), so Ri = db (h0 + d)^2 / (du^2 h0): the depth
  // h0 + d = sqrt(ri_b du^2 h0 / db). The exchange carries the momentum with the water, which closes the jump.
  if (shear && ri_b > 0 && db > 0) {
    const real du = shear[i];
    const real hn = sqrt(ri_b * du * du * h0 / db);
    if (hn - h0 > dm) dm = hn - h0;
  }
  // Upwelling (V2-6d, #173): where the currents' divergence has thinned the mixed layer below h_ent, it takes water from below to
  // h_ent again, whatever the turbulence (Anderson & McCreary 1985's minimum thickness): Ekman divergence draws the thermocline
  // up by continuity. Without it the layer's floor (hmin) stopped the divergence itself: half the equatorial Pacific sat there.
  if (h_ent > 0 && h0 + dm < h_ent) dm = h_ent - h0;
  real up_max = h1 - hmin;
  // (#170) in one interval only down to the first layer with water, kb, through the emptied ones above it: its jump db set the entrainment
  if (reach > 0) { up_max = 0; for (int k = 1; k <= kb; k++) up_max += fmax(h[(size_t)k * N + i] - hmin, (real)0); }
  if (hmax - h0 < up_max) up_max = hmax - h0;
  const real dn_max = h0 - hmin;
  if (dm > up_max) dm = up_max > 0 ? up_max : (real)0;
  if (-dm > dn_max) dm = dn_max > 0 ? -dn_max : (real)0;
  wx[i] = dm;
  // (#170) what layer 1 lacks comes up through it from below: add[k], the water passing up across the interface below layer k.
  // (#189) Taken first, so formation and mixing see it: across an interface water already passes up through, no layer's water
  // forms downward (with ri_b's deep targets the two together emptied a layer below its floor: NaN in 3 days, earth7o5)
  real add[LMAX + 1];
  for (int k = 0; k <= LMAX; k++) add[k] = 0;
  if (reach > 0 && dm > 0) {
    real rem = dm - fmax(h1 - hmin, (real)0);
    for (int k = 1; k < L - 1 && rem > 0; k++) {
      add[k] = rem;
      rem -= fmax(h[(size_t)(k + 1) * N + i] - hmin, (real)0);
    }
  }
  real gave = dm > 0 ? dm - add[1] : (real)0;                   // (what layer k's own water already gives the layer above)
  for (int k = 1; k < L - 1; k++) {
    const real hk = h[(size_t)k * N + i], hb = h[(size_t)(k + 1) * N + i];
    real v = 0;
    if (dwf > 0 && Bns < 0 && add[k] <= 0 && buoy(T[(size_t)k * N + i], S[(size_t)k * N + i], q) <= buoy(T[(size_t)(k + 1) * N + i], S[(size_t)(k + 1) * N + i], q))
      v = -fmax(hk - hmin - gave, (real)0);                    // formed: down into the layer below
    else if (kappa_d > 0)
      v = fmin(2 * kappa_d / (hk + hb) * dt, fmax(hb - hmin - (add[k] - add[k + 1]), (real)0));   // mixed: up from it
    wx[(size_t)k * N + i] = v + add[k];
    gave = (v > 0 ? v : (real)0) + (add[k] - add[k + 1]);         // (the next layer's own water passed up through this one)
  }
  // (#194) the water the mixed layer leaves behind joins the class of its own density (the isopycnal models' detrainment), passing
  // down through the lighter classes above it; water lighter than every class joins the lightest. Without it, it all joined layer 1
  // whatever its temperature (polar winter water into the 26 C class: 55,000 Sv a year in and out again through the class sorting)
  if (Tc && det_class > 0 && dm < 0) {
    int ks = 1;
    const real b0 = buoy(T0, S[i], q);                         // (by density, as the class sorting: fresh polar water is light)
    for (int k = 2; k < L; k++)
      if (b0 <= (real)0.5 * (buoy(Tc[k - 1], Sc ? Sc[k - 1] : S_ref, q) + buoy(Tc[k], Sc ? Sc[k] : S_ref, q))) ks = k;
    for (int k = 1; k < ks; k++) wx[(size_t)k * N + i] += dm;
  }
}

// Convective adjustment before every ocean step (decision #66): heat mixed downward wherever surface cooling made a layer
// colder than the one below (with T-dependent density, left for the daily mixing, g' went negative between mixings).
// The currents' buoyancy (V2-6d, #166): sigma_k = g (rho_k - rho_0) / rho_0 = -b(T_k, S_k - S_ref) of each layer, from the
// column physics' equation of state. A layer lighter than the one above it (between the adjustments; currents carry T)
// counts as neutral, as dense as that one: a hydrostatic layer cannot overturn, and its interface's waves would grow.
extern "C" __global__ void ocn_sigma(int N, int L, const real* T, const real* S, real grav, real alpha, real alpha2, real beta,
                                     real S_ref, real* sig) {
  LOOP1(i, N)
  const Eos q = {grav, alpha, alpha2, beta};
  real prev = -1e30;
  for (int k = 0; k < L; k++) {
    const real s = fmax(-buoy(T[(size_t)k * N + i], S[(size_t)k * N + i] - S_ref, q), prev);
    sig[(size_t)k * N + i] = s;
    prev = s;
  }
}

extern "C" __global__ void ocn_overturn(int N, int L, const real* h, real* T, real* S, real grav, real alpha, real alpha2,
                                        real beta, const real* land) {
  LOOP1(i, N)
  if (land && land[i] > (real)0.5) return;
  const Eos q = {grav, alpha, alpha2, beta};
  adjust(N, L, i, h, T, S, q);
}

// Fresh water into the mixed layer every air step (decision #76): rain less evaporation, and less the water frozen into
// sea ice (ice melting gives it back), as a virtual salt flux at the reference salinity: dS0 = -S_ref fw / (rho_w h0).
// Salt is conserved up to S_ref times the water the air, the ice and the land store. fw_acc sums fw (kg/m^2) for the mixing.
// A coast also receives the water waiting at its mouth (kg/m^2; decision #85), which it empties.
extern "C" __global__ void ocn_fresh(int N, const real* h, real* S, const real* evap, const real* rain, const real* ice,
                                     real* ice_prev, real S_ref, real rho_w, real dt, real* fw_acc, const real* land, real* mouth, real fw_local,
                                     real* hw, real* M, const real* area, real hfloor) {
  LOOP1(i, N)
  if (land && land[i] > (real)0.5) return;
  real fw = (rain[i] - evap[i]) * dt - (ice[i] - ice_prev[i]);
  if (mouth) { fw += mouth[i]; mouth[i] = 0; }
  // fw_local (V2-6d, #165): the fresh water comes with its volume: the mixed layer thickens by fw / rho_w (hw, its tracer mass M
  // with it) at its own temperature, its salt kept (S h unchanged: exact, and never below 0); else the virtual flux at S_ref (#76)
  if (fw_local > 0) {
    const real h1 = fmax(h[i] + fw / rho_w, fmin(h[i], hfloor));   // (a sea with no way in evaporating dry: kept at hfloor (10 m), its salt still kept;
                                                                  // #441: the hybrid's 1 m, its 10 m top layer then losing what evaporates)
    S[i] *= h[i] / h1;
    hw[i] = h1;
    M[i] = h1 * area[i];
  } else S[i] -= S_ref * fw / (rho_w * h[i]);
  ice_prev[i] = ice[i];
  fw_acc[i] += fw;
}

// Mixing along the layers (V2-6d, #164): the mesoscale eddies a ~480 km cell cannot resolve stir heat and salt along each layer,
// as every coarse ocean model's along-isopycnal diffusion (Redi 1982; kappa_h ~ 500-2000 m^2/s): across each open edge the
// flux kappa_h h_e (X_j - X_i) le / de, h_e the thinner side's thickness (a layer squeezed to its floor passes little); exactly
// conserved (each edge's flux is the same seen from both cells), over the mixing interval dt. Out to Tn, Sn (then copied back).
extern "C" __global__ void ocn_diffuse(int N, int L, const real* h, const real* T, const real* S, real* Tn, real* Sn, const int* cellEdge,
                                       const int* eI, const int* eJ, const real* le, const real* de, const real* areaCell,
                                       const real* wall, real kappa_h, real dt) {
  LOOP1(i, N)
  for (int k = 0; k < L; k++) {
    const size_t a = (size_t)k * N;
    const real hi = h[a + i], Ti = T[a + i], Si = S[a + i];
    real fT = 0, fS = 0;
    for (int m = 0; m < 6; m++) {
      const int e = cellEdge[i * 6 + m];
      if (e < 0) break;
      if (wall && wall[e] == 0) continue;
      const int j = eI[e] == i ? eJ[e] : eI[e];
      const real he = fmin(hi, h[a + j]), c = kappa_h * he * le[e] / de[e] * dt;
      fT += c * (T[a + j] - Ti);
      fS += c * (S[a + j] - Si);
    }
    Tn[a + i] = Ti + fT / (hi * areaCell[i]);
    Sn[a + i] = Si + fS / (hi * areaCell[i]);
  }
}

// (V2-7c, #524) The eddies' stirring along density surfaces instead of along the layers (Redi 1982; the neutral diffusion of Shao et al. 2020,
// MOM6): the fixed layers lie level across the ocean's sloping density surfaces, and mixing along them carries heat across density (the
// Veronis effect: 0.18 of 0.25 PW at 55S). Each edge's two columns get their density at the layers' interfaces (T, S linear between layer middles,
// density made monotone); the interfaces' densities of both, merged, cut the columns into sublayers of equal density, and each exchanges heat and
// salt at kappa on the harmonic mean of its two thicknesses, only down the layers' own difference too. Within both columns' mixed layers the
// eddies stir along the surface: the layers' own mixing as in ocn_diffuse. Always worked from cell eI's side: exactly conserved.
extern "C" __global__ void ocn_neutral(int N, int L, const real* h, const real* T, const real* S, real* Tn, real* Sn, const int* cellEdge,
                                       const int* eI, const int* eJ, const real* le, const real* de, const real* areaCell,
                                       const real* wall, const real* hml, real grav, real alpha, real alpha2, real beta, real kappa, real dt) {
  LOOP1(i, N)
  const Eos eq = {grav, alpha, alpha2, beta};
  real fT[LMAX], fS[LMAX];
  for (int k = 0; k < L; k++) fT[k] = fS[k] = 0;
  for (int m = 0; m < 6; m++) {
    const int e = cellEdge[i * 6 + m];
    if (e < 0) break;
    if (wall && wall[e] == 0) continue;
    const int c2[2] = {eI[e], eJ[e]};
    const int me = c2[0] == i ? 0 : 1;
    const real c = kappa * le[e] / de[e] * dt;
    real hh[2][LMAX], TT[2][LMAX], SS[2][LMAX], Te[2][LMAX + 1], Se[2][LMAX + 1], re[2][LMAX + 1];
    int k0[2];
    for (int s = 0; s < 2; s++) {
      real z = 0; k0[s] = -1;
      for (int k = 0; k < L; k++) {
        const size_t o = (size_t)k * N + c2[s];
        hh[s][k] = h[o]; TT[s][k] = T[o]; SS[s][k] = S[o];
        if (k0[s] < 0 && k > 0 && z + (real)0.5 * h[o] > hml[c2[s]]) k0[s] = k;
        z += h[o];
      }
      if (k0[s] < 0) k0[s] = L;
      Te[s][0] = TT[s][0]; Se[s][0] = SS[s][0]; Te[s][L] = TT[s][L - 1]; Se[s][L] = SS[s][L - 1];
      for (int k = 1; k < L; k++) {
        const real w = hh[s][k - 1] / (hh[s][k - 1] + hh[s][k]);
        Te[s][k] = TT[s][k - 1] + w * (TT[s][k] - TT[s][k - 1]); Se[s][k] = SS[s][k - 1] + w * (SS[s][k] - SS[s][k - 1]);
      }
      for (int k = 0; k <= L; k++) { re[s][k] = -buoy(Te[s][k], Se[s][k], eq); if (k > 0) re[s][k] = fmax(re[s][k], re[s][k - 1]); }
    }
    const int kt = k0[0] < k0[1] ? k0[0] : k0[1];
    for (int k = 0; k < kt; k++) {
      const real q = (me == 0 ? c : -c) * fmin(hh[0][k], hh[1][k]);
      fT[k] += q * (TT[1][k] - TT[0][k]); fS[k] += q * (SS[1][k] - SS[0][k]);
    }
    int k[2] = {k0[0], k0[1]};
    if (k[0] >= L || k[1] >= L) continue;
    real x[2] = {0, 0}, r = fmax(re[0][k[0]], re[1][k[1]]);
    // bring each column to the first density both have
    for (int s = 0; s < 2; s++) {
      while (k[s] < L && re[s][k[s] + 1] <= r && re[s][k[s]] < r) k[s]++;
      if (k[s] < L && r > re[s][k[s]]) x[s] = (r - re[s][k[s]]) / (re[s][k[s] + 1] - re[s][k[s]]);
    }
    while (k[0] < L && k[1] < L) {
      const real r2 = fmin(re[0][k[0] + 1], re[1][k[1] + 1]);
      real y[2], t[2], q[2], d[2];
      for (int s = 0; s < 2; s++) {
        const int j = k[s]; const real a = re[s][j], b = re[s][j + 1];
        y[s] = r2 >= b ? (real)1 : fmin((real)1, fmax(x[s], (r2 - a) / (b - a)));
        const real xm = (real)0.5 * (x[s] + y[s]);
        t[s] = Te[s][j] + xm * (Te[s][j + 1] - Te[s][j]); q[s] = Se[s][j] + xm * (Se[s][j + 1] - Se[s][j]);
        d[s] = hh[s][j] * (y[s] - x[s]);
      }
      if (d[0] > 0 && d[1] > 0) {
        const real g = c * 2 * d[0] * d[1] / (d[0] + d[1]), sg = me == 0 ? (real)1 : (real)-1;
        const real dT = t[1] - t[0], dS = q[1] - q[0];
        if (dT * (TT[1][k[1]] - TT[0][k[0]]) > 0) fT[k[me]] += sg * g * dT;
        if (dS * (SS[1][k[1]] - SS[0][k[0]]) > 0) fS[k[me]] += sg * g * dS;
      }
      const bool n0 = y[0] >= (real)1, n1 = y[1] >= (real)1;
      x[0] = y[0]; x[1] = y[1];
      if (n0) { k[0]++; x[0] = 0; }
      if (n1) { k[1]++; x[1] = 0; }
      if (!n0 && !n1) break;
    }
  }
  for (int k = 0; k < L; k++) {
    const size_t o = (size_t)k * N + i;
    Tn[o] = T[o] + fT[k] / (h[o] * areaCell[i]); Sn[o] = S[o] + fS[k] / (h[o] * areaCell[i]);
  }
}

// (V2-7c, #515) The mesoscale eddies' bolus transport (Gent & McWilliams 1990): a ~480 km cell resolves none of the baroclinic eddies
// that flatten the ocean's density surfaces, so every coarse ocean model parameterizes them; in a layered ocean the parameterization is
// the diffusion of the interior interfaces' depths, de/dt = div(kappa_gm grad e) (Gent, Willebrand, McDougall & McWilliams 1995), the
// layers' volume moved with its heat and salt (upwind), each column's volume unchanged. Interfaces k0+1 .. L-1 only: the surface, the
// fixed layers' base (k0, at a fixed depth) and the sea floor are not diffused. Each interface's exchange at an edge is the same seen
// from both cells (exactly conserved; each column's volume kept), capped by its two donors' volume above hmin (a twelfth of it per
// interface and edge over dt). Out to hn, Tn, Sn and M (h area).
extern "C" __global__ void ocn_gm(int N, int L, int k0, const real* h, const real* T, const real* S, real* hn, real* Tn, real* Sn, real* M,
                                  const int* cellEdge, const int* eI, const int* eJ, const real* le, const real* de, const real* areaCell,
                                  const real* wall, const real* land, real kappa, real hmin, real dt) {
  LOOP1(i, N)
  if (land && land[i] > (real)0.5) {
    for (int k = 0; k < L; k++) { const size_t a = (size_t)k * N + i; hn[a] = h[a]; Tn[a] = T[a]; Sn[a] = S[a]; }
    return;
  }
  real ei[LMAX + 1], dV[LMAX], dT[LMAX], dS[LMAX];
  ei[0] = 0;
  for (int k = 0; k < L; k++) { ei[k + 1] = ei[k] + h[(size_t)k * N + i]; dV[k] = dT[k] = dS[k] = 0; }
  for (int m = 0; m < 6; m++) {
    const int e = cellEdge[i * 6 + m];
    if (e < 0) break;
    if (wall && wall[e] == 0) continue;
    const int j = eI[e] == i ? eJ[e] : eI[e];
    if (land && land[j] > (real)0.5) continue;
    const real c = kappa * le[e] / de[e];
    real ej = 0;
    for (int k = 0; k < L; k++) {
      ej += h[(size_t)k * N + j];
      const int m_ = k + 1;                                        // interface m_ (top of layer m_), between layers k and m_
      if (m_ < k0 + 1 || m_ > L - 1) continue;
      // volume of the layer above (k) into cell i, the same volume of the layer below (m_) out of it
      real G = c * (ej - ei[m_]);
      const size_t ak = (size_t)k * N, am = (size_t)m_ * N;
      const int du = G > 0 ? j : i, dl = G > 0 ? i : j;            // the donors: the upper layer's and the lower layer's
      const real cap = fmin(fmax((real)0, h[ak + du] - hmin) * areaCell[du], fmax((real)0, h[am + dl] - hmin) * areaCell[dl]) / (12 * dt);
      G = fmax(-cap, fmin(cap, G)) * dt;
      dV[k] += G; dT[k] += G * T[ak + du]; dS[k] += G * S[ak + du];
      dV[m_] -= G; dT[m_] -= G * T[am + dl]; dS[m_] -= G * S[am + dl];
    }
  }
  for (int k = 0; k < L; k++) {
    const size_t a = (size_t)k * N + i;
    const real V = h[a] * areaCell[i], Vn = V + dV[k];
    hn[a] = Vn / areaCell[i]; M[a] = Vn;
    Tn[a] = (V * T[a] + dT[k]) / Vn; Sn[a] = (V * S[a] + dS[k]) / Vn;
  }
}

// (V2-7c, #526) The bolus transport over the whole column (kappa_gm with gm_full): ocn_gm above diffuses the moving layers' interfaces alone, so the
// fixed layers (the top 230 m, where the density surfaces slope most) had no eddies' return of the heat the mean currents carry down, and an
// interface off its density surface counted by its own slope. Here the transport's streamfunction psi at each edge's interfaces solves Ferrari,
// Griffies, Nurser & Vallis (2010): N^2 psi - c^2 psi'' = kappa M^2, psi = 0 at the surface and the shallower side's floor, c the first
// baroclinic wave speed (int N dz / pi, at least 0.1 m/s): kappa times the density surfaces' slope where the water is stratified (Gent et al.
// 1995), finite and smooth through the mixed layer and weakly stratified water, with no slope limit or taper. M^2, the buoyancy's horizontal
// gradient, comes from the interface's own slope and the density difference along it (as MOM6's thickness diffusion). Each layer passes the
// difference of its two interfaces' transports, upwind: each column's volume, and heat and salt, exactly kept; the fixed layers' regridding then
// makes the vertical part. Capped as ocn_gm.
extern "C" __global__ void ocn_gm_full(int N, int L, const real* h, const real* T, const real* S, real* hn, real* Tn, real* Sn, real* M,
                                       const int* cellEdge, const int* eI, const int* eJ, const real* le, const real* de, const real* areaCell,
                                       const real* wall, const real* land, real grav, real alpha, real alpha2, real beta, real kappa, real hmin, real dt) {
  LOOP1(i, N)
  if (land && land[i] > (real)0.5) {
    for (int k = 0; k < L; k++) { const size_t a = (size_t)k * N + i; hn[a] = h[a]; Tn[a] = T[a]; Sn[a] = S[a]; }
    return;
  }
  const Eos eq = {grav, alpha, alpha2, beta};
  real dV[LMAX], dT[LMAX], dS[LMAX];
  for (int k = 0; k < L; k++) dV[k] = dT[k] = dS[k] = 0;
  for (int m = 0; m < 6; m++) {
    const int e = cellEdge[i * 6 + m];
    if (e < 0) break;
    if (wall && wall[e] == 0) continue;
    const int c2[2] = {eI[e], eJ[e]};                              // always worked from cell eI's side
    if (land && (land[c2[0]] > (real)0.5 || land[c2[1]] > (real)0.5)) continue;
    real D[2] = {0, 0}, z[2] = {0, 0}, X[LMAX + 1], N2[LMAX + 1], zm[LMAX + 1], G[LMAX + 1], cp_[LMAX + 1];
    for (int k = 0; k < L; k++) for (int s = 0; s < 2; s++) D[s] += h[(size_t)k * N + c2[s]];
    int n = 0;                                                     // the interfaces 1 .. n above both floors (the layers below more than squeezed)
    real cw = 0; zm[0] = 0;
    for (int j = 1; j < L; j++) {
      real r[2], g[2], zf = 0;
      for (int s = 0; s < 2; s++) {
        const size_t u = (size_t)(j - 1) * N + c2[s], l = (size_t)j * N + c2[s];
        z[s] += h[u]; zf = s == 0 ? D[0] - z[0] : fmin(zf, D[1] - z[1]);
        const real w = h[u] / (h[u] + h[l]), H = (real)0.5 * (h[u] + h[l]);
        r[s] = -buoy(T[u] + w * (T[l] - T[u]), S[u] + w * (S[l] - S[u]), eq);
        g[s] = fmax((real)0, buoy(T[u], S[u], eq) - buoy(T[l], S[l], eq)) / H;
      }
      if (zf < 2 * hmin * (L - j)) break;
      n = j; zm[j] = (real)0.5 * (z[0] + z[1]); N2[j] = (real)0.5 * (g[0] + g[1]);
      X[j] = N2[j] * (z[1] - z[0]) - (r[1] - r[0]);
      cw += sqrt(N2[j]) * (zm[j] - zm[j - 1]);
    }
    if (n < 1) continue;
    zm[n + 1] = fmax(fmin(D[0], D[1]), zm[n] + hmin);
    cw = fmax((real)0.1, cw / (real)3.141592653589793); const real c2w = cw * cw, c = kappa * le[e] / de[e];
    for (int j = 0; j <= L; j++) G[j] = 0;
    for (int j = 1; j <= n; j++) {                                 // Thomas; G[j]: volume a second of the layers above interface j from eJ into eI, below it back
      const real a = zm[j] - zm[j - 1], b = zm[j + 1] - zm[j], q = 2 * c2w / (a + b), lo = q / a, up = q / b;
      const real p = N2[j] + lo + up - (j > 1 ? lo * cp_[j - 1] : (real)0);
      cp_[j] = up / p; G[j] = (c * X[j] + lo * G[j - 1]) / p;
    }
    for (int j = n - 1; j >= 1; j--) G[j] += cp_[j] * G[j + 1];
    for (int j = 1; j <= n; j++) {
      const int du = G[j] > 0 ? c2[1] : c2[0], dl = G[j] > 0 ? c2[0] : c2[1];
      const real cap = fmin(fmax((real)0, h[(size_t)(j - 1) * N + du] - hmin) * areaCell[du],
                            fmax((real)0, h[(size_t)j * N + dl] - hmin) * areaCell[dl]) / (12 * dt);
      G[j] = fmax(-cap, fmin(cap, G[j])) * dt;
    }
    const real sg = c2[0] == i ? (real)1 : (real)-1;
    for (int k = 0; k < L; k++) {
      const real F = G[k + 1] - G[k];                              // into eI in layer k
      const size_t o = (size_t)k * N + (F > 0 ? c2[1] : c2[0]);
      dV[k] += sg * F; dT[k] += sg * F * T[o]; dS[k] += sg * F * S[o];
    }
  }
  for (int k = 0; k < L; k++) {
    const size_t a = (size_t)k * N + i;
    const real V = h[a] * areaCell[i], Vn = V + dV[k];
    hn[a] = Vn / areaCell[i]; M[a] = Vn;
    Tn[a] = (V * T[a] + dT[k]) / Vn; Sn[a] = (V * S[a] + dS[k]) / Vn;
  }
}

// Salt with the water the mixing moves between layers (wx as in Layers.exchange, applied before it; upwind, conserved).
// Density classes (V2-6d, #169): layers k >= 1 each stand for a class of water, its density that of T_class[k] at S_ref
// (Bk = b / g). Heating, cooling, freshening and mixing change a layer's density; in a layered ocean such a change is water
// crossing into the neighbouring class (water-mass transformation, Walin 1982), not a layer drifting out of its own. A layer
// lighter than its class is read as part water of its class and part of the class above (the mixed layer's own density
// when it is lighter, for layer 1); denser, of its class and the one below. The two parts keep the layer's salinity, with
// temperatures solving the equation of state for the two densities, and split its volume so that its heat is kept:
// h_a = h (T - T_b) / (T_a - T_b) at T_a joins the neighbour, the rest stays at T_b (h_a at most h - hmin; the whole layer
// when it lies beyond the neighbour's class). Volume, heat and salt are conserved exactly; the result is the interfaces'
// net flux wx (moved with momentum by Layers.exchange) and every layer's new T and S.
__device__ __forceinline__ real temp_of(real B, real S, const Eos& q) {     // T (K) where b / g = B at S; < 0 if none
  const real c = B + q.beta * S, disc = q.a * q.a + 2 * q.a2 * c;
  if (disc < 0) return (real)-1;
  return (real)273.15 + (-q.a + sqrt(disc)) / q.a2;
}
extern "C" __global__ void ocn_classes(int N, int L, int k1, const real* h, const real* T, const real* S, const real* Tc, real grav,
                                       real alpha, real alpha2, real beta, real S_ref, real hmin, real Tmin, const real* land,
                                       real* wx, real* Tn, real* Sn, real top, const real* Sc) {
  LOOP1(i, N)
  if (land && land[i] > (real)0.5) {
    for (int k = 0; k < L - 1; k++) wx[(size_t)k * N + i] = 0;
    for (int k = 0; k < L; k++) { Tn[(size_t)k * N + i] = T[(size_t)k * N + i]; Sn[(size_t)k * N + i] = S[(size_t)k * N + i]; }
    return;
  }
  const Eos q = {(real)1, alpha, alpha2, beta};                 // (b / g)
  real hk[LMAX], Hk[LMAX], Sk[LMAX], Bc[LMAX], up[LMAX], dn[LMAX];
  for (int k = 0; k < L; k++) {
    const size_t o = (size_t)k * N + i;
    hk[k] = h[o]; Hk[k] = h[o] * T[o]; Sk[k] = h[o] * S[o]; up[k] = 0; dn[k] = 0;
    Bc[k] = k >= k1 ? buoy(Tc[k], Sc ? Sc[k] : S_ref, q) : (real)0;   // (#198) each class's own salinity, when given; (#441) classes from layer k1
  }
  real gH[LMAX], gS[LMAX], gh[LMAX];                             // what each layer receives
  for (int k = 0; k < L; k++) { gH[k] = 0; gS[k] = 0; gh[k] = 0; }
  real keepT[LMAX];
  for (int k = 0; k < L; k++) keepT[k] = T[(size_t)k * N + i];
  for (int k = k1; k < L; k++) {
    const size_t o = (size_t)k * N + i;
    const real Tk = T[o], Sl = S[o], b = buoy(Tk, Sl, q), room = hk[k] - hmin;
    if (room <= 0) continue;
    int to = -1;
    real Bd = 0;
    if (b > Bc[k]) {                                            // too light: part joins the class above
      Bd = k > k1 ? Bc[k - 1] : buoy(T[(size_t)(k - 1) * N + i], S[(size_t)(k - 1) * N + i], q);
      if (Bd > Bc[k] && (k > k1 || top > 0)) to = k - 1;   // (top 0: layer 1 open above, the seasonal thermocline's water kept)
    } else if (b < Bc[k] && k + 1 < L) {                        // too dense: part joins the class below
      Bd = Bc[k + 1];
      if (Bd < Bc[k]) to = k + 1;
    }
    if (to < 0) continue;
    const real Tb = temp_of(Bc[k], Sl, q), Ta0 = temp_of(Bd, Sl, q);
    if (Tb < Tmin || Ta0 < Tmin) continue;
    real ha, Ta, Tr;
    if ((to < k && b >= Bd) || (to > k && b <= Bd)) { ha = room; Ta = Tk; Tr = Tk; }   // beyond the neighbour's class: as much as can go
    else {
      ha = hk[k] * (Tk - Tb) / (Ta0 - Tb);
      Ta = Ta0; Tr = Tb;
      if (ha > room) { ha = room; Tr = (hk[k] * Tk - ha * Ta) / (hk[k] - ha); }
    }
    if (!(ha > 0)) continue;
    keepT[k] = Tr;
    if (to < k) up[k] = ha; else dn[k] = ha;
    gh[to] += ha; gH[to] += ha * Ta; gS[to] += ha * Sl;
  }
  for (int k = 0; k < L; k++) {
    const size_t o = (size_t)k * N + i;
    const real out = up[k] + dn[k], h0 = hk[k] - out, h1 = h0 + gh[k];
    Tn[o] = (h0 * keepT[k] + gH[k]) / h1;
    Sn[o] = (h0 * S[o] + gS[k]) / h1;
    if (k + 1 < L) wx[o] = up[k + 1] - dn[k];                  // the interface below layer k, positive up
  }
}

// Subduction with free temperatures (V2-7b, #319; det_class 2): the water the mixed layer left behind this mixing (v = -dm, at its
// temperature T0 and salinity S0 then; the exchange put it into layer 1) joins the layer of its own density among the layers as they now
// are (b0 at or below the midpoint of layers k-1 and k: layer k), not #194's fixed classes: winter water left at 30-60 degrees as the
// mixed layer shoals in spring goes under the warmer thermocline water (the ventilated thermocline's cold supply, Luyten, Pedlosky &
// Stommel 1983; Stommel 1979's demon: only the water the late-winter layer leaves stays down). Moved directly: layer 1 gives back
// v T0 and v S0 and layer ks receives them; the layers between keep their water (their interfaces move only). Heat, salt and volume
// exact. wx gets the interfaces' flux (moved with momentum by Layers.exchange), Tn and Sn every layer's new temperature and salinity.
extern "C" __global__ void ocn_subduct(int N, int L, const real* h, const real* T, const real* S, const real* dm0, const real* T0s,
                                       const real* S0s, real grav, real alpha, real alpha2, real beta, real hmin, const real* land,
                                       real* wx, real* Tn, real* Sn) {
  LOOP1(i, N)
  for (int k = 0; k < L; k++) { const size_t o = (size_t)k * N + i; Tn[o] = T[o]; Sn[o] = S[o]; if (k < L - 1) wx[o] = 0; }
  if ((land && land[i] > (real)0.5) || !(dm0[i] < 0) || L < 3) return;
  const Eos q = {(real)1, alpha, alpha2, beta};
  const real b0 = buoy(T0s[i], S0s[i], q);
  int ks = 1;
  for (int k = 2; k < L; k++) {
    const size_t a = (size_t)(k - 1) * N + i, b = (size_t)k * N + i;
    if (b0 <= (real)0.5 * (buoy(T[a], S[a], q) + buoy(T[b], S[b], q))) ks = k;
  }
  if (ks < 2) return;
  const size_t o1 = (size_t)N + i, os = (size_t)ks * N + i;
  const real v = fmin(-dm0[i], h[o1] - hmin);
  if (!(v > 0)) return;
  Tn[o1] = (h[o1] * T[o1] - v * T0s[i]) / (h[o1] - v);
  Sn[o1] = (h[o1] * S[o1] - v * S0s[i]) / (h[o1] - v);
  Tn[os] = (h[os] * T[os] + v * T0s[i]) / (h[os] + v);
  Sn[os] = (h[os] * S[os] + v * S0s[i]) / (h[os] + v);
  for (int k = 1; k < ks; k++) wx[(size_t)k * N + i] = -v;
}

// seq (#170): upward moves from the bottom interface up, downward from the top down, each at its donor's salinity as it stands then,
// so water passing through a layer in one step carries its own salt, not the passed layer's (as xch_edge does for momentum)
extern "C" __global__ void ocn_xch_salt(int N, int L, const real* wx, const real* h, real* S, int seq) {
  LOOP1(i, N)
  real hs[LMAX], tr[LMAX];
  for (int k = 0; k < L; k++) { hs[k] = h[(size_t)k * N + i]; tr[k] = hs[k] * S[(size_t)k * N + i]; }
  if (seq) {
    for (int pass = 0; pass < 2; pass++)
      for (int n = 0; n + 1 < L; n++) {
        const int k = pass == 0 ? L - 2 - n : n;
        const real v = wx[(size_t)k * N + i];
        if (pass == 0 ? !(v > 0) : !(v < 0)) continue;
        const int d = v > 0 ? k + 1 : k;
        const real s = tr[d] / hs[d];
        tr[k] += v * s; tr[k + 1] -= v * s;
        hs[k] += v; hs[k + 1] -= v;
      }
    for (int k = 0; k < L; k++) S[(size_t)k * N + i] = tr[k] / hs[k];
    return;
  }
  for (int k = 0; k + 1 < L; k++) {
    const real v = wx[(size_t)k * N + i];
    const real s = v > 0 ? S[(size_t)(k + 1) * N + i] : S[(size_t)k * N + i];
    tr[k] += v * s; tr[k + 1] -= v * s;
    hs[k] += v; hs[k + 1] -= v;
  }
  for (int k = 0; k < L; k++) S[(size_t)k * N + i] = tr[k] / hs[k];
}

// Sunlight below the mixed layer (decision #70), every air step: of the sunlight the air column put into the mixed layer,
// the part passing depth z, f(z) (sun_f), heats the layers below instead, each the part absorbed within it. Heat is
// moved, not made. qns_acc and sun_acc sum the mixed layer's non-solar flux and the sunlight entering the water for the
// mixing (decision #74).
extern "C" __global__ void ocn_pen(int N, int L, const real* h, real* T, const real* qocean, const real* qsw, real rho_cw,
                                   real R, real z1, real z2, real dt, real* qns_acc, real* sun_acc, const real* land, const real* up) {
  LOOP1(i, N)
  if (land && land[i] > (real)0.5) return;
  qns_acc[i] += (qocean[i] - qsw[i]) * dt;
  sun_acc[i] += qsw[i] * dt;
  // (#189) where water rose into the mixed layer at the last mixing (up = the exchange across its base, positive up), the sunlight
  // passing its base heats water on its way up into it: the mixed layer keeps it all
  if (up && up[i] > 0) return;
  real z = h[i];
  real f = sun_f(z, R, z1, z2);
  const real pen = qsw[i] * f;
  T[i] -= pen * dt / (rho_cw * h[i]);
  for (int k = 1; k < L; k++) {
    const real hk = h[(size_t)k * N + i];
    z += hk;
    const real fb = k < L - 1 ? sun_f(z, R, z1, z2) : (real)0;
    T[(size_t)k * N + i] += qsw[i] * (f - fb) * dt / (rho_cw * hk);
    f = fb;
  }
}

// Diagnostic (decision #80): H += sign rho c_w sum_k h_k (T_k - 273.15 K), J/m^2 relative to 0 C. Taken with sign -1 before
// the currents' step and +1 after their heat transport, it sums the currents' heat convergence per cell.
extern "C" __global__ void ocn_heat(int N, int L, const real* h, const real* T, real rho_cw, real sign, real* H) {
  LOOP1(i, N)
  real s = 0;
  for (int k = 0; k < L; k++) s += h[(size_t)k * N + i] * (T[(size_t)k * N + i] - (real)273.15);
  H[i] += sign * rho_cw * s;
}

// The ground below its skin (#118), on land cells: T1 holds the deep ground's temperature (capacity c_deep, J/m^2/K) under the
// skin's T0 (capacity cap). They exchange heat by conduction at the force-restore rate (Deardorff 1978): the skin relaxes to the
// deep ground at the daily frequency omega, so the conductance is omega times the skin's capacity. Taken exactly over the step
// (two bodies), energy conserved.
extern "C" __global__ void ocn_ground(int N, const real* land, real* T, const real* cap, real c_deep, real dt, real day_s) {
  LOOP1(i, N)
  if (!(land[i] > (real)0.5)) return;
  const real Cs = cap[i], a = T[i], b = T[(size_t)N + i];
  const real k = (real)(2 * 3.14159265358979323846) / day_s * Cs, Te = (Cs * a + c_deep * b) / (Cs + c_deep);
  const real d = (a - b) * exp(-k * dt * (1 / Cs + 1 / c_deep));
  T[i] = Te + d * c_deep / (Cs + c_deep);
  T[(size_t)N + i] = Te - d * Cs / (Cs + c_deep);
}

// The land column (V2-6e, #218), on land cells: under the ground's skin T0 (capacity cap, J/m^2/K) K soil layers, thickness dz (m),
// volumetric heat capacity c_soil (J/m^3/K) and conductivity k_soil (W/m/K), their temperatures Tg (K x N). Heat is conducted between
// neighbours across their centres, the skin as thick as its capacity in soil (cap / c_soil); none passes the bottom. Stepped
// implicitly (backward Euler, one tridiagonal solve per column): stable however thin the layers, the column's heat kept to rounding.
#define KSOIL 16
extern "C" __global__ void land_column(int N, int K, const real* land, real* T, const real* cap, real* Tg, const real* dz, real c_soil,
                                       real k_soil, real dt) {
  LOOP1(i, N)
  if (!(land[i] > (real)0.5)) return;
  const int n = K + 1;
  real C[KSOIL + 1], G[KSOIL + 1], x[KSOIL + 1], cp_[KSOIL + 1], dp[KSOIL + 1];
  C[0] = cap[i]; x[0] = T[i];
  real half = cap[i] / c_soil / 2;
  for (int k = 1; k < n; k++) {
    const real d = dz[k - 1];
    C[k] = c_soil * d; x[k] = Tg[(size_t)(k - 1) * N + i];
    G[k - 1] = dt * k_soil / (half + d / 2);                     // (times dt) between node k-1 and k
    half = d / 2;
  }
  G[n - 1] = 0;
  // (C_k + G_{k-1} + G_k) x'_k - G_{k-1} x'_{k-1} - G_k x'_{k+1} = C_k x_k  (Thomas)
  for (int k = 0; k < n; k++) {
    const real a = k ? G[k - 1] : (real)0, c = G[k];
    const real den = C[k] + a + c - (k ? a * cp_[k - 1] : (real)0);
    cp_[k] = c / den;
    dp[k] = (C[k] * x[k] + (k ? a * dp[k - 1] : (real)0)) / den;
  }
  x[n - 1] = dp[n - 1];
  for (int k = n - 2; k >= 0; k--) x[k] = dp[k] + cp_[k] * x[k + 1];
  T[i] = x[0];
  for (int k = 1; k < n; k++) Tg[(size_t)(k - 1) * N + i] = x[k];
}

// (V2-7, #238) The same column under every cell, its conductivity per cell (a planet's ground from its thermal inertia; ground.py).
extern "C" __global__ void land_column_k(int N, int K, real* T, const real* cap, real* Tg, const real* dz, real c_soil,
                                         const real* k_soil, real dt) {
  LOOP1(i, N)
  const int n = K + 1;
  real C[KSOIL + 1], G[KSOIL + 1], x[KSOIL + 1], cp_[KSOIL + 1], dp[KSOIL + 1];
  C[0] = cap[i]; x[0] = T[i];
  real half = cap[i] / c_soil / 2;
  for (int k = 1; k < n; k++) {
    const real d = dz[k - 1];
    C[k] = c_soil * d; x[k] = Tg[(size_t)(k - 1) * N + i];
    G[k - 1] = dt * k_soil[i] / (half + d / 2);
    half = d / 2;
  }
  G[n - 1] = 0;
  for (int k = 0; k < n; k++) {
    const real a = k ? G[k - 1] : (real)0, c = G[k];
    const real den = C[k] + a + c - (k ? a * cp_[k - 1] : (real)0);
    cp_[k] = c / den;
    dp[k] = (C[k] * x[k] + (k ? a * dp[k - 1] : (real)0)) / den;
  }
  x[n - 1] = dp[n - 1];
  for (int k = n - 2; k >= 0; k--) x[k] = dp[k] + cp_[k] * x[k + 1];
  T[i] = x[0];
  for (int k = 1; k < n; k++) Tg[(size_t)(k - 1) * N + i] = x[k];
}

// The mixed layer's heat capacity per cell for the air's surface physics: rho_w c_w h0 (J/m^2/K).
extern "C" __global__ void ocn_cap(int N, const real* h, real rho_cw, real* cap, const real* land, real c_land) {
  LOOP1(i, N)
  cap[i] = land && land[i] > (real)0.5 ? (cap[i] > 0 ? cap[i] : c_land) : rho_cw * h[i];   // land's stays once set: the air's column may set it by its soil water
}

// Sea-ice drift (V2-6e, #185): free drift, the ice moving with the mixed layer's current plus ice_drift (~2%) of the air's bottom
// wind turned ice_turn to the right in the north (left in the south; Thorndike & Colony 1982); no internal stress, except that no
// ice is pushed into a cell already ice_hmax thick (where real pack ice's strength stops the convergence). Donor-cell (upwind)
// fluxes through sea edges only, limited so a cell sends at most the ice it holds; the ice's energy (-Lf m) and its fresh water
// go with it, so ice_prev moves too (moved ice is not melt). F (kg, positive from eI to eJ) per edge; si per cell.
extern "C" __global__ void ice_flux(int E, int La, const real* ua, const real* uo, const int* eI, const int* eJ, const int* eoeStart,
                                    const int* eoe, const real* w, const real* sn, real cs, real cwind, const real* wall,
                                    const real* ice, const real* le, real rho_ice, real hmax, real dt, real* F) {
  LOOP1(e, E)
  F[e] = 0;
  if (wall && wall[e] == 0) return;
  const real* a = ua + (size_t)(La - 1) * E;
  real ut = 0;                                              // the wind along the edge (TRiSK's tangential: k x n)
  for (int j = eoeStart[e]; j < eoeStart[e + 1]; j++) ut += w[j] * a[eoe[j]];
  const real v = uo[e] + cwind * (cs * a[e] + sn[e] * ut);
  const int dn = v > 0 ? eI[e] : eJ[e], rc = v > 0 ? eJ[e] : eI[e];
  if (!(ice[dn] > 0) || ice[rc] >= rho_ice * hmax) return;
  F[e] = v * dt * le[e] * ice[dn];
}

extern "C" __global__ void ice_limit(int N, const real* F, const int* cellEdge, const int* eI, const real* ice, const real* area, real* si) {
  LOOP1(i, N)
  real out = 0;
  for (int m = 0; m < 6; m++) {
    const int e = cellEdge[i * 6 + m];
    if (e < 0) break;
    const real f = eI[e] == i ? F[e] : -F[e];
    if (f > 0) out += f;
  }
  const real have = ice[i] > 0 ? ice[i] * area[i] : (real)0;
  si[i] = out > have ? have / out : (real)1;
}

extern "C" __global__ void ice_move(int N, const real* F, const real* si, const int* cellEdge, const int* eI, const int* eJ,
                                   const real* area, real* ice, real* ice_prev) {
  LOOP1(i, N)
  real d = 0;
  for (int m = 0; m < 6; m++) {
    const int e = cellEdge[i * 6 + m];
    if (e < 0) break;
    const real f = F[e] * si[F[e] > 0 ? eI[e] : eJ[e]];     // from eI to eJ, scaled by its donor's limit
    d += eI[e] == i ? -f : f;
  }
  if (d == 0) return;
  d /= area[i];
  ice[i] += d;
  if (ice_prev) ice_prev[i] += d;
}

// (#200) The wind's momentum in the Ekman layer: the stress just given to the mixed layer (its impulse h0 (u0 - u0b)) is spread
// over the top ek metres of water, each layer within it accelerated alike (a layer partly within by its share), so where the
// mixed layer is thinner than the wind-stirred layer the Ekman transport is carried by the water the wind stirs, not passed down
// by the interfacial stress within hours (#194). Momentum exact; the kinetic energy the spreading removes goes to diss (heat).
extern "C" __global__ void ek_spread(int N, int E, int L, const real* h, real* u, const real* u0b, const int* eI, const int* eJ,
                                     real ek, real rho_w, const real* wall, real* diss) {
  LOOP1(e, E)
  if (wall && wall[e] == 0) return;
  const real h0 = (real)0.5 * (h[eI[e]] + h[eJ[e]]);
  if (h0 >= ek) return;
  const real I = h0 * (u[e] - u0b[e]);
  if (I == 0) return;
  real z = 0, ke0 = 0, ke1 = 0;
  for (int k = 0; k < L && z < ek; k++) {
    const real hk = (real)0.5 * (h[(size_t)k * N + eI[e]] + h[(size_t)k * N + eJ[e]]);
    const real take = fmin(hk, ek - z);
    real* pu = u + (size_t)k * E + e;
    const real ub = k == 0 ? u0b[e] : *pu, uo = *pu, un = ub + I * take / (ek * hk);
    ke0 += (real)0.5 * hk * uo * uo; ke1 += (real)0.5 * hk * un * un;
    *pu = un; z += take;
  }
  if (diss) diss[e] += rho_w * (ke0 - ke1);
}

// ---- V2-7c (#441): the hybrid ocean. The top K layers keep fixed thicknesses zfix (m; scaled down where the sea is shallower than
// their sum plus the layers below at their floor), the layers below move with the water (their own density, eos_currents). The mixed
// layer is no longer layer 0 but a depth hml (m) over the fixed layers: its block, the layers whose middle lies above hml (at least
// layer 0), shares one temperature and salinity, and the air heats the whole block. ----

// The block: the number of layers whose middle lies above hml (at least 1), and their thickness.
__device__ __forceinline__ int hy_block(int N, int L, int i, const real* h, real hml, real* Hb) {
  real z = 0; int nb = 0; *Hb = 0;
  for (int k = 0; k < L - 1; k++) {
    const real hk = h[(size_t)k * N + i];
    if (k > 0 && z + (real)0.5 * hk > hml) break;
    z += hk; *Hb += hk; nb++;
  }
  if (nb == 0) { nb = 1; *Hb = h[i]; }
  return nb;
}

// Regrid (every ocean step, after the layers moved): wx (L-1 rows, m, positive up) restoring the fixed layers' thicknesses, the water
// taken from or given to the first moving layer, and through it from the next when it would fall below its floor.
extern "C" __global__ void ocn_regrid(int N, int L, int K, const real* h, const real* zfix, real hmin, const real* land, real* wx, real zmin) {
  LOOP1(i, N)
  for (int k = 0; k < L - 1; k++) wx[(size_t)k * N + i] = 0;
  if (land && land[i] > (real)0.5) return;
  real D = 0, Z = 0;
  for (int k = 0; k < L; k++) D += h[(size_t)k * N + i];
  for (int k = 0; k < K && zfix; k++) Z += zfix[k];
  const real room = D - (L - K) * hmin;                         // what the fixed layers may hold, the rest at their floor
  const real s = room < Z ? fmax(room, K * hmin) / Z : (real)1;
  real F = 0;                                                    // the water passing up into layer k across its base
  // (#560: zfix NULL, between the mixings with regrid_mix: the fixed layers left as they are, only the moving layers' least thickness kept)
  for (int k = 0; k < K && zfix; k++) {
    F = s * zfix[k] - h[(size_t)k * N + i] + F;
    wx[(size_t)k * N + i] = F;
  }
  // the moving layers below give what the fixed ones need, each down to its floor, the rest passing up through them
  for (int k = K; k < L - 1 && F > 0; k++) {
    const real avail = h[(size_t)k * N + i] - hmin;
    if (avail >= F) break;
    F -= fmax(avail, (real)0);
    wx[(size_t)k * N + i] = F;
  }
  // (#528) a moving layer keeps at least zmin over deep water, filled from the ones below (each down to its floor), as HYCOM's hybrid layers (Bleck 2002):
  // in weakly stratified seas they thinned to a few metres beside cells where they held 150 m, away from the floor's handling (#174), and ran away
  if (zmin > 0) {
    real hn[LMAX];
    for (int k = 0; k < L; k++) hn[k] = h[(size_t)k * N + i] + (k < L - 1 ? wx[(size_t)k * N + i] : (real)0) - (k > 0 ? wx[(size_t)(k - 1) * N + i] : (real)0);
    for (int k = K; k < L - 1; k++) {
      real av = 0;
      for (int m = k + 1; m < L; m++) av += fmax((real)0, hn[m] - hmin);
      real r = fmin(zmin - hn[k], av);
      if (!(r > 0)) continue;
      hn[k] += r;
      for (int m = k + 1; m < L && r > 0; m++) {
        wx[(size_t)(m - 1) * N + i] += r;
        const real t = fmin(r, fmax((real)0, hn[m] - hmin));
        hn[m] -= t; r -= t;
      }
    }
  }
}

// (V2-7c, #524) The regridding's heat and salt by the piecewise parabolic method (Colella & Woodward 1984; as HYCOM's and MOM6's ALE remapping,
// White & Adcroft 2008): each layer a parabola through fourth-order edge values on the layers' own thicknesses, limited monotone, the top and
// bottom layers uniform; wx (m, up across the base of layer k) carries the profile's integral between the interface's old and new depth. The
// first-order remap (each layer uniform) mixed the thermocline at 2e-4 m^2/s at 225 m, 20 times kv. Conservative by its fluxes; T, S kept.
__device__ real ppm_part(real h, real q, real l, real r, real x) {     // the content of a layer's top fraction x
  const real a6 = (real)6 * (q - (real)0.5 * (l + r));
  return h * x * (l + x * ((real)0.5 * (r - l + a6) - x * a6 / (real)3));
}
__device__ void ppm_col(int N, int L, int i, const real* wx, const real* h, const real* q, real* out) {
  real hk[LMAX], a[LMAX], d[LMAX], e[LMAX], l[LMAX], r[LMAX], J[LMAX];
  for (int k = 0; k < L; k++) { hk[k] = h[(size_t)k * N + i]; a[k] = q[(size_t)k * N + i]; d[k] = 0; }
  for (int k = 1; k < L - 1; k++) {
    const real up = a[k] - a[k - 1], dn = a[k + 1] - a[k];
    if (!(up * dn > 0)) continue;
    const real c = hk[k] / (hk[k - 1] + hk[k] + hk[k + 1]) * ((2 * hk[k - 1] + hk[k]) / (hk[k + 1] + hk[k]) * dn + (hk[k] + 2 * hk[k + 1]) / (hk[k - 1] + hk[k]) * up);
    d[k] = copysign(fmin(fabs(c), 2 * fmin(fabs(up), fabs(dn))), c);
  }
  for (int k = 0; k < L - 1; k++) {                                     // e[k]: the value at the base of layer k
    const real h1 = hk[k], h2 = hk[k + 1], da = a[k + 1] - a[k];
    e[k] = a[k] + h1 / (h1 + h2) * da;
    if (k == 0 || k == L - 2) continue;
    const real h0 = hk[k - 1], h3 = hk[k + 2], za = (h0 + h1) / (2 * h1 + h2), zb = (h3 + h2) / (2 * h2 + h1);
    e[k] += (2 * h2 * h1 / (h1 + h2) * (za - zb) * da - h1 * za * d[k + 1] + h2 * zb * d[k]) / (h0 + h1 + h2 + h3);
  }
  for (int k = 0; k < L; k++) {
    l[k] = r[k] = a[k];
    if (k == 0 || k == L - 1) continue;
    real p = e[k - 1], s = e[k];
    if (!((s - a[k]) * (a[k] - p) > 0)) continue;
    const real w = s - p, m = w * (a[k] - (real)0.5 * (p + s)), v = w * w / (real)6;
    if (m > v) p = 3 * a[k] - 2 * s; else if (m < -v) s = 3 * a[k] - 2 * p;
    l[k] = p; r[k] = s;
  }
  for (int k = 0; k < L - 1; k++) {
    real F = wx[(size_t)k * N + i]; J[k] = 0;
    if (F > 0) {
      for (int j = k + 1; j < L && F > 0; j++) {
        const real t = fmin(F, hk[j]);
        J[k] += t < hk[j] ? ppm_part(hk[j], a[j], l[j], r[j], t / hk[j]) : hk[j] * a[j];
        F -= t;
      }
    } else if (F < 0) {
      F = -F;
      for (int j = k; j >= 0 && F > 0; j--) {
        const real t = fmin(F, hk[j]);
        J[k] -= t < hk[j] ? ppm_part(hk[j], a[j], r[j], l[j], t / hk[j]) : hk[j] * a[j];   // (from the base up: the parabola mirrored)
        F -= t;
      }
    }
  }
  for (int k = 0; k < L; k++) {
    const real wd = k < L - 1 ? wx[(size_t)k * N + i] : (real)0, wu = k > 0 ? wx[(size_t)(k - 1) * N + i] : (real)0;
    out[(size_t)k * N + i] = (hk[k] * a[k] + (k < L - 1 ? J[k] : (real)0) - (k > 0 ? J[k - 1] : (real)0)) / (hk[k] + wd - wu);
  }
}
extern "C" __global__ void ocn_remap(int N, int L, const real* wx, const real* h, const real* T, const real* S, real* Tn, real* Sn) {
  LOOP1(i, N)
  ppm_col(N, L, i, wx, h, T, Tn);
  ppm_col(N, L, i, wx, h, S, Sn);
}

// The block's heat capacity for the air's surface physics (rho c_w times its thickness); land's stays (as ocn_cap).
extern "C" __global__ void ocn_hcap(int N, int L, const real* h, const real* hml, real rho_cw, real* cap, const real* land, real c_land) {
  LOOP1(i, N)
  if (land && land[i] > (real)0.5) { cap[i] = cap[i] > 0 ? cap[i] : c_land; return; }
  real Hb; hy_block(N, L, i, h, hml[i], &Hb);
  cap[i] = rho_cw * Hb;
}

// Every air step, after the air's surface physics changed layer 0's temperature by dT0 on the block's capacity cap: the rest of the
// block takes the same heat per kilogram (exact: cap dT0 in all), then the sunlight passing the block's base heats the layers below
// (moved from the block, as ocn_pen), and the mixing's sums (as ocn_pen).
extern "C" __global__ void ocn_hspread(int N, int L, const real* h, real* T, const real* T0m, const real* hml, const real* cap,
                                       const real* qocean, const real* qsw, real rho_cw, real R, real z1, real z2, real dt,
                                       real* qns_acc, real* sun_acc, const real* land) {
  LOOP1(i, N)
  if (land && land[i] > (real)0.5) return;
  qns_acc[i] += (qocean[i] - qsw[i]) * dt;
  sun_acc[i] += qsw[i] * dt;
  real Hb; const int nb = hy_block(N, L, i, h, hml[i], &Hb);
  const real dT0 = T[i] - T0m[i], H1 = Hb - h[i];
  if (nb > 1 && H1 > 0) {
    const real d = dT0 * (cap[i] / rho_cw - h[i]) / H1;
    for (int k = 1; k < nb; k++) T[(size_t)k * N + i] += d;
  }
  real f = sun_f(Hb, R, z1, z2);
  const real pen = qsw[i] * f;
  for (int k = 0; k < nb; k++) T[(size_t)k * N + i] -= pen * dt / (rho_cw * Hb);
  real z = Hb;
  for (int k = nb; k < L; k++) {
    const real hk = h[(size_t)k * N + i];
    z += hk;
    const real fb = k < L - 1 ? sun_f(z, R, z1, z2) : (real)0;
    T[(size_t)k * N + i] += qsw[i] * (f - fb) * dt / (rho_cw * hk);
    f = fb;
  }
}

// The mixed layer over the mixing interval (as ocn_column's Kraus-Turner energetics, decisions #66-#74, on the depth hml): convective
// adjustment; the turbulent energy at depth hml deepens it at P / (hml db) (db the jump to the layer below the block) or shoals it to
// the Monin-Obukhov depth; the water down to the new depth mixed into one (the layer it ends in, by its share above); then the
// interior's diffusion kv (m^2/s) across every interface below the block, implicit.
extern "C" __global__ void ocn_hmix(int N, int L, const real* h, real* T, real* S, real* hml, const real* taum, const real* qns,
                                    const real* qfw, const real* qsun, real grav, real alpha, real alpha2, real beta, real S_ref,
                                    real alpha_ref, real rho_w, real cw, real m_kt, real n_kt, real hml_min, real hmax, real dTmin,
                                    real R, real z1, real z2, real dt, real kv0, const real* land, real ml_sub, const real* kvf
#ifdef KTDEC
                                    , const real* kdec
#endif
                                    ) {
  LOOP1(i, N)
  if (land && land[i] > (real)0.5) return;
  const real kv = kvf ? kv0 * kvf[i] : kv0;                      // (kv_lat: the internal waves' latitude dependence)
  const Eos q = {grav, alpha, alpha2, beta};
  adjust(N, L, i, h, T, S, q);
  real D = 0;
  for (int k = 0; k < L; k++) D += h[(size_t)k * N + i];
  real Hb; const int nb = hy_block(N, L, i, h, hml[i], &Hb);
  const real h0 = fmax(hml[i], h[i]);
  const real T0 = T[i], S0 = S[i];
  const int kb = nb < L ? nb : L - 1;
  const real us = sqrt(taum[i] / rho_w), us3 = us * us * us;
#ifdef KTDEC
  // (#603, kt_decay, compiled only when on: -DKTDEC) the wind's stirring dies off below the surface over the Ekman depth's share u* / (kt_decay |f|) (Oberhuber 1993, eq. 28, with
  // 1 / kappa = 2.5 and m 1.25, as MOM6's bulk mixed layer); without it the stirring reaches any depth undiminished
  const real dk = kdec[i] / fmax(us, (real)1e-6);
#define STIR(z_) (us3 * exp(-dk * (z_)))
#else
#define STIR(z_) us3
#endif
  const real ga = grav * expand(T0, q);
  const real Bns = ga * qns[i] / (rho_w * cw) + grav * beta * S_ref * qfw[i] / rho_w, Bsw = ga * qsun[i] / (rho_w * cw);
  const real P = kt_energy(h0, STIR(h0), kt_buoy(h0, Bns, Bsw, R, z1, z2), m_kt, n_kt);
  const real db = buoy(T0, S0, q) - buoy(T[(size_t)kb * N + i], S[(size_t)kb * N + i], q);
  real hn = h0;
  // (#527) the layer the mixed layer ends in (kp, its share f0 inside): its own water below hml, from its mean less the mixed share at the surface's
  // T and S, no further than the next layer's
  int kp = 0; real zp = 0, f0 = 1, Tu = 0, Su = 0;
  if (ml_sub > 0) {
    while (kp < L - 1 && zp + h[(size_t)kp * N + i] <= h0) { zp += h[(size_t)kp * N + i]; kp++; }
    const size_t o = (size_t)kp * N + i;
    f0 = fmin((real)0.95, fmax((real)0, (h0 - zp) / h[o]));
    const real r = f0 / (1 - f0);
    real dT = (T[o] - T0) * r, dS = (S[o] - S0) * r;
    const real nT = kp < L - 1 ? T[o + N] - T[o] : (real)0, nS = kp < L - 1 ? S[o + N] - S[o] : (real)0;
    dT = dT * nT > 0 ? (fabs(dT) < fabs(nT) ? dT : nT) : (real)0;
    dS = dS * nS > 0 ? (fabs(dS) < fabs(nS) ? dS : nS) : (real)0;
    Tu = T[o] + dT; Su = S[o] + dS;
  }
  if (P > 0 && ml_sub > 0) {                                     // the energy P dt spent layer by layer on each one's own jump
    real E = P * dt, zk = zp;
    for (int k = kp; k < L - 1 && E > 0; k++) {
      const size_t o = (size_t)k * N + i;
      const real d = buoy(T0, S0, q) - (k == kp ? buoy(Tu, Su, q) : buoy(T[o], S[o], q));
      const real c = hn * fmax(d, grav * alpha_ref * dTmin), room = zk + h[o] - hn;
      zk += h[o];
      if (c * room >= E) { hn += E / c; break; }
      E -= c * room; hn = zk;
    }
  } else if (P > 0) {
    // (#441) the jump at least g alpha_ref dTmin: a weak jump deepens the layer fast but at a finite rate (taking a mixed layer below whole
    // at once cascaded through weakly stratified polar water, a 200 m mean depth bringing the Southern Ocean's warm deep water up)
    hn = h0 + P / (h0 * fmax(db, grav * alpha_ref * dTmin)) * dt;
  } else {
    real lo = hml_min, hi = h0;
    if (kt_energy(lo, STIR(lo), kt_buoy(lo, Bns, Bsw, R, z1, z2), m_kt, n_kt) > 0)
      for (int it = 0; it < 50; it++) {
        const real mid = (real)0.5 * (lo + hi);
        if (kt_energy(mid, STIR(mid), kt_buoy(mid, Bns, Bsw, R, z1, z2), m_kt, n_kt) > 0) lo = mid; else hi = mid;
      }
    hn = lo;
  }
  hn = fmin(fmax(hn, hml_min), fmin(hmax, D - h[(size_t)(L - 1) * N + i]));
  hml[i] = hn;
  // mix the water down to hn: whole layers, and the share of the layer it ends in
  real z = 0, ht = 0, Tt = 0, St = 0, fl[LMAX];
  if (ml_sub > 0) {                                              // (#527) only water not yet in it: the ended-in layer's share already mixed is not mixed again
    int kn = 0; real zn = 0;                                     // where it ends now
    while (kn < L - 1 && zn + h[(size_t)kn * N + i] <= hn) { zn += h[(size_t)kn * N + i]; kn++; }
    const size_t o = (size_t)kn * N + i;
    const real f1 = fmin((real)1, fmax((real)0, (hn - zn) / h[o]));
    // the water the ended-in layer keeps below hn: its own below the old depth, else its mean (a deeper layer, or the mixed layer shoaled past it)
    const real Tk = kn == kp ? Tu : T[o], Sk = kn == kp ? Su : S[o];
    const real fk = kn == kp ? 1 - fmax(f0, f1) : 1 - f1;
    for (int k = 0; k <= kn; k++) { const size_t a = (size_t)k * N + i; ht += h[a]; Tt += h[a] * T[a]; St += h[a] * S[a]; }
    const real hu = fk * h[o];
    Tt -= hu * Tk; St -= hu * Sk; ht -= hu;
    Tt /= ht; St /= ht;
    for (int k = 0; k < kn; k++) { const size_t a = (size_t)k * N + i; T[a] = Tt; S[a] = St; }
    T[o] = fk * Tk + (1 - fk) * Tt; S[o] = fk * Sk + (1 - fk) * St;
  } else {
  for (int k = 0; k < L; k++) {
    const real hk = h[(size_t)k * N + i];
    const real f = fmin((real)1, fmax((real)0, (hn - z) / hk));
    fl[k] = k == 0 ? (real)1 : f;
    ht += fl[k] * hk; Tt += fl[k] * hk * T[(size_t)k * N + i]; St += fl[k] * hk * S[(size_t)k * N + i];
    z += hk;
  }
  Tt /= ht; St /= ht;
  for (int k = 0; k < L; k++) {
    if (!(fl[k] > 0)) continue;
    const size_t o = (size_t)k * N + i;
    T[o] += fl[k] * (Tt - T[o]); S[o] += fl[k] * (St - S[o]);
  }
  }
  // the interior's diffusion (kv) across the interfaces below the mixed block, implicit (Thomas)
  if (kv > 0) {
    real a[LMAX], b[LMAX], c[LMAX], dT[LMAX], dS[LMAX];
    int k0 = 0; z = 0;
    for (int k = 0; k < L; k++) { const real hk = h[(size_t)k * N + i]; if (z + (real)0.5 * hk <= hn) k0 = k; z += hk; }
    const int n = L - k0;
    if (n >= 2) {
      for (int j = 0; j < n; j++) {
        const int k = k0 + j; const real hk = h[(size_t)k * N + i];
        const real gu = j > 0 ? kv * dt / ((real)0.5 * (hk + h[(size_t)(k - 1) * N + i])) : (real)0;
        const real gd = j < n - 1 ? kv * dt / ((real)0.5 * (hk + h[(size_t)(k + 1) * N + i])) : (real)0;
        a[j] = -gu; c[j] = -gd; b[j] = hk + gu + gd;
        dT[j] = hk * T[(size_t)k * N + i]; dS[j] = hk * S[(size_t)k * N + i];
      }
      for (int j = 1; j < n; j++) { const real m = a[j] / b[j - 1]; b[j] -= m * c[j - 1]; dT[j] -= m * dT[j - 1]; dS[j] -= m * dS[j - 1]; }
      dT[n - 1] /= b[n - 1]; dS[n - 1] /= b[n - 1];
      for (int j = n - 2; j >= 0; j--) { dT[j] = (dT[j] - c[j] * dT[j + 1]) / b[j]; dS[j] = (dS[j] - c[j] * dS[j + 1]) / b[j]; }
      for (int j = 0; j < n; j++) { T[(size_t)(k0 + j) * N + i] = dT[j]; S[(size_t)(k0 + j) * N + i] = dS[j]; }
    }
  }
}

// The mixed layer's momentum (every ocean step): at each edge the layers within the mixed depth there (the mean of its two cells'
// hml, by the layers' middles at the edge) share one velocity, thickness-weighted (momentum exact; the kinetic energy it removes to
// diss, J/m^2, for the air's heat as the stress's).
extern "C" __global__ void ocn_umix(int N, int E, int L, const real* h, real* u, const real* hml, const int* eI, const int* eJ,
                                    const real* wall, real rho_w, real* diss) {
  LOOP1(e, E)
  if (wall && !(wall[e] > 0)) return;
  const int a = eI[e], b = eJ[e];
  const real hm = (real)0.5 * (hml[a] + hml[b]);
  real z = 0, H = 0, M = 0, K0 = 0; int nb = 0;
  for (int k = 0; k < L - 1; k++) {
    const real he = (real)0.5 * (h[(size_t)k * N + a] + h[(size_t)k * N + b]);
    if (k > 0 && z + (real)0.5 * he > hm) break;
    const real uk = u[(size_t)k * E + e];
    H += he; M += he * uk; K0 += he * uk * uk; z += he; nb++;
  }
  if (nb < 2) return;
  const real um = M / H;
  for (int k = 0; k < nb; k++) u[(size_t)k * E + e] = um;
  if (diss) diss[e] += (real)0.5 * rho_w * (K0 - H * um * um);
}
