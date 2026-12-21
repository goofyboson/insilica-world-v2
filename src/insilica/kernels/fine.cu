// (V2-7c, #518) The ocean on a finer grid than the air's: the coupler between the air's grid (the "shell", n4 below: the air's surface
// and its land) and the fine ocean's (n5 below). Every fine cell has one parent, the air cell whose centre is nearest (the Voronoi
// cell it lies in); every air sea cell has at least one child. Scalars go down by the parent's value, up by the children's
// capacity-weighted mean (gathered from a list per parent, in a fixed order: deterministic); fluxes keep their totals exactly.

typedef REAL real;
#define LOOP1(i, n) const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= (n)) return;

// The air's change of the shell's surface temperature since the last sync (an outside change, as OBSERVED SEA's relaxation) to the
// fine ocean's layer 0, every child the same (the shell's temperature stays the children's mean).
extern "C" __global__ void fo_ext(int N5, const int* par, const real* land5, const real* T4, const real* T4s, real* T5) {
  LOOP1(i, N5)
  if (land5[i] > (real)0.5) return;
  T5[i] += T4[par[i]] - T4s[par[i]];
}

// The air step's heat into the fine ocean (after the column physics): each child's layer 0 takes the shell's change dT, so the children
// take cap4 dT A4 in all (cap4 = sum A5 cap5 / A4, fo_sync): exact. T0m5 the layer's temperature before it (for ocn_hspread); the
// shell's flux into the sea and its sunlight to the children.
extern "C" __global__ void fo_heat(int N5, const int* par, const real* land5, const real* T4, const real* T0m4, real* T5, real* T0m5,
                                   const real* qo4, const real* qs4, real* qo5, real* qs5) {
  LOOP1(i, N5)
  if (land5[i] > (real)0.5) return;
  const int p = par[i];
  T0m5[i] = T5[i];
  T5[i] += T4[p] - T0m4[p];
  qo5[i] = qo4[p];
  qs5[i] = qs4[p];
}

// The air step's fresh water to the children, scaled by r4 = A4 / (the children's area) so each parent's total is kept exactly: rain,
// evaporation (kg/m^2/s), the sea ice's change (kg/m^2, as ice with ice_prev 0) and the rivers' water (kg/m^2).
extern "C" __global__ void fo_fresh(int N5, const int* par, const real* land5, const real* r4, const real* ev4, const real* rn4,
                                    const real* ice4, const real* ip4, const real* mo4, real* ev5, real* rn5, real* ice5, real* ip5, real* mo5) {
  LOOP1(i, N5)
  if (land5[i] > (real)0.5) return;
  const int p = par[i];
  const real r = r4[p];
  ev5[i] = r * ev4[p];
  rn5[i] = r * rn4[p];
  ice5[i] = r * (ice4[p] - ip4[p]);
  ip5[i] = 0;
  if (mo4) mo5[i] = r * mo4[p];
}

// The shell's side of ocn_fresh: the ice it counts its change from, and its rivers' water (now the children's)
extern "C" __global__ void fo_fresh_shell(int N4, const real* land4, const real* ice4, real* ip4, real* mo4) {
  LOOP1(i, N4)
  if (land4 && land4[i] > (real)0.5) return;
  ip4[i] = ice4[i];
  if (mo4) mo4[i] = 0;
}

// The shell's surface from its children: temperature their layer 0's capacity-weighted mean, capacity their capacity per the parent's area
extern "C" __global__ void fo_sync(int N4, const int* start, const int* mem, const real* A5, const real* A4, const real* cap5, const real* T5,
                                   const real* land4, real* T4, real* T4s, real* cap4) {
  LOOP1(i, N4)
  if (land4 && land4[i] > (real)0.5) return;
  real s = 0, st = 0;
  for (int m = start[i]; m < start[i + 1]; m++) {
    const int j = mem[m];
    const real c = A5[j] * cap5[j];
    s += c; st += c * T5[j];
  }
  if (!(s > 0)) return;
  T4[i] = st / s;
  T4s[i] = T4[i];
  cap4[i] = s / A4[i];
}

// The wind's impulse the shell's mixed layer took in couple_stress (rho h0 du, kg/m/s per m^2, along each edge's normal), the shell's
// current put back (its water does not move: the fine ocean's does)
extern "C" __global__ void fo_impulse(int N4, int E4, const int* eI, const int* eJ, const real* h4, real* u4, const real* u0b, real rho, real* s) {
  LOOP1(e, E4)
  s[e] = rho * (real)0.5 * (h4[eI[e]] + h4[eJ[e]]) * (u4[e] - u0b[e]);
  u4[e] = u0b[e];
}

// A vector per cell from normal components on its edges: V = sum_m R[i, m] s[cellEdge[i, m]] (R: least squares on the open edges, or Perot)
extern "C" __global__ void fo_recon(int N, const int* cellEdge, const real* R, const real* s, real* V) {
  LOOP1(i, N)
  real v0 = 0, v1 = 0, v2 = 0;
  for (int m = 0; m < 6; m++) {
    const int e = cellEdge[i * 6 + m];
    if (e < 0) break;
    const real* r = R + ((size_t)i * 6 + m) * 3;
    v0 += r[0] * s[e]; v1 += r[1] * s[e]; v2 += r[2] * s[e];
  }
  V[(size_t)i * 3] = v0; V[(size_t)i * 3 + 1] = v1; V[(size_t)i * 3 + 2] = v2;
}

// The impulse to the fine ocean's layer 0: at each open fine edge the shell's vectors interpolated (weights over the nearby sea parents)
// and taken along the edge's normal; its stress (N/m^2) summed as tau^2 dt in tau5 (the mixed layer's u*, as couple_stress's tau_acc)
extern "C" __global__ void fo_stress(int N5, int E5, int K, const int* idx, const real* wt, const real* V4, const real* ne5, const int* eI,
                                     const int* eJ, const real* h5, real* u5, const real* wall5, real rho, real dt, real* tau5) {
  LOOP1(e, E5)
  if (wall5 && !(wall5[e] > 0)) return;
  real v0 = 0, v1 = 0, v2 = 0;
  for (int k = 0; k < K; k++) {
    const int c = idx[(size_t)e * K + k];
    if (c < 0) break;
    const real w = wt[(size_t)e * K + k];
    v0 += w * V4[(size_t)c * 3]; v1 += w * V4[(size_t)c * 3 + 1]; v2 += w * V4[(size_t)c * 3 + 2];
  }
  const real sn = v0 * ne5[(size_t)e * 3] + v1 * ne5[(size_t)e * 3 + 1] + v2 * ne5[(size_t)e * 3 + 2];
  u5[e] += sn / (rho * (real)0.5 * (h5[eI[e]] + h5[eJ[e]]));
  tau5[e] += sn * sn / dt;
}

// The kinetic energy the fine ocean's stirring of its mixed layer removed (ocn_umix's diss, J/m^2 per fine edge, weighted by l d) to the
// air: each parent's share (J) spread over its edges as the shell's diss, which vmix_heat books as the air's heat (exact in total)
extern "C" __global__ void fo_diss_cell(int N4, const int* start, const int* list, const real* lw, const real* diss5, real* Ec) {
  LOOP1(i, N4)
  real s = 0;
  for (int m = start[i]; m < start[i + 1]; m++) s += lw[m] * diss5[list[m]];
  Ec[i] = s;
}
extern "C" __global__ void fo_diss_edge(int E4, const int* eI, const int* eJ, const int* nE, const real* le, const real* de, const real* Ec, real* diss4) {
  LOOP1(e, E4)
  diss4[e] += (Ec[eI[e]] / nE[eI[e]] + Ec[eJ[e]] / nE[eJ[e]]) / (le[e] * de[e]);
}

// The fine ocean's surface current up to the shell: its cells' vectors (Perot) averaged over each parent's children by area, then each
// open shell edge the mean of its two cells' along its normal
extern "C" __global__ void fo_vec_up(int N4, const int* start, const int* mem, const real* A5, const real* V5, real* V4) {
  LOOP1(i, N4)
  real s = 0, v0 = 0, v1 = 0, v2 = 0;
  for (int m = start[i]; m < start[i + 1]; m++) {
    const int j = mem[m];
    s += A5[j]; v0 += A5[j] * V5[(size_t)j * 3]; v1 += A5[j] * V5[(size_t)j * 3 + 1]; v2 += A5[j] * V5[(size_t)j * 3 + 2];
  }
  if (s > 0) { v0 /= s; v1 /= s; v2 /= s; }
  V4[(size_t)i * 3] = v0; V4[(size_t)i * 3 + 1] = v1; V4[(size_t)i * 3 + 2] = v2;
}
extern "C" __global__ void fo_edge(int E4, const int* eI, const int* eJ, const real* ne4, const real* V4, const real* wall4, real* u4) {
  LOOP1(e, E4)
  if (wall4 && !(wall4[e] > 0)) return;
  const int a = eI[e], b = eJ[e];
  real s = 0;
  for (int d = 0; d < 3; d++) s += (real)0.5 * (V4[(size_t)a * 3 + d] + V4[(size_t)b * 3 + d]) * ne4[(size_t)e * 3 + d];
  u4[e] = s;
}
