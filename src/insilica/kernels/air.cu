// Column physics of the air layers over a slab surface (stages V2-2a and V2-2b, decisions #32-#35, #40, #45-#50):
// radiation (v1's shortwave, a gray longwave with a fixed optical-depth profile in pressure) and surface exchange,
// heating as potential temperature, air crossing each isentropic interface theta*_j only when heated or cooled across
// it; with moisture (V2-2b) vapor in every layer, evaporation from open water, condensation and rain, moist convection
// (plumes from the bottom layer detraining where they stop being buoyant), and thermodynamic sea ice on the slab.
// One thread per cell; layers k = 0 (top) .. L-1 (bottom), L = 2 or 3, mass mu_k (kg/m^2), specific humidity q_k
// (kg/kg). Interface j lies between layers j and j+1 at pressure p_j = g (mu_0 + .. + mu_j); its theta* is theta_star
// for the lowest interface (j = L-2) and theta_star2 for the one above it (L = 3).
//
// Energy (J/m^2): a layer's enthalpy mu_k pibar_k theta_k (pibar the mass-mean Exner function, cp T = pibar theta), its
// latent energy Lv mu_k q_k, the slab's C Ts, and the ice's -Lf m_ice (relative to water at Tf). Every process moves
// energy between these exactly; re-dividing the column (crossing, convection) books its rounding-level residual into
// the receiving layer, so the ledger closes to rounding. Rain leaves with no energy (its latent heat was released on
// condensing); vapor taken from the slab costs the slab Lv per kilogram.

typedef REAL real;
// NL, the world's layer count, given at compile time (V2-5): the column's arrays then fit in registers and its loops unroll
#ifdef NL
#define LMAX NL
#else
#define LMAX 8
#endif
#define PI_ 3.14159265358979323846
#if defined(NL) && NL > 24 && !defined(SWDYN)
#define SWDYN   // (#449) sw_column's rows in dynamic shared memory (radiation.Shortwave opts in)
#endif
#ifndef LWCHUNK
#define LWCHUNK 100000
#endif
// Mixed precision (SPEC #106): these transcendentals in 32-bit, all sums, the state and the energy ledger in 64-bit.
// Kept 64-bit: layer_exner (its p x - pt xt cancels for thin layers) and the edge shape's expm1/log1p (arguments to ±700).
#if defined(MIXED)
#define FEXP(x) ((real)expf((float)(x)))
#define FPOW(x, y) ((real)powf((float)(x), (float)(y)))
#define FLOG(x) ((real)logf((float)(x)))
#define OMEXP(x) ((real)-expm1f(-(float)(x)))                  // 1 - e^-x, accurate for small x
typedef float fast;                                              // the capacity, condensation and spread arithmetic
#else
#define FEXP(x) exp(x)
#define FPOW(x, y) pow(x, y)
#define FLOG(x) log(x)
#define OMEXP(x) (1 - exp(-(x)))
typedef real fast;
#endif

struct Par {
  real S0, asw, tau0, mu_ref, eps_s, h_sens, u0, alb, c_slab, mu_bl, theta_star, floor_, sigma, grav, cp, kappa, p0;
  real tilt, year_s, day_s, tau_lin, theta_star2;
  real moist, Lv, Lf, Tf, k_evap, tau_conv, alb_ice, rho_ice, ice_cover, k_ice, Rv, sat_layer, sw_tau;
  real alb_dry, alb_wet, soil_beta, k_inf, pond_cover, alb_snow, alb_ice_melt, alb_snow_melt, alb_glacier, snow_cover, alb_ramp, land_exch, plume_deep, lw_w0, c_dry, c_wet, sat_prof, land_rs, sat_base, bl_bot, cloud, rh_crit, re_liq, re_ice, cloud_g, k_lw_liq, k_lw_ice, c_auto, q_auto, v_ice, l_det, tau_erode, k_revap, mu_cloud, theta_rise, bl_mix, mu_night, bl_ent, bl_cap, bulk_c, bulk_gust, bulk_z, bulk_w, plume_ent, l_ice, storm_area, graupel_v, ice_small, q_shape, edge_heat, freeze_dry, edge_vap, conv_revap, plume_root, bl_q, sfc, z0_land, downdraft, ent_cloud, c_deep, rs_max, rs_sun, q_sea, bl_reach, dry_edge, bl_lcl;
  real bl_room;                                            // (set per column: the mixed layer's room up to its cloud base, #124)
  int Lm1;                                         // the column's bottom layer
  int edge_k;                                      // the layer under the 380 K edge: the layers above it are the stratosphere (#129)
  real ent_ifs;                                   // the cloud layer's entrainment and detrainment as the IFS's (V2-6c, #139)
  real shallow;                                   // the shallow plume's convective fraction at cloud base (V2-6c, #140)
  real cu_dth;                                    // the cumulus layer's span in theta above the mixed layer (V2-6c, #142)
  real cu_sub;                                    // the plumes' air out of the mixed layer replaced from the cumulus layer, up to cloud base (V2-6c, #146)
  real det_all;                                   // the deep plume's IFS entrainment and detrainment through every tropospheric layer it crosses (V2-6c, #155)
  real cl_float;                                  // the cloud layer's lower edge floating this far (K) above the cumulus layer's lifted top (V2-6c, #156)
  real ml_clear;                                  // the mixed layer's cloud only where its air is saturated, no subgrid spread (V2-6c, #157)
  real firn, k_firn, rho_firn, c_ice;   // firn (V2-6d, #160): its depth (m; 0 off), conductivity, density, the ice's heat capacity
  real liq_cold;
  real sub_mix;                                   // (#213) the compensating subsidence at cloud base brings the cumulus layer's air, sub_mix of the way from its bottom slice to its mean
  real ent_lcl;                                   // (#211) the mixed layer's entrainment not stopped at its cloud base (#124's rule then sends the excess up)
  real* xf;                                       // (#217, GASX) the column's gas tracers, xf[g * LMAX + k] (mole fractions), carried by every move
  real cw_qs;                                     // (#205) a cloud's typical water content at most cw_qs of its layer's saturation (cold clouds hold less); 0: q_auto, l_ice everywhere                                  // (#201) the clouds' phase for radiation and cover: all ice this far (K) below freezing (20; observed supercooled liquid: 40)
  real ecc, lam_peri;                             // Earth's orbit (V2-6e, #184): eccentricity (0: circular) and the sun's longitude at perihelion (rad)
  real ent_loc;                                   // (#180) the plume's surroundings hold their layer's vapor at the layer's relative humidity, level by level
  real lw_refl;                         // (V2-6d, #175) the surface reflects 1 - eps_s of the longwave reaching it (Kirchhoff), absorbing eps_s
  real cu_cloud;                                  // with ml_clear: the thermals' cloud above their condensation level, in the cumulus layer (V2-6c, #158)
  real bare_fx;                                   // bare soil evaporates as (wet / full)^bare_fx, Noah's direct soil evaporation (V2-6c, #148); 0: as the plants'
  real buoy_v;                                    // the plumes' buoyancy in virtual theta, theta (1 + 0.608 q) (V2-6c, #145)
  real cu_dp;                                     // or its top where the mixed layer's air, lifted saturated cu_dp (Pa) above cloud base, gets to (V2-6c, #144)
  real ent_det;                                   // the cloud layer's entrainment comes with as much detrainment (V2-6c, #138)
  real root_q;                                    // plumes root in the mixed layer's vapor plus the thermals' excess (V2-6c, #137)
  real revap, revap_rhs, revap_rhl, revap_area;   // rain and snow evaporation by Kessler's form as Tiedtke's (V2-6c, #136)
  real ice_air;                                    // ice in the air (V2-6c, #134): ice saturation below freezing, snow, freezing heat aloft
  real frost, frost_x, L_co2, T_fref, alb_frost, frost_cover;   // CO2 frost (V2-7, #236): on (1), CO2's mole fraction, its latent heat (J/kg),
                                                   // the frost's reference temperature (K), its albedo and the frost (kg/m^2) that covers the ground
  real frost_eps;                                  // (V2-7, #240) CO2 frost's emissivity
  real ice_settle;                                 // (V2-7, #244) ice falling out of a cloud joins the cloud below it
  real ice_sheet;                                  // (V2-7, #244) ice falls out of a sheet this deep (m), not out of its whole layer
  real bl_width;                                   // (V2-7, #260) the thermals' statistics' half-width, a share of saturation (0: rh_crit's)
  real ml_moist;                                   // (V2-7b, #307) the mixed layer's cloud from its theta_l and q_t, and its cloud top's cooling in its entrainment (0: off)
  real cw_warm;                                    // (V2-7, #320) cw_qs's typical water content uncapped for warm clouds (0: capped at q_auto, #205)
  real cb_dp; int ntr;                             // (V2-7b, #308) the cloud-base layer's depth (Pa) the mixed layer's air is lifted to its top edge (0: off); 1 with it
  int cl_layers, kcl;                              // (V2-7, #250) the free layers below the cloud layer's fixed top edge that share its role; the cloud layer found
  real ths0[LMAX];                                 // (#250) the interfaces' fixed theta*
  real ths[LMAX];                                  // the theta* of the interfaces above the lowest one, from the top (decision #101)
  real core, core_ent, ent_sc;                     // (V2-7, #327) the deep plume's core member: its share of the closure mass, its entrainment factor; ent_sc: the member's now
  real cong, cong_ent;                             // (V2-7, #329) its congestus member: share, entrainment factor
  real det_l;                                      // (V2-7, #330) the deep plume's detrained air carries its condensate into the layers it crosses (0: off)
  real anv;                                        // (V2-7, #332) the share of the deep plume's rain-bound condensate it leaves at its top as anvil cloud (0: off)
  real ice_cov;                                     // (V2-7, #335) the cover spreads a cloud's ice at l_ice, not scaled by cw_qs q_s (0: off)
  real re_sun;                                      // (V2-7, #337) ice effective radius by Sun (2001) from in-cloud IWC and T, its least effective diameter (um; 0: off, re_ice)
  real cb_lift;                                     // (V2-7, #338) with cb_self, the cloud-base layer's air is lifted at least cb_dp, not its own depth alone (0: off)
  real v_sun;                                       // (V2-7, #339) with re_sun, the ice falls at the anvil cirrus fall speed of its size (Mitchell et al., SPartICus) (0: off, v_ice)
  real lw_sun;                                      // (V2-7, #342) with re_sun, the ice's longwave absorption per mass k_lw_ice re_ice / r_e (0: off)
  real cu_env;                                      // (V2-7, #345) the cumulus top where the mixed layer's air, lifted saturated, meets the column's theta (at most cu_dp up; 0: off)
  real cu_plume, cu_prev;                           // (V2-7, #347) the cumulus top at most the shallow plume's theta where it stopped the step before (cloudo row 4L+3; 0: off)
  int hyb_n;
  real deep_dp;                                     // (V2-7 H3, #362) the deep plume only where its cloud is this deep (Pa, cloud base to top; 0: off)
  real lat_det;                                     // (V2-7 H3, #369) the deep plume sheds its air through its cloud, the mass flux falling linearly in pressure from cloud base to its top (0: off)
  real cu_norain;                                   // (V2-7 H3, #369) a plume whose cloud is shallower than this (Pa) rains none of its condensate (0: off)
  real ent_sh, sh_dp, ent_m, melt_cap;
  real rev_pl, root_dil;                            // (V2-7 H3, #376) the plumes carry up to rev_pl (kg/kg) of their condensate (0: off); the deep root's excess dilutes at root_dil (/m) below cloud base (0: off)
  real sort_b;
  real cb_grant;
  real cvp;                                         // (#402) the column's plume mass last step (conv), set per column: ero_k's full rate where it convected
  real c0_pl;                                       // (V2-7 H3, #399) the deep plume's condensate rains on its way at the IFS's c0 (/s) with l_crit 0.5 g/kg (0: cu_norain / l_det at its top)
  real c0_bf;                                       // (V2-7 H4, #411) with c0_pl, the Bergeron-Findeisen factor below 268 K: rate x F, l_crit / F, F = 1 + c0_bf sqrt(268 - T) (Sundqvist 1988; 0: off)
  real ero_ft;                                      // (V2-7 H4, #411) ero_k's edge erosion only above the hybrid zone (the free troposphere's detrained cloud; 0: everywhere)
  real st_max;                                      // (V2-7 H4, #426) st_kh's cover at most st_max (0: 1)
  real ent_lay;                                    // (V2-7 H4, #431) the deep plume's entrained air taken from each layer it entrains in (Gl), not all from the layer above its root (0: off)
  real dd_lfs;                                     // (V2-7 H4, #432) the downdraft starts at Tiedtke's level of free sinking, the deep plume's layer of least theta_e below dd_lfs (Pa) (0: off)
  real fd_cp;                                      // (V2-7 H4, #434) freeze-drying at the column's cold point, the tropopause layer's top on the radiation's profile (0: off)
  real sea_snow, k_snow, rho_snow;
  real zp_sig; int kz;                              // (V2-7c, #446) the zone's physics rules (cloud width, erosion, the plumes' zone rules) in the layers whose
                                                    // middle lies below zp_sig of the surface's pressure (0: the dynamic zone's layers); kz, that first layer (-1: unset)
  real lw_mro;                                      // (V2-7c, #442) the longwave's clouds at maximum-random overlap, as the shortwave's (#422; 0: random)                 // (V2-7, #439) snow lies on sea ice: its albedo, its insulation (k_snow W/m/K at rho_snow kg/m^3), melting first (0: off)
  real st_kh;                                       // (V2-7 H4, #424) marine stratus cover from the inversion's strength, Klein & Hartmann's, times st_kh (0: off)
  real det_ev;                                      // (V2-7 H4, #423) the plumes' detrained condensate evaporates into the air it mixes with: det_ev times the detrained air's mass of the layer's air (0: off)
  real sw_mro;                                      // (V2-7 H4, #422) the shortwave's clouds at maximum-random overlap, McICA sub-columns per g-point (0: random overlap)
  real re_nd, re_ndl;                               // (V2-7 H4, #421) the droplets' effective radius from the cloud's water and their number (cm^-3), sea and land (Martin et al. 1994; 0: re_liq)
  real cr_lev;                                      // (V2-7 H4, #416) the plumes' rain evaporates in each layer it falls through below their top, above freezing (0: below their base only)
  real ero_k;                                       // (V2-7 H3, #398) Tiedtke's cloud erosion: cloud above the statistics' evaporates at cover x ero_k x (q_s - q) (/s; 0: tau_erode only)
  real kk_auto;                                     // (V2-7 H3, #395) warm clouds' autoconversion Khairoutdinov & Kogan's with kk_auto droplets per cm^3 (0: c_auto's)
  real lat_pl;                                      // (V2-7 H3, #393) lat_det's shed air is the plume's own at each layer's top, as shed_pl's (0: the top layer's mean)
  real det_zone;                                    // (V2-7 H3, #390) in the zone the deep plume detrains det_zone times its entrainment (at most 1; 0: the IFS's 0.75e-4 /m)
  real spec_sh;                                     // (V2-7 H3, #389) the members (core, cong) share one cloud-base mass, the IFS-rate plume's closure (0: each its own)
  real cb_cap;                                      // (V2-7 H3, #386) the deep plume's cloud-base mass at most cb_cap rho w* dt in the zone (Grant 2001 as a bound; 0: off)
  real ent_zone;                                    // (V2-7 H3, #385) the deep plume's entrainment in the zone's saturated layers, times the IFS's deep rate (0: off)
  real edge_lin;                                    // (V2-7 H3, #384) the zone's edges interpolated in pressure between layer means, slivers skipped (0: off)
  real zone_w;                                      // (V2-7 H3, #383) the hybrid zone's cloud statistics' half-width, a share of saturation (0: rh_crit's)
  real sort_mix;                                    // (V2-7 H3, #381) sort_b's mass also lost by mixing detrainment, eps (1 - chi_c)^2 (Kain & Fritsch 1990; 0: off)
  real shed_pl;                                     // (V2-7 H3, #380) sort_b's shed air as the plume's at the level it stops (0: off)                                    // (V2-7 H3, #379) the deep plume's cloud-base mass at least cb_grant rho w* dt (Grant 2001; 0: off)                                      // (V2-7 H3, #377) the deep plume's buoyancy spread (K): its mass thins through the cloud as Phi(min B / sort_b) (0: off)
  real stab_edge;                                   // (V2-7 H3, #374) the plumes see each interface at no less than the theta of the air below it (0: off)                        // (V2-7 H3, #371) a deep plume whose cloud is shallower than sh_dp (Pa) ascends again entraining ent_sh times the IFS's rate (0: off); ent_m: the factor now; melt_cap: snow melts in each layer at most what cools it to its base's freezing (0: off)
  real pw0;                                         // (V2-7 H3, #356) the updraft's speed at cloud base (m/s) for its vertical-velocity equation (0: off)                                        // (V2-7 H1, #349) the terrain-following layers at the bottom: their interfaces are the remap's, not crossed (0: none)
  real cb_self;                                    // (V2-7, #322) the cloud-base layer's top edge from its own depth, at least this (K) above its bottom (0: cb_dp's, #308)
  real rhc_top; real rhc[LMAX];                    // (V2-7c, #451) the cloud statistics' critical humidity falling with height, ECHAM's
                                                    // rh_top + (rh_crit - rh_top) exp(1 - (p_s / p)^4) (Lohmann & Roeckner 1996; 0: rh_crit everywhere); rhc, per layer
};

// The dry air's constants (V2-6e, #216): a world with its own gases compiles its values in (constants.air_props); otherwise
// those the model has always used, bit for bit.
#define GASN 3                                   // (#217) the gas tracers carried: CO2, N2O, CH4
#ifndef AIR_RD
#define AIR_RD 287.0
#endif
#ifndef AIR_EPS
#define AIR_EPS 0.622
#endif
#ifndef AIR_VF
#define AIR_VF 0.61
#endif
#ifndef AIR_VFB
#define AIR_VFB 0.608
#endif
#ifndef AIR_M
#define AIR_M 28.9647
#endif
#ifndef AIR_MKG
#define AIR_MKG 28.9647e-3
#endif
// (#226) the radiation's air: O2's mole fraction, Rayleigh scattering's factor on Earth air's, lines read at the pressure times
// the air's broadening, ozone's factor; AIR_CIA: collision-induced absorption's weights in the sub-levels (constants.air_props)
#ifndef AIR_O2
#define AIR_O2 0.2095
#endif
#ifdef AIR_RAY
#define RAYF(x) ((x) * (fast)AIR_RAY)
#else
#define RAYF(x) (x)
#endif
#ifdef AIR_BROAD
#define BROADP(p) ((p) * (real)AIR_BROAD)
#else
#define BROADP(p) (p)
#endif
#ifdef AIR_O3
#define O3F(x) ((x) * (fast)AIR_O3)
#else
#define O3F(x) (x)
#endif

// The parameters arrive as an array in this order (atmosphere.PAR_ORDER).
__device__ Par unpack(const real* a) {
  Par P;
  P.S0 = a[0]; P.asw = a[1]; P.tau0 = a[2]; P.mu_ref = a[3]; P.eps_s = a[4]; P.h_sens = a[5]; P.u0 = a[6]; P.alb = a[7];
  P.c_slab = a[8]; P.mu_bl = a[9]; P.theta_star = a[10]; P.floor_ = a[11]; P.sigma = a[12]; P.grav = a[13]; P.cp = a[14];
  P.kappa = a[15]; P.p0 = a[16]; P.tilt = a[17]; P.year_s = a[18]; P.day_s = a[19]; P.tau_lin = a[20]; P.theta_star2 = a[21];
  P.moist = a[22]; P.Lv = a[23]; P.Lf = a[24]; P.Tf = a[25]; P.k_evap = a[26]; P.tau_conv = a[27]; P.alb_ice = a[28];
  P.rho_ice = a[29]; P.ice_cover = a[30]; P.k_ice = a[31]; P.Rv = a[32]; P.sat_layer = a[33]; P.sw_tau = a[34];
  P.alb_dry = a[35]; P.alb_wet = a[36]; P.soil_beta = a[37]; P.k_inf = a[38]; P.pond_cover = a[39]; P.alb_snow = a[40]; P.alb_ice_melt = a[41]; P.alb_snow_melt = a[42]; P.alb_glacier = a[43]; P.snow_cover = a[44]; P.alb_ramp = a[45]; P.land_exch = a[46]; P.plume_deep = a[47]; P.lw_w0 = a[48]; P.c_dry = a[49]; P.c_wet = a[50]; P.sat_prof = a[51]; P.land_rs = a[52]; P.sat_base = a[53]; P.bl_bot = a[54]; P.cloud = a[55]; P.rh_crit = a[56]; P.re_liq = a[57]; P.re_ice = a[58]; P.cloud_g = a[59]; P.k_lw_liq = a[60]; P.k_lw_ice = a[61]; P.c_auto = a[62]; P.q_auto = a[63]; P.v_ice = a[64]; P.l_det = a[65]; P.tau_erode = a[66]; P.k_revap = a[67]; P.mu_cloud = a[68]; P.theta_rise = a[69]; P.bl_mix = a[70]; P.mu_night = a[71]; P.bl_ent = a[72]; P.bl_cap = a[73]; P.bulk_c = a[74]; P.bulk_gust = a[75]; P.bulk_z = a[76]; P.bulk_w = a[77]; P.plume_ent = a[78]; P.l_ice = a[79]; P.storm_area = a[80]; P.graupel_v = a[81]; P.ice_small = a[82]; P.q_shape = a[83]; P.edge_heat = a[84]; P.freeze_dry = a[85]; P.edge_vap = a[86]; P.conv_revap = a[87]; P.plume_root = a[88]; P.bl_q = a[89]; P.sfc = a[90]; P.z0_land = a[91]; P.downdraft = a[92]; P.ent_cloud = a[93]; P.c_deep = a[94]; P.rs_max = a[95]; P.rs_sun = a[96]; P.q_sea = a[97]; P.bl_reach = a[98]; P.dry_edge = a[99]; P.bl_lcl = a[100]; P.edge_k = (int)a[101]; P.ice_air = a[102]; P.revap = a[103]; P.revap_rhs = a[104]; P.revap_rhl = a[105]; P.revap_area = a[106]; P.root_q = a[107]; P.ent_det = a[108]; P.ent_ifs = a[109]; P.shallow = a[110]; P.cu_dth = a[111]; P.cu_dp = a[112]; P.buoy_v = a[113]; P.cu_sub = a[114]; P.bare_fx = a[115]; P.det_all = a[116]; P.cl_float = a[117]; P.ml_clear = a[118]; P.cu_cloud = a[119]; P.firn = a[120]; P.k_firn = a[121]; P.rho_firn = a[122]; P.c_ice = a[123]; P.lw_refl = a[124]; P.ent_loc = a[125]; P.ecc = a[126]; P.lam_peri = a[127]; P.liq_cold = a[128]; P.cw_qs = a[129]; P.ent_lcl = a[130]; P.sub_mix = a[131]; P.frost = a[132]; P.frost_x = a[133]; P.L_co2 = a[134]; P.T_fref = a[135]; P.alb_frost = a[136]; P.frost_cover = a[137]; P.frost_eps = a[138]; P.ice_settle = a[139]; P.ice_sheet = a[140]; P.cl_layers = (int)a[141]; P.bl_width = a[142]; P.ml_moist = a[143]; P.cb_dp = a[144]; P.cw_warm = a[145]; P.cb_self = a[146]; P.core = a[147]; P.core_ent = a[148]; P.ent_sc = 1; P.cong = a[149]; P.cong_ent = a[150]; P.det_l = a[151]; P.anv = a[152]; P.ice_cov = a[153]; P.re_sun = a[154]; P.cb_lift = a[155]; P.v_sun = a[156]; P.lw_sun = a[157]; P.cu_env = a[158]; P.cu_plume = a[159]; P.cu_prev = 0; P.hyb_n = (int)a[160]; P.pw0 = a[161]; P.deep_dp = a[162]; P.lat_det = a[163]; P.cu_norain = a[164]; P.ent_sh = a[165]; P.sh_dp = a[166]; P.melt_cap = a[167]; P.stab_edge = a[168]; P.rev_pl = a[169]; P.root_dil = a[170]; P.sort_b = a[171]; P.cb_grant = a[172]; P.shed_pl = a[173]; P.sort_mix = a[174]; P.zone_w = a[175]; P.edge_lin = a[176]; P.ent_zone = a[177]; P.cb_cap = a[178]; P.spec_sh = a[179]; P.det_zone = a[180]; P.lat_pl = a[181]; P.kk_auto = a[182]; P.ero_k = a[183]; P.c0_pl = a[184]; P.c0_bf = a[185]; P.ero_ft = a[186]; P.cr_lev = a[187]; P.re_nd = a[188]; P.re_ndl = a[189]; P.sw_mro = a[190]; P.det_ev = a[191]; P.st_kh = a[192]; P.st_max = a[193]; P.ent_lay = a[194]; P.dd_lfs = a[195]; P.fd_cp = a[196]; P.sea_snow = a[197]; P.k_snow = a[198]; P.rho_snow = a[199]; P.lw_mro = a[200]; P.zp_sig = a[201]; P.kz = -1; P.rhc_top = a[202]; if (P.rhc_top > 0) for (int j = 0; j < LMAX; j++) P.rhc[j] = P.rh_crit; P.cvp = 0; P.ent_m = 1; P.ntr = P.cb_dp > 0 ? 1 : 0; P.kcl = -1; P.xf = 0; P.bl_room = (real)1e30; for (int j = 0; j < LMAX; j++) P.ths0[j] = P.ths[j] = a[203 + j];
  return P;
}

__device__ void layer_exner(int L, const real* mu, const Par& P, real* pb, real* pib, real* exi = 0) {
  real p = 0, xt = 0;
  for (int k = 0; k < L; k++) {
    const real pt = p;
    p = p + P.grav * mu[k];
    pb[k] = p;
    const real x = pow(p / P.p0, P.kappa);                       // one pow per interface
    pib[k] = P.cp * (p * x - pt * xt) / ((P.kappa + 1) * (p - pt));
    if (exi) exi[k] = x;                                         // (p_k / p0)^kappa at the layer's lower edge
    xt = x;
  }
}

// (p / p0)^kappa at each layer's four capacity nodes (gx[4k + j]), for layer_cap while the layers' masses stay as they are (V2-5)
__device__ void node_exner(int L, const real* mu, const Par& P, real* gx) {
  const real GX[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526};
  for (int k = 0; k < L; k++) {
    real pt = 0;
    for (int j = 0; j < k; j++) pt += P.grav * mu[j];
    const real pb = pt + P.grav * mu[k];
    for (int j = 0; j < 4; j++) {
      const real p = (real)0.5 * (pt + pb) + (real)0.5 * (pb - pt) * GX[j];
      gx[4 * k + j] = FPOW(p / P.p0, P.kappa);
    }
  }
}

// Saturation specific humidity (v1's qsat: Tetens over water), at temperature T (K) and pressure p (Pa).
__device__ __forceinline__ fast qsat(fast T, fast p) {
  return (fast)AIR_EPS * (fast)611.0 * (fast)FEXP((fast)17.27 * (T - (fast)273.15) / (T - (fast)35.85)) / p;
}
// The liquid share of condensate at temperature T: 1 at freezing, 0 at -20 C (the clouds' rule, #95; IFS's mixed phase is 0 to -23 C).
__device__ __forceinline__ fast liq_of(fast T) { return fmin((fast)1, fmax((fast)0, (T - (fast)253.15) / (fast)20)); }
// The air's saturation (V2-6c, #134): with ice_air, below freezing the blend of water's and ice's (Tetens over ice: Murray 1967)
// by the liquid share, as IFS's; without, water's everywhere (v1's).
__device__ __forceinline__ fast qsat_a(fast T, fast p, real ice) {
  const fast w = qsat(T, p);
  if (!(ice > 0) || T >= (fast)273.15) return w;
  const fast l = liq_of(T), si = (fast)AIR_EPS * (fast)611.0 * (fast)FEXP((fast)21.875 * (T - (fast)273.16) / (T - (fast)7.66)) / p;
  return l * w + (1 - l) * si;
}

// The pressure whose Exner function is pib (a layer's representative pressure).
// The sun's ecliptic longitude at time t (s from the March equinox) and its distance factor (a / r)^2 (V2-6e, #184): Kepler's equation
// for an orbit of eccentricity ecc whose perihelion falls at the sun's longitude lam_peri; ecc = 0, the circular orbit (2 pi t / year, 1).
__device__ __forceinline__ real sun_lon(real t, const Par& P, real* fd) {
  if (!(P.ecc > 0)) { *fd = 1; return 2 * PI_ * t / P.year_s; }
  const real e = P.ecc, nu0 = -P.lam_peri;                      // the true anomaly at the equinox
  const real E0 = 2 * atan(sqrt((1 - e) / (1 + e)) * tan(nu0 / 2));
  const real M = E0 - e * sin(E0) + 2 * PI_ * t / P.year_s;      // the mean anomaly, uniform in time
  real E = M;
  for (int it = 0; it < 5; it++) E -= (E - e * sin(E) - M) / (1 - e * cos(E));
  const real nu = 2 * atan2(sqrt(1 + e) * sin(E / 2), sqrt(1 - e) * cos(E / 2)), r = 1 - e * cos(E);
  *fd = 1 / (r * r);
  return nu + P.lam_peri;
}

__device__ __forceinline__ real p_of(real pib, const Par& P) { return FPOW(pib / P.cp, 1 / P.kappa) * P.p0; }

// Saturation adjustment of air at Exner pib and pressure p in one Newton step: vapor beyond q_sat condenses and its
// latent heat warms the air. Updates theta and q; returns the condensate (kg/kg).
__device__ real condense(real& th, real& q, real pib, real p, const Par& P) {
  const fast T = (fast)pib * (fast)th / (fast)P.cp, qs = qsat_a(T, (fast)p, P.ice_air);
  if (!(q > qs)) return 0;
  const real dq = (fast)(q - qs) / ((fast)1 + (fast)P.Lv * (fast)P.Lv * qs / ((fast)P.cp * (fast)P.Rv * T * T));
  q -= dq;
  th += P.Lv * dq / pib;
  return dq;
}

// The theta* of interface j (between layers j and j+1).
__device__ __forceinline__ real tstar(int j, int L, const Par& P) { return j == L - 2 ? P.theta_star : P.ths[j]; }
#ifdef HYBUP
// (#522, compiled only when on) Bleck's hybrid generalized coordinate in the upper troposphere (Bleck & Benjamin 1993, RUC; Bleck et al.
// 2010, NOAA's FIM; HYCOM): the theta layers whose class lies within HU_TLO..HU_THI K keep at least HYBUP Pa. Where their classes crowd
// into the mid-latitude tropopause a layer is inflated with the air below it and follows pressure; where there is room again it is
// restored to its class with the air above. hu_band: layer k is one of them
#ifndef HU_TLO
#define HU_TLO 330.0
#endif
#ifndef HU_THI
#define HU_THI 380.0
#endif
#ifndef HU_M
#define HU_M 0.25
#endif
__device__ __forceinline__ bool hu_band(int k, int L, const Par& P) {
  return k >= 1 && k < L - 1 - P.hyb_n && tstar(k, L, P) >= (real)HU_TLO - (real)1e-6 && tstar(k - 1, L, P) <= (real)HU_THI + (real)1e-6;
}
// a layer inside its class (one inflated below it holds the air of the layer below, not its class's spread)
#define HU_IN(k_, th_, L_) (!hu_band((k_), (L_), P) || (th_) > tstar((k_), (L_), P))
#else
#define HU_IN(k_, th_, L_) true
#endif
// (#250) the cloud layer: the one cu_edges found, else the layer above the cumulus layer
__device__ __forceinline__ int cloud_k(int bot, const Par& P) { return P.kcl >= 0 ? P.kcl : bot - 2 - P.ntr; }

#if defined(MIXED)
// Mixed precision: the same r(s) = x solved in 32-bit on |s| <= 30, its series near 0 (no cancellation), and beyond 30 the
// exact asymptotes (e^-30 ~ 1e-13 left out): r = 1 - 1/s for s > 30, r = -1/s for s < -30.
__device__ real edge_shape(real a, real b, real m) {
  real xd = (m - a) / (b - a);
  if (xd < (real)1e-6) xd = (real)1e-6;
  if (xd > 1 - (real)1e-6) xd = 1 - (real)1e-6;
  if (xd > 1 - (real)1 / 30) return 1 / (1 - xd);
  if (xd < (real)1 / 30) return -1 / xd;
  const float x = (float)xd;
  float lo = -30.f, hi = 30.f, t = 12.f * (x - 0.5f);
  for (int it = 0; it < 30; it++) {
    float r, dr;
    if (fabsf(t) < 0.5f) {
      const float t2 = t * t;
      r = 0.5f + t * (1.f / 12 + t2 * (-1.f / 720 + t2 * (1.f / 30240 - t2 / 1209600.f)));
      dr = 1.f / 12 + t2 * (-1.f / 240 + t2 * (1.f / 6048 - t2 / 172800.f));
    } else {
      const float e1 = expm1f(t);
      r = 1.f - 1.f / t + 1.f / e1;
      dr = 1.f / (t * t) - (e1 + 1.f) / (e1 * e1);
    }
    if (r < x) lo = t; else hi = t;
    float tn = t - (r - x) / dr;
    if (r == x) break;
    if (!(tn >= lo && tn <= hi) || !(dr > 0)) tn = 0.5f * (lo + hi);
    if (fabsf(tn - t) < 1e-6f * (1.f + fabsf(t))) { t = tn; break; }
    t = tn;
  }
  return t;
}
// The mass share m's theta in a layer of shape s, as a fraction of the way between the edges: ln(1 + m (e^s - 1)) / s.
__device__ __forceinline__ fast spread_frac(fast m, fast s) {
  if (fabsf(s) < 1e-6f) return m;
  if (s > 30.f) return 1.f + logf(m) / s;
  if (s < -30.f) return log1pf(-m) / s;
  return log1pf(m * expm1f(s)) / s;
}
#define SPREAD(m, s, es) spread_frac((fast)(m), (fast)(s))
#define ES(s) ((real)0)
#else
#define SPREAD(m, s, es) (fabs(s) < (real)1e-6 ? (m) : log1p((m) * (es)) / (s))
#define ES(s) expm1(s)
__device__ real edge_shape(real a, real b, real m) {
  const real W = b - a;
  real x = (m - a) / W;
  if (x < (real)1e-6) x = (real)1e-6;
  if (x > 1 - (real)1e-6) x = 1 - (real)1e-6;
  // safeguarded Newton on r(s) = x within a bracket (r rises with s; r'(s) = 1/s^2 - e^s/(e^s - 1)^2, 1/12 at s = 0)
  real lo = -700, hi = 700, s = 12 * (x - (real)0.5);
  for (int it = 0; it < 40; it++) {
    real r, dr;
    if (fabs(s) < (real)1e-4) { r = (real)0.5 + s / 12; dr = (real)1 / 12; }
    else {
      const real e1 = expm1(s);
      r = 1 - 1 / s + 1 / e1;
      dr = 1 / (s * s) - (e1 + 1) / (e1 * e1);
    }
    if (r < x) lo = s; else hi = s;
    real sn = s - (r - x) / dr;
    if (r == x) break;
    if (!(sn >= lo && sn <= hi) || !(dr > 0)) sn = (real)0.5 * (lo + hi);
    if (fabs(sn - s) < (real)1e-12 * (1 + fabs(s))) { s = sn; break; }
    s = sn;
  }
  return s;
}
#endif

// Saturation adjustment of a layer of uniform theta spanning pressures [pt, pb] (Pa), against the layer's capacity: q_sat
// averaged over its pressure range (4-point Gauss-Legendre; temperatures below 160 K hold no vapor worth counting), so
// a deep layer's warm bottom counts, as it does when its relative humidity is uniform with height. One Newton step with
// d(q_sat)/d(theta) from Clausius-Clapeyron at each node. Updates theta and q; returns the condensate (kg/kg).
__device__ real condense_layer(real& th, real& q, real pib, real pt, real pb, const Par& P) {
  const real x[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526};
  const real wq[4] = {0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538};
  fast qs = 0, dqs = 0;
  for (int j = 0; j < 4; j++) {
    const real p = (real)0.5 * (pt + pb) + (real)0.5 * (pb - pt) * x[j];
    const fast ex = FPOW(p / P.p0, P.kappa), T = (fast)th * ex;
    if (T < 160) continue;
    const fast s = qsat_a(T, (fast)p, P.ice_air);
    qs += (fast)0.5 * (fast)wq[j] * s;
    dqs += (fast)0.5 * (fast)wq[j] * s * (fast)P.Lv / ((fast)P.Rv * T * T) * ex;
  }
  if (!(q > qs)) return 0;
  const real dq = (fast)(q - qs) / ((fast)1 + (fast)P.Lv / (fast)pib * dqs);
  q -= dq;
  th += P.Lv * dq / pib;
  return dq;
}

// A middle layer's capacity with its theta spread between its edges as edge_shape has it (decision #91), not uniform: its base
// is near the lower edge's theta, so far colder than the layer's mean. One Newton step, the whole spread shifting with the mean.
__device__ real condense_spread(real a, real b, real& th, real& q, real pib, real pt, real pb, const Par& P) {
  const real x[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526};
  const real wq[4] = {0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538};
  const real s = edge_shape(a, b, th);
  fast qs = 0, dqs = 0;
  for (int j = 0; j < 4; j++) {
    const real p = (real)0.5 * (pt + pb) + (real)0.5 * (pb - pt) * x[j], m = (pb - p) / (pb - pt);
    const real tn = a + (b - a) * SPREAD(m, s, ES(s));
    const fast ex = FPOW(p / P.p0, P.kappa), T = (fast)tn * ex;
    if (T < 160) continue;
    const fast v = qsat_a(T, (fast)p, P.ice_air);
    qs += (fast)0.5 * (fast)wq[j] * v;
    dqs += (fast)0.5 * (fast)wq[j] * v * (fast)P.Lv / ((fast)P.Rv * T * T) * ex;
  }
  if (!(q > qs)) return 0;
  const real dq = (fast)(q - qs) / ((fast)1 + (fast)P.Lv / (fast)pib * dqs);
  q -= dq;
  th += P.Lv * dq / pib;
  return dq;
}

// Condensation in layer k of the column (mass mu): the layer-integrated capacity when sat_layer, else v1's rule at the
// layer's mass-mean pressure.
__device__ real condense_k(int k, const real* mu, real* th, real* q, const real* pib, const Par& P) {
  if (P.sat_layer > 0) {
    real pt = 0;
    for (int j = 0; j < k; j++) pt += P.grav * mu[j];
    if (P.sat_prof > 0 && k >= P.edge_k && k < P.Lm1 && th[k] < tstar(k - 1, P.Lm1 + 1, P) && HU_IN(k, th[k], P.Lm1 + 1))
      return condense_spread(tstar(k, P.Lm1 + 1, P), tstar(k - 1, P.Lm1 + 1, P), th[k], q[k], pib[k], pt, pt + P.grav * mu[k], P);
    // the bottom layer is mixed, its vapor even through its depth: clouds at its top aren't rain; it rains by itself only when saturated at its base, and plumes take the rest (decision #93)
    if (P.sat_base > 0 && k == 2) { const real pb = pt + P.grav * mu[k]; return condense(th[k], q[k], P.cp * FPOW(pb / P.p0, P.kappa), pb, P); }
    return condense_layer(th[k], q[k], pib[k], pt, pt + P.grav * mu[k], P);
  }
  return condense(th[k], q[k], pib[k], p_of(pib[k], P), P);
}

// ---- clouds (decision #95): water that has condensed and not yet rained, cw (kg/kg) per layer ----
// A layer's vapor capacity qs and its change with theta, dqs (as condense_layer and condense_spread have them).
__device__ void layer_cap(int k, const real* mu, real th, const Par& P, real& qs, real& dqs, const real* gx = 0) {   // gx: node_exner's, if the masses are unchanged
  const real x[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526};
  const real wq[4] = {0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538};
  real pt = 0;
  for (int j = 0; j < k; j++) pt += P.grav * mu[j];
  const real pb = pt + P.grav * mu[k];
  const bool spread = P.sat_prof > 0 && k >= P.edge_k && k < P.Lm1 && th < tstar(k - 1, P.Lm1 + 1, P) && HU_IN(k, th, P.Lm1 + 1);
  const real ea = spread ? tstar(k, P.Lm1 + 1, P) : (real)0, eb = spread ? tstar(k - 1, P.Lm1 + 1, P) : (real)0;
  const real s = spread ? edge_shape(ea, eb, th) : (real)0, es = spread ? ES(s) : (real)0;
  fast qf = 0, dqf = 0;
  for (int j = 0; j < 4; j++) {
    const real p = (real)0.5 * (pt + pb) + (real)0.5 * (pb - pt) * x[j], m = (pb - p) / (pb - pt);
    const real tn = !spread ? th : ea + (eb - ea) * SPREAD(m, s, es);
    const fast ex = gx ? (fast)gx[4 * k + j] : (fast)FPOW(p / P.p0, P.kappa), T = (fast)tn * ex;
    if (T < 160) continue;
    const fast v = qsat_a(T, (fast)p, P.ice_air);
    qf += (fast)0.5 * (fast)wq[j] * v;
    dqf += (fast)0.5 * (fast)wq[j] * v * (fast)P.Lv / ((fast)P.Rv * T * T) * ex;
  }
  qs = qf; dqs = dqf;
}

// Edge vapor (#112): the vapor of layer k's air at its top edge (top) or bottom edge, its relative humidity against the
// layer's capacity (layer_cap) held uniform through the layer, so the vapor sits where the air is warm (most of a deep
// layer's at its base); the edge's temperature from layer_cap's theta profile (a spread middle layer's edge at its theta*).
// The top layer of three or more keeps its vapor well mixed, as the stratosphere's is (and as the radiation has it).
// Air of mass m leaving through that edge takes at most the layer's whole vapor.
__device__ real edge_q(int k, bool top, const real* mu, const real* th, const real* q, real m, const Par& P) {
  const int L = P.Lm1 + 1;
  if (!(q[k] > 0) || (k < P.edge_k && L >= 3) || (P.bl_q > 0 && k == P.Lm1 && k > 0)) return q[k];   // (bl_q: the bottom layer's vapor is even)
  real qs, dqs;
  layer_cap(k, mu, th[k], P, qs, dqs);
  if (!(qs > 0)) return q[k];
  real pt = 0;
  for (int j = 0; j < k; j++) pt += P.grav * mu[j];
  const real p = top ? pt : pt + P.grav * mu[k];
  if (!(p > 0)) return q[k];
  const bool spread = P.sat_prof > 0 && k >= P.edge_k && k < P.Lm1 && th[k] < tstar(k - 1, L, P) && HU_IN(k, th[k], L);
  const real te = spread ? (top ? tstar(k - 1, L, P) : tstar(k, L, P)) : th[k];
  const real T = te * FPOW(p / P.p0, P.kappa);
  const real qe = T < 160 ? (real)0 : q[k] * (real)qsat_a((fast)T, (fast)p, P.ice_air) / qs;
  // a slice taking a share f of the layer from its edge holds, for a linear profile, the edge's vapor plus f of the way to the mean (V2-6b):
  // all of the layer the mean, and what stays at most twice the mean; (taking the edge's alone left a nearly emptied layer's excess in its floor air)
  const real f = m > 0 ? fmin((real)1, m / mu[k]) : (real)0;
  return m > 0 ? fmin(qe + (q[k] - qe) * f, mu[k] * q[k] / m) : qe;
}

// The cell's water spread evenly over +-b about its mean qt, b = (1 - rh_crit) qs (Sundqvist-style statistics): its
// saturated share f and the mean condensate l that share holds.
// zone_w (#383): in the hybrid zone's layers (k given) the spread is the boundary layer's own, +-zone_w qs: its turbulence keeps its total water
// within ~0.5-1 g/kg of the mean (BOMEX's LES), not rh_crit's +-20% of saturation (~4 g/kg), a free-tropospheric layer's spread over the grid
// cell. With rh_crit's width BOMEX's subcloud and cloud-base layers (RH ~0.9) took 17-33% cover in the first hour (LES 3% at most), their
// condensate raining 6 mm/day and warming the lowest 2 km by ~1 K (#383); cumulus cloud there is the plumes' (their detrained condensate)
// (#446) the first layer of the zone's physics rules: kz when zp_sig set it, else the dynamic zone's first layer
#define KZ(P_, L_) ((P_).kz >= 0 ? (P_).kz : (L_) - (P_).hyb_n)
__device__ void cloud_pdf(real qt, real qs, const Par& P, real& l, real& f, int k = -1) {
#ifdef RHC
  real b = (P.zone_w > 0 && P.hyb_n > 0 && k >= 0 && k >= KZ(P, P.Lm1 + 1) ? P.zone_w : 1 - P.rh_crit) * qs, s = qt - qs;
#else
  const real b = (P.zone_w > 0 && P.hyb_n > 0 && k >= 0 && k >= KZ(P, P.Lm1 + 1) ? P.zone_w : 1 - P.rh_crit) * qs, s = qt - qs;
#endif
#ifdef RHC
  if (P.rhc_top > 0 && k >= 0 && !(P.zone_w > 0 && P.hyb_n > 0 && k >= KZ(P, P.Lm1 + 1))) b = (1 - P.rhc[k]) * qs;   // (#451)
#endif
  if (s <= -b) { l = 0; f = 0; }
  else if (s >= b) { l = s; f = 1; }
  else { f = (s + b) / (2 * b); l = (s + b) * f / 2; }
}

// The layer's cloud cover: the statistics', or its water spread in sheets at a cloud's typical water content, by phase (liquid q_auto, ice l_ice).
// (#205) With cw_qs, the typical water content falls with the layer's saturation qs (a cloud's water scales with what its air can hold:
// an adiabatic cloud's dq_s/dz), at most cw_qs qs, so a cold cloud's water spreads wider; warm clouds as before.
__device__ real cover_of(real cw, real mu, real liq, const Par& P, real qs = 0) {
  // (#320) cw_warm: uncapped, so a warm cloud's water spreads as thinly as an adiabatic cloud's holds it (0.025 q_s: ~0.4-0.5 g/kg in the
  // subtropical boundary layer, Warren & Hahn's trade cumulus ~0.2-1 g/kg), not at the cap's 0.3 g/kg
  const real s = P.cw_qs > 0 && qs > 0 ? (P.cw_warm > 0 ? P.cw_qs * qs / P.q_auto : fmin((real)1, P.cw_qs * qs / P.q_auto)) : (real)1;
  // ice_cov (#335): the ice's typical content l_ice as observed in-cloud (~160 ppmv: within cirrus's core band near 235-240 K, Schiller et
  // al. 2008; Luebke et al. 2013), not cw_qs q_s's (~5 ppmv at 235 hPa), so a cell's cover follows its ice
  if (P.ice_cov > 0) return fmin((real)1, cw / (s * liq * P.q_auto + (1 - liq) * P.l_ice) * fmax((real)1, mu / P.mu_cloud));
  return fmin((real)1, cw / (s * (liq * P.q_auto + (1 - liq) * P.l_ice)) * fmax((real)1, mu / P.mu_cloud));
}
// bl_q (#112): the bottom layer is mixed (its theta even through its depth, by convection and turbulence), so its vapor is
// even too and it is nearest saturation at its top, under the inversion at theta*: stratocumulus and trade cumulus. Its cloud
// statistics at each of layer_cap's four levels: l the layer's mean condensate, f the cover where it is most (its levels' clouds
// overlapping), dqf the condensate's fall per kelvin of warming (each level's saturated share times its capacity's change).
// Returns false for any other layer (or without bl_q).
// pdf: the statistics even with ml_clear (cu_cloud, #158: the thermals' spread at the layer's top, whose cloud is above it)
__device__ bool mixed_cloud(int k, const real* mu, real th, real qt, const Par& P, real& l, real& f, real& dqf, const real* gx = 0, bool pdf = false,
                            real cwk = -1) {
  if (!(P.bl_q > 0 && k == P.Lm1 && k > 0)) return false;
  // ml_moist (V2-7b, #307): the mixed layer is mixed in what condensation conserves, theta_l = theta - L_v l / (c_p Pi) and q_t, both even
  // through it (Lilly 1968): each level's temperature is theta_l's there plus the latent heat of the level's own saturation excess, so
  // the layer's cloud no longer counts its own latent heat at every level as clear air's warmth (cwk: the layer's cloud water)
  const bool mm = P.ml_moist > 0 && cwk >= 0;
  const real x[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526};
  const real wq[4] = {0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538};
  real pt = 0;
  for (int j = 0; j < k; j++) pt += P.grav * mu[j];
  const real pb = pt + P.grav * mu[k];
  l = 0; f = 0; dqf = 0;
  const real thl = mm ? th - P.Lv * cwk / (P.cp * FPOW((real)0.5 * (pt + pb) / P.p0, P.kappa)) : th;
  for (int j = 0; j < 4; j++) {
    const real p = (real)0.5 * (pt + pb) + (real)0.5 * (pb - pt) * x[j];
    const real ex = gx ? gx[4 * k + j] : FPOW(p / P.p0, P.kappa);
    real T = thl * ex;
    if (T < 160) continue;
    real sq = qsat_a((fast)T, (fast)p, P.ice_air);
    if (mm && !pdf && qt > sq) {                  // (saturated: the level's temperature with its condensate's heat, by Newton steps)
      const real Tl = T;
      for (int it = 0; it < 4; it++) {
        const real s_ = qsat_a((fast)T, (fast)p, P.ice_air), ds = s_ * (real)17.27 * ((real)273.15 - (real)35.85) / ((T - (real)35.85) * (T - (real)35.85));
        T -= (T - Tl - P.Lv / P.cp * (qt - s_)) / (1 + P.Lv / P.cp * ds);
      }
      sq = qsat_a((fast)T, (fast)p, P.ice_air);
    }
    real lj, fj;
    // ml_clear (#157): the subcloud layer's vapor varies by ~1 g/kg (~5% of saturation), not rh_crit's 20%: below its cloud base (#124
    // keeps its top there) it holds no cloud, which the plumes make above it; only air actually saturated condenses
    if (P.ml_clear > 0 && !pdf) { lj = fmax((real)0, qt - sq); fj = qt > sq ? (real)1 : (real)0; }
    else if (pdf && P.bl_width > 0) {
      // bl_width (V2-7, #260): the thermals' statistics (cu_cloud's cloud-base cover and the plumes' closure) spread the mixed layer's own
      // water, +-bl_width qs (#157: it varies by ~1 g/kg, ~5% of saturation), not the grid's large-scale rh_crit width
      const real bw = P.bl_width * sq, sw_ = qt - sq;
      if (sw_ <= -bw) { lj = 0; fj = 0; } else if (sw_ >= bw) { lj = sw_; fj = 1; } else { fj = (sw_ + bw) / (2 * bw); lj = (sw_ + bw) * fj / 2; }
    }
    else cloud_pdf(qt, sq, P, lj, fj);
    l += (real)0.5 * wq[j] * lj;
    f = fmax(f, fj);
    dqf += (real)0.5 * wq[j] * fj * sq * P.Lv / (P.Rv * T * T) * ex;
  }
  return true;
}

__device__ real cloud_cover(int k, const real* mu, const real* th, const real* q, const real* cw, real liq, const Par& P, const real* gx = 0) {
  real qs = 0, dqs, l, f;
  if (!mixed_cloud(k, mu, th[k], q[k] + cw[k], P, l, f, dqs, gx, false, cw[k])) {
    layer_cap(k, mu, th[k], P, qs, dqs, gx);
    cloud_pdf(q[k] + cw[k], qs, P, l, f, k);
  } else if (P.cw_qs > 0) { real d_; layer_cap(k, mu, th[k], P, qs, d_, gx); }
  return fmax(f, cover_of(cw[k], mu[k], liq, P, qs));
}

// Condense up to the statistics' condensate, with the latent heat's feedback on the capacity; above it, cloud erodes over tau_erode.
__device__ real cloud_adjust(int k, const real* mu, real* th, real* q, real* cw, const real* pib, real dt, const Par& P, const real* gx = 0) {
  real qs, dqs, l, f, qse = 0;
  if (mixed_cloud(k, mu, th[k], q[k] + cw[k], P, l, f, dqs, gx, false, cw[k])) f = 1;     // (dqs then already carries each level's share)
  else {
    layer_cap(k, mu, th[k], P, qs, dqs, gx);
    if (!(qs > 0)) return 0;
    cloud_pdf(q[k] + cw[k], qs, P, l, f, k);
    qse = qs;
  }
  // (ml_moist, #307: the mixed layer's statistics are its theta_l equilibrium, which condensing or evaporating toward does not move:
  // its cloud goes there at once, both ways, as a well-mixed layer's does)
  real dl = P.ml_moist > 0 && k == P.Lm1 && P.bl_q > 0 && k > 0 ? l - cw[k]
                : l > cw[k] ? (l - cw[k]) / (1 + P.Lv / pib[k] * dqs * f) : -(cw[k] - l) * OMEXP(dt / P.tau_erode);
  // ero_k (#398): cloud above the statistics' also erodes by turbulent mixing at its edges, Tiedtke (1993)'s a K_E (q_s - q) (the IFS's
  // K_E 1e-4 /s with convection): the plumes' detrained water in RICO's dry cloud layer (RH ~0.4-0.8) lasted ~a day at tau_erode's
  // 1e5 s, leaving 100-400 g/m2 at cover 0.56-0.80 where the LES holds 1-18 g/m2 at 0.12-0.30, and drizzling 1.2 mm/day
  // ero_ft (#411): not inside the hybrid zone: the edge mixing of convection's detrained cloud with the dry free troposphere (the IFS's
  // K_E); the boundary layer's cloud is mixed by the zone's eddies. Everywhere, at 1e-4 /s with the shallow plume firing under them, the
  // decks' cloud effect fell to -7 W/m2 (CERES -61) and the global low cover to 0.06 (#411)
  if (P.ero_k > 0 && qse > 0 && l < cw[k] && !(P.ml_moist > 0 && k == P.Lm1 && P.bl_q > 0 && k > 0)
      && !(P.ero_ft > 0 && P.hyb_n > 0 && k >= KZ(P, P.Lm1 + 1))) {
    const real a_ = fmax(f, cover_of(cw[k], mu[k], (real)1, P, qse));
    // (#402) at the IFS's convective K_E only where the column convected last step, a hundredth of it elsewhere (Tiedtke 1993's 1e-4 and 1e-6
    // /s): at 1e-4 everywhere APE's midlatitude and tropical layer clouds thinned, absorbed sunlight +20 W/m2, the TOA surplus 25-29 W/m2 (#400)
    const real ke_ = P.cvp > 0 ? P.ero_k : (real)0.01 * P.ero_k;
    dl = -fmin(cw[k] - l, (cw[k] - l) * OMEXP(dt / P.tau_erode) + a_ * ke_ * fmax((real)0, qse - q[k]) * dt);
  }
  cw[k] += dl; q[k] -= dl;
  th[k] += P.Lv * dl / pib[k];
  return dl;
}

// Air at pressure p saturated by evaporating rain into it (the wet bulb), in Newton steps: theta falls by the latent heat.
__device__ void wet_bulb(real& th, real& q, real p, const Par& P) {
  const real ex = FPOW(p / P.p0, P.kappa);
  for (int it = 0; it < 3; it++) {
    const real T = th * ex;
    if (T < 160) return;
    const real qs = (real)qsat_a((fast)T, (fast)p, P.ice_air), d = qs - q;
    if (!(d > 0)) return;
    const real dqs = qs * (real)17.27 * ((real)273.15 - (real)35.85) / ((T - (real)35.85) * (T - (real)35.85));
    const real e = d / (1 + P.Lv / P.cp * dqs);
    q += e;
    th -= P.Lv * e / (P.cp * ex);
  }
}

// A parcel (theta, q) lifted to pressure p (Pa): its theta and vapor there after condensing what it can't hold.
__device__ real parcel(real th, real q, real p, const Par& P, real& thp, real& qp) {  // th, q by value: thp, qp may be the same air
  thp = th; qp = q;
  const real ex = FPOW(p / P.p0, P.kappa);
  condense(thp, qp, P.cp * ex, p, P);
  return ex;                                     // (p / p0)^kappa, for the caller
}

// The temperature at layer k's lower edge: its theta*, for a middle layer spread between its edges, else its own theta (V2-6c).
__device__ real base_T(int k, const real* mu, const real* th, const Par& P) {
  real pt = 0;
  for (int j = 0; j < k; j++) pt += P.grav * mu[j];
  const real pb = pt + P.grav * mu[k];
  const bool spread = P.sat_prof > 0 && k >= P.edge_k && k < P.Lm1 && th[k] < tstar(k - 1, P.Lm1 + 1, P) && HU_IN(k, th[k], P.Lm1 + 1);
  return (spread ? tstar(k, P.Lm1 + 1, P) : th[k]) * FPOW(pb / P.p0, P.kappa);
}

// CO2's frost point (K) at its partial pressure pc (Pa): James et al. (1992), 3148 / (23.102 - ln(0.01 pc)); 147.3 K at 0.951 of 610 Pa
__device__ __forceinline__ real frost_point(real pc) { return (real)3148 / ((real)23.102 - log((real)0.01 * fmax(pc, (real)1e-3))); }

// det_ev (#423): condensate X (kg/m^2) just detrained into layer k with Md kg/m^2 of the plume's air evaporates into the layer's air it
// mixes with, det_ev Md of it, as far as that air's saturation deficit holds it (the latent cooling's lowering of q_s counted): a cumulus's
// detritus mixed into drier air evaporates within minutes, moistening its layer (Tiedtke 1989; the trade-cumulus LES of Siebesma et al.
// 2003), where the cloud scheme had kept it as cloud to rain out (the cloud-water budget of #423: 350-640 g/m^2/day detrained into the
// 850-930 hPa layers, 430-550 rained back out, ~10 eroded). Water and energy are kept (latent heat from the layer's theta).
__device__ void det_evap(int k, real X, real Md, real* mu, real* th, real* q, real* cl, const real* pib, const Par& P);
__device__ real column_energy(int L, const real* mu, const real* pib, const real* th, const real* q, const Par& P) {
  real E = 0;
  for (int k = 0; k < L; k++) E += mu[k] * pib[k] * th[k] + P.Lv * mu[k] * q[k];
  return E;
}
__device__ void det_evap(int k, real X, real Md, real* mu, real* th, real* q, real* cl, const real* pib, const Par& P) {
  if (!(P.det_ev > 0) || !(X > 0) || !(Md > 0) || !cl) return;
  real qs, dqs;
  layer_cap(k, mu, th[k], P, qs, dqs);
  const real def = fmax((real)0, qs - q[k]);
  real e = fmin(X, P.det_ev * Md * def / (1 + P.Lv / pib[k] * dqs));
  e = fmin(e, mu[k] * cl[k]);
  if (!(e > 0)) return;
  cl[k] -= e / mu[k];
  q[k] += e / mu[k];
  th[k] -= P.Lv * e / (mu[k] * pib[k]);
}


// Re-divide the column after moving mass m (kg/m^2, > 0) from layer `from` to layer `to`. The air leaves with theta
// th_leave and vapor q_leave per kilogram and arrives with th_arrive and q_arrive (different when it condensed on the
// way). The column's energy is the same before and after up to rounding; that residual is booked into the receiving
// layer.
__device__ void move_mass(int L, const Par& P, real* mu, real* th, real* q, real* pib, int from, int to, real m,
                          real th_leave, real th_arrive, real q_leave, real q_arrive, real* cl = 0) {
  if (m == 0) return;
  real pb2[LMAX], pib2[LMAX], mu2[LMAX], th2[LMAX], q2[LMAX];
  const real Eb = column_energy(L, mu, pib, th, q, P);
  for (int k = 0; k < L; k++) { mu2[k] = mu[k]; th2[k] = th[k]; q2[k] = q[k]; }
  mu2[from] -= m; mu2[to] += m;
#ifdef GASX
  if (P.xf) {                                    // (#217) the gases move with the air, the donor's mole fraction into the receiver's
    const int d = m > 0 ? from : to, r = m > 0 ? to : from;
    const real am = m > 0 ? m : -m;
    for (int g = 0; g < GASN; g++) P.xf[g * LMAX + r] = (mu[r] * P.xf[g * LMAX + r] + am * P.xf[g * LMAX + d]) / mu2[r];
  }
#endif
  layer_exner(L, mu2, P, pb2, pib2);
  th2[from] = (mu[from] * th[from] - m * th_leave) / mu2[from];
  th2[to] = (mu[to] * th[to] + m * th_arrive) / mu2[to];
  q2[from] = (mu[from] * q[from] - m * q_leave) / mu2[from];
  q2[to] = (mu[to] * q[to] + m * q_arrive) / mu2[to];
  if (cl) cl[to] = (mu[to] * cl[to] + m * cl[from]) / mu2[to];
  const real Ea = column_energy(L, mu2, pib2, th2, q2, P);
  th2[to] += (Eb - Ea) / (mu2[to] * pib2[to]);
  for (int k = 0; k < L; k++) { th[k] = th2[k]; mu[k] = mu2[k]; pib[k] = pib2[k]; q[k] = q2[k]; }
}

// A middle layer's theta between its two edges [a, b] (decision #58): a truncated exponential density proportional to
// exp(s (theta - a) / (b - a)) with the layer's mean m. Its mean is a + (b - a) r(s), r(s) = 1 - 1/s + 1/(e^s - 1)
// (1/2 at s = 0, rising with s), solved for s by bisection; the share of the layer's mass per kelvin at the edges is then
// fa = s / (e^s - 1) / (b - a) and fb = s e^s / (e^s - 1) / (b - a). A layer whose mean sits near one edge holds most of
// its air there and little at the other.
__device__ void edge_density(real a, real b, real m, real& fa, real& fb) {
  // a span turned backwards (#123: a mixed layer warmer than 305 K sets the cloud layer's lower edge above its upper one) holds no air
  // at its edges: its density had come out negative, and the mixed layer's intake an outflow of the whole layer
  if (!(b > a)) { fa = 0; fb = 0; return; }
  const real W = b - a, s = edge_shape(a, b, m);
  if (fabs(s) < (real)1e-6) { fa = (1 - s / 2) / W; fb = (1 + s / 2) / W; return; }
#if defined(MIXED)
  if (s > 30) { fa = 0; fb = s / W; return; }                    // (e^-s left out, as in edge_shape)
  if (s < -30) { fa = -s / W; fb = 0; return; }
#endif
  const real e1 = expm1(s);
  fa = s / e1 / W;
  fb = s * (e1 + 1) / e1 / W;
}

// The plume's full ascent (decision #88): bottom air (th0, q0) lifted from the bottom layer's top (pressure pi_) up through the
// layer above, condensing and raining as it goes, against that layer's air as edge_density spreads it (the theta at mass
// share x above its lower edge a is a + (b - a) ln(1 + x (e^s - 1)) / s). A: the buoyancy summed by mass up to the highest level
// it beats (K kg/m^2), negative stretches included, the bottom layer's stretch as a triangle up to its buoyancy at the
// interface. kd, thd, qd: the layer it detrains into and its theta and vapor there.
// ice_air (#134): what it condenses below freezing freezes by the liquid-share rule, its Lf warming the plume (the extra buoyancy of
// the ice phase); FZ: that frozen condensate up to detrainment, per kg leaving the bottom layer.
__device__ void plume_ascent(int bot, const real* mu, const real* th, real th0, real q0, real pi_, const Par& P, real& A, int& kd, real& thd, real& qd, const real* q = 0, real* qx = 0, real* lt = 0, real* G = 0, real* FZ = 0, bool shal = false, real* ptop = 0, real* Gl = 0, real* Dl = 0
#ifdef VAPDIAG
                             , real* tpo = 0
#endif
                             , real* Fs = 0, real* Tq = 0, real* Rp = 0) {
  const int L = bot + 1, M = bot > 2 ? 3 : 8;
  real gk[LMAX], dk[LMAX], dzc = 0;                        // (cu_dth, #143: the growth taken in from each layer; the half sub-level left at a layer's top)
  real Mp = 1;                                   // the plume's mass per kg leaving the bottom layer (ent_cloud)
  real tp, qp, fz = 0;
  // rev_pl (#376): the plume carries its condensate, up to rev_pl per kg (the rest rains out of it, as all of it did): its weight counts in the
  // plume's buoyancy, entrained air dilutes it, and where the mixture is subsaturated it evaporates, cooling the plume (a reversible ascent, as the
  // LES's cloud cores and its conserved thl, qt: Siebesma & Cuijpers 1995; the IFS's updraft carries its cloud water l_u to its rain's
  // conversion). Dropped before the test, the plume was 0.35-0.56 K more buoyant at 1-2 km in BOMEX's column (#375). lp: per kg of plume; exl:
  // the Exner function where it last condensed
  real lp = 0, exl = 1;
  // sort_b (#377): the plume stands for a spread of updrafts (the thermals' excesses differ), their buoyancy spread ~ sort_b about its mean: a
  // share Phi(B_min / sort_b) of its mass is still buoyant where B_min is the least buoyancy the mean plume has met since cloud base, the rest
  // having stopped below (a buoyancy-sorting ensemble: Kain & Fritsch 1990; Neggers, Siebesma & Jonker 2002's multiple parcels). The
  // plume goes on, its mass thinning, until under 1% is left; Fs[k]: the share at layer k's top (1 below cloud base). One plume tested
  // interface by interface either overshot BOMEX's inversion or stopped at cloud base (#376), against the LES's mass flux falling through
  // the cloud layer as its clouds stop at every height (Siebesma et al. 2003)
  // (below its cloud base, unsaturated, the plume is tested as before: B > 0; untested, a dry plume rose through a cold column at 64 N, its
  // mass growing 263-fold, and its column's heat went to NaN)
  // (#378) sorted from the first interface above its cloud base: in the layer where it saturates it still carries the dry thermal's deficit
  // (untested below its condensation level, #356), which a real updraft crosses on its momentum; counted, 97-99% of BOMEX's spread stopped there
  // with the root diluted (#377)
  real bmin_ = (real)1e30, Fc_ = 1, Fx_ = 1;   // (Fx_: sort_mix's surviving share, #381)
  bool cb_ = false, srt_ = false;
  if (Tq) for (int m = 0; m <= bot; m++) { Tq[m] = 0; Tq[LMAX + m] = 0; }   // (lat_pl, #393: its theta and vapor at each layer's top)
  if (Fs) for (int m = 0; m <= bot; m++) { Fs[m] = 1; Fs[LMAX + m] = 0; Fs[2 * LMAX + m] = 0; Fs[3 * LMAX + m] = 0; }   // (#380: and its theta, vapor at each top; #410: its carried condensate)
  auto sortb = [&](real B_, real p_, bool if_) { if (!cb_) { const real T_ = tp * FPOW(p_ / P.p0, P.kappa); cb_ = T_ > 160 && qp >= (real)0.999 * (real)qsat_a((fast)T_, (fast)p_, P.ice_air); } if (!cb_) return B_ > 0; if (if_) srt_ = true; if (!srt_) return true; { bmin_ = fmin(bmin_, B_); Fc_ = Fx_ * (real)0.5 * erfc(-bmin_ / (P.sort_b * (real)1.41421356237)); } return Fc_ > (real)0.01; };
  // c0_pl (#399): the condensate it carries, lc_ per kg of plume, rains on the way as the IFS's updraft's: dl/dz = -c0 / w l (1 - exp(-(l /
  // l_crit)^2)), l_crit 0.5 g/kg, w 1.5 m/s (Bechtold et al. 2014; the IFS divides by 0.75 w_u); rp_ the rain per kg leaving the bottom layer.
  // cu_norain's cliff (#369: a cloud under 300 hPa deep rains nothing, a deeper one all it condenses but l_det) made BOMEX's plumes rain
  // 0.2-0.9 mm/day as the inversion's stability moved under them (#398), where its cumulus rain none
  real lc_ = 0, rp_ = 0, plast_ = pi_;
  // (ice_air: the condensate of a lift to pressure p_ freezes by its liquid share, warming the plume by Lf)
  auto lift = [&](real p_) {
    const real q_ = qp;
    real lq_ = 0;
    if (P.rev_pl > 0 && lp > 0) { tp -= P.Lv * lp / (P.cp * exl); qp += lp; lq_ = lp; lp = 0; }
    const real ex_ = parcel(tp, qp, p_, P, tp, qp);
    if (P.rev_pl > 0) { lp = fmin(fmax((real)0, q_ + lq_ - qp), P.rev_pl); exl = ex_; }
    if (P.c0_pl > 0) {
      lc_ += fmax((real)0, q_ + lq_ - qp);
      if (p_ < plast_) {
        const real dz_ = (real)AIR_RD * tp * ex_ / P.grav * log(plast_ / p_);
        // c0_bf (#411): ice-phase growth speeds the conversion where the plume is colder than 268 K (Sundqvist 1988's Bergeron-Findeisen
        // factor, as the IFS's cloud and convection schemes): at the liquid rate the anvils' plumes kept several g/kg, the tropics' cloud
        // water path 615 g/m2 and their sunlight cloud effect -124 W/m2 (#410-#411)
        const real fbf_ = P.c0_bf > 0 ? 1 + P.c0_bf * sqrt(fmax((real)0, (real)268 - tp * ex_)) : (real)1;
        const real x_ = lc_ * fbf_ / (real)5e-4, dr_ = lc_ * OMEXP(fbf_ * P.c0_pl / (real)1.5 * OMEXP(x_ * x_) * dz_);
        lc_ -= dr_; rp_ += Mp * dr_;
      }
      plast_ = p_;
    }
    if (P.ice_air > 0 && q_ > qp) {
      const real z_ = (q_ - qp) * (1 - (real)liq_of((fast)(tp * ex_)));
      tp += P.Lf * z_ / (P.cp * ex_);
      fz += Mp * z_;
    }
    return ex_;
  };
  tp = th0; qp = q0;
  lift(pi_);
  // buoy_v (#145): buoyancy in virtual theta, the plume's vapor against its surroundings' (the layer's), as the IFS's test parcel (Bechtold,
  // ECMWF lecture notes 3.2): over the sea the mixed layer's buoyancy is mostly its vapor's, ~1 K against the cumulus layer
  auto vf = [&](real qv_) { return P.buoy_v > 0 || P.hyb_n > 0 ? (real)1 + (real)AIR_VFB * qv_ : (real)1; };   // (#356: and in the hybrid zone)
  auto qe_ = [&](int k_) { return q && k_ >= 0 ? q[k_] : (real)0; };
  auto ld = [&]() { return P.rev_pl > 0 ? lp : (real)0; };   // (rev_pl: the condensate's weight)
  real sum = (real)0.5 * mu[bot] * (tp * (vf(qp) - ld()) - tstar(bot - 1, L, P) * vf(qe_(bot - 1))), pt = pi_;
#ifdef CBA
  // (#475, compiled only when on) the closure's buoyancy counted from where the plume saturates (its cloud base), as the IFS's CAPE: the
  // dry ascent below it is the boundary layer's (its mixing). Counted from the root, a well-mixed neutral zone's thermal excess (0.5-1.5 K
  // over ~2000 kg/m^2) made A, and the closure moved 22% of the zone a step (~600 kg/m^2) into the layer above, which the remap sank back:
  // over the Sahara, Australia and snow at 65 N in March, 5% of the area carried 53% of the plume mass through the zone's top, 0.4% of the rain
  sum = 0;
  bool cba_ = false;
#endif
  A = 0; kd = -1; thd = tp; qd = qp;
  real cape = 0, q0c = -1, q40 = -1, p0c = 0, p40 = 0;  // lightning (#104): the parcel's buoyant energy, its vapor and pressure at 0 C and -40 C
  real qa[LMAX];                                 // what it has given each layer so far by mixing, per kg of plume
  // (ent_ifs: the environment's saturation at cloud base, the mixed layer's top)
  const real qsb = P.ent_ifs > 0 ? (real)qsat_a((fast)(th[bot] * FPOW(pi_ / P.p0, P.kappa)), (fast)pi_, P.ice_air) : (real)1;
  for (int k = 0; k <= bot; k++) { qa[k] = 0; gk[k] = 0; dk[k] = 0; if (qx) qx[k] = 0; if (Gl) Gl[k] = 0; if (Dl) Dl[k] = 0; }
  // (H3, #356, pw0) the updraft's vertical velocity (Simpson & Wiggert 1969; the IFS's, Bechtold et al. 2008): d(w^2 / 2) / dz = a B - b eps w^2,
  // a 2/3 (virtual mass), b 1, eps its entrainment; it starts at cloud base (where it first saturates) at pw0 and rises while w^2 > 0, through
  // thin stable layers on its own momentum; tested layer by layer instead, 83% of the deep plume's mass stopped within 60 hPa of cloud base
  real w2 = -1, eps_now = 0;
  for (int k = bot - 1; k >= 0; k--) {
    if (P.pw0 > 0 && w2 < 0) {
      const real Tb_ = tp * FPOW(pt / P.p0, P.kappa);
      if (Tb_ > 160 && qp >= (real)qsat_a((fast)Tb_, (fast)pt, P.ice_air)) w2 = P.pw0 * P.pw0;
    }
#ifdef EDGEK
    // (#606, compiled only when on: -DEDGEK) the hybrid's classes at their floor mass (1 hPa) are no air of their own: the plume crosses them untested and
    // leaves nothing there, and an interface lies between the layers that hold air (over 5 hPa), no colder than the air under it. With stab_edge alone
    // plumes stopped in the floor-mass classes: 57 g/kg of vapor in one of them in RIDGE
    auto thin = [&](int k_) { return P.hyb_n > 0 && k_ > 0 && k_ < bot && P.grav * mu[k_] < (real)500; };
    if (thin(k)) {
      pt -= P.grav * mu[k];
      lift(pt);
      if (Tq) { Tq[k] = tp; Tq[LMAX + k] = qp; }
      if (Fs) { Fs[k] = Fc_; Fs[LMAX + k] = tp; Fs[2 * LMAX + k] = qp; Fs[3 * LMAX + k] = lc_; }
      continue;
    }
    int ku = k - 1, kl = k + 1;
    while (ku > 0 && thin(ku)) ku--;
    while (kl < bot && thin(kl)) kl++;
    real a = tstar(k, L, P), b = k > 0 ? tstar(ku, L, P) : (real)0;
    if (P.hyb_n > 0) {
      if (k < bot) a = fmax(a, fmin(th[kl], th[k]));
      if (k > 0) b = fmax(b, th[k]);
    }
#else
    const int ku = k - 1;
    real a = tstar(k, L, P), b = k > 0 ? tstar(k - 1, L, P) : (real)0;
#endif
    // stab_edge (#374): an interface is no colder than the air below it (a stable column's theta rises across each one): the transition layer's
    // top is fixed at 305 K, but in BOMEX's columns the air there is ~308 K and the layer above averages 312 K; the plume, tested against
    // 305 K there and in that layer's lower part, passed the trade inversion to ~630 hPa (#373). (The bottom edge at most the layer's own theta)
    if (P.stab_edge > 0) {
      if (k < bot) a = fmax(a, fmin(th[k + 1], th[k]));
      if (k > 0) b = fmax(b, th[k]);
    }
    const real s = k > 0 ? edge_shape(a, b, th[k]) : (real)0;
    const real es = k > 0 ? ES(s) : (real)0;
    // (#141: with ent_ifs the cloud layer's ascent in sub-levels of ~25 hPa, as the IFS's levels near cloud base: in three, a shallow plume
    // could only stop half a sub-level, ~90 hPa, up, and the entrainment's exponent over one sub-level reached ~2.5)
    // (cu_dth, #143: and through the cloud layer above the cumulus layer, the IFS's entrainment there too)
    // det_all (#155): and the deep plume through every tropospheric layer above them (below edge_k's stratosphere), as the IFS's deep
    // updraft is followed to its top: it detrains 0.75e-4 /m of its air into each layer it crosses, not only where it stops
    const bool ek = k > 0 && ((k >= bot - 1 - P.ntr && k <= bot - 1) || (P.cu_dth > 0 && P.ent_ifs > 0 && k >= cloud_k(bot, P) && k <= bot - 2) || (P.det_all > 0 && P.ent_ifs > 0 && !shal && k >= P.edge_k));
    const int Mk = P.ent_ifs > 0 && ek ? min(48, max(M, (int)ceil(P.grav * mu[k] / (real)2500))) : M;
    const real f = q && P.plume_ent > 0 ? OMEXP(((P.core > 0 || P.cong > 0) && !shal ? P.plume_ent * P.ent_sc : P.plume_ent) * P.grav * mu[k] / Mk) : (real)0;   // the mixing per sub-level
    // ent_loc (#180): the air the plume takes in at each sub-level holds the layer's vapor at the layer's relative humidity there (its vapor where its
    // air is warm, as edge_q's), not the layer's mean: in the 400 hPa 305-330 K layer the mean is half the vapor above 305 K, so the plume met air
    // at RH ~0.2 where the layer's is ~0.45. qsl: the mean of the sub-levels' saturation, so their vapor averages the layer's; what the plume takes
    // in at more (or less) than the mean, which plume_out moves at the mean, is booked through qa
    const bool loc = P.ent_loc > 0 && G && q && P.ent_cloud > 0 && P.ent_ifs > 0 && ek && k >= P.edge_k && q[k] > 0;
    real qsl = 0;
    if (loc) {
      for (int j = 0; j < Mk; j++) {
        const real x = (j + (real)0.5) / Mk, pl = pt - x * P.grav * mu[k];
        const real te = a + (b - a) * SPREAD(x, s, es);
        qsl += (real)qsat_a((fast)(te * FPOW(pl / P.p0, P.kappa)), (fast)pl, P.ice_air) / Mk;
      }
    }
    bool last = false;
    for (int j = 0; j < Mk; j++) {
      const real x = (j + (real)0.5) / Mk, pl = pt - x * P.grav * mu[k];
      const real ex = lift(pl);
      const real te = k == 0 ? th[0] : a + (b - a) * SPREAD(x, s, es);   // the top layer has no upper edge: its mean
      // it mixes with the air it rises through, an equal mass going each way (decision #103): dry surroundings cool and dry it, so it stops sooner
      // ent_cloud (V2-6b): through the layer above the bottom layer, the cloud layer, the updraft takes in its surroundings, its mass
      // growing as exp(ent_cloud z) (Tiedtke 1989's deep entrainment, 1e-4 per m), the air taken in mixed through it
      if (G && q && P.ent_cloud > 0 && ek) {
        real dz = (real)AIR_RD * te * ex / P.grav * (P.grav * mu[k] / Mk) / pl;
        if (P.ent_ifs > 0 && j == 0) dz *= (real)0.5;   // (#141: from cloud base the plume is followed to the first sub-level's middle, half of it)
        if (P.cu_dth > 0 && j == 0) dz += dzc;          // (#143: and from the middle of the layer below's last sub-level, the rest of that)
        if (P.cu_dth > 0 && j == Mk - 1) dzc = (real)0.5 * (real)AIR_RD * te * ex / P.grav * (P.grav * mu[k] / Mk) / pl;
        if (P.ent_ifs > 0) {
          // ent_ifs (#139): the IFS's (Bechtold et al. 2008, 2014; Bechtold, ECMWF lecture notes eq. 3.19-3.20) entrainment 1.75e-3 /m (1.3 - RH)
          // (q_s(T) / q_s at cloud base)^3 and mixing detrainment 0.75e-4 /m: strong in dry air near cloud base, so a diluted plume stops low and
          // leaves its air there. The detrainment is an equal-mass exchange (its vapor to the layer, as plume_ent's); the rest of the entrainment
          // grows the plume, the air taken in rising with it
          const real qse = (real)qsat_a((fast)(te * ex), (fast)pl, P.ice_air), qen = loc && qsl > 0 ? q[k] * qse / qsl : q[k];
          const real rh = fmin((real)1, fmax((real)0, qen / qse));
          const real fs = fmin((real)1, qse / qsb);    // (at most 1, as above cloud base in the tropics: over an inversion the layer is warmer than cloud base)
          const real eps0_ = (shal ? (real)3.5e-3 : (real)1.75e-3) * ((real)1.3 - rh) * fs * fs * fs;
          // (ent_zone, #385: once saturated; below its condensation level the zone's thermal keeps the deep rate, #377's desert plume)
          const bool dry_ = P.ent_zone > 0 && !Fs && qp < (real)0.999 * (real)qsat_a((fast)(tp * ex), (fast)pl, P.ice_air);
          const real eps_ = ((P.core > 0 || P.cong > 0) && !shal ? eps0_ * P.ent_sc : eps0_) * (shal || (P.hyb_n > 0 && k < KZ(P, L)) || (Fs && !cb_) || dry_ ? (real)1 : P.ent_m);   // (#327: the member's)
          // det_zone (#390): in the zone's layers shallow cumulus detrain as fast as they entrain or faster (BOMEX's LES: eps ~2e-3, delta ~3e-3 /m,
          // Siebesma & Cuijpers 1995; de Rooy et al. 2013), so their mass flux does not grow through the cloud layer. At the IFS's deep detrainment
          // the zone's plume grew ~1.7-fold to BOMEX's inversion at hour 1, and more entrainment (ent_zone, #385) grew it more: the closure's
          // mass and its compensating subsidence through the whole cloud layer rose with the dilution
          const real del_ = P.det_zone > 0 && !shal && P.hyb_n > 0 && k >= KZ(P, L) ? fmin((real)1, P.det_zone) * eps_ : fmin(eps_, (real)0.75e-4);
          const real fe_ = -expm1(-eps_ * dz), fd_ = -expm1(-del_ * dz);
          eps_now = eps_;
#ifdef DETDIAG
          if (k >= KZ(P, L)) qa[k] += Mp * fd_ * (qp - qen);   // (diagnostic: no detrained excess vapor above the zone)
#else
          qa[k] += Mp * fd_ * (qp - qen);
#endif
          if (loc) qa[k] -= Mp * expm1((eps_ - del_) * dz) * (qen - q[k]);   // (the growth taken in at qen; plume_out moves it at q[k])
          tp += fe_ * (te - tp);
          lc_ *= 1 - fe_;
          qp += fe_ * (qen - qp);
          if (P.rev_pl > 0) { qa[k] += Mp * fd_ * lp; lp *= 1 - fe_; }   // (rev_pl: the detrained air's condensate to the layer, as vapor)
          gk[k] += Mp * expm1((eps_ - del_) * dz);
          if (Dl) dk[k] += Mp * fd_;                       // (#330: the air its detrainment leaves here)
          Mp *= exp((eps_ - del_) * dz);
          // sort_mix (#381): buoyancy-sorting detrainment through the cloud (Kain & Fritsch 1990; de Rooy & Siebesma 2008): the air the plume
          // mixes with at each level forms mixtures of every share chi of environment air; those beyond chi_c, where the mixture's virtual theta
          // (its retained condensate evaporating into the environment's deficit) falls to the environment's, are negatively buoyant and leave
          // the updraft: its mass falls by eps (1 - chi_c)^2 per m (the uniform-mixture form). Sorted by the least buoyancy alone (#377), a plume
          // buoyant through BOMEX's lower cloud layer shed nothing there and most of its mass at the inversion, against the LES's mass flux
          // falling steadily from cloud base (Siebesma et al. 2003)
          if (Fs && P.sort_mix > 0 && cb_) {
            const real lq0 = P.rev_pl > 0 ? lp : P.l_det, tev_ = te * vf(qen), Ts_ = te * ex;
            const real qs_ = (real)qsat_a((fast)Ts_, (fast)pl, P.ice_air), gam_ = 1 + P.Lv * P.Lv * qs_ / (P.cp * (real)461.5 * Ts_ * Ts_);
            auto bx = [&](real c_) {
              const real tm = tp + c_ * (te - tp), qm = qp + c_ * (qen - qp), lm = (1 - c_) * lq0;
              const real ev = fmin(lm, (qs_ + (real)(1 - c_) * (qp - qs_) - qm) / gam_);   // (linearized about the env's saturation; <0 condenses)
              return (tm - P.Lv * ev / (P.cp * ex)) * (vf(qm + ev) - (P.rev_pl > 0 ? lm - ev : (real)0)) - tev_;
            };
            real chi = 0;
            if (bx(0) > 0) {
              real lo = 0, hi = 1;
              if (bx(1) > 0) chi = 1;
              else { for (int it = 0; it < 24; it++) { const real m_ = (real)0.5 * (lo + hi); if (bx(m_) > 0) lo = m_; else hi = m_; } chi = lo; }
            }
            Fx_ *= exp(-P.sort_mix * eps_ * (1 - chi) * (1 - chi) * dz);
          }
        } else {
        const real g_ = expm1(P.ent_cloud * dz), fe = g_ / (1 + g_);
        // ent_det (#138): Tiedtke's turbulent entrainment comes with as much detrainment (delta = epsilon): the plume keeps its mass and gives the
        // layer the air it sheds, saturated and warm, an equal mass each way as plume_ent's mixing (its vapor in qa, its heat to the receiving layer)
        if (P.ent_det > 0) qa[k] += Mp * fe * (qp - q[k]);
        tp += fe * (te - tp);
        qp += fe * (q[k] - qp);
        lp *= 1 - fe;
        lc_ *= 1 - fe;
        if (!(P.ent_det > 0)) Mp *= 1 + g_;
        }
      }
      if (q && P.plume_ent > 0) {
        qa[k] += Mp * f * (qp - q[k]);
        tp += f * (te - tp);
        qp += f * (q[k] - qp);
        lp *= 1 - f;
        lc_ *= 1 - f;
      }
      const real tpv = tp * (vf(qp) - ld()), tev = te * vf(qe_(k));
      if (Fs) {
        // (sort_b: in the closure's A, from cloud base, the spread's buoyant part: E[max(B + e, 0)] for e ~ N(0, sort_b), sort_b (x Phi(x) +
        // phi(x)), x = B / sort_b; the mean plume's B weighted by the surviving share was negative from cloud base in BOMEX's column, -0.1 to
        // -0.2 K, with 44% of the spread still buoyant, and the closure moved no mass)
        last = sortb(tpv - tev, pl, false);
        // (in the hybrid zone, still unsaturated, it goes on untested to the layer's top, #356: a dry thermal's last sub-level below its condensation
        // level stopped 97-99% of BOMEX's diluted plumes before the interface that sorting tests, #378)
        if (!cb_ && P.hyb_n > 0 && k >= KZ(P, L) - 1 && k > 0) last = true;
        real e_ = tpv - tev;
        if (cb_) { const real x_ = e_ / P.sort_b; e_ = P.sort_b * (x_ * (real)0.5 * erfc(-x_ * (real)0.70710678119) + exp((real)-0.5 * x_ * x_) * (real)0.39894228040); }
#ifdef CBA
        if (!cba_ && qp >= (real)0.999 * (real)qsat_a((fast)(tp * ex), (fast)pl, P.ice_air)) cba_ = true;
        if (cba_)
#endif
        sum += mu[k] / Mk * e_;
      } else {
#ifdef CBA
      if (!cba_ && qp >= (real)0.999 * (real)qsat_a((fast)(tp * ex), (fast)pl, P.ice_air)) cba_ = true;
      if (cba_)
#endif
      sum += mu[k] / Mk * (tpv - tev);
      last = tpv > tev;
      }
      if (P.pw0 > 0 && w2 >= 0) {
        const real dzs = (real)AIR_RD * te * ex / P.grav * (P.grav * mu[k] / Mk) / pl;
        w2 += 2 * dzs * ((real)(2.0 / 3.0) * P.grav * (tpv - tev) / tev - eps_now * w2);
        last = w2 > 0;
      }
      if (lt) {
        const real Tp = tp * ex;
        if (tpv > tev) cape += AIR_RD * (tpv - tev) * ex * P.grav * mu[k] / Mk / pl;
        if (q0c < 0 && Tp < P.Tf) { q0c = qp; p0c = pl; }
        if (q40 < 0 && Tp < P.Tf - 40) { q40 = qp; p40 = pl; }
      }
      if (last) { if (ptop) *ptop = pl; A = sum; kd = k; thd = tp; qd = qp; if (G) *G = Mp; if (FZ) *FZ = fz; if (qx) for (int m = 0; m <= bot; m++) qx[m] = qa[m]; if (Gl) for (int m = 0; m <= bot; m++) Gl[m] = gk[m];  if (Dl) for (int m = 0; m <= bot; m++) Dl[m] = dk[m]; if (Rp) *Rp = rp_; }
    }
#ifdef VAPDIAG
    if (tpo) { tpo[k] = tp; tpo[LMAX + k] = qp; tpo[2 * LMAX + k] = Mp; }   // (the plume's theta, vapor and mass at the layer's top)
#endif
    // (H3, #356) in the hybrid zone, below its condensation level the plume is a boundary-layer thermal (the zone's eddy diffusion is its
    // mixing): it goes on up untested, its buoyancy tested from where it saturates (cloud base); tested from the ground, 86% of the deep
    // plume's mass stopped below 870 hPa, a dry parcel against the slowly rising theta of the subcloud air
    if (P.hyb_n > 0 && k >= KZ(P, L) - 1 && k > 0) {
      const real ptop_ = pt - P.grav * mu[k], Tp_ = tp * FPOW(ptop_ / P.p0, P.kappa);
      if (Tp_ > 160 && qp < (real)qsat_a((fast)Tp_, (fast)ptop_, P.ice_air)) { pt = ptop_; lift(pt); continue; }
    }
    if (!last || k == 0 || (shal && !(P.cu_dth > 0 && k >= bot - 1 - P.ntr))) break;   // (the shallow plume stops in the cloud layer; with cu_dth, #143, in the cumulus layer or the cloud layer above it)
    pt -= P.grav * mu[k];
    lift(pt);
    if (Tq) { Tq[k] = tp; Tq[LMAX + k] = qp; }
    if (Fs) { if (!sortb(tp * (vf(qp) - ld()) - b * vf(qe_(ku)), pt, true)) break; Fs[k] = Fc_; Fs[LMAX + k] = tp; Fs[2 * LMAX + k] = qp; Fs[3 * LMAX + k] = lc_; continue; }
    if (!(P.pw0 > 0 && w2 >= 0) && !(tp * (vf(qp) - ld()) > b * vf(qe_(ku)))) break;   // not through the interface above (#356: with pw0, its w^2 decides)
  }
  if (lt) {                                     // what freezes between 0 and -40 C (to where it stops, if sooner), that band's depth in pressure, the energy
    if (q0c >= 0 && q40 < 0) { q40 = qd; p40 = pt; }
    lt[0] = q0c >= 0 ? fmax((real)0, q0c - q40) : (real)0;
    lt[1] = q0c >= 0 ? p0c : (real)0;
    lt[2] = q0c >= 0 ? p40 : (real)0;
    lt[3] = cape;
  }
}

// cu_dp (#144): the theta the mixed layer's air reaches lifted from its cloud base (the mixed layer's top) by cu_dp, condensing on the way
// (dry below its condensation level, then moist-adiabatically, in eight steps): the top of shallow cumulus, the IFS's 200 hPa cloud depth.
__device__ real cu_top(int L, const real* mu, const real* th, const real* q, const Par& P, real dp = -1) {
  const real dp_ = dp >= 0 ? dp : P.cu_dp;
  const int bot = L - 1;
  real pb = 0;
  for (int k = 0; k < bot; k++) pb += P.grav * mu[k];
  real thp = th[bot], qp = q[bot];
  for (int s_ = 1; s_ <= 8; s_++) {
    const real p = fmax(pb - dp_ * s_ / 8, (real)1000);
    condense(thp, qp, P.cp * FPOW(p / P.p0, P.kappa), p, P);
  }
  return thp;
}

// cu_env (#345): the shallow cumulus's top where it stops: the mixed layer's air lifted saturated from its cloud base (16 steps, at most cu_dp)
// until its theta falls below the column's (each layer's theta at its mid-pressure, linear in pressure between them), the crossing's theta
// returned: under a stratocumulus deck's strong inversion it stops low and the moist layer stays shallow; in the trades it goes on up
// (Wood & Bretherton 2006: the inversion's strength sets the deck)
__device__ real cu_top_env(int L, const real* mu, const real* th, const real* q, const Par& P) {
  const int bot = L - 1;
  real pm[LMAX], acc = 0;
  for (int k = 0; k < L; k++) { pm[k] = acc + (real)0.5 * P.grav * mu[k]; acc += P.grav * mu[k]; }
  const real pb = pm[bot] - (real)0.5 * P.grav * mu[bot];
  real thp = th[bot], qp = q[bot], d0 = 0, t0 = thp;
  // (cu_env 2: the theta the plume meets inside each layer above the mixed layer, linear in pressure from its bottom edge to its top edge,
  // the bottom edge the top of the layer below (the mixed layer's own theta first), the top such that the layer's mean is its theta: a
  // layer holding the inversion's air is cool at its bottom and warm at its top, not its mean throughout)
  real eb[LMAX], et[LMAX];
  if (P.cu_env > (real)1.5) {
    real b_ = th[bot];
    for (int k = bot - 1; k >= 0; k--) { eb[k] = b_; et[k] = fmax(b_, 2 * th[k] - b_); b_ = et[k]; }
  }
  for (int s_ = 1; s_ <= 16; s_++) {
    const real p = fmax(pb - P.cu_dp * s_ / 16, (real)1000);
    condense(thp, qp, P.cp * FPOW(p / P.p0, P.kappa), p, P);
    real te;
    if (P.cu_env > (real)1.5) {
      int k = bot - 1;                                             // (the layer holding p: its top pm - mu g / 2 <= p)
      while (k > 0 && pm[k] - (real)0.5 * P.grav * mu[k] > p) k--;
      const real ptk = pm[k] - (real)0.5 * P.grav * mu[k], pbk = pm[k] + (real)0.5 * P.grav * mu[k];
      const real f = pbk > ptk ? fmin((real)1, fmax((real)0, (pbk - p) / (pbk - ptk))) : (real)1;
      te = eb[k] + f * (et[k] - eb[k]);
    } else {
    int j = bot;                                                   // (the layer mid-points bracketing p: pm[j-1] <= p < pm[j])
    while (j > 1 && pm[j - 1] > p) j--;
    const real f = pm[j] > pm[j - 1] ? fmin((real)1, fmax((real)0, (pm[j] - p) / (pm[j] - pm[j - 1]))) : (real)1;
    te = th[j] + f * (th[j - 1] - th[j]);
    }
    const real d = thp - te;
    if (d < 0) return s_ == 1 ? thp : t0 + (thp - t0) * d0 / (d0 - d);
    d0 = d; t0 = thp;
  }
  return thp;
}

// (H2, #353) the hybrid zone's interfaces have no theta* of their own: each column's, every step, the mean of the two layers beside it (the
// zone's top's of the zone's top layer and the layer above it). The physics reads them where it reads any edge (the plumes' buoyancy at
// the interface, a layer's saturation spread between its edges); the crossing leaves them alone. As placeholders (305 K) the surface air
// was never buoyant at the first interface and the zone's layers looked far from saturation
// edge_lin (#384): each edge the theta interpolated in pressure between the means of the layers either side at their mid-pressures, a layer
// under edge_lin hPa skipped for the next beyond it; with that, also the edge over the transition layer (the zone's top theta*, the coordinate's
// 305 K) when that layer is such a sliver, at least its theta*. The mean of the two layers made BOMEX's trade inversion, inside the zone's
// 580 hPa-deep top layer under a 7 hPa transition layer that the remap fills with the zone's own ~303 K air, an edge of ~305 K where the air is
// ~308.5 K (MicroHH's LES): the plumes crossed it and 78% of their mass stopped in the theta layer above, at 2.3-3.8 km, against the LES's tops
// below 2 km (#384)
__device__ void hyb_edges(int L, const real* th, Par& P, const real* mu = 0) {
  if (P.hyb_n <= 0) return;
  const bool lin = P.edge_lin > 0 && mu;
  real pe[LMAX + 1];
  if (lin) { pe[0] = 0; for (int k = 0; k < L; k++) pe[k + 1] = pe[k] + P.grav * mu[k]; }
  for (int j = L - 1 - P.hyb_n - (lin ? 1 : 0); j <= L - 2; j++) {
    if (j < 0) continue;
    real v = (real)0.5 * (th[j] + th[j + 1]);
#ifdef EDGESKIP
    // (#460, compiled only when on: -DEDGESKIP=<Pa>) the zone's top edge takes the first layer above it holding at least EDGESKIP Pa, not the
    // class just above: with the 20 layers' cold classes (285/275/265 K) near-empty 1-2 hPa slivers over the subtropical zone, the mean of a 265 K
    // sliver and the 296 K zone top put the edge at ~280 K, so the plume met a 16 K-too-cold top half and crossed the trade inversion
    if (mu && j == L - 1 - P.hyb_n) {
      int ku = j;
      while (ku > 0 && P.grav * mu[ku] < (real)EDGESKIP) ku--;
      v = (real)0.5 * (th[ku] + th[j + 1]);
    }
#endif
    if (lin) {
      int ku = j, kl = j + 1;
      while (ku > 0 && P.grav * mu[ku] < P.edge_lin) ku--;
      while (kl < L - 1 && P.grav * mu[kl] < P.edge_lin) kl++;
      const real pu = (real)0.5 * (pe[ku] + pe[ku + 1]), pl = (real)0.5 * (pe[kl] + pe[kl + 1]), pi = pe[j + 1];
      v = pl > pu ? th[kl] + (th[ku] - th[kl]) * (pl - pi) / (pl - pu) : v;
      if (j == L - 2 - P.hyb_n) { if (P.grav * mu[j + 1] < P.edge_lin) P.ths[j] = fmax(P.ths[j], v); continue; }
    }
    if (j == L - 2) P.theta_star = v; else P.ths[j] = v;
  }
}

// (#392) with edge_lin, a transition layer thinner than edge_lin (a sliver at the floor's mass) is brought inside its two edges, its heat
// taken from (or given to) the zone's top layer below it, the column's energy kept: the edges skip it, so over a hot, high desert's zone
// (331 K under a 305 K sliver, both its edges ~335 K) its mean lay 30 K below both, and the column's heating, spread between the edges, cooled
// its 98 Pa by ~14 K a step until its theta went negative (26.7 N, 22 h into BOMEX's runs)
__device__ void sliver_fit(int L, const real* mu, real* th, const real* pib, const Par& P) {
  if (!(P.edge_lin > 0) || P.hyb_n <= 0) return;
  const int k = L - 1 - P.hyb_n;
  if (k < 1 || k + 1 > L - 1 || !(P.grav * mu[k] < P.edge_lin)) return;
  const real a = tstar(k, L, P), b = tstar(k - 1, L, P), lo = fmin(a, b), hi = fmax(a, b);
  const real t = fmin(hi, fmax(lo, th[k]));
  if (t == th[k]) return;
  th[k + 1] -= mu[k] * pib[k] * (t - th[k]) / (mu[k + 1] * pib[k + 1]);
  th[k] = t;
}

// cl_layers (V2-7, #250): the n free layers between the cumulus layer and the n-th interface above it (the 305 K edge) share the cloud layer's
// role. The cloud layer is the lowest of them holding air (1% of the column or more) whose fixed top edge is above the cumulus top the plume
// wants (cu_top; #251: by the plume, not by the mass alone, which flickered about 1% in the tropics and each time dropped the top under
// 295 K and pushed the cumulus air up whole). Where the lower ones are passed their edges follow the cumulus top up just above it (their fixed
// theta* where that is higher) and their air moves out across them. n = 1: the layer above the cumulus layer, as before
__device__ void cu_edges(int L, const real* mu, const real* th, const real* q, Par& P) {
  real want = P.cu_dp > 0 ? (P.cu_env > 0 ? cu_top_env(L, mu, th, q, P) : cu_top(L, mu, th, q, P)) : P.theta_star + P.cu_dth;
  // cu_plume (#347): at most the theta the shallow plume had where it stopped the step before (its last buoyant layer's top): under a deck's
  // strong inversion it stops low and the cumulus layer stays shallow, in the trades it rises to cu_dp's lift (Wood & Bretherton 2006)
  if (P.cu_plume > 0 && P.cu_prev > 0) want = fmin(want, P.cu_prev);
  // cb_dp (V2-7b, #308): the cloud-base layer above the mixed layer, from its top to the theta its air reaches lifted cb_dp from there,
  // condensing (a stratocumulus deck's depth, 200-500 m: Wood 2012), at least 2 K and below the cumulus layer's mean; the cumulus top above
  const int n_ = P.ntr, t_ = L - 3 - n_;          // (t_: the cumulus top's interface)
  // cb_self (#322): lifted across the layer's own depth, not a fixed cb_dp (the layer, ~30 hPa in the tropics, was then a 2 K inversion more
  // stable than the moist adiabat that even undiluted mixed-layer air could not cross: the shallow plume stopped 2-12 hPa above cloud base and
  // left its heat there), at least cb_self above its bottom (the cloud-base transition layer's ~0.5 K jump: Malkus 1958, Augstein et al. 1974)
  if (n_) P.ths[L - 3] = fmax(P.theta_star + 2, fmin(cu_top(L, mu, th, q, P, P.cb_dp), th[L - 3] - 1));
  // cb_lift (#338): its own depth alone collapses the layer where the air above is more stable than the moist adiabat (a thinner layer, a
  // lower top, thinner still: to ~1-2 hPa, ~15 m, in 97-99% of cells, taking the deck's water), so the lift is at least cb_dp (the deck's 200-500 m)
  if (n_ && P.cb_self > 0) P.ths[L - 3] = fmax(P.theta_star + P.cb_self, fmin(cu_top(L, mu, th, q, P, P.cb_lift > 0 ? fmax(P.grav * mu[L - 2], P.cb_dp) : P.grav * mu[L - 2]), th[L - 3] - 1));
  const real lo_ = n_ ? P.ths[L - 3] : P.theta_star;
  int kc = t_;
  if (P.cl_layers > 1) {
    real mt = 0;
    for (int k = 0; k < L; k++) mt += mu[k];
    for (int k = t_ - 1; k >= t_ + 1 - P.cl_layers && k >= 0; k--) P.ths[k] = P.ths0[k];
    while (kc > t_ + 1 - P.cl_layers && kc > 1 && (mu[kc] < (real)0.01 * mt || want >= P.ths0[kc - 1] - (real)0.5)) kc--;
  }
  P.kcl = kc;
  P.ths[t_] = fmax(lo_ + (real)0.5, fmin(want, fmin(th[kc] - 1, P.ths[kc - 1] - (real)0.5)));
  for (int j = t_ - 1; j >= kc; j--) P.ths[j] = fmax(P.ths0[j], P.ths[t_] + (real)0.5 * (t_ - j) / (t_ + 1 - kc));
}

// cu_dth (#143): a plume of base mass m (kg/m^2) from the bottom layer (theta th0, vapor q0) detraining into layer kd at (thp, qc), having
// taken in Gl[k] per kg from each layer k on its way and given qx[k] by mixing. The air taken in below kd rises with it; kd's own leaves at the
// layer's vapor and comes back at the plume's (as the shallow plume's, #140). m is first cut to what the layers hold: their air above the floor
// and half their vapor. Its condensate per kg (cond; det of it left as cloud, at most ldet per kg of plume) is returned for the rain, and G,
// its mass at kd per kg; the column's energy is kept, the residual into kd.
__device__ void plume_out(int L, const Par& P, real* mu, real* th, real* q, real* pib, real* cl, int kd, real& m, real th0, real q0,
                          real thp, real qc, const real* Gl, const real* qx, real* wxo, real ldet, real& cond, real& det, real& G) {
  const int bot = L - 1;
  m = fmin(m, mu[bot] - P.floor_);
  for (int k = 0; k < bot; k++) {
    if (Gl[k] > 0) m = fmin(m, fmax((real)0, mu[k] - P.floor_) / Gl[k]);
    const real take = Gl[k] * q[k] - qx[k];
    if (take > 0) m = fmin(m, (real)0.5 * mu[k] * q[k] / take);
  }
  G = 1; cond = 0; det = 0;
  if (!(m > 0)) { m = 0; return; }
  real qin = 0, xs = 0;
  for (int k = 0; k < bot; k++) { G += Gl[k]; qin += Gl[k] * q[k]; xs += qx[k]; }
  const real cond_ = q0 + qin - G * qc - xs;
  cond = fmax((real)0, cond_);
  det = cl ? fmin(cond, ldet * G) : (real)0;
  const real qarr = qc + (cond_ - cond) / G;
  real tk[LMAX], qk[LMAX];
  for (int k = 0; k < bot; k++) { tk[k] = th[k]; qk[k] = q[k]; }
  const real Ec = column_energy(L, mu, pib, th, q, P);
  for (int k = 0; k < bot; k++) q[k] = fmax((real)0, q[k] + m * qx[k] / mu[k]);
  move_mass(L, P, mu, th, q, pib, bot, kd, m, th0, thp, q0, qarr, cl);
  for (int j = kd; j < bot; j++) wxo[j] += m;
  for (int k = kd + 1; k < bot; k++)
    if (Gl[k] > 0) {
      move_mass(L, P, mu, th, q, pib, k, kd, m * Gl[k], tk[k], thp, qk[k], qarr, cl);
      for (int j = kd; j < k; j++) wxo[j] += m * Gl[k];
    }
  if (Gl[kd] > 0) q[kd] = fmax((real)0, q[kd] + m * Gl[kd] * (qarr - qk[kd]) / mu[kd]);
  th[kd] += (Ec - column_energy(L, mu, pib, th, q, P)) / (mu[kd] * pib[kd]);
}

// Lightning from one storm's physics (decision #104): Deierling et al. (2008), a storm's flash rate is 9.0e-15 f_p f_np per minute, f_p the falling graupel's
// mass flux (kg m/s, its mass above the melting level times its fall speed) and f_np the rising small ice's (kg/s). The plume's ice flux divides among storms of
// updraft area storm_area, each rising at half its thermodynamic speed sqrt(2 CAPE), and only an updraft faster than graupel falls can hold it up to charge.
__device__ real storm_flashes(real mflux, const real* lt, const Par& P) {
  const real qi = lt[0], w = (real)0.5 * sqrt(2 * fmax((real)0, lt[3]));
  if (!(mflux > 0) || !(qi > 0) || !(w > P.graupel_v)) return 0;
  const real rho = lt[1] / (AIR_RD * P.Tf), phi = rho * w * P.storm_area, lift = 1 - P.graupel_v * P.graupel_v / (w * w);
  const real H = AIR_RD * (P.Tf - 20) / P.grav * FLOG(lt[1] / lt[2]);
  const real up = phi * qi * lift, fnp = up * P.ice_small, fp = up * (1 - P.ice_small) * H / w * P.graupel_v;
  return mflux / phi * (real)9.0e-15 * fp * fnp / 60;       // flashes/s/m^2
}

// Crossing the interfaces (decisions #34, #40, #47, #58). Heating carries air up across a layer's top edge, cooling
// carries it down across its bottom edge: the mass crossing is the layer's mass per kelvin at that edge times |d theta|,
// from the theta before the heating; a layer wholly beyond the edge crosses to its floor. The bottom and top layers
// have one known edge: their theta spans [lo, hi] evenly about the mean with theta*_j at the shared edge, so the mass
// crossing is mu |d theta| / (2 |theta* - theta|). A middle layer has both: its air is spread by edge_density. The
// convectively mixed bottom layer and the middle layer cross by their mean heating; the stratified top layer by the
// heating of its air at its bottom edge (dth_up; the radiative
// case passes its mean heating). All crossings are worked out from the state before any of them, then applied, lowest
// interface first; crossing air carries theta* (or its whole layer's theta) and its layer's vapor. Floor air stays on its
// own side of every interface. wxo[j] (j = 0..L-2) receives the mass moved up across interface j (kg/m^2); gross, if
// given, the up and down parts at each interface before netting and limiting (gross[2j], gross[2j+1]; diagnostics).
// dtop, dbot (optional): each layer's heating (as theta) at its top and bottom edge, where the air crosses; the layer's mean
// dth otherwise (decision #111: the k-tables' sub-levels give the edges their own heating)
__device__ void crossing(int L, const Par& P, real* mu, real* th, real* q, const real* dth, real dth_up, real* pib,
                         real* wxo, real* gross = 0, real* cl = 0, const real* dtop = 0, const real* dbot = 0) {
  for (int j = 0; j + 1 < L; j++) wxo[j] = 0;
  if (P.theta_star <= 0) return;                           // theta_star <= 0: no crossing (diagnostics)
  real dmj[LMAX], thcj[LMAX];
  // a layer's edge densities from its theta before the heating, the same at both its edges: solved once per layer (V2-5)
  real efa[LMAX], efb[LMAX];
  bool got[LMAX];
  for (int k = 0; k < L; k++) got[k] = false;
  auto dens = [&](int k, real& fa, real& fb) {
    if (!got[k]) { edge_density(tstar(k, L, P), tstar(k - 1, L, P), th[k] - dth[k], efa[k], efb[k]); got[k] = true; }
    fa = efa[k]; fb = efb[k];
  };
#ifdef SIGX
  // (#505) interface j's mass per kelvin: half of each adjacent layer's mass over the difference of their thetas before the heating
  // (at least 1 K apart)
  auto sigx = [&](int j) -> real {
    const real d = fmax((real)1, (th[j] - dth[j]) - (th[j + 1] - dth[j + 1]));
    return (real)0.5 * (mu[j] + mu[j + 1]) / d;
  };
#endif
  for (int j = 0; j + 1 < L; j++) {
    const int a = j, b = j + 1;                            // the layers above and below interface j
    const real ts_ = tstar(j, L, P);
    real dm = 0, thc = ts_, thd = ts_;                     // thc: the rising air's theta, thd: the sinking air's (#119)
    if (gross) { gross[2 * j] = 0; gross[2 * j + 1] = 0; }
    if (dth[b] > 0 && P.bl_mix > 0 && b == L - 1) {
      // the mixed bottom layer (decision #98): heated past the air above's lowest theta it takes that air in, deepening, and never drains up by heating
      if (th[b] >= ts_) {
        real fa, fb;
        dens(a, fa, fb);
        // (turbulence takes it in over hours at the least, however little of the air above lies near the edge; dth over a day's mass as the cap)
        dm = -fmin(fmin(mu[a] * dth[b] * fa, fmax(mu[a] - P.mu_bl, (real)0) * P.bl_cap), P.bl_room);
        thd = ts_ - (real)0.5 * dth[b];
      }
    } else if (P.bl_mix > 0 && b < L - 1 && th[b] >= ts_) {
      // (the four-layer air, V2-6b: a middle layer warmer than its top edge, the residual of a hot mixed layer's night release, belongs above it, heated or not)
      dm = mu[b] - P.floor_; thc = th[b];
    } else if ((dtop ? dtop[b] : dth[b]) > 0) {
      const real eh = dtop ? dtop[b] : dth[b];              // the heating at b's top edge
      if (th[b] >= ts_) { dm = mu[b] - P.floor_; thc = th[b]; }
      else if (b == L - 1) dm = mu[b] * eh / (2 * (ts_ - (th[b] - dth[b])));
      else {                                                // a middle layer's top edge
#ifdef SIGX
        // (#505) the mass per kelvin at the interface from the column's resolved stratification across it (the two layers' masses over
        // their theta difference, before the heating; Hsu & Arakawa 1990), the same for the air crossing up or down, not each layer's
        // assumed spread at its own edge, which grows without bound as its mean nears the edge and made the crossings grid-scale noise
        dm = eh * sigx(j);
#else
        real fa, fb;
        dens(b, fa, fb);
        dm = mu[b] * eh * fb;
#endif
      }
    }
    const real da = dbot ? dbot[a] : (a == 0 ? dth_up : dth[a]);
    if (P.bl_mix > 0 && a >= 1 && th[a] <= ts_ && dm <= 0) {
      // (and one colder than its bottom edge belongs below it)
      const real down = mu[a] - P.floor_;
      thd = th[a];
      dm -= down;
      if (gross) gross[2 * j + 1] = down;
    } else if (da < 0) {
      real down;
      if (th[a] <= ts_) {
#ifdef HYBUP
        if (hu_band(a, L, P)) { down = (-da) * (real)0.5 * (mu[a] + mu[b]) / fmax((real)1, (th[a] - dth[a]) - (th[b] - dth[b])); thd = th[a]; } else
#endif
        { down = mu[a] - P.floor_; thd = th[a]; }
      }
      else if (a == 0) down = mu[a] * (-da) / (2 * ((th[a] - dth[a]) - ts_));
      else {                                                // a middle layer's bottom edge
#ifdef SIGX
        down = (-da) * sigx(j);
#else
        real fa, fb;
        dens(a, fa, fb);
        down = mu[a] * (-da) * fa;
#endif
      }
      dm -= down;
      if (gross) gross[2 * j + 1] = down;
    }
    if (P.hyb_n > 0 && j >= L - 1 - P.hyb_n) dm = 0;          // (H1, #349: the terrain-following layers' interfaces and their top are the remap's;
                                                              // #353: heated zone air leaves by the plumes; crossed at a placeholder theta* the
                                                              // zone's top layer was emptied whole whenever warmer than it)
    if (gross) gross[2 * j] = dm + gross[2 * j + 1];
    // (the net flow is the air of its own direction: air sinking from above carried the theta of the air below rising to meet it, and
    // emptied the layer above of heat it never held; #119)
    dmj[j] = dm; thcj[j] = dm > 0 ? thc : thd;
  }
  for (int j = L - 2; j >= 0; j--) {
    const int a = j, b = j + 1;
    real dm = dmj[j];
    const real maxup = mu[b] - P.floor_, maxdn = mu[a] - P.floor_;
    if (dm > maxup) dm = maxup > 0 ? maxup : (real)0;
    if (-dm > maxdn) dm = maxdn > 0 ? -maxdn : (real)0;
    // edge vapor (#112): the crossing air carries the vapor at the edge it leaves through, not its layer's mean
    const bool ev = P.edge_vap > 0;
    if (dm > 0 && a == P.edge_k - 1 && L >= 3 && P.freeze_dry > 0) {
      // freeze-drying (#112): air rising into the stratosphere passes the tropopause's cold point, the interface at theta*, and
      // holds no more vapor than saturation there; the rest freezes and falls back, staying in the layer below with its cloud
      real pi_ = 0;
      for (int k = 0; k <= a; k++) pi_ += P.grav * mu[k];
      real Ti = tstar(a, L, P) * FPOW(pi_ / P.p0, P.kappa);
      // fd_cp (#434): the cold point the rising air passes is the top of the tropopause layer below the edge, on the temperature profile
      // the radiation gives that layer (T ~ p^0.190 keeping its mean, lw_setup's tmode 2), not the edge's theta* at its mean pressure:
      // two coarse layers put the edge at ~120 hPa and ~207 K where the tropical cold point is ~95 hPa and ~190 K (Fueglistaler et al. 2009)
      if (P.fd_cp > 0) {
        const real pt = pi_, pb_ = pi_ + P.grav * mu[b], n_ = (real)0.190, Tb = pib[b] * th[b] / P.cp;
        const real Tt = Tb * (n_ + 1) * (pb_ - pt) / (pow(pb_, n_ + 1) - pow(pt, n_ + 1)) * pow(pt, n_);
        Ti = fmin(Ti, Tt);
      }
      const real qx = fmin(ev ? edge_q(b, true, mu, th, q, dm, P) : q[b], Ti < 160 ? (real)0 : (real)qsat_a((fast)Ti, (fast)pi_, P.ice_air));
      const real ma = mu[a], mb = mu[b], ca = cl ? cl[a] : (real)0, cb = cl ? cl[b] : (real)0;
      move_mass(L, P, mu, th, q, pib, b, a, dm, thcj[j], thcj[j], qx, qx, cl);
      if (cl) { cl[a] = ma * ca / mu[a]; cl[b] = mb * cb / mu[b]; }
    } else if (dm > 0) {
      const real qx = ev ? edge_q(b, true, mu, th, q, dm, P) : q[b];
      move_mass(L, P, mu, th, q, pib, b, a, dm, thcj[j], thcj[j], qx, qx, cl);
    } else if (dm < 0) {
      const real qx = ev ? edge_q(a, false, mu, th, q, -dm, P) : q[a];
      move_mass(L, P, mu, th, q, pib, a, b, -dm, thcj[j], thcj[j], qx, qx, cl);
    }
    wxo[j] = dm;
  }
  const real tiny = P.floor_ * (real)1.000001;
  for (int j = L - 2; j >= 0; j--) {
    const int a = j, b = j + 1;
    const real ts_ = tstar(j, L, P);
    if (P.hyb_n > 0 && j >= L - 1 - P.hyb_n) continue;
    if (mu[b] <= tiny && th[b] > ts_) {
      th[a] += mu[b] * pib[b] * (th[b] - ts_) / (mu[a] * pib[a]);
      th[b] = ts_;
    }
    if (mu[a] <= tiny && th[a] < ts_) {
      th[b] -= mu[a] * pib[a] * (ts_ - th[a]) / (mu[b] * pib[b]);
      th[a] = ts_;
    }
  }
}

#ifdef HYBUP
// (#522) the regrid, top down, after the column's physics: a band layer thinner than HYBUP takes the air below it up to that thickness
// (the layer below keeps HYBUP); one colder than HU_M into its class takes the air above it until it is there, as far as the layer above
// keeps HYBUP. Whole-layer air at its layer's theta and vapor; the column's energy kept by move_mass; wxo books the mass for the winds
__device__ void hyb_up(int L, const Par& P, real* mu, real* th, real* q, real* pib, real* wxo, real* cl) {
  const real mmin = (real)HYBUP / P.grav;
  for (int k = 1; k + 1 < L; k++) {
    if (!hu_band(k, L, P)) continue;
    if (mu[k] < mmin) {
      const int b = k + 1;
      const real dm = fmin(mmin - mu[k], fmax(mu[b] - fmax(mmin, P.floor_), (real)0));
      if (dm > 0) {
        move_mass(L, P, mu, th, q, pib, b, k, dm, th[b], th[b], q[b], q[b], cl);
        wxo[k] += dm;
      }
    }
    const real tt = tstar(k, L, P) + (real)HU_M * (tstar(k - 1, L, P) - tstar(k, L, P));
    if (th[k] < tt - (real)0.01 && th[k - 1] > tt + (real)0.01) {
      const int a = k - 1;
      const real x = fmin(mu[k] * (tt - th[k]) / (th[a] - tt), fmax(mu[a] - fmax(mmin, P.floor_), (real)0));
      if (x > 0) {
        move_mass(L, P, mu, th, q, pib, a, k, x, th[a], th[a], q[a], q[a], cl);
        wxo[a] -= x;
      }
    }
  }
}
#endif

// The longwave optical depth above pressure p in a column whose surface is at ps: tau0 [f s + (1 - f) s^4], s = p / ps
// (Frierson et al. 2006's gray profile: a linear part for well-mixed absorbers, a quartic one for vapor, which sits low;
// vapor-independent, decision #48).
__device__ __forceinline__ real tau_p(real p, real ps, const Par& P) {
  const real s = p / ps, s2 = s * s;
  return P.tau0 * (P.tau_lin * s + (1 - P.tau_lin) * s2 * s2);
}

// mode 0: the sun at time t (diurnal and seasonal, v1's sunVector); mode 1: insol[i], a given mean insolation.
// Outputs per cell: wx (L-1 x N: mass moved up across each interface, dry crossing + moist convection), olr, sw_abs
// (W/m^2), stored (the
// column's energy change, J/m^2), rain and evap (kg/m^2/s), conv (kg/m^2 moved up by moist convection this step),
// tsurf (K: the surface that radiates, the ice skin where the ice is thicker than ice_cover, else the slab), rainp
// (4 x N, kg/m^2/s; the last row the snow in all of it, #134: the rain from condensation in the layers above the bottom one, in the bottom one, and convection).
// qv and ice are read and written only when moist. On land (land[i] > 0.5, moist air; decision #84) the surface has the heat
// capacity cap and the albedo of its soil's wetness; it evaporates from the soil bucket (soil, capacity soilcap; kg/m^2),
// at the full rate above soil_beta of capacity (Manabe's bucket), and from surface water (pond, kg/m^2; decision #85), which
// covers pond / pond_cover of the cell at the sea's albedo and evaporates at the full rate. Rain and the ice's melt reach the
// pond, or rain falls as snow on ground below freezing (its latent heat to the ground) and lies as ice; a pond freezes on
// such ground; otherwise it soaks in at k_inf (1 - soil / soilcap). What the bucket cannot hold comes back to the pond.
// Albedos by surface (decision #87): snow (the part of the land's ice that fell as snow, snow kg/m^2, melting first) from alb_snow
// when cold to alb_snow_melt at freezing air, over alb_ramp K, covering snow / snow_cover of the ice; the rest is bare glacier ice,
// alb_glacier. Sea ice goes from alb_ice to alb_ice_melt in the same way.
// Land cover (V2-6b, #132; lc, 8 x N from cases.earth_cover, else NULL): the snow-free land is its bare share's soil (its own dry and
// wet albedo) and its plants' albedo; the land's ice shows v of its brightening (snow between the trees); the surface resistance is
// the bare share's none and the plants' own minimum and light response, in parallel; the roughness is the cover's (surface_layer).
extern "C" __global__ void air_column(int N, int L_in, const real* par, int mode, const real* t, const real* insol, const real* pos,
                                      const real* uabs, real* mu_in, real* theta, real* qv, real* Ts, real* ice, real dt,
                                      real* wx, real* olr, real* sw_abs, real* stored, real* rain, real* evap, real* conv,
                                      real* tsurf, real* rainp, real* dgo, real* cap, real* qocean,
                                      real* qsw, const real* land, const real* soilcap, real* soil, real* pond, real* snow, real* cloudw, real* cloudo, const real* elev, real* flash,
                                      const real* radf, const real* swf, real* swalb, const real* ch, const real* lc, real* firn, real* xfer,
                                      real* frost, real* co2x, const real* salb, real* seps, real* qrk) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
#ifdef NL
  const int L = NL;                              // (L_in is the same)
#else
  const int L = L_in;
#endif
  Par P = unpack(par);
  P.cvp = conv ? conv[i] : (real)0;                     // (#402: before this step overwrites it)
#ifdef GASX
  real xfl[GASN * LMAX];                         // (#217) the column's gas tracers, carried by every move of its air
  for (int g = 0; g < GASN; g++) for (int k = 0; k < L; k++) xfl[g * LMAX + k] = xfer ? xfer[((size_t)g * L + k) * N + i] : (real)0;
  P.xf = xfer ? xfl : (real*)0;
#endif
  // the bottom layer's upper edge rises with the ground (decision #96): air over high ground is warmer in theta, so the layer keeps its mass there, bent over the mountain
  if (elev && P.theta_rise > 0 && elev[i] > 0) P.theta_star += P.theta_rise * elev[i];
  const real ts_base = P.theta_star;
  P.Lm1 = L - 1;
  P.bl_cap = OMEXP(dt / 86400.0);
  const bool moist = P.moist > 0;
  const bool cloudy = moist && P.cloud > 0 && cloudw;
  real mu[LMAX], th[LMAX], q[LMAX], pb[LMAX], pib[LMAX], Q[LMAX], T[LMAX], eps[LMAX];
  real mt = 0;
  for (int k = 0; k < L; k++) {
    mu[k] = mu_in[(size_t)k * N + i]; th[k] = theta[(size_t)k * N + i]; q[k] = moist ? qv[(size_t)k * N + i] : (real)0;
    mt += mu[k]; Q[k] = 0;
  }
  real exi[LMAX], gx[4 * LMAX];
  layer_exner(L, mu, P, pb, pib, exi);
  if (cloudy) node_exner(L, mu, P, gx);                          // good until the first mass moves (the crossing)
  // the lowest theta of the air above the mixed bottom layer: no colder than the layer itself, and below that air's mean
  if (P.bl_mix > 0 && L > 2) P.theta_star = fmin(fmax(ts_base, th[L - 1]), th[L - 2] - 1);
  // cu_dth (#142): the cumulus layer above the mixed layer spans cu_dth in theta from the mixed layer's top (BOMEX's conditionally unstable
  // layer, 298.7 to ~302.4 K between cloud base and the trade inversion), its top below the cloud layer's mean and its 305 K edge
  // (cu_dp, #144: or as far as the mixed layer's air gets lifted saturated cu_dp above its cloud base)
  // cl_float (#156): the cloud layer's lower edge (the 305 K interface) floats cl_float above that lifted top where it is higher, below the
  // layer above's mean and its upper edge: the three layers below it had shared ~220 hPa over the tropical sea, the cumulus layer's
  // top held by the cloud layer's mean (303 K) instead of the trade inversion the lifted parcel reaches (311 K). The edges move no air:
  // the crossings and plumes refill the layers to their new spans
  const real ths_cl = L > 4 + P.ntr ? P.ths[L - 4 - P.ntr] : (real)0;           // (the fixed edge, set again each time)
  if (P.cl_float > 0 && P.cu_dth > 0 && P.cu_dp > 0 && L > 4 + P.ntr) P.ths[L - 4 - P.ntr] = fmax(ths_cl, fmin(cu_top(L, mu, th, q, P) + P.cl_float, fmin(th[L - 4 - P.ntr] - 1, P.ths[L - 5 - P.ntr] - (real)0.5)));
  if (P.cu_plume > 0 && cloudo) P.cu_prev = cloudo[(size_t)(4 * L + 3) * N + i];
  hyb_edges(L, th, P, mu);
  sliver_fit(L, mu, th, pib, P);
  if (P.cu_dth > 0 && L > 3) cu_edges(L, mu, th, q, P);
  // zp_sig (#446): the first layer whose middle lies below zp_sig of the surface's pressure, at most the dynamic zone's depth
  if (P.zp_sig > 0 && P.hyb_n > 0) {
    real ps_ = 0, p_ = 0;
    for (int k = 0; k < L; k++) ps_ += P.grav * mu[k];
    int kz_ = L - 1;
    for (int k = 0; k < L; k++) { if (p_ + (real)0.5 * P.grav * mu[k] >= P.zp_sig * ps_) { kz_ = k; break; } p_ += P.grav * mu[k]; }
    P.kz = kz_ > L - P.hyb_n ? kz_ : L - P.hyb_n;
  }
#ifdef RHC
  // rhc_top (#451): each layer's critical humidity at its middle's pressure (ECHAM5's profile, n = 4)
  if (P.rhc_top > 0) {
    real ps_ = 0, p_ = 0;
    for (int k = 0; k < L; k++) ps_ += P.grav * mu[k];
    for (int k = 0; k < L; k++) { const real pm_ = p_ + (real)0.5 * P.grav * mu[k], x_ = ps_ / fmax(pm_, (real)1); P.rhc[k] = P.rhc_top + (P.rh_crit - P.rhc_top) * exp(1 - x_ * x_ * x_ * x_); p_ += P.grav * mu[k]; }
  }
#endif
  real cl[LMAX], fc[LMAX], cwp[LMAX], eps0[LMAX], liq[LMAX], rei[LMAX], rel[LMAX];
  for (int k = 0; k < L; k++) { cl[k] = cloudy ? cloudw[(size_t)k * N + i] : (real)0; fc[k] = 0; }
#ifdef VAPDIAG
  // (diagnostics, compiled only with -DVAPDIAG: each layer's vapor and cloud water, kg/m^2, at the column's stages, into dgo after its rows)
  // (with -DHEATDIAG as well, the cloud-water rows hold each layer's mu theta instead: its heat budget by stage)
#ifdef HEATDIAG
  #define HEATROW(k_) (mu[k_] * th[k_])
#elif defined(MUDIAG)
  #define HEATROW(k_) (mu[k_])   // (#464, with -DMUDIAG: each layer's mass at each stage, for budgets per kilogram)
#else
  #define HEATROW(k_) (mu[k_] * cl[k_])
#endif
  #define SNAP(n_) if (dgo) for (int k_ = 0; k_ < L; k_++) { dgo[(size_t)(5 * L - 2 + (n_) * L + k_) * N + i] = mu[k_] * q[k_];                                                        dgo[(size_t)(15 * L - 2 + (n_) * L + k_) * N + i] = HEATROW(k_); dgo[(size_t)(25 * L + 2 + (n_) * L + k_) * N + i] = mu[k_]; }
  #define SNAPS(a_, b_) for (int n2_ = a_; n2_ <= b_; n2_++) SNAP(n2_)
  // (and the mixed layer's mass and vapor taken in by each of its exchanges before the plumes, rows 35L+2+2s, +1)
  real mlm_ = 0, mlv_ = 0;
  #define MLA() { mlm_ = mu[L - 1]; mlv_ = mu[L - 1] * q[L - 1]; }
  #define MLB(s_) if (dgo) { dgo[(size_t)(35 * L + 2 + 2 * (s_)) * N + i] = mu[L - 1] - mlm_; dgo[(size_t)(35 * L + 3 + 2 * (s_)) * N + i] = mu[L - 1] * q[L - 1] - mlv_; }
#else
  #define SNAP(n_)
  #define SNAPS(a_, b_)
  #define MLA()
  #define MLB(s_)
#endif
  SNAP(0)
  real m_ice = moist ? ice[i] : (real)0;
  // the surface water's heat capacity (J/m^2/K): the ocean's mixed layer when coupled (cap), else the slab
  // Land's by its soil water when c_wet is set (decision #90): wet soil stores and conducts heat better. The ground's heat relative to T_REF stays as the water changes.
  if (cap && P.c_wet > 0 && moist && land && land[i] > (real)0.5) {
    const real r = fmin((real)1, soil[i] / soilcap[i]), Cn = P.c_dry + (P.c_wet - P.c_dry) * r;
    Ts[i] = P.Tf + (Ts[i] - P.Tf) * cap[i] / Cn;
    cap[i] = Cn;
  }
  const real Cw = cap ? cap[i] : P.c_slab;
  // firn (V2-6d, #160): the top firn_depth of a land ice sheet (at least that much ice) with its own temperature Tfn, between the skin and
  // the ice below; its heat Cf (Tfn - Tf) (Tfn = Tf wherever there is none)
  const real Cf = firn && P.firn > 0 ? P.c_ice * P.rho_firn * P.firn : (real)0;
  real Tfn = Cf > 0 ? firn[i] : P.Tf;
  // CO2 frost (V2-7, #236): its mass m_fr (kg/m^2) on the ground; its energy per kg the air's enthalpy at T_fref less the latent heat (and
  // the ground's geopotential, which the air's mass carries too, so it cancels here), its own heat capacity left out (the frost point moves ~2 K)
  const bool fro = frost && P.frost > 0;
  const real ef = P.cp * P.T_fref - P.L_co2;
  real m_fr = fro ? frost[i] : (real)0, dmx[LMAX];
  for (int k = 0; k < L; k++) dmx[k] = 0;
  const real E0 = column_energy(L, mu, pib, th, q, P) + Cw * Ts[i] - P.Lf * m_ice + Cf * (Tfn - P.Tf) + ef * m_fr;
  for (int k = 0; k < L; k++) T[k] = pib[k] * th[k] / P.cp;
  const int top = 0, bot = L - 1;
  // each layer's cover, in-cloud water path (kg/m^2) and liquid share (all ice below -20 C)
  if (cloudy)
    for (int k = 0; k < L; k++) {
      // a middle layer's clouds, and the plumes' outflow, sit high in it: their phase by its upper part
      const real pc = k == bot ? (real)0.5 * (pb[k] + (k ? pb[k - 1] : (real)0)) : (k ? pb[k - 1] : (real)0) + (real)0.25 * (pb[k] - (k ? pb[k - 1] : (real)0));
#ifdef HUPH
      // (#599, compiled only when on: -DHUPH) the liquid share as satellite lidar and radiometers find it (Hu et al. 2010, JGR 115, D00H34; used
      // in CAM4 by Cheng et al. 2012): 1 / (1 + exp(-p(t))), t in deg C, ~0.99 at -10, 0.92 at -20, 0.2 at -30, none under -40. liq_cold's straight
      // line makes a cloud at -10 a quarter ice, which falls out of it. (The coefficients from memory: not checked against the paper)
      const real tc_ = fmin((real)0, fmax((real)-40, th[k] * FPOW(pc / P.p0, P.kappa) - P.Tf));
      liq[k] = tc_ <= (real)-40 ? (real)0 : tc_ >= 0 ? (real)1 : 1 / (1 + exp(-((real)5.3608 + tc_ * ((real)0.4025 + tc_ * ((real)0.08387 + tc_ * ((real)0.007182 + tc_ * ((real)2.39e-4 + tc_ * (real)2.87e-6)))))));
#else
      liq[k] = fmax((real)0, fmin((real)1, (th[k] * FPOW(pc / P.p0, P.kappa) - P.Tf + P.liq_cold) / P.liq_cold));
#endif
      fc[k] = cloud_cover(k, mu, th, q, cl, liq[k], P, gx);
      cwp[k] = fc[k] > (real)1e-6 ? mu[k] * cl[k] / fc[k] : (real)0;
      rei[k] = P.re_ice;
      rel[k] = P.re_liq;
      // re_nd (#421): the droplets' effective radius from the cloud's liquid water content and their number, r_e = (3 LWC / (4 pi rho_w k N))^(1/3),
      // k = 0.8 (Martin, Johnson & Spice 1994, the Met Office's), LWC in the cloud's sheet as re_sun's ice; N re_nd over the sea, re_ndl over land
      // (maritime air ~50-150 cm^-3, continental ~200-600): thin decks ~10 um, the wetter tropical cumulus ~12-13 um, land clouds ~8 um; 4-25 um
      if (P.re_nd > 0 && cwp[k] > 0 && liq[k] > 0) {
        const real Tk = th[k] * FPOW(pc / P.p0, P.kappa), lwc = pc / (AIR_RD * Tk) * cwp[k] / fmin(mu[k], P.mu_cloud);
        const real Nd = (land && land[i] > (real)0.5 ? P.re_ndl : P.re_nd) * (real)1e6;
        rel[k] = fmin((real)25e-6, fmax((real)4e-6, cbrt((real)3 * lwc / ((real)4 * (real)PI_ * (real)1000 * (real)0.8 * Nd))));
      }
#ifdef NWIND
      // (#559) the droplets' number by the wind, as the IFS's (its documentation, part IV; ecRad's liquid_effective_radius.F90; Martin, Johnson & Spice
      // 1994): the wind raises sea salt. The aerosol's number Na = 10^(c + d log10 exp(a U10 + b)) cm^-3, over the sea c 1.2, d 0.5 and a 0.16, b 1.45
      // below 15 m/s (0.13, 1.89 above, to 30); its droplets -1.15e-3 Na^2 + 0.963 Na + 5.30: 36 in calm air, 69 at 10 m/s. Over land 150 (its 140-170).
      // U10: the bottom layer's wind down a neutral log profile over a 0.1 mm sea. The spread of the sizes k 0.77 over the sea, 0.69 over land
      if (cwp[k] > 0 && liq[k] > 0) {
        const real Tk = th[k] * FPOW(pc / P.p0, P.kappa), lwc = pc / (AIR_RD * Tk) * cwp[k] / fmin(mu[k], P.mu_cloud);
        const bool ld = land && land[i] > (real)0.5;
        const real dpb = pb[bot] - (bot ? pb[bot - 1] : (real)0), zb = fmax((real)10, AIR_RD * th[bot] * FPOW(pb[bot] / P.p0, P.kappa) / P.grav * dpb / pb[bot] * (real)0.36787944117144233);
        const real u10 = fmin((real)30, uabs[i] * log((real)1e5) / log(zb * (real)1e4));
        const real Na = pow((real)10, (real)1.2 + (real)0.5 * (real)0.43429448190325182 * (u10 < 15 ? (real)0.16 * u10 + (real)1.45 : (real)0.13 * u10 + (real)1.89));
        const real Nd = (ld ? (real)150 : (real)-1.15e-3 * Na * Na + (real)0.963 * Na + (real)5.30) * (real)1e6;
        rel[k] = fmin((real)30e-6, fmax((real)4e-6, cbrt((real)3 * lwc / ((real)4 * (real)PI_ * (real)1000 * (ld ? (real)0.69 : (real)0.77) * Nd))));
      }
#endif
      // re_sun (#337): the ice's effective radius grows with its in-cloud content and temperature (Sun & Rikus 1999, revised by Sun 2001;
      // as the IFS: the effective diameter from IWC in g/m^3 in the cloud's sheet mu_cloud, between re_sun and 155 um, radius 3 sqrt(3)/8 of it)
      if (P.re_sun > 0 && cwp[k] > 0 && liq[k] < 1) {
        const real Tk = th[k] * FPOW(pc / P.p0, P.kappa), iwc = 1000 * pc / (AIR_RD * Tk) * (1 - liq[k]) * cwp[k] / fmin(mu[k], P.mu_cloud);
        const real De = ((real)1.2351 + (real)0.0105 * (Tk - (real)273.15)) * ((real)45.8966 * pow(iwc, (real)0.2214) + (real)0.7957 * pow(iwc, (real)0.2535) * (Tk - (real)83.15));
        rei[k] = (real)0.649519e-6 * fmin(fmax(De, P.re_sun), (real)155);
      }
    }
  // st_kh (#424): marine stratus. Over open sea the cover of the stratocumulus under the boundary layer's inversion follows the lower
  // troposphere's stability, 0.057 (theta_700 - theta_surface) - 0.5573 (Klein & Hartmann 1993's seasonal fit, CAM3's stratus, Collins et al.
  // 2004), times st_kh, placed in the zone layer under the column's largest theta jump below 700 hPa, its water an adiabatic cloud's (the
  // cover rule's cw_qs q_s through at most mu_cloud): for the radiation only. The hybrid zone's own clouds are its plumes' detrained water
  // (#423), which a layer cloud under an inversion is not; a boundary layer that saturates at its top under the inversion did not form in
  // any variant tried (#355, #414, #423)
  if (cloudy && P.st_kh > 0 && P.hyb_n > 0 && !(land && land[i] > (real)0.5) && Ts[i] > P.Tf - 1 && !(moist && m_ice > 0)) {
    real th7 = th[0], pa_ = 0;
    for (int k = 0; k < L; k++) {
      const real pm_ = pa_ + (real)0.5 * P.grav * mu[k];
      if (pm_ > 7e4) {
        if (k > 0) {
          const real pu = pa_ - (real)0.5 * P.grav * mu[k - 1], f_ = (log(pm_) - log((real)7e4)) / fmax(log(pm_) - log(fmax(pu, (real)1)), (real)1e-6);
          th7 = th[k] + (th[k - 1] - th[k]) * fmin((real)1, fmax((real)0, f_));
        } else th7 = th[k];
        break;
      }
      pa_ += P.grav * mu[k];
    }
    const real ps_ = pb[bot], ths = Ts[i] * FPOW(P.p0 / ps_, P.kappa);
#ifdef STEIS
    // (#542) the cover by the inversion's estimated strength in place of the whole stability: 0.06 EIS + 0.14, EIS = LTS - G (z700 - LCL), G the moist
    // adiabat's theta gradient at 850 hPa and the mean of the surface's and 700 hPa's temperatures, the LCL of air at 80% (Wood & Bretherton 2006, eqs.
    // 4, 5): one line for the subtropics and the midlatitudes' cold seas, where a given LTS is a stronger inversion
    const real T7 = th7 * FPOW((real)7e4 / P.p0, P.kappa), Tm = (real)0.5 * (Ts[i] + T7), qm = qsat(Tm, (real)8.5e4), Rd_ = P.kappa * P.cp;
    const real Gm = P.grav / P.cp * (1 - (1 + P.Lv * qm / (Rd_ * Tm)) / (1 + P.Lv * P.Lv * qm / (P.cp * (real)461.5 * Tm * Tm)));
    const real Td = 1 / (1 / Ts[i] - (real)461.5 / P.Lv * log((real)0.8)), z7 = Rd_ * Tm / P.grav * log(ps_ / (real)7e4), zl = (Ts[i] - Td) * (real)125;
    const real fst = fmin(P.st_max > 0 ? P.st_max : (real)1, fmax((real)0, P.st_kh * ((real)0.06 * (th7 - ths - Gm * fmax((real)0, z7 - zl)) + (real)0.14)));
#else
    const real fst = fmin(P.st_max > 0 ? P.st_max : (real)1, fmax((real)0, P.st_kh * ((real)0.057 * (th7 - ths) - (real)0.5573)));   // (st_max, #426)
#endif
    if (fst > 0) {
      int ks = -1; real jump = 0, pt_ = 0;
      for (int k = 0; k < L; k++) {
        const real pbk = pt_ + P.grav * mu[k];
        if (k >= KZ(P, L) && k > 0 && pt_ > 7e4 && th[k - 1] - th[k] > jump) { jump = th[k - 1] - th[k]; ks = k; }
        pt_ = pbk;
      }
      if (ks >= 0 && fst > fc[ks]) {
        real qs, dqs;
        layer_cap(ks, mu, th[ks], P, qs, dqs);
        const real cws = fmin(mu[ks], P.mu_cloud) * P.cw_qs * qs;   // (its in-cloud water path, kg/m^2)
        cwp[ks] = (fc[ks] * cwp[ks] + (fst - fc[ks]) * cws) / fst;
        fc[ks] = fst;
        liq[ks] = 1;
      }
    }
  }
  // cu_cloud (#158): with the mixed layer clear below its cloud base (ml_clear), the cloud its thermals make is above it, in the cumulus
  // layer: the thermals' statistics at the mixed layer's levels give its cover at cloud base and its water (per kg of mixed-layer air),
  // trade cumulus and stratocumulus. It is the radiation's (the condensate is the plumes', which carry it up and rain it); its cover
  // overlaps the cumulus layer's own cloud at most
  if (cloudy && P.cu_cloud > 0 && P.ml_clear > 0 && P.bl_q > 0 && L > 2) {
    real l_, f_, d_;
    if (mixed_cloud(bot, mu, th[bot], q[bot] + cl[bot], P, l_, f_, d_, gx, true, cl[bot]) && f_ > (real)1e-6) {
      const int kc = bot - 1;
      // (cu_cloud 2: the cover alone; its water the cumulus layer's own, the plumes' detrained condensate, which rains as it grows)
      const real w_ = mu[kc] * cl[kc] + (P.cu_cloud > (real)1.5 ? (real)0 : mu[bot] * l_);
      fc[kc] = fmax(fc[kc], f_);
      cwp[kc] = w_ / fc[kc];
    }
  }

  // ---- the air touching the ground: the bottom mu_bl of the column ----
  real wbl[LMAX], thb = 0, qb = 0, mb = 0;
  {
    // the air touching the ground is the mixed bottom layer, as deep as it is down to a share bl_bot of mu_bl; what it takes from the layer above is that layer's coldest air, at its lower edge, not its warm mean (decision #94)
    // (bl_mix, V2-6b: the bottom layer is the mixed boundary layer, and the surface's fluxes go into it alone)
    real need = P.bl_mix > 0 ? mu[bot] : P.bl_bot > 0 && mu[bot] < P.mu_bl ? fmax(mu[bot], P.bl_bot * P.mu_bl) : P.mu_bl;
    for (int k = bot; k >= 0; k--) { const real m = mu[k] < need ? mu[k] : need; wbl[k] = m; need -= m; thb += m * (P.bl_bot > 0 && k < bot && th[k] > tstar(k, L, P) ? tstar(k, L, P) : th[k]); qb += m * q[k]; mb += m; }
  }
  thb /= mb; qb /= mb;
  const real ps = pb[bot];
  const real Tsa = thb * exi[bot];
  const bool sfc = P.sfc > 0 && ch;               // the surface layer's exchange (V2-6b): rho C_H U from surface_layer, roughness and stability in it
  const real rough = !sfc && moist && land && land[i] > (real)0.5 ? P.land_exch : (real)1;
  // the bulk exchange (decision #102): rho C (|U| + gust) per unit difference, zero but for the gusts in calm air; bulk_c 0 keeps v1's form,
  // whose 10 W/m^2/K at calm thermally damped the bottom layer's storms in about 2 days
  // and the air's stability (Louis 1979, bulk Richardson number over a height bulk_z): warm air over a cold surface hardly mixes, cold air over a warm one mixes more
  real stab = 1;
  if (P.bulk_c > 0 && P.bulk_z > 0) {
    const real Ub = uabs[i] + P.bulk_gust, Ri = P.grav * P.bulk_z * (Tsa - Ts[i]) / (Tsa * Ub * Ub);
    stab = Ri > 0 ? 1 / (1 + 10 * Ri * (1 + 5 * Ri)) : 1 - 10 * Ri / (1 + 10 * sqrt(-Ri));
  }
  real bulk = sfc ? ch[i] : P.bulk_c > 0 ? ps / (AIR_RD * Tsa) * P.bulk_c * stab * (uabs[i] + P.bulk_gust) : (real)0;
  // a thin surface layer in series, quasi-steady (a test, decision #102): what the surface gives reaches the bottom layer's air only as turbulence carries it up,
  // at bulk_w (m/s) through a neutral or stable top, three times that when the ground heats the air; so conductances add as 1/g = 1/g_surface + 1/g_top
  if (!sfc && P.bulk_c > 0 && P.bulk_w > 0) {
    const real gt = ps / (AIR_RD * Tsa) * P.bulk_w * (Ts[i] > Tsa ? (real)3 : (real)1);
    bulk = bulk * gt / (bulk + gt);
  }
  // (sfc: the air's side taken implicitly, as the surface's is: the exchange over a step can at most bring the air touching the ground,
  // mass mb, to the surface's value, however thin the mixed layer; conductance g / (1 + g dt / mb))
  if (sfc) bulk = bulk / (1 + bulk * dt / mb);
  // (V2-7, #236, #241: the same for the bulk exchange, on every world: over Mars's high ground the bottom layer thins to its floor, under
  // 1 Pa, and an explicit step there passed it more than its whole difference from the ground, its theta swinging to -38,000 K)
  else if (P.bulk_c > 0) bulk = bulk / (1 + bulk * dt / mb);
  const real hs = rough * (P.bulk_c > 0 || sfc ? P.cp * bulk : P.h_sens * (1 + uabs[i] / P.u0));

  // ---- shortwave; the surface's albedo with the ice cover ----
  real qrad[LMAX], qet[LMAX], qeb[LMAX];                         // k-tables: each layer's radiative heating, and its top and bottom sub-level's (W/m^2)
  for (int k = 0; k < L; k++) { qrad[k] = 0; qet[k] = 0; qeb[k] = 0; }
  real I;
  if (mode == 0) {
    real fd;
    const real ang = sun_lon(t[0], P, &fd);
    const real dec = asin(sin(P.tilt) * sin(ang));
    const real rot = 2 * PI_ * fmod(t[0], P.day_s) / P.day_s;
    const real sx = cos(dec) * cos(-rot), sy = cos(dec) * sin(-rot), sz = sin(dec);
    const real cz = pos[3 * i] * sx + pos[3 * i + 1] * sy + pos[3 * i + 2] * sz;
    I = P.S0 * fd * (cz > 0 ? cz : (real)0);
  } else {
    I = insol[i];
  }
  const real dice = m_ice / P.rho_ice;                           // ice thickness (m)
  const real fice = moist ? fmin((real)1, dice / P.ice_cover) : (real)0;
  const bool isl = moist && land && land[i] > (real)0.5;
  const real ice0 = m_ice;
  real wet = isl ? soil[i] : (real)0;
  real pw = isl ? pond[i] : (real)0;
  const real pcov = isl && pw > 0 ? fmin((real)1, pw / P.pond_cover) : (real)0;
  const real alb0 = !isl ? (salb ? salb[i] : P.alb)              // (V2-7, #238: a map's, per cell)
                  : lc ? pcov * P.alb + (1 - pcov) * (lc[3 * N + i] * (lc[N + i] + (lc[2 * N + i] - lc[N + i]) * wet / soilcap[i])
                                                     + (1 - lc[3 * N + i]) * lc[4 * N + i])
                       : pcov * P.alb + (1 - pcov) * (P.alb_dry + (P.alb_wet - P.alb_dry) * wet / soilcap[i]);
  const real warm = fmax((real)0, fmin((real)1, (Tsa - P.Tf + P.alb_ramp) / P.alb_ramp));
  real alb_i = P.alb_ice + (P.alb_ice_melt - P.alb_ice) * warm;
#ifdef ICERAMP
  // (#470, compiled only when on: -DICERAMP=<K>) sea ice (and the snow on it) darkens only within ICERAMP of melting, as CICE's melt onset
  // (its surface within ~1 K of 0 C), not over alb_ramp's 10 K of air (land's snow): with May's air at -1.6 C the Arctic's ice sat at 0.53
  // and absorbed 105-162 W/m^2 of sunlight in May-July against ~70-90 observed, melting 1.9 m in three months
  const real warm_s = isl ? warm : fmax((real)0, fmin((real)1, (Tsa - P.Tf + (real)ICERAMP) / (real)ICERAMP));
  if (!isl) alb_i = P.alb_ice + (P.alb_ice_melt - P.alb_ice) * warm_s;
#else
  const real warm_s = warm;
#endif
  if (isl) {
    const real fs = fmin((real)1, snow[i] / P.snow_cover);
    alb_i = fs * (P.alb_snow + (P.alb_snow_melt - P.alb_snow) * warm) + (1 - fs) * P.alb_glacier;
  }
  // sea_snow (#439): snow lies on the sea ice as on the land's (snow kg/m^2, part of the ice's mass), its albedo over snow / snow_cover of the ice
  const bool ssn = moist && !isl && snow && P.sea_snow > 0;
  if (ssn) {
    const real fs = fmin((real)1, snow[i] / P.snow_cover);
    alb_i = fs * (P.alb_snow + (P.alb_snow_melt - P.alb_snow) * warm_s) + (1 - fs) * alb_i;
  }
  const real fsee = isl && lc ? fice * lc[5 * N + i] : fice;    // (#132: the ice the cover lets show)
  real alb = fsee * alb_i + (1 - fsee) * alb0;
  if (fro) alb += (P.alb_frost - alb) * fmin((real)1, m_fr / P.frost_cover);   // (#236) the frost's
  if (swalb) swalb[i] = alb;
#ifdef SEAZEN
  if (swalb) swalb[(size_t)N + i] = (1 - fsee) * (isl ? pcov : (real)1);     // (#595) the cell's open water: its beam's albedo follows the sun (sw_column)
#endif
  // (V2-7, #240) the surface's emissivity: the frost's where it lies (its hemisphere's), the ground's elsewhere; for the next radiation
  // step it also reflects the rest of the longwave reaching it (seps: lw_column, Kirchhoff)
  real eps_i = P.eps_s;
  if (fro) eps_i += (P.frost_eps - P.eps_s) * fmin((real)1, m_fr / P.frost_cover);
  if (seps) seps[i] = eps_i;                                     // for the next radiation step (k-tables)
  // the k-tables' shortwave (sw_column at the last radiation step): each layer's and the surface's share of the sunlight
  const real toAir = swf ? [&]() { real s = 0; for (int k = 0; k < L; k++) s += swf[(size_t)k * N + i]; return s * I; }()
                         : P.asw * (mt / P.mu_ref) * I;
  if (swf)
    for (int k = 0; k < L; k++) {
      Q[k] += I * swf[(size_t)k * N + i];
      qrad[k] += I * swf[(size_t)k * N + i];
      qet[k] += I * swf[(size_t)(L + 2 + 2 * k) * N + i];
      qeb[k] += I * swf[(size_t)(L + 3 + 2 * k) * N + i];
    }
  else if (P.sw_tau > 1) {                  // split like the vapor part (s^4) of the longwave profile (decision #59)
    const real ps_ = pb[bot];
    real st = 0;
    for (int k = 0; k < L; k++) {
      const real sb = pb[k] / ps_, sb4 = sb * sb * sb * sb;
      Q[k] += toAir * (sb4 - st);
      st = sb4;
    }
  } else if (P.sw_tau > 0)             // split like the longwave optical depth, where the vapor is (decision #51)
    for (int k = 0; k < L; k++)
      Q[k] += toAir * (tau_p(pb[k], pb[bot], P) - tau_p(k ? pb[k - 1] : (real)0, pb[bot], P)) / P.tau0;
  else
    for (int k = 0; k < L; k++) Q[k] += toAir * mu[k] / mt;
  // clouds reflect: each layer's cloud by two-stream conservative scattering of its optical depth 3 W / (2 rho r), layers at random
  // overlap, with the reflections between them and the ground
  real Tc = 1;
  if (cloudy)
    for (int k = 0; k < L; k++) {
      const real tau = (real)1.5 * cwp[k] * (liq[k] / (1000 * rel[k]) + (1 - liq[k]) / (P.rho_ice * rei[k])), g1 = (1 - P.cloud_g) * tau;
      Tc *= 1 - fc[k] * g1 / (2 + g1);
    }
  const real swS = swf ? I * swf[(size_t)L * N + i] : (I - toAir) * Tc * (1 - alb) / (1 - alb * (1 - Tc));

  // ---- longwave: each layer's emissivity from its share of the optical-depth profile; the downward longwave reaching
  // the surface ----
  if (moist && P.lw_w0 > 0) {
    // the longwave's vapor part from the column's own vapor (decision #89): its optical depth grows as the square root of the vapor
    // path (strong lines), reference path lw_w0, shared among the layers by their vapor; the well-mixed part stays by pressure
    real W = 0;
    for (int k = 0; k < L; k++) W += mu[k] * (q[k] > 0 ? q[k] : (real)0);
    const real tv = P.tau0 * (1 - P.tau_lin) * sqrt(W / P.lw_w0);
    for (int k = 0; k < L; k++) {
      const real sb = pb[k] / pb[bot], st = k ? pb[k - 1] / pb[bot] : (real)0;
      eps[k] = OMEXP((P.tau0 * P.tau_lin * (sb - st) + (W > 0 ? tv * mu[k] * (q[k] > 0 ? q[k] : (real)0) / W : (real)0)));
    }
  } else
  for (int k = 0; k < L; k++) eps[k] = OMEXP((tau_p(pb[k], pb[bot], P) - tau_p(k ? pb[k - 1] : (real)0, pb[bot], P)));
  // clouds absorb and emit by their water path, on top of the gas
  if (cloudy)
    for (int k = 0; k < L; k++) {
      eps0[k] = eps[k];
      // lw_sun (#342): with re_sun, large crystals absorb by their projected area (geometric optics, absorption efficiency ~1), so the
      // absorption per mass goes as 1 / r_e: k_lw_ice is re_ice's
      const real kl = liq[k] * P.k_lw_liq + (1 - liq[k]) * (P.lw_sun > 0 && P.re_sun > 0 ? P.k_lw_ice * P.re_ice / rei[k] : P.k_lw_ice);
      eps[k] = 1 - (1 - eps[k]) * (1 - fc[k] * OMEXP(kl * cwp[k]));
    }
  real ldown = 0;
  // the k-tables' longwave (V2-6a, lw_column at the last radiation step): rows up, dn, tr at the L + 1 layer edges from the
  // top, the clear sky's top-of-air flux and transmission; the air's emission as saved, the surface's spread by tr
  const int RW = L + 1;
  if (radf) ldown = radf[(size_t)(2 * RW - 1) * N + i] - radf[(size_t)L * N + i];   // (less what the surface reflects, lw_refl: row 0's bottom edge, else 0)
  else
  for (int k = 0; k < L; k++) {
    real dn = eps[k] * P.sigma * T[k] * T[k] * T[k] * T[k];
    for (int j = k + 1; j < L; j++) dn -= eps[j] * dn;
    ldown += dn;
  }

  // ---- the surface: open water at Ts, or (ice thicker than ice_cover) a zero-heat-capacity skin at Tsk balancing
  // conduction through the ice against sunlight, longwave and sensible heat, capped at freezing (v1 SPEC 18 #11) ----
  // the air's exchange per unit vapor deficit (kg/m^2/s), the vapor of the air touching the surface, the share of open water's
  // evaporation the soil and plants let through, and the saturation of the surface's water
#ifdef ZQB
  // (#551) the sea's roughness for vapor is 0.62 nu/u*, heat's 0.40 (Beljaars 1995, as the IFS): the vapor's coefficient over the heat's is
  // ln(z_r / z_h) / ln(z_r / z_q), z_r the surface layer's reference height, u* from the heat's coefficient (its log near 14; the ratio ~1.03)
  real kex = rough * (P.bulk_c > 0 || sfc ? bulk : P.k_evap * (1 + uabs[i] / P.u0));
  if (sfc && moist && !isl) {
    const real rh_ = ps / (AIR_RD * Tsa), dp_ = mu[bot] / rh_, us_ = fmax(ch[i] / rh_ * (real)35, (real)1e-3);
#ifdef ZRFV
    const real zr_ = fmax((real)10, fmin(dp_ * (real)0.36787944117144233, fmax((real)100, (real)0.1 * dp_)));
#else
    const real zr_ = fmax((real)10, (real)0.1 * dp_);
#endif
    const real nu_ = (real)1.5e-5 / us_;
#ifndef COARE   // (its roughness is the vapor's already, #601)
    kex *= log(zr_ / ((real)0.40 * nu_)) / log(zr_ / ((real)0.62 * nu_));
#endif
  }
#else
  const real kex = rough * (P.bulk_c > 0 || sfc ? bulk : P.k_evap * (1 + uabs[i] / P.u0));
#endif
  // q_shape (#112): the air at the surface holds the bottom layer's vapor at its relative humidity there, as the radiation
  // spreads it (uniform relative humidity through the layer), not the deep layer's mean
  real qa = qb;
#ifdef QSEVEN
  // (#604, compiled only when on: -DQSEVEN) the hybrid's bottom layer (~130 m) is well mixed: its vapor is even with height and its relative humidity
  // rises, so the exchange's profile (taken at z_r inside the layer, #550) meets the layer's own vapor, as surface_layer's stability does; spread at an
  // even relative humidity, a rule for the deep mixed layer, the surface air read ~0.7 g/kg (5%) too moist and the sea gave ~10% too little vapor
  if (moist && P.q_shape > 0 && !(P.bl_q > 0) && !(P.hyb_n > 0)) {
#else
  if (moist && P.q_shape > 0 && !(P.bl_q > 0)) {   // (bl_q: the vapor is even, the surface air holds the layer's mean)
#endif
    real qsl, dqsl;
    layer_cap(bot, mu, th[bot], P, qsl, dqsl, cloudy ? gx : (real*)0);
    const real qss = qsat(Tsa, ps);
    if (qsl > 0) qa = fmin(qb * qss / qsl, qss);
  }
  // soil and plants hold their water back: a surface resistance in series with the air's (decision #92); open water has none.
  // rs_max (#118): the stomata open with the sunlight (Jarvis 1976, as Noah's F1): rs = land_rs / F1, F1 = (land_rs / rs_max + f) / (1 + f),
  // f = the sunlight reaching the ground / rs_sun; land_rs by day, rs_max at night
  real rfac = 1, fbare = 0, rveg = 1;
  if (isl && P.land_rs > 0 && kex > 0) {
    const real r0 = lc ? lc[6 * N + i] : P.land_rs, rsun = lc ? lc[7 * N + i] : P.rs_sun;
    real rs = r0;
    if (P.rs_max > 0) {
      const real f = swS / fmax(1 - alb, (real)0.05) / rsun;
      rs = r0 * (1 + f) / (r0 / P.rs_max + f);
    }
#ifdef NOAHF
    // (#484, compiled only when on) Noah's other stomatal factors (Chen et al. 1996; Ek et al. 2003): the air's temperature,
    // F2 = 1 - 0.0016 (298 - T)^2, and its vapour deficit, F3 = 1 - hs (q_s(T) - q), hs 41.69 (kg/kg)^-1, each at least 0.05: with the
    // sunlight's factor alone the land evaporated 2.35 mm/day (observed ~1.4-1.5), the Tibetan plateau 4.3 mm/day in summer at 4250 m
    {
      const real f2 = fmax((real)0.05, 1 - (real)0.0016 * (298 - Tsa) * (298 - Tsa));
      const real f3 = fmax((real)0.05, 1 - (real)41.69 * fmax((real)0, qsat(Tsa, ps) - qa));
      rs /= f2 * f3;
    }
#endif
    const real ra = ps / (AIR_RD * Tsa) / kex;
    rfac = ra / (ra + rs);
    rveg = rfac;
    if (lc) { fbare = lc[3 * N + i]; rfac = fbare + (1 - fbare) * rfac; }      // (#132: the bare share has none)
  }
  // bare_fx (#148): the plants draw on the whole root zone, the bare soil only on its top, which dries first: its evaporation falls as
  // (wet / full)^2 (Noah's direct soil evaporation, Ek et al. 2003; Betts et al. 1997, fx = 2), the plants' as wet / full
  const bool bfx = isl && P.bare_fx > 0 && lc && P.land_rs > 0;
  auto soilf = [&](real w_) { const real x_ = fmin((real)1, w_); return fbare * pow(x_, P.bare_fx) + (1 - fbare) * rveg * x_; };
  const real qfac = !isl && P.q_sea > 0 ? P.q_sea : (real)1;     // q_sea (#118): salt lowers the sea's saturation (Raoult, 2% at 35 psu)
  const bool skin = moist && dice > P.ice_cover;
  // firn (#160) where the land's ice is thick enough; where it ends (melted or flowed away), its heat goes to the ground below
  const bool fon = Cf > 0 && isl && skin && m_ice >= P.rho_firn * P.firn;
  if (Cf > 0 && !fon && Tfn != P.Tf) { Ts[i] += Cf * (Tfn - P.Tf) / Cw; Tfn = P.Tf; }
  const real ts = Ts[i];
  real tsk = ts, melt_top = 0, cond = 0, condb = 0;
  if (skin) {
    // the skin conducts to what lies under it: the ice down to the ground, or the firn's middle
    real kc = fon ? 2 * P.k_firn / P.firn : P.k_ice / dice;
    const real tb = fon ? Tfn : ts;
    // (#439) the snow on sea ice in series with the ice under it: its depth snow / rho_snow at k_snow
    if (ssn && snow[i] > 0) kc = 1 / (snow[i] / (P.rho_snow * P.k_snow) + fmax(m_ice - snow[i], (real)0) / (P.rho_ice * P.k_ice));
    real x = fmin(tb, P.Tf);
    for (int it = 0; it < 8; it++) {
      const real x3 = x * x * x;
      const real f = kc * (tb - x) - P.eps_s * P.sigma * x3 * x + swS + ldown - hs * (x - Tsa);
      x -= f / (-kc - 4 * P.eps_s * P.sigma * x3 - hs);
    }
    if (x > P.Tf) x = P.Tf;
    const real x4 = x * x * x * x;
    // what the skin can't pass on at its temperature melts ice from the top (zero when the balance was met)
    melt_top = kc * (tb - x) - P.eps_s * P.sigma * x4 + swS + ldown - hs * (x - Tsa);
    tsk = x;
    cond = kc * (tb - tsk);                                      // W/m^2 up from the slab (or the firn) into the skin
    if (fon) {                                                   // and from the ground below through the rest of the ice to the firn's middle
      const real rest = fmax(dice - P.rho_firn * P.firn / P.rho_ice, (real)0);
      condb = (ts - Tfn) / (rest / P.k_ice + P.firn / (2 * P.k_firn));
    }
  }
  // the ground's skin (c_deep, #118): the daily cycle's thin layer (its capacity cap), stepped implicitly, since its capacity is
  // too small for the explicit step: the temperature x with C (x - ts) = dt F(x), F the surface's net gain (sunlight, longwave,
  // sensible heat and the evaporation as computed below, before the water runs short), solved by Newton; every flux then
  // takes the skin at x, so the ground's change below is C (x - ts) and the energy is exact
  if (isl && !skin && P.c_deep > 0) {
    const real wfull = wet / fmax(P.soil_beta * soilcap[i], (real)1e-9);
    const real beta = moist ? kex * (pcov + (1 - pcov) * (bfx ? soilf(wfull) : rfac * fmin((real)1, wfull))) * (1 - fice) : (real)0;
    real x = ts;
    for (int it = 0; it < 6; it++) {
      const real x3 = x * x * x, d = qsat(x, ps) - qa;
      const real e = d > 0 ? beta * d : (real)0, de = d > 0 ? beta * (qsat(x + (real)0.01, ps) - qsat(x - (real)0.01, ps)) * 50 : (real)0;
      const real g = Cw * (x - ts) - dt * (swS + ldown - P.eps_s * P.sigma * x3 * x - hs * (x - Tsa) - P.Lv * e);
      x -= g / (Cw + dt * (4 * P.eps_s * P.sigma * x3 + hs + P.Lv * de));
    }
    tsk = x;
  }

#ifdef CSKIN
  // (#546) the open sea's skin (Zeng & Beljaars 2005, as the IFS's; Fairall et al. 1996): the top millimetre loses the surface's heat by
  // conduction alone, so it is cooler than the water under it (dc, ~0.2-0.3 K), and by day the sunlight taken in the top 3 m warms it (xw, a
  // warm layer with a (z/d)^0.3 profile, carried in cloudo's last row). Every flux sees the skin, and the water below gives up exactly those
  // fluxes. In COARE the first added 11 W/m^2 to the sea's heat and the second took 4 back (Fairall et al. 1996). The friction velocity is
  // from the exchange coefficient, with C_D = C_H = 1.2e-3 (~10%)
  if (moist && !isl && !skin && cloudo && kex > 0) {
    const real rc = (real)4.1e6, nu_w = (real)1e-6, kc_ = (real)0.6, kd_ = kc_ / rc, d_ = 3, pn = (real)0.3;
    const real al_ = fmax((real)1e-5, (real)2.1e-5 * pow(fmax((real)0, ts - (real)269.96), (real)0.79)), usw = fmax((real)0.03, (real)29 * kex * AIR_RD * Tsa / ps) * sqrt(ps / (AIR_RD * Tsa) / 1025);
    real &xw = cloudo[(size_t)(4 * L + 4) * N + i];
    real x = ts + xw, qn = 0, dc = 0;
    for (int it = 0; it < 4; it++) {
      const real df = qfac * qsat(x, ps) - qa;
      qn = ldown - eps_i * P.sigma * x * x * x * x - hs * (x - Tsa) - (df > 0 ? P.Lv * kex * df : (real)0);      // (negative: the sea loses it)
      real dl = 6 * nu_w / usw;                                    // the conducting sublayer's depth (m), thinner where cooling stirs it
      if (qn < 0) dl *= 1 / cbrt(1 + pow(-16 * P.grav * al_ * nu_w * nu_w * nu_w / (usw * usw * usw * usw * kd_ * kd_) * qn / rc, (real)0.75));
      const real fs = fmax((real)0.01, (real)0.065 + 11 * dl - (real)6.6e-5 / dl * (1 - exp(-dl / (real)8e-4)));
      dc = fmin((real)0, dl / kc_ * (qn + fs * swS));
      x = ts + xw + dc;
    }
    // the warm layer: heated by what the top 3 m keep (0.635 of the sunlight, Soloviev 1982), mixed away by the wind's and the waves' turbulence:
    const real qd = qn + (real)0.635 * swS, ga = P.grav * al_;
    const real fd = qd > 0 ? ga * qd : (xw > 0 ? sqrt(pn * ga * xw / (5 * d_)) * rc * usw * usw : (real)0);
    // Takaya et al. (2010)'s stability function and Langmuir factor La^(-2/3), as the IFS's (ecLand voskin_mod.F90), La = 0.3, a developed sea's
    const real ze = d_ * (real)0.4 * fd / (rc * usw * usw * usw), ph = (ze > 0 ? (1 + (5 * ze + 4 * ze * ze) / (1 + 3 * ze + (real)0.25 * ze * ze)) / (real)2.23 : 1 / sqrt(1 - 16 * ze));
    xw = fmax((real)0, (xw + dt * qd * (pn + 1) / (d_ * rc * pn)) / (1 + dt * (pn + 1) * (real)0.4 * usw / (d_ * ph)));
    tsk = ts + (1 - fice) * (xw + dc);
  }
#endif

  // ---- longwave from the emitting surface, up through the layers ----
  real up = eps_i * P.sigma * tsk * tsk * tsk * tsk;
  if (radf) {
    const real Es = up;
    #define RF(r, k) radf[(size_t)((r) * RW + (k)) * N + i]
    for (int k = 0; k < L; k++) {                                // the layer's net longwave: edges' net fluxes, and its share of the surface's
      const real ql = (RF(0, k + 1) - RF(1, k + 1)) - (RF(0, k) - RF(1, k)) + (RF(2, k + 1) - RF(2, k)) * Es;
      Q[k] += ql;
      // its top and bottom sub-levels' (the levels inside: rows 3 RW + 3 + 6k + {up, dn, tr} below the top sub-level, + 3 above the bottom one)
      #define RE(r) radf[(size_t)(3 * RW + 3 + 6 * k + (r)) * N + i]
      const real n1 = RE(0) - RE(1) + RE(2) * Es, n2 = RE(3) - RE(4) + RE(5) * Es;
      qrad[k] += ql;
      qet[k] += n1 - ((RF(0, k) - RF(1, k)) + RF(2, k) * Es);
      qeb[k] += ((RF(0, k + 1) - RF(1, k + 1)) + RF(2, k + 1) * Es) - n2;
      #undef RE
    }
    up = RF(0, 0) + RF(2, 0) * Es;
    if (cloudy && cloudo) {
      real clear = 1;
      for (int k = 0; k < L; k++) { cloudo[(size_t)k * N + i] = fc[k]; clear *= 1 - fc[k]; }
      cloudo[(size_t)L * N + i] = 1 - clear;
      cloudo[(size_t)(L + 1) * N + i] = swf ? I * (swf[(size_t)(L + 1) * N + i] - (1 - (toAir / fmax(I, (real)1e-30) + swf[(size_t)L * N + i])))
                                            : swS - (I - toAir) * (1 - alb);
      cloudo[(size_t)(L + 2) * N + i] = radf[(size_t)(3 * RW) * N + i] + radf[(size_t)(3 * RW + 1) * N + i] * Es - up;
      for (int k = 0; k < L; k++) {                              // in-cloud longwave and shortwave optical depths, for the next radiation step
        cloudo[(size_t)(L + 3 + k) * N + i] = fc[k] > (real)1e-6 ? (liq[k] * P.k_lw_liq + (1 - liq[k]) * (P.lw_sun > 0 && P.re_sun > 0 ? P.k_lw_ice * P.re_ice / rei[k] : P.k_lw_ice)) * cwp[k] : (real)0;
        cloudo[(size_t)(2 * L + 3 + k) * N + i] = (real)1.5 * cwp[k] * (liq[k] / (1000 * rel[k]) + (1 - liq[k]) / (P.rho_ice * rei[k]));
        {                                                        // (#154: the liquid's share of that depth, for ice_sw)
          const real tl_ = liq[k] / (1000 * rel[k]), ti_ = (1 - liq[k]) / (P.rho_ice * rei[k]);
          cloudo[(size_t)(3 * L + 3 + k) * N + i] = tl_ + ti_ > 0 ? tl_ / (tl_ + ti_) : (real)1;
        }
      }
    }
    #undef RF
  } else {
  for (int k = bot; k >= 0; k--) {
    const real a = eps[k] * up;
    Q[k] += a;
    const real em = eps[k] * P.sigma * T[k] * T[k] * T[k] * T[k];
    Q[k] -= 2 * em;
    up = up - a + em;
  }
  olr[i] = up;
  if (cloudy && cloudo) {                                        // cover and the cloud effects at the top (W/m^2), diagnostics
    real up0 = P.eps_s * P.sigma * tsk * tsk * tsk * tsk, clear = 1;
    for (int k = bot; k >= 0; k--) up0 = up0 - eps0[k] * up0 + eps0[k] * P.sigma * T[k] * T[k] * T[k] * T[k];
    for (int k = 0; k < L; k++) { cloudo[(size_t)k * N + i] = fc[k]; clear *= 1 - fc[k]; }
    cloudo[(size_t)L * N + i] = 1 - clear;
    cloudo[(size_t)(L + 1) * N + i] = swS - (I - toAir) * (1 - alb);
    cloudo[(size_t)(L + 2) * N + i] = up0 - up;
  }
  for (int k = 0; k < L; k++) {
    real dn = eps[k] * P.sigma * T[k] * T[k] * T[k] * T[k];
    for (int j = k + 1; j < L; j++) { const real a = eps[j] * dn; Q[j] += a; dn -= a; }
  }
  }
  olr[i] = up;

  // ---- sensible heat and evaporation into the bottom air ----
  const real H = hs * (tsk - Tsa);
  for (int k = 0; k < L; k++) Q[k] += H * wbl[k] / mb;
  real E = 0;
  if (moist) {
    const real def = qfac * qsat(tsk, ps) - qa;
    E = def > 0 ? kex * def * (1 - fice) : (real)0;   // kg/m^2/s, open water only
    if (isl) {
      const real full = P.soil_beta * soilcap[i];
      real Es = (1 - pcov) * E, Ep = pcov * E;
      if (bfx) Es *= soilf(wet / full);
      else {
      Es *= rfac;                                  // the surface resistance (above)
      if (wet < full) Es *= wet / full;
      }
      if (Es * dt > wet) Es = wet / dt;
      if (Ep * dt > pw) Ep = pw / dt;
      E = Es + Ep;
      wet -= Es * dt;
      pw -= Ep * dt;
    }
    for (int k = 0; k < L; k++) q[k] += E * dt * wbl[k] / mb / mu[k];
  }
  evap[i] = E;
  tsurf[i] = tsk;
  if (qrk) for (int k = 0; k < L; k++) qrk[(size_t)k * N + i] = qrad[k];   // (H2, #354) each layer's radiative heating (W/m^2), for the zone's mixing
#ifdef VAPDIAG
  // (diagnostics, #321: each layer's radiative heating qrad and the sensible heat it takes, W/m^2, rows 40 L + k and 41 L + k)
  if (dgo) for (int k = 0; k < L; k++) { dgo[(size_t)(40 * L + k) * N + i] = qrad[k]; dgo[(size_t)(41 * L + k) * N + i] = H * wbl[k] / mb; }
#endif

  SNAP(1)
  // ---- heating as potential temperature ----
  real dth[LMAX];
  for (int k = 0; k < L; k++) { dth[k] = Q[k] * dt / (mu[k] * pib[k]); th[k] += dth[k]; }
  // diagnostics (dgo, optional, rows x N): per layer radiative + sensible heating (W/m^2), latent heating (W/m^2); per
  // interface the gross dry crossing up and down (kg/m^2 per step); per layer the convective mass delivered into it
  real dgl[LMAX], gross[2 * LMAX], cin[LMAX];
  real dlat[LMAX];                               // each layer's latent heating (as theta) before the crossing (#121)
  for (int k = 0; k < L; k++) { dgl[k] = 0; cin[k] = 0; dlat[k] = 0; }

  // ---- the slab: open water takes the surface fluxes (evaporation costs it Lv per kg); under ice, the conduction up
  // into the skin. Freezing below Tf turns slab heat into ice; ice melts with slab heat above Tf and from the top
  // with the skin's surplus ----
  real qS;
  if (fon) Tfn += (condb - cond) * dt / Cf;                      // the firn between them
  if (skin) qS = fon ? -condb : -cond;
  else qS = swS + ldown - eps_i * P.sigma * tsk * tsk * tsk * tsk - H - P.Lv * E;   // (tsk: the slab's own, or the ground's skin)
  real Tn = ts + qS * dt / Cw;
  if (qocean) qocean[i] = qS;                                    // W/m^2 into the surface water (before ice)
  if (qsw) qsw[i] = skin ? (real)0 : swS;                      // its sunlight (open water), part of which passes below
  if (moist) {
    m_ice -= melt_top * dt / P.Lf;
    if (m_ice < 0) { Tn += -m_ice * P.Lf / Cw; m_ice = 0; }   // more top melt than ice: the rest warms the slab
#ifdef TFSEA
    // (#470, compiled only when on: -DTFSEA=<K>) the sea freezes, and its ice melts from below, at seawater's freezing point (~271.35 K at
    // 34 psu), not fresh water's: held at 273.15 K the water under the Arctic's ice stayed at 0 C through the winter, 1.8 K over WOA23's
    const real Tfz = isl ? P.Tf : (real)TFSEA;
#else
    const real Tfz = P.Tf;
#endif
    if (Tn < Tfz) { if (!isl) { m_ice += (Tfz - Tn) * Cw / P.Lf; Tn = Tfz; } }
    else if (m_ice > 0) {
      const real m = (Tn - Tfz) * Cw / P.Lf;
      if (m <= m_ice) { m_ice -= m; Tn = Tfz; } else { Tn = Tfz + (m - m_ice) * P.Lf / Cw; m_ice = 0; }
    }
    ice[i] = m_ice;
    if (ssn) snow[i] = fmax((real)0, fmin(snow[i] - melt_top * dt / P.Lf, m_ice));   // (#439) the top melt takes the snow first
  }
  // ---- CO2 frost (V2-7, #236) ----
  if (fro) {
    // on the ground: below the frost point at the surface the ground stays there and CO2 condenses out of the air touching it, the bottom
    // layer, leaving with its energy there (cp T at its lower edge); above it the frost sublimates, the gas joining the bottom layer at the
    // frost point. Each move's energy is exact, the ground taking the rest; the bottom layer keeps twice the floor
    const real Tc = frost_point(P.frost_x * pb[bot]);
    if (Tn < Tc) {
      const real Ea = column_energy(L, mu, pib, th, q, P);
      const real dm = fmin(fmax(mu[bot] - 2 * P.floor_, (real)0), Cw * (Tc - Tn) / (P.cp * th[bot] * exi[bot] - ef));
      if (dm > 0) {
        mu[bot] -= dm;
        layer_exner(L, mu, P, pb, pib, exi);
        Tn += (Ea - column_energy(L, mu, pib, th, q, P) - dm * ef) / Cw;
        m_fr += dm;
        dmx[bot] += dm;
      }
    } else if (m_fr > 0 && Tn > Tc) {
      const real sg = P.cp * Tc, dm = fmin(m_fr, Cw * (Tn - Tc) / (sg - ef));
      const real Ea = column_energy(L, mu, pib, th, q, P);
      mu[bot] += dm;
      layer_exner(L, mu, P, pb, pib, exi);
      th[bot] += (Ea + dm * sg - column_energy(L, mu, pib, th, q, P)) / (mu[bot] * pib[bot]);
      Tn -= dm * (sg - ef) / Cw;
      m_fr = dm < m_fr ? m_fr - dm : (real)0;
      dmx[bot] -= dm;
    }
    // in the air: a layer colder than the frost point at its middle condenses about as much as warms it back there with the latent heat;
    // the snow falls at once to the ground's frost, the layer keeping the rest of what that air had (its latent heat, its height's energy)
    for (int k = 0; k < L; k++) {
      const real pt = k ? pb[k - 1] : (real)0, Tk = pib[k] * th[k] / P.cp, Tck = frost_point(P.frost_x * (real)0.5 * (pt + pb[k]));
      if (Tk >= Tck) continue;
      const real dm = fmin(fmax(mu[k] - 2 * P.floor_, (real)0), mu[k] * P.cp * (Tck - Tk) / (P.L_co2 + P.cp * (Tk - P.T_fref)));
      if (dm <= 0) continue;
      const real Ea = column_energy(L, mu, pib, th, q, P);
      mu[k] -= dm;
      layer_exner(L, mu, P, pb, pib, exi);
      th[k] += (Ea - dm * ef - column_energy(L, mu, pib, th, q, P)) / (mu[k] * pib[k]);
      m_fr += dm;
      dmx[k] += dm;
    }
  }
  Ts[i] = Tn;
  sw_abs[i] = toAir + swS;

  // ---- condensation: one-step saturation adjustment per layer (v1 SPEC 18 #25); the latent heat warms the layer and
  // counts as heating for the crossing of theta*; the water rains out ----
  real R = 0, Rk[2] = {0, 0}, Rc = 0;            // Rk: condensation in the layers above the bottom, in the bottom
  real S = 0;                                    // (ice_air, #134: what of R falls as snow)
  const bool icy = P.ice_air > 0;
#ifdef CLINT
  // (#535) the cloud water's sources and its rain-out solved together over the step, dl/dt = S - D l, l1 = l0 e^-x + S dt (1 - e^-x) / x, x = D dt
  // (Tiedtke 1993, the IFS's exact integration), D at the step's mean content. Added in one lump and then rained out for a whole step, the
  // statistics' condensate left x / (e^x - 1) of its steady content: 54% at 1800 s, 74% at 900 s, so a finer grid's shorter step made brighter
  // clouds (-6 W/m^2 at half the step). Pass 1 after the convection takes what it and the mixing brought since the first
  real cl1_[LMAX], sr_[LMAX];
#ifdef ACCR
  real f1_[LMAX];
#endif
  auto rainout = [&](const int pass) {
#endif
  if (cloudy) {
    // cloud water forms and erodes; liquid turns to rain (Sundqvist 1989), ice falls out; rain evaporates in the clear air it falls through.
    // ice_air (V2-6c, #134): the cloud's water counts as liquid (supercooled, as it can be to -40 C) until it falls: the ice that falls out
    // freezes in its layer, giving it Lf; falling snow melts in a layer whose lower edge is above freezing, taking Lf from it, and
    // sublimates in clear air with Lv + Lf; what is left reaches the ground as snow (S)
    real Fr = 0, Fs = 0;                         // the falling water, and the snow in it (kg/m^2/s)
    real fa = 0, psf = 0;                        // (revap: the rain's area, the largest cover it fell from; the surface pressure)
    for (int k = 0; k < L; k++) psf += P.grav * mu[k];
    for (int k = 0; k < L; k++) {
#ifdef CLINT
      if (k == 0 && !pass) for (int j = 0; j < L; j++) sr_[j] = 0;
      const real dl = pass ? (real)0 : cloud_adjust(k, mu, th, q, cl, pib, dt, P, gx);
      if (pass) sr_[k] = fmax((real)0, cl[k] - cl1_[k] / mu[k]); else sr_[k] = fmin(cl[k], sr_[k] + fmax(dl, (real)0));
#else
      const real dl = cloud_adjust(k, mu, th, q, cl, pib, dt, P, gx);
#endif
      dth[k] += P.Lv * dl / pib[k];
      dlat[k] += P.Lv * dl / pib[k];
      dgl[k] += P.Lv * mu[k] * dl / dt;
      real qs, dqs, l, f;
      layer_cap(k, mu, th[k], P, qs, dqs, gx);
      real dqf;
      if (!mixed_cloud(k, mu, th[k], q[k] + cl[k], P, l, f, dqf, gx, false, cl[k])) cloud_pdf(q[k] + cl[k], qs, P, l, f, k);
      f = fmax(f, cover_of(cl[k], mu[k], liq[k], P, qs));
      // a cloud is thin next to a thick layer: its water sits in a depth mu_cloud of the layer's mass, so its water content is that much higher
      const real inc = f > (real)1e-6 ? cl[k] / f * fmax((real)1, mu[k] / P.mu_cloud) : (real)0, r = inc / P.q_auto;
      real pt_ = 0;
      for (int j = 0; j < k; j++) pt_ += P.grav * mu[j];
      // ice_sheet (#244): the cloud's ice falls out of a sheet ice_sheet metres deep (a cirrus deck's observed depth), not out of the whole layer,
      // so its time aloft does not depend on where the layer's edges are
      const real pm = pt_ + (real)0.5 * P.grav * mu[k], Tk = pib[k] * th[k] / P.cp,
                 depth = P.ice_sheet > 0 ? fmin(mu[k] / (pm / (AIR_RD * Tk)), P.ice_sheet) : mu[k] / (pm / (AIR_RD * Tk));
      // v_sun (#339): with re_sun, the ice's mass-weighted fall speed from its effective diameter, anvil cirrus (Mitchell et al. 2013 DOE report,
      // SPartICus, Eq. 11: Vm = 0.0047 De^2 + 0.0678 De cm/s, De um, at -20 C and 500 hPa), to the layer's air density as rho^-0.54
      // (Heymsfield et al. 2007)
      real vi = P.v_ice;
      if (P.v_sun > 0 && P.re_sun > 0) {
        const real De = rei[k] / (real)0.649519e-6;
        vi = (real)0.01 * ((real)0.0047 * De * De + (real)0.0678 * De) * pow((real)(5e4 / (AIR_RD * 253.15)) / (pm / (AIR_RD * Tk)), (real)0.54);
      }
#ifdef ICEHD
      // (#587, compiled only when on: -DICEHD=<factor>) the ice's fall speed from its in-cloud content, 3.29 (rho q_i)^0.16 m/s (Heymsfield & Donner
      // 1990; so in WRF's WSM3, Hong et al. 2004, and in LMDZ, there times 0.8): 0.5 m/s at 0.01 g/m^3, 1.1 at 1 g/m^3; thick anvils empty faster
      // than thin cirrus, where v_ice gave both one speed
      if (f > (real)1e-6 && cl[k] > 0) vi = (real)ICEHD * (real)3.29 * pow(pm / (AIR_RD * Tk) * cl[k] / f, (real)0.16);
#endif
      // kk_auto (#395): a warm cloud's water becomes drizzle at Khairoutdinov & Kogan (2000)'s 1350 l^2.47 N^-1.79 (l in-cloud kg/kg, N droplets
      // per cm^3; fitted to LES of stratocumulus drizzle), not c_auto's ~1e-3 /s once l passes q_auto: DYCOMS-II's deck (~0.4 g/kg in-cloud,
      // N ~70) drizzled 1.1-1.3 mm/day under it, its latent heat warming the boundary layer ~35 W/m2, where the LES and the flight had none
      const real rl_ = P.kk_auto > 0 ? (real)1350 * pow(fmax(inc, (real)0), (real)1.47) * pow(P.kk_auto, (real)-1.79) : P.c_auto * OMEXP(r * r);
      const real rate = liq[k] * rl_ + (1 - liq[k]) * vi / depth;
#ifdef CLINT
      real rate_ = rate, loss = 0;
#ifdef ACCR
      // (#536) the rain falling through the cloud collects its droplets: Sundqvist (1978; et al. 1989)'s F1 = 1 + ACCR sqrt(P), P the rain (kg/m^2/s)
      // where it falls, raises the rate and lowers the threshold q_auto alike (the IFS's b1 = 100: Tiedtke 1993); pass 1 with pass 0's rain
      if (!pass) f1_[k] = Fr > 0 ? 1 + (real)ACCR * sqrt(Fr / fmax(fa, P.revap_area)) : (real)1;
#ifdef BERGF
      // (#537) the Bergeron-Findeisen process in supercooled cloud: ice crystals grow at the droplets' expense and fall. Sundqvist (et al. 1989)'s
      // F2 = 1 + BERGF sqrt(268 K - T), at most its value at 250 K, multiplies F1 (the IFS's b2 = 0.5: Tiedtke 1993)
      const real F1 = f1_[k] * (1 + (real)BERGF * sqrt(fmin((real)18, fmax((real)0, (real)268 - th[k] * pib[k] / P.cp))));
#else
      const real F1 = f1_[k];
#endif
#else
      const real F1 = 1;
#endif
      for (int it = 0; it < 4; it++) {
        const real x = rate_ * dt, e1 = OMEXP(x), ph = x > (real)1e-6 ? e1 / x : (real)1, c0 = cl[k] - sr_[k];
        loss = pass ? sr_[k] * (1 - ph) : c0 * e1 + sr_[k] * (1 - ph);
        if (it == 3 || !(cl[k] > 0)) break;
        // the mean content over the step, and the rate at it (the cover follows the water as cover_of's does)
        const real cm = pass ? c0 + (real)0.5 * sr_[k] * (1 + ph) * (real)0.5 : c0 * ph + sr_[k] * (x > (real)1e-3 ? (1 - ph) / x : (real)0.5);
        const real fm = fmin((real)1, fmax(f * fmin((real)1, cm / cl[k]), cover_of(cm, mu[k], liq[k], P, qs)));
        const real im = fm > (real)1e-6 ? cm / fm * fmax((real)1, mu[k] / P.mu_cloud) : (real)0, rm = im * F1 / P.q_auto;
        const real rlm = P.kk_auto > 0 ? (real)1350 * pow(fmax(im, (real)0), (real)1.47) * pow(P.kk_auto, (real)-1.79) : P.c_auto * F1 * OMEXP(rm * rm);
        rate_ = liq[k] * rlm + (1 - liq[k]) * vi / depth;
      }
      cl[k] -= loss;
#define rate rate_
#else
      real loss = cl[k] * OMEXP(rate * dt);
      cl[k] -= loss;
#endif
      const real fz = rate > 0 ? fmin((real)1, (1 - liq[k]) * vi / depth / rate) : (real)0;
      real dz = loss * fz;
#ifdef CLINT
#undef rate
#endif
#ifdef VAPDIAG
      // (diagnostics: per layer, kg/m^2 this tick: cloud formed, eroded, rained or fallen out (before settling); the condensate the statistics
      // allow; the cover)
      if (dgo) { const size_t o = (size_t)(40 * L + 40);
        dgo[(o + k) * N + i] = mu[k] * fmax(dl, (real)0); dgo[(o + L + k) * N + i] = mu[k] * fmin(dl, (real)0);
        dgo[(o + 2 * L + k) * N + i] = mu[k] * loss; dgo[(o + 3 * L + k) * N + i] = mu[k] * l; dgo[(o + 4 * L + k) * N + i] = f; dgo[(o + 5 * L + k) * N + i] = qs; dgo[(o + 6 * L + k) * N + i] = q[k] + cl[k] + loss; }
#endif
      // ice_settle (#244): the ice falls at v_ice out of its layer; the share that falls into the cloud of the layer below (the clouds
      // overlapping as much as they can) joins that cloud instead of leaving the column, so a cloud spanning two layers keeps its ice
      // as long as one layer of the same depth would; the rest falls on as snow
      if (P.ice_settle > 0 && k < L - 1 && f > (real)1e-6 && dz > 0) {
        const real ds = dz * fmin((real)1, fc[k + 1] / f);
        cl[k + 1] += mu[k] * ds / mu[k + 1];
#ifdef CLINT
        if (pass) cl1_[k + 1] = fmin(cl1_[k + 1], cl[k + 1] * mu[k + 1] - mu[k] * ds); else sr_[k + 1] += mu[k] * ds / mu[k + 1];
#endif
        loss -= ds;
        dz -= ds;
      }
      Fr += mu[k] * loss / dt;
      if (icy) {
        Fs += mu[k] * dz / dt;
        th[k] += P.Lf * dz / pib[k];
        dth[k] += P.Lf * dz / pib[k];
        dlat[k] += P.Lf * dz / pib[k];
        dgl[k] += P.Lf * mu[k] * dz / dt;
        if (Fs > 0 && base_T(k, mu, th, P) > P.Tf) {
          const real dm = Fs * dt / (mu[k] * pib[k]) * P.Lf;
          th[k] -= dm; dth[k] -= dm; dlat[k] -= dm;
          dgl[k] -= P.Lf * Fs;
          Fs = 0;
        }
      }
      real ev = 0;
      if (loss > 0) fa = fmax(fa, f);
      // revap (#136): Kessler's (1969) form as the IFS's (Tiedtke 1993; Bechtold, ECMWF lecture notes, eq. 3.26), per kg of air
      // a alpha1 (RH_c q_s - q) [sqrt(p / p_s) / alpha2 F / a]^alpha3, alpha1 5.44e-4 /s, alpha2 5.09e-3, alpha3 0.577, F the falling
      // water (kg/m^2/s) on its area a (the largest cover it fell from, at least revap_area), evaporating in the part of a clear of this
      // layer's cloud, up to RH_c (revap_rhs over the sea, revap_rhl over land)
      const real rc_ = P.revap > 0 ? (isl ? P.revap_rhl : P.revap_rhs) : (real)1;
      if (Fr > 0 && rc_ * qs > q[k]) {
        if (P.revap > 0) {
          const real a_ = fmax(fa, P.revap_area), ac = fmax((real)0, a_ - f);
          ev = ac * (real)5.44e-4 * (rc_ * qs - q[k]) * pow(sqrt(pm / psf) / (real)5.09e-3 * Fr / a_, (real)0.577) * mu[k];
        } else
          ev = P.k_revap * (1 - f) * (1 - q[k] / qs) * sqrt(Fr) * mu[k];
        ev = fmin(ev, fmin(Fr, (rc_ * qs - q[k]) * mu[k] / dt / (1 + P.Lv / pib[k] * dqs)));
        const real es = Fr > 0 ? ev * Fs / Fr : (real)0;          // (the snow's share sublimates)
        const real Le = P.Lv * ev + P.Lf * es;
        Fr -= ev;
        Fs -= es;
        q[k] += ev * dt / mu[k];
        th[k] -= Le * dt / (mu[k] * pib[k]);
        dth[k] -= Le * dt / (mu[k] * pib[k]);
        dlat[k] -= Le * dt / (mu[k] * pib[k]);
        dgl[k] -= Le;
      }
      Rk[k == bot ? 1 : 0] += mu[k] * loss - ev * dt;
    }
#ifdef CLINT
    if (pass) { const real R2 = Fr * dt; R += R2; S += fmax((real)0, fmin(Fs * dt, R2)); }
    else { R = Fr * dt; S = fmax((real)0, fmin(Fs * dt, R)); for (int j = 0; j < L; j++) cl1_[j] = mu[j] * cl[j]; }
#else
    R = Fr * dt;
    S = fmax((real)0, fmin(Fs * dt, R));
#endif
  } else if (moist)
    for (int k = 0; k < L; k++) {
      const real dq = condense_k(k, mu, th, q, pib, P);
      dth[k] += P.Lv * dq / pib[k];
      dlat[k] += P.Lv * dq / pib[k];
      dgl[k] += P.Lv * mu[k] * dq / dt;
      R += mu[k] * dq;
      Rk[k == bot ? 1 : 0] += mu[k] * dq;
    }

#ifdef CLINT
  };
  rainout(0);
#endif
  SNAP(2)
  // ---- dry crossing of the interfaces ----
  real wxo[LMAX];
  if (P.bl_mix > 0 && L > 2) P.theta_star = fmin(fmax(ts_base, th[bot]), th[bot - 1] - 1);
  // cu_dth (#142): the cumulus layer above the mixed layer spans cu_dth in theta from the mixed layer's top (BOMEX's conditionally unstable
  // layer, 298.7 to ~302.4 K between cloud base and the trade inversion), its top below the cloud layer's mean and its 305 K edge
  // (cu_dp, #144: or as far as the mixed layer's air gets lifted saturated cu_dp above its cloud base)
  if (P.cl_float > 0 && P.cu_dth > 0 && P.cu_dp > 0 && L > 4 + P.ntr) P.ths[L - 4 - P.ntr] = fmax(ths_cl, fmin(cu_top(L, mu, th, q, P) + P.cl_float, fmin(th[L - 4 - P.ntr] - 1, P.ths[L - 5 - P.ntr] - (real)0.5)));
  if (P.cu_plume > 0 && cloudo) P.cu_prev = cloudo[(size_t)(4 * L + 3) * N + i];
  hyb_edges(L, th, P, mu);
  sliver_fit(L, mu, th, pib, P);
  if (P.cu_dth > 0 && L > 3) cu_edges(L, mu, th, q, P);
#ifdef VAPDIAG
  if (dgo && L > 3) { dgo[(size_t)(42 * L) * N + i] = P.theta_star; dgo[(size_t)(42 * L + 1) * N + i] = P.ths[L - 3]; }
#endif
  // the mixed layer ends at its cloud base (#124): mixed dry-adiabatically with its vapor even, its air saturates where lifted to its
  // condensation level, and above that the air is cloud, carried up by the plumes; grown past it, the mixed layer condensed inside itself
  // (2000 W/m^2 over the Amazon), warmed past the air above, took that in too, and became the whole troposphere at theta 355 K
  // the mixed layer's mass up to the level where its air, lifted dry-adiabatically, saturates (bisection in pressure)
  auto lcl_mass = [&]() -> real {
    real ps_ = 0;
    for (int k = 0; k < L; k++) ps_ += P.grav * mu[k];
    auto sat = [&](real p_) { return (real)qsat_a((fast)(th[bot] * FPOW(p_ / P.p0, P.kappa)), (fast)p_, P.ice_air) <= q[bot]; };
    if (sat(ps_)) return (real)0;
    if (!sat((real)0.1 * ps_)) return (real)1e30;
    real lo = (real)0.1 * ps_, hi = ps_;                                          // saturated at lo, not at hi
    for (int it = 0; it < 40; it++) { const real m_ = (real)0.5 * (lo + hi); if (sat(m_)) lo = m_; else hi = m_; }
    return (ps_ - (real)0.5 * (lo + hi)) / P.grav;
  };
  real mu_lcl = (real)1e30;
  if (P.bl_lcl > 0 && P.bl_mix > 0 && L > 2) {
    mu_lcl = lcl_mass();
    P.bl_room = fmax((real)0, mu_lcl - mu[bot]);
  }
  // the k-tables' sub-levels: the edges' own heating, the layer's mean radiative heating swapped for its edge sub-level's (#111)
  real dtop[LMAX], dbot[LMAX];
  if (radf) {
    real pt_ = 0;
    for (int k = 0; k < L; k++) {
      const real pbk = pt_ + P.grav * mu[k], dp = pbk - pt_;
      const real ft = k == 0 ? (real)0.05 : (real)0.25, fb = k == 0 ? (real)0.5 : (real)0.25;
      const real pit = P.cp * FPOW((pt_ + 0.5 * ft * dp) / P.p0, P.kappa), pibt = P.cp * FPOW((pbk - 0.5 * fb * dp) / P.p0, P.kappa);
      const real mean = qrad[k] * dt / (mu[k] * pib[k]);
      dtop[k] = dth[k] - mean + qet[k] * dt / (ft * mu[k] * pit);
      dbot[k] = dth[k] - mean + qeb[k] * dt / (fb * mu[k] * pibt);
      if (k == L - 1 && P.bl_mix > 0) dtop[k] = dbot[k] = dth[k];    // the mixed bottom layer heats evenly
      pt_ = pbk;
    }
    // (#121) the 380 K edge: the layer's condensation happens in its storms' outflow far below, the edge air at the cold point holding
    // next to no vapor; spread over the layer, its latent heat had driven the edge's air across 380 K, filling the stratosphere
    if (P.dry_edge > 0 && L > 2) dtop[P.edge_k] -= dlat[P.edge_k];
  }
  // (off, #111: with isothermal layers an edge sub-level's temperature is not the edge's, and the middle layer's base, far colder than
  // the air below it, warmed and stopped feeding the bottom layer; kept for a temperature profile continuous across the interfaces)
  // The 380 K interface alone takes the middle layer's top-edge heating (#112): the layer-mean heating there is a cooling, so the
  // stratosphere's night cooling moved air down and the day's warming at the edge never moved it back, draining the top layer
  const bool edges = P.edge_heat > 0;
  real dtop1[LMAX];
  if (radf && !edges && L > 1) {
    for (int k = 0; k < L; k++) dtop1[k] = dth[k];
    for (int k = 1; k <= P.edge_k && k < L; k++) dtop1[k] = dtop[k];   // (#129: and the stratosphere's own interfaces)
  }
  MLA()
  crossing(L, P, mu, th, q, dth, dth[top], pib, wxo, gross, cloudy ? cl : (real*)0,
           radf ? (edges ? dtop : (L > 1 ? dtop1 : (real*)0)) : (real*)0, edges && radf ? dbot : (real*)0);
#ifdef VAPDIAG
  // (diagnostics: each layer's top-edge heating the crossing used, its mean heating, and its latent heating, rows 52L+48 ...)
  if (dgo && radf) for (int k = 0; k < L; k++) { dgo[(size_t)(52 * L + 48 + k) * N + i] = dtop[k]; dgo[(size_t)(53 * L + 48 + k) * N + i] = dth[k];
                                                  dgo[(size_t)(54 * L + 48 + k) * N + i] = dlat[k]; dgo[(size_t)(55 * L + 48 + k) * N + i] = qrad[k] * dt / (mu[k] * pib[k]); }
#endif
  MLB(0)
  // the surface's buoyancy flux sets the layer's depth (decision #98): rising, it entrains air from above at bl_ent of that flux across the jump to it
  // (Tennekes 1973); falling, turbulence dies and the layer gives its top back as residual air, at the whole flux, down to a thin night layer
  if (P.bl_mix > 0 && L > 2) {
    // ka: the layer the mixed layer takes air from, the one above it, or with bl_reach (#120) the lowest above it that holds air: a mixed
    // layer whose neighbour above is down to its floor otherwise had no air to take in, and over hot land sat at theta 330 K under air of 305-325 K
    int ka = bot - 1;
    // the lower edge of a layer the mixed layer touches through emptied layers (#122): the mixed layer's theta, as its own top's theta* is
    // (the air over a mixed layer is no colder than it). At its nominal theta* the slices taken from it were colder than any air it held:
    // the mixed layer's air, passed up into it through the emptied layer, came back colder each step, pumping heat up into it until
    // its mean reached its top edge and the whole layer crossed into the stratosphere
    auto reach_edge = [&](int k) -> real { return k < bot - 1 ? fmax(tstar(k, L, P), th[bot]) : tstar(k, L, P); };
    MLA()
    if (P.bl_reach > 0) {
      // dry convection (#120): air above colder than the mixed layer belongs in it (the encroachment of the heated layer into the profile above,
      // as a middle layer warmer than its top edge belongs above it). From each layer up, a slice from its bottom edge: with its theta linear in
      // mass from the edge e to twice its mean's distance, the share x the layer takes until its theta equals the slice's top,
      // mb (thb - e) = 2 mb D x + M D x^2 (D = mean - e); at most the day's intake cap of the crossing's encroachment, or a day's mu_bl
      // where the layer is thinner. A layer wholly taken lets the next one up in.
      for (int k = bot - 1; k >= 1; k--) {
        const real avail = mu[k] - P.floor_;
        if (avail > 0) {
          const real e = reach_edge(k), D = th[k] - e;
          const bool spread = D > 0 && th[k] < tstar(k - 1, L, P) && HU_IN(k, th[k], L);
          real x = spread ? (th[bot] > e ? mu[bot] / mu[k] * (sqrt(1 + mu[k] * (th[bot] - e) / (mu[bot] * D)) - 1) : (real)0)
                          : (th[k] < th[bot] ? (real)1 : (real)0);
          const real want = fmin((real)1, x) * mu[k];
          const real m = fmin(fmin(fmin(want, avail), P.bl_cap * fmax(mu[k] - P.mu_bl, P.mu_bl)), fmax((real)0, mu_lcl - mu[bot]));
          if (m > 0) {
            const real fm = m / mu[k], thl = spread ? e + fm * D : th[k];
            const real qx = P.edge_vap > 0 ? edge_q(k, false, mu, th, q, m, P) : q[k];
            move_mass(L, P, mu, th, q, pib, k, bot, m, thl, thl, qx, qx, cloudy ? cl : (real*)0);
            for (int j = k; j < bot; j++) wxo[j] -= m;
          }
          if (!(m >= avail * (1 - (real)1e-9))) break;      // air left in it: the layers above stay out of reach
        }
      }
      ka = bot - 1;
      while (ka > 1 && !(mu[ka] > P.floor_ * (real)1.000001)) ka--;
    }
    MLB(1) MLA()
    const real eka = reach_edge(ka);
    // ml_moist (#307): a cloudy mixed layer's top cools to space and stirs it as the surface's heating does (Lilly 1968; Lock et al. 2000):
    // its cover times its radiative cooling (the column's heating of it less the sensible heat)
    const real Bct = P.ml_moist > 0 ? fc[bot] * fmax((real)0, -(Q[bot] - H * wbl[bot] / mb)) : (real)0;
    const real Bf = H + (real)AIR_VF * P.cp * Tsa * E + Bct, jump = fmax((real)1, eka - th[bot]);
    if (Bf > 0) {
      const real m = fmin(fmin(P.bl_ent * Bf * dt / (P.cp * jump), mu[ka] - P.floor_), P.ent_lcl > 0 ? (real)1e30 : fmax((real)0, mu_lcl - mu[bot]));
      if (m > 0) {
        // the slice it takes, a share f of the layer above from its bottom edge, holds for a linear profile the edge's theta plus f of the
        // way to the layer's mean, as its vapor does (#112): the edge's alone left a nearly emptied layer's excess heat in its floor air (#119)
        const bool spread = ka >= 1 && th[ka] < tstar(ka - 1, L, P) && th[ka] > eka;   // (a layer all colder than its edge gives its mean, #122)
        const real fm = fmin((real)1, m / mu[ka]);
        const real thc = spread ? eka + fm * (th[ka] - eka) : th[ka];
        const real qx = P.edge_vap > 0 ? edge_q(ka, false, mu, th, q, m, P) : q[ka];   // (edge vapor, #112)
        move_mass(L, P, mu, th, q, pib, ka, bot, m, thc, thc, qx, qx, cloudy ? cl : (real*)0);
        for (int j = ka; j < bot; j++) wxo[j] -= m;
      }
    }
    MLB(2) MLA()
    if (!(Bf > 0) && mu[bot] > P.mu_night) {
      const real m = fmin(-Bf * dt / (P.cp * jump), mu[bot] - P.mu_night);
      const real qx = P.edge_vap > 0 ? edge_q(bot, true, mu, th, q, m, P) : q[bot];
      move_mass(L, P, mu, th, q, pib, bot, bot - 1, m, th[bot], th[bot], qx, qx, cloudy ? cl : (real*)0);
      wxo[bot - 1] += m;
    }
    // (#124) air of the mixed layer above its cloud base, brought there by the winds' convergence or by its own warming, is cloud: it
    // leaves through the layer's top into the cloud layer, which condenses it, and the crossings and plumes carry it on up
    MLB(3) MLA()
    if (P.bl_lcl > 0) {
      const real m = mu[bot] - fmax(lcl_mass(), P.mu_night);
      if (m > 0) {
        const real qx = P.edge_vap > 0 ? edge_q(bot, true, mu, th, q, m, P) : q[bot];
        move_mass(L, P, mu, th, q, pib, bot, bot - 1, m, th[bot], th[bot], qx, qx, cloudy ? cl : (real*)0);
        wxo[bot - 1] += m;
      }
    }
    MLB(4)
  }

  SNAPS(3, 7)
  const real mu_pre_ = mu[bot];                  // (cu_sub: the mixed layer's mass before the plumes)
  // ---- moist convection (decisions #46, #49): a plume of bottom-layer air lifted to the interface above it, condensing
  // on the way, compared with the air there, which is at theta*. Buoyant (theta_p > theta*), it rises; it keeps rising
  // through each further interface it is buoyant at and detrains into the layer above the last one, with its latent
  // heat; its condensate rains. Removing bottom air lowers the first interface, where the plume condenses less, so the
  // mass that would remove the buoyancy there is d / (-d(theta_p)/dp) / g; a share 1 - exp(-dt/tau_conv) of it moves per
  // step (a Betts-Miller-style relaxation; the one convective constant). ----
  real mc = 0, Scg = 0;                          // (Scg: the plumes' snow that reaches the ground)
#ifdef CMT
  real wcm[LMAX];                                // (#596) the plumes' own mass through each interface: what they add to wxo, downdrafts apart (to wx's rows L + j, for cmt_edge)
  for (int j = 0; j + 1 < L; j++) wcm[j] = wxo[j];
#endif
  real qss_r = 0, ex_r = -1, ws_r = 0, rho_r = 0;  // (the root's saturation and the thermals' excess, w* and density: for the shallow plume)
  if (flash) flash[i] = 0;
#ifdef CMT
  for (int j = 0; j + 1 < L; j++) wx[(size_t)(L + j) * N + i] = 0;
#endif
  if (moist && P.theta_star > 0) {
    real pi_ = 0;
    for (int k = 0; k < bot; k++) pi_ += P.grav * mu[k];     // the bottom layer's top
    const real th0 = th[bot];
    real q0 = q[bot];
    if (P.plume_root > 0) {
      // plume_root (#112; edge_vap's first form): plumes root in the air at the surface, which holds the layer's vapor at its relative humidity there
      // (edge_q at the layer's bottom edge), and in its moistest part by the statistics, against the surface air's capacity
      const real ps0 = pi_ + P.grav * mu[bot], Ts0 = th0 * FPOW(ps0 / P.p0, P.kappa);
      const real qss = Ts0 < 160 ? (real)0 : (real)qsat_a((fast)Ts0, (fast)ps0, P.ice_air);
      q0 = edge_q(bot, false, mu, th, q, 0, P);
      if (P.root_q > 0) {
        // root_q (#137): the thermals carry the layer's vapor plus their excess b (w'q')_0 / w_m, b = 8.5 and w_m = (u*^3 + 0.28 w*^3)^(1/3)
        // (Holtslag & Boville 1993; Troen & Mahrt 1986), u*^2 = C U^2 from the surface layer's exchange (its heat's C for the drag's), not the
        // moistest edge of the cloud scheme's spread (+(1 - rh_crit) q_s, ~3.6 g/kg over the tropical sea against a few tenths)
        const real rho = ps / ((real)AIR_RD * Tsa), Ub = uabs[i] + P.bulk_gust;
        const real us3 = sfc ? FPOW(fmax((real)0, ch[i] / rho * Ub), (real)1.5) : (real)0;
        const real Bk = fmax((real)0, (H + (real)AIR_VF * P.cp * Tsa * E) / (rho * P.cp));
        const real hb = (real)AIR_RD * Tsa / P.grav * log(ps / fmax(ps - P.grav * mu[bot], (real)1));
#ifdef EXCZI
        // (#581, compiled only when on) w_m's free convection over the boundary layer's depth, ~1 km at least (Holtslag & Boville 1993's h), not
        // a thin bottom layer's ~130 m, which doubled the thermals' moisture excess
        const real wm = cbrt(us3 + (real)0.28 * P.grav / Tsa * Bk * fmax(hb, (real)1000));
#else
        const real wm = cbrt(us3 + (real)0.28 * P.grav / Tsa * Bk * hb);
#endif
#ifdef EXCONV
        // (#483, compiled only when on) the excess is the convective boundary layer's (Holtslag & Boville 1993 use it only where the surface's
        // buoyancy flux is upward): under a stable surface layer (night over land, warm air over cooler water) w_m is u* alone and 8.5 E / (rho u*)
        // saturated the root, plumes firing from air the surface was cooling
        const real ex = Bk > 0 && wm > (real)1e-3 ? (real)8.5 * fmax((real)0, E) / (rho * wm) : (real)0;
#else
        const real ex = wm > (real)1e-3 ? (real)8.5 * fmax((real)0, E) / (rho * wm) : (real)0;
#endif
        q0 += fmin(ex, fmax((real)0, qss - q0));
        qss_r = qss; ex_r = ex; rho_r = rho; ws_r = cbrt(P.grav / Tsa * Bk * hb);
      } else if (cloudy) q0 = fmax(q0, fmin(qss, q0 + (1 - P.rh_crit) * qss));
    } else if (cloudy) {              // plumes root in the cell's moist air: its moistest, by the statistics
      real qs, dqs;
      layer_cap(bot, mu, th0, P, qs, dqs);
      q0 = fmax(q0, fmin(qs, q0 + (1 - P.rh_crit) * qs));
    }
    real thp, qc, thp2, qc2;
    // (H3, #357) in the hybrid zone the deep plume roots in the whole subcloud layer: the zone's layers whose tops the surface's root parcel
    // reaches unsaturated, its root their mass-weighted theta and vapor (plus the thermals' moisture excess over the surface layer's), its mass
    // drawn from each in proportion to its mass; rooted in the 20 hPa surface layer alone it drained it (~9% a step), the remap refilling it
    // with the drier air above (the surface layer drier than the zone over it, against NCEP's moister)
    real th0d = th0, q0d = q0, wsb[LMAX], msub = mu[bot] - P.floor_;
    int ksb = bot;
    if (P.hyb_n > 0) {
      for (int pass = 0; pass < 2; pass++) {
        real ptk = pi_;
        ksb = bot;
        for (int k = bot - 1; k >= KZ(P, L) && k >= 1; k--) {   // (the zone's layers only, not the transition layer over them)
          ptk -= P.grav * mu[k];
          const real Tk_ = th0d * FPOW(ptk / P.p0, P.kappa);
          if (Tk_ < 160 || q0d >= (real)qsat_a((fast)Tk_, (fast)ptk, P.ice_air)) break;
          ksb = k;
        }
        real ms = 0, mt = 0, mq = 0;              // (each layer's draw in proportion to its mass above the floor)
        for (int k = ksb; k <= bot; k++) { const real a_ = fmax((real)0, mu[k] - P.floor_); ms += a_; mt += a_ * th[k]; mq += a_ * q[k]; }
        if (!(ms > 0)) { ksb = bot; th0d = th0; q0d = q0; break; }
        // root_dil (#376): the surface thermals' excess over the surface layer's air thins on the way to cloud base, as they take in the subcloud
        // air around them (the EDMF's dry updraft entrains ~c/z: Siebesma, Soares & Teixeira 2007): exp(-root_dil dz), dz from the surface
        // layer's middle to the mixed layer's top, where the root layers' mean air saturates lifted dry (250 Pa steps): the thermals cross the
        // mixed layer to its clouds (to the moist root's own condensation level, ~100 hPa lower, the excess hardly thinned). Carried undiluted,
        // BOMEX's plume held 17.9 g/kg at 951 hPa against the air's 16.2 and the surface air's 17.0 (#375)
        real fdl_ = 1;
        if (P.root_dil > 0) {
          const real pmb_ = pi_ + (real)0.5 * P.grav * mu[bot], thm_ = mt / ms, qm_ = mq / ms;
          real pk_ = pmb_;
          for (int s_ = 0; s_ < 400; s_++) {
            const real T_ = thm_ * FPOW(pk_ / P.p0, P.kappa);
            if (T_ < 160 || qm_ >= (real)qsat_a((fast)T_, (fast)pk_, P.ice_air)) break;
            pk_ -= 250;
          }
          fdl_ = exp(-P.root_dil * (real)AIR_RD * th0 * FPOW(pmb_ / P.p0, P.kappa) / P.grav * log(pmb_ / fmax(pk_, (real)1)));
        }
        th0d = mt / ms + fmax((real)0, th0 - th[bot]) * fdl_;
        q0d = mq / ms + fmax((real)0, q0 - q[bot]) * fdl_;
      }
    }
    if (P.plume_deep > 0 && bot >= 2) {
     // core (#327): two members sharing the closure mass, a spectrum of entrainment rates even from 0 to twice the IFS's in two equal-mass
     // halves (core 0.5, core_ent 0.5: 0.5 and 1.5 times; in general the other's factor keeps the mass-weighted mean 1): the plumes that reach
     // the upper troposphere are the least diluted (a single bulk plume left it at its diluted plume's theta, ~19 K under the undiluted)
     // cong (#329): and a congestus member, entraining cong_ent times the IFS's (smaller clouds entrain more, ~1/radius; the IFS's shallow
     // plume twice its deep), which stops in the dry middle troposphere and leaves its air there, as the congestus of the tropics' three modes
     // do (Johnson et al. 1999); the bulk member keeps the IFS's rate (or, with core, the mean of the three)
     // spec_sh (#389): the members share one cloud-base mass, the closure of a first ascent at the IFS's rate (mb = -1, applied nowhere), each
     // taking its share and stopping where its own dilution leaves it: a spread of cumulus fed by one subcloud layer. Each member's own
     // closure gave the diluted member, near neutral, as much mass as the boundary layer's buoyancy allowed it, raining 15-30 mm/day (#387)
     const int nmb = 1 + (P.core > 0 ? 1 : 0) + (P.cong > 0 ? 1 : 0);
     real mcs_ = -1;
     for (int mb = (P.spec_sh > 0 && nmb > 1 ? -1 : 0); mb < nmb; mb++) {
      const real mc0_ = mc, Rc0_ = Rc, Scg0_ = Scg;
      mc = 0;
      const int role = mb <= 0 ? 0 : (mb == 1 && P.core > 0 ? 1 : 2);
      if (mb < 0) P.ent_sc = 1;
      else if (P.core > 0 || P.cong > 0)
        P.ent_sc = role == 1 ? P.core_ent : role == 2 ? P.cong_ent : P.core > 0 ? (1 - P.core * P.core_ent - P.cong * P.cong_ent) / (1 - P.core - P.cong) : (real)1;
      // the air it rises through sinks to make room, warming each level by the theta it had below: over the ascent, A falls by
      // m (theta at detrainment - theta*) per mass m moved, so that mass removes the buoyancy; it relaxes over tau_conv
      real A, G = 1, FZ = 0; int kd;
      bool shal_ = false;                        // (#519) a shallow cumulus: the plume the deep criterion rejects, kept by ent_sh (#517)
      // (#377) with sort_b, ent_sh is the deep plume's own rate in the hybrid zone's layers from its first ascent (its sorted mass falls with its
      // buoyancy; at the IFS deep rate it stayed ~1.3 K buoyant through BOMEX's cloud layer, shedding at cloud base and the inversion only)
      // (from its cloud base on: below it, through a dry desert column's subcloud zone at 42.8 N, the plume's mass grew 10^4-fold)
      if (P.sort_b > 0 && P.ent_sh > 0) P.ent_m = P.ent_sh;
      // ent_zone (#385): through the zone's layers (the boundary layer and, in the trades, the whole cumulus layer) the plume entrains ent_zone
      // times the IFS's deep rate from its first ascent, whatever its depth: cumulus there entrain ~2e-3 /m (BOMEX's LES, Siebesma & Cuijpers
      // 1995), about twice the deep rate. Classified by a first ascent at the deep rate (ent_sh), BOMEX's plumes went ~2 K more buoyant than the
      // LES's cores through the inversion and counted as deep, and the first hour's closure carried 0.042 kg/m2/s through 2 km (LES <0.005)
      else if (P.ent_zone > 0) P.ent_m = P.ent_zone;
      real qx[LMAX], xs = 0;
      real lt[4], Gl[LMAX], Dl_[LMAX], Fs_[4 * LMAX], Tq_[2 * LMAX], rpo_ = 0;
#ifdef SHLAT
      // (#603, compiled only when on: -DSHLAT) lat_det's shedding on the way and stab_edge's edges for the shallow cumulus only (shal_; the ascent ent_sh
      // gives it): a shallow cloud field's mass thins with height as its many small clouds stop (Siebesma et al. 2003; de Rooy & Siebesma 2008), a
      // deep tower carries its mass to its top (the IFS's organized detrainment: Bechtold et al. 2014). On every plume they cooled the tropics' 300 hPa by 3.4 K
      const real stab_ = P.stab_edge; P.stab_edge = 0;
#endif
#ifdef VAPDIAG
      real ptd_ = 0, tpo_[3 * LMAX];
      for (int k = 0; k < 3 * LMAX; k++) tpo_[k] = 0;
      plume_ascent(bot, mu, th, th0d, q0d, pi_, P, A, kd, thp, qc, q, qx, lt, &G, &FZ, false, &ptd_, Gl, P.det_l > 0 ? Dl_ : (real*)0, tpo_, P.sort_b > 0 ? Fs_ : (real*)0, P.lat_pl > 0 ? Tq_ : (real*)0, P.c0_pl > 0 ? &rpo_ : (real*)0);
      if (dgo && mb == nmb - 1) for (int k = 0; k < L; k++) { dgo[(size_t)(48 * L + 46 + k) * N + i] = tpo_[k]; dgo[(size_t)(49 * L + 46 + k) * N + i] = tpo_[LMAX + k]; dgo[(size_t)(50 * L + 46 + k) * N + i] = tpo_[2 * LMAX + k]; }
      if (dgo && mb == nmb - 1) { dgo[(size_t)(48 * L + 40) * N + i] = kd; dgo[(size_t)(48 * L + 41) * N + i] = thp; dgo[(size_t)(48 * L + 42) * N + i] = A; dgo[(size_t)(48 * L + 43) * N + i] = ptd_; dgo[(size_t)(48 * L + 44) * N + i] = q0; dgo[(size_t)(48 * L + 45) * N + i] = 0; }
#else
      real ptd_ = 0;
      plume_ascent(bot, mu, th, th0d, q0d, pi_, P, A, kd, thp, qc, q, qx, lt, &G, &FZ, false, &ptd_, Gl, P.det_l > 0 ? Dl_ : (real*)0, P.sort_b > 0 ? Fs_ : (real*)0, P.lat_pl > 0 ? Tq_ : (real*)0, P.c0_pl > 0 ? &rpo_ : (real*)0);
#endif
      for (int k = 0; k <= bot; k++) xs += qx[k];
      P.ent_m = 1;
      // (#369) where its root saturates, lifted dry (250 Pa steps): its cloud base, for lat_det and cu_norain
      real pcb_ = pi_;
#ifdef DRYW
      if (kd >= 0)
#else
      if ((P.lat_det > 0 || P.cu_norain > 0 || P.ent_sh > 0 || P.cb_grant > 0 || P.cb_cap > 0) && kd >= 0)
#endif
        for (int s_ = 0; s_ < 400; s_++) {
          const real T_ = th0d * FPOW(pcb_ / P.p0, P.kappa);
          if (T_ < 160 || q0d >= (real)qsat_a((fast)T_, (fast)pcb_, P.ice_air)) break;
          pcb_ -= 250;
        }
      // ent_sh (#371): a plume whose cloud (from its root's cloud base to its top) is shallower than sh_dp is a shallow cumulus, and those entrain
      // more: the IFS takes twice its deep rate for them (Bechtold et al. 2014), BOMEX's LES ~2e-3 /m (Siebesma & Cuijpers 1995), ~4 times the
      // deep rate in the trade cloud layer. At the deep rate the plume was ~1 K too buoyant in BOMEX's sounding and the closure warmed the cloud
      // layer 2-3 K toward its profile (#370). Classified by its first ascent, as the IFS's by its test parcel's cloud depth (200 hPa); in the
      // hybrid zone, a plume stopping in it and the extra entrainment in its layers only (taken through a 526 hPa transition layer in a cold
      // column at 61 S, the plume's mass grew ~e^15 and its vapor's books overflowed)
      if (P.ent_sh > 0 && !(P.sort_b > 0) && kd >= 0 && pcb_ - ptd_ < P.sh_dp && (P.hyb_n <= 0 || kd >= KZ(P, L))) {
        P.ent_m = P.ent_sh;
#ifdef SHLAT
        P.stab_edge = stab_;
#endif
#ifdef VAPDIAG
        for (int k = 0; k < 3 * LMAX; k++) tpo_[k] = 0;
        plume_ascent(bot, mu, th, th0d, q0d, pi_, P, A, kd, thp, qc, q, qx, lt, &G, &FZ, false, &ptd_, Gl, P.det_l > 0 ? Dl_ : (real*)0, tpo_, P.sort_b > 0 ? Fs_ : (real*)0, P.lat_pl > 0 ? Tq_ : (real*)0, P.c0_pl > 0 ? &rpo_ : (real*)0);
        if (dgo && mb == nmb - 1) for (int k = 0; k < L; k++) { dgo[(size_t)(48 * L + 46 + k) * N + i] = tpo_[k]; dgo[(size_t)(49 * L + 46 + k) * N + i] = tpo_[LMAX + k]; dgo[(size_t)(50 * L + 46 + k) * N + i] = tpo_[2 * LMAX + k]; }
        if (dgo && mb == nmb - 1) { dgo[(size_t)(48 * L + 40) * N + i] = kd; dgo[(size_t)(48 * L + 41) * N + i] = thp; dgo[(size_t)(48 * L + 42) * N + i] = A; dgo[(size_t)(48 * L + 43) * N + i] = ptd_; }
#else
        plume_ascent(bot, mu, th, th0d, q0d, pi_, P, A, kd, thp, qc, q, qx, lt, &G, &FZ, false, &ptd_, Gl, P.det_l > 0 ? Dl_ : (real*)0, P.sort_b > 0 ? Fs_ : (real*)0, P.lat_pl > 0 ? Tq_ : (real*)0, P.c0_pl > 0 ? &rpo_ : (real*)0);
#endif
        P.ent_m = 1;
        xs = 0;
        for (int k = 0; k <= bot; k++) xs += qx[k];
      }
#ifdef SHLAT
      P.stab_edge = stab_;
#endif
      // deep_dp (H3, #362): the deep plume is deep, its cloud (from where its root saturates, lifted dry, to its top) at least deep_dp, as the IFS
      // calls an updraft deep only over 200 hPa of cloud (Bechtold et al. 2008); a shallower one is left to the shallow plume. Without it 77% of
      // the hybrid deep plume's mass stopped within ~50 hPa of cloud base at NCEP's state (#361), by the closure's A / rise of near-neutral stops
      if (P.deep_dp > 0 && kd >= 0 && A > 0) {
        real pc_ = pi_;
        for (int s_ = 0; s_ < 200; s_++) {
          const real T_ = th0d * FPOW(pc_ / P.p0, P.kappa);
          if (T_ < 160 || q0d >= (real)qsat_a((fast)T_, (fast)pc_, P.ice_air)) break;
          pc_ -= 500;
        }
        // (#517) with ent_sh (#371) the shallower plume is not dropped but goes on as a shallow cumulus, with the shallow entrainment its
        // first ascent took (the IFS's shallow scheme for the updrafts its deep test rejects; Bechtold et al. 2008, 2014): without it
        // the hybrid zone had no shallow convection at all, and the mid-latitudes' cloud had been the deep plume's detrained water
        if (pc_ - ptd_ < P.deep_dp && !(P.ent_sh > 0)) A = 0;
        shal_ = pc_ - ptd_ < P.deep_dp && P.ent_sh > 0;
      }
      int kr = bot;
      if (P.hyb_n > 0) {
        kr = ksb > kd + 1 ? ksb : kd + 1;
        if (kr > bot) kr = bot;
        real ms = 0;
        for (int k = kr; k <= bot; k++) ms += fmax((real)0, mu[k] - P.floor_);
        for (int k = kr; k <= bot; k++) wsb[k] = ms > 0 ? fmax((real)0, mu[k] - P.floor_) / ms : (k == bot ? (real)1 : (real)0);
        msub = ms;
      }
      if (mb < 0 && !(kd >= 0 && A > 0)) { mcs_ = 0; mc = mc0_; continue; }
      if (kd >= 0 && (A > 0 || mcs_ > 0)) {
        const real rise = thp - tstar(bot - 1, L, P);
        mc = fmin(A / (rise > 1 ? rise : (real)1), msub) * OMEXP(dt / P.tau_conv);
#ifdef CAPDIAG
        // (#465, diagnostic, compiled only when on: the closure's two arms, the buoyancy's A / rise and the subcloud mass it may take, kg/m^2)
        if (dgo && mb == nmb - 1) { dgo[(size_t)(58 * L) * N + i] = A / (rise > 1 ? rise : (real)1); dgo[(size_t)(58 * L + 1) * N + i] = msub; }
#endif
        // cb_grant (#379): in the hybrid zone, a plume that reaches its cloud carries at least Grant (2001)'s cloud-base mass flux rho a w*,
        // a = cb_grant, w* the surface's buoyancy flux through the whole subcloud layer (surface to the root's cloud base): the trade cumulus
        // layer is near neutral, so the buoyancy's relaxation moved ~0.0015 kg/m2/s into BOMEX's clouds against LES's ~0.03 (#379); the
        // boundary layer's equilibrium sets shallow cumulus' mass flux (the IFS's shallow closure: Bechtold et al. 2014)
        if (P.cb_grant > 0 && P.hyb_n > 0 && ws_r > 0 && rho_r > 0 && ptd_ < pcb_ && pcb_ < ps) {
          const real hb_ = (real)AIR_RD * Tsa / P.grav * log(ps / fmax(ps - P.grav * mu[bot], (real)1));
          const real zi_ = (real)AIR_RD * Tsa / P.grav * log(ps / pcb_);
          const real wsm_ = ws_r * cbrt(fmax(zi_, hb_) / hb_);
          mc = fmax(mc, fmin(P.cb_grant * rho_r * wsm_ * dt, msub * OMEXP(dt / P.tau_conv)));
        }
        // cb_cap (#386): and at most cb_cap rho w* dt: the subcloud layer's thermals supply the cloud base no faster than its equilibrium allows
        // (Grant 2001; BOMEX's LES ~0.02-0.03 kg/m2/s, about 0.04 rho w*). Relaxing the conditionally unstable start's buoyancy over tau_conv
        // carried 0.042 kg/m2/s through 2 km in the first hour, while the LES's clouds formed with <0.005 there, and its compensating subsidence
        // warmed the 1312 m layer 1.2 K that never came back (#385)
#ifdef SHCAP
        // (#521, compiled only when on) Grant (2001)'s cap for the shallow cumulus only (shal_, #517): the subcloud layer's equilibrium sets a
        // shallow cloud's base mass flux (the UM's and the IFS's shallow closures), while a deep plume keeps its buoyancy closure (the IFS's CAPE)
        // (#597) none over a surface that does not heat the air (ws_r 0; it had been uncapped there, as DRYW's thermals are not): in a well-mixed zone
        // A / rise has a rise near 0, so the plume took the subcloud mass's whole share each step (~430 kg/m^2, 0.4 kg/m^2/s against the ~0.02 of
        // observed trade cumulus) day and night: 8% of the columns carried 65% of the globe's convective mass
        if (shal_ && P.cb_cap > 0 && P.hyb_n > 0 && rho_r > 0 && ptd_ < pcb_ && pcb_ < ps) {
#else
        if (P.cb_cap > 0 && P.hyb_n > 0 && ws_r > 0 && rho_r > 0 && ptd_ < pcb_ && pcb_ < ps) {
#endif
          const real hb_ = (real)AIR_RD * Tsa / P.grav * log(ps / fmax(ps - P.grav * mu[bot], (real)1));
          const real zi_ = (real)AIR_RD * Tsa / P.grav * log(ps / pcb_);
          mc = fmin(mc, P.cb_cap * rho_r * ws_r * cbrt(fmax(zi_, hb_) / hb_) * dt);
        }
#ifdef DRYW
        // (#476, compiled only when on) a plume that never saturates (its root's cloud base at or above its top) is the boundary layer's dry
        // thermals: they move at most DRYW rho w* dt across the zone (an updraft area ~0.1 at w*'s speed, the dry convective boundary layer's
        // mass flux in EDMF schemes; w* scaled to the plume's top as cb_cap's), none where the surface does not heat the air. Uncapped, a
        // well-mixed neutral zone's thermal excess moved 22% of the zone a step (~600 kg/m^2) into the layer above, over snow at 65 N in March
        if (P.hyb_n > 0 && !(ptd_ < pcb_)) {
          const real hb_ = (real)AIR_RD * Tsa / P.grav * log(ps / fmax(ps - P.grav * mu[bot], (real)1));
          const real zi_ = (real)AIR_RD * Tsa / P.grav * log(ps / fmax(ptd_, (real)1));
          mc = fmin(mc, (real)DRYW * rho_r * ws_r * cbrt(fmax(zi_, hb_) / hb_) * dt);
        }
#endif
        if (mb >= 0 && mcs_ >= 0) mc = mcs_;       // (spec_sh: the shared mass, to the vapor limits below with this member's state)
        if (P.plume_root > 0 && q0 > 0 && P.hyb_n <= 0) mc = fmin(mc, mu[bot] * q[bot] / q0);   // (its moist root takes at most the layer's vapor)
        if (P.hyb_n > 0 && q0d > 0) {             // (no layer gives more vapor than it holds: its share mc w_k leaves with q_k + the excess)
          real wq = 0; for (int k = kr; k <= bot; k++) wq += wsb[k] * q[k];
          const real ex_ = fmax((real)0, q0d - wq);
          for (int k = kr; k <= bot; k++) if (wsb[k] > 0) mc = fmin(mc, mu[k] * q[k] / (wsb[k] * (q[k] + ex_)));
        }
        // the mixed boundary layer (V2-6b): plumes leave it through the clouds at its top, at most rho a w* with a their share there and w* the
        // free convection's velocity scale (Neggers, Stevens & Neelin 2006): a layer below its condensation level has no cloud to leave
        // through and deepens until it reaches it; above it, the deep convection's own closure decides
        if (P.bl_mix > 0 && P.bl_q > 0) {
          real l_, f_, d_;
          if (mixed_cloud(bot, mu, th[bot], q[bot] + (cloudy ? cl[bot] : (real)0), P, l_, f_, d_, 0, P.cu_cloud > 0, cloudy ? cl[bot] : (real)0)) {
            const real rho = ps / ((real)AIR_RD * Tsa), Bk = fmax((real)0, (H + (real)AIR_VF * P.cp * Tsa * E) / (rho * P.cp));
            const real hb = (real)AIR_RD * Tsa / P.grav * log(ps / fmax(ps - P.grav * mu[bot], (real)1));
            const real ws = cbrt(P.grav / Tsa * Bk * hb);
            mc = fmin(mc, rho * f_ * ws * dt);
          }
        }
        if (mb < 0) { mcs_ = mc; mc = mc0_; continue; }
        if (P.core > 0 || P.cong > 0) mc *= role == 1 ? P.core : role == 2 ? P.cong : 1 - P.core - P.cong;
#ifdef VAPDIAG
        if (dgo && mb == nmb - 1) dgo[(size_t)(48 * L + 45) * N + i] = mc;
#endif
        real cond_cu = 0, det_cu = 0, G_cu = 1;
        const bool cu = P.cu_dth > 0;
        if (mc > 0 && cu) {
          // (#143: through the cumulus and cloud layers, what it took in from each, the layer it stops in included)
          SNAPS(4, 7)
          plume_out(L, P, mu, th, q, pib, cloudy ? cl : (real*)0, kd, mc, th0, q0, thp, qc, Gl, qx, wxo, P.l_det, cond_cu, det_cu, G_cu);
          SNAPS(5, 7)
        }
        if (mc > 0) {
          const real mkd0_ = mu[kd];                 // (shed_pl, #380: the top layer's mass before the plume arrives)
          // what it took in through the cloud layer (ent_cloud) rises with it to kd; a plume stopping in that layer only mixes there
          if (!(kd < bot - 1)) G = 1;
          // ent_lay (#431): the air the plume took in on its way comes from the layers it took it in from (Gl, per kg of its base mass, as
          // plume_out's, #143), not all from the layer above its root: taken from 946 hPa, the zone's top-of-mixed-layer air fed every plume's
          // growth while 925-600 hPa, which the plume entrained, was never drawn on (#430). Its base mass at most what each layer can give
          const bool lay_ = P.ent_lay > 0 && !cu && kd < bot - 1 && G > 1;
          real qin_ = 0, gm_ = 0;
          if (lay_) {
            for (int k = kd; k < bot; k++)
              if (Gl[k] > 0) mc = fmin(mc, fmax((real)0, mu[k] - P.floor_) / (Gl[k] + (P.hyb_n > 0 && kr <= k ? wsb[k] : (real)0)));
            G = 1;
            for (int k = kd; k < bot; k++) { G += Gl[k]; qin_ += Gl[k] * q[k]; }
            for (int k = kd + 1; k < bot; k++) gm_ += mc * Gl[k];
          }
          // (#357: in the hybrid zone the layer it takes in from may also be one of its root's; what the root draws from it is left there)
          const real me = cu ? mc * (G_cu - 1) : lay_ ? (real)0 : fmin(mc * (G - 1), fmax((real)0, mu[bot - 1] - P.floor_ - (P.hyb_n > 0 && kr <= bot - 1 ? mc * wsb[bot - 1] : (real)0))), qe = bot >= 1 ? q[bot - 1] : (real)0, the = bot >= 1 ? th[bot - 1] : (real)0;
          G = cu ? G_cu : lay_ ? G : 1 + me / mc;
          // the plume keeps l_det of its condensate and leaves it as cloud; the rest rains inside it (per kg leaving the bottom layer)
          const real cond_ = cu ? cond_cu : lay_ ? q0d + qin_ - G * qc - xs : q0d + (G - 1) * qe - G * qc - xs;
          const real cond = cu ? cond_cu : fmax((real)0, cond_);
          real det = cu ? det_cu : cloudy ? fmin(cond, P.l_det * G) : (real)0;
          // cu_norain (#369): a cloud shallower than cu_norain rains none of its condensate: it leaves with the air, as cloud (trade cumulus
          // ~1.5 km deep hardly rain: BOMEX's are non-precipitating, Siebesma et al. 2003; Tiedtke 1989 forms rain only in clouds deeper than
          // ~150 hPa over the sea)
          if (P.cu_norain > 0 && !cu && cloudy && pcb_ - ptd_ < P.cu_norain) det = cond;
          if (P.c0_pl > 0 && !cu && cloudy) det = fmax((real)0, cond - rpo_);   // (c0_pl, #399: what did not rain on the way leaves as cloud)
#ifdef SHNORAIN
          // (#519, compiled only when on) cu_norain over c0_pl too: a shallow cloud rains none of what it condensed on the way (with c0_pl the
          // line above had set the rain on the way regardless)
          if (P.cu_norain > 0 && !cu && cloudy && pcb_ - ptd_ < P.cu_norain) det = cond;
#endif
          // anv (#332): a share of what would rain leaves the plume's top as anvil cloud (the convective region's condensate carried into
          // the stratiform region: Gamache & Houze 1983; Houze 1997); it falls out of the layer's cloud as the stratiform rain, or evaporates
          if (P.anv > 0 && cloudy && cond > det) det += P.anv * (cond - det);
          if (flash) flash[i] += storm_flashes(mc / dt, lt, P);
          // det_l (#330): the air the plume detrains on its way (the IFS's turbulent detrainment, delta 0.75e-4 /m, #139) leaves with its
          // condensate, l_det per kg as at its top (as the IFS's updraft's detrained cloud water, D l_u: Tiedtke 1993), as cloud in the layer it
          // crosses, out of what would rain (at most that): congestus and deep towers moisten the middle troposphere by their detrained
          // condensate's evaporation; the vapor of that air was its already (qa)
          real dmid = 0;
          if (P.det_l > 0 && cloudy && mc > 0 && kd < bot - 1) {
            real tot = 0;
            for (int k = kd + 1; k < bot; k++) tot += Dl_[k];
            const real lq = tot > 0 ? fmin(P.l_det, fmax((real)0, cond - det) / tot) : (real)0;
            for (int k = kd + 1; k < bot && lq > 0; k++) {
              const real d_ = mc * Dl_[k] * lq;
              if (!(d_ > 0)) continue;
              cl[k] += d_ / mu[k];
              dmid += d_;
              det_evap(k, d_, mc * Dl_[k], mu, th, q, cl, pib, P);   // (det_ev, #423)
              cloud_adjust(k, mu, th, q, cl, pib, dt, P);
            }
          }
          R += mc * (cond - det) - dmid;
          Rc = mc * (cond - det) - dmid;
          if (!cu) {
          // (what the mixing took or gave in vapor, and any surplus were it to give more than it condensed; its heat falls to the receiving layer in move_mass)
          const real qarr = qc + (cond_ - cond) / G;
          // (the vapor its mixing gave each layer was part of what it lifted: the column's energy is kept from before it is shared out, the
          // residual into the receiving layer, so its latent energy is not counted again there; V2-6b)
          const real Ec = column_energy(L, mu, pib, th, q, P);
          real tk_[LMAX], qk_[LMAX];
          if (lay_) for (int k = 0; k < bot; k++) { tk_[k] = th[k]; qk_[k] = q[k]; }
          for (int k = 0; k < bot; k++) q[k] = fmax((real)0, q[k] + mc * qx[k] / mu[k]);
          SNAPS(4, 7)
          if (P.hyb_n > 0 && kr < bot) {
            // (#357) from each subcloud layer below the one it stops in its share, at its own theta and vapor plus the excess (the vapor
            // leaving is the root's q0d per kg; its theta the layers' own, the difference from th0d in the column's energy fix below)
            const real exq = q0d - [&] { real a_ = 0; for (int k = kr; k <= bot; k++) a_ += wsb[k] * q[k]; return a_; }();
            real thl[LMAX], ql_[LMAX];
            for (int k = kr; k <= bot; k++) { thl[k] = th[k]; ql_[k] = q[k] + exq; }
            for (int k = kr; k <= bot; k++)
              move_mass(L, P, mu, th, q, pib, k, kd, mc * wsb[k], thl[k], thp, ql_[k], qarr, cloudy ? cl : (real*)0);
          } else
          move_mass(L, P, mu, th, q, pib, bot, kd, mc, th0d, thp, q0d, qarr, cloudy ? cl : (real*)0);
          SNAPS(5, 7)
          if (me > 0) move_mass(L, P, mu, th, q, pib, bot - 1, kd, me, the, thp, qe, qarr, cloudy ? cl : (real*)0);
          if (lay_) {
            for (int k = kd + 1; k < bot; k++)
              if (Gl[k] > 0) move_mass(L, P, mu, th, q, pib, k, kd, mc * Gl[k], tk_[k], thp, qk_[k], qarr, cloudy ? cl : (real*)0);
            if (Gl[kd] > 0) q[kd] = fmax((real)0, q[kd] + mc * Gl[kd] * (qarr - qk_[kd]) / mu[kd]);
          }
          th[kd] += (Ec - column_energy(L, mu, pib, th, q, P)) / (mu[kd] * pib[kd]);
          }
          // ice_air (#134): the frozen share of its rain leaves as snow, its freezing heat to the layer it rose into (where its heat goes);
          // falling, it melts in the first layer below whose lower edge is above freezing
          real Sc = 0;
          if (icy && cond > 0 && cond > det) {
            Sc = (mc * (cond - det) - dmid) * fmin((real)1, FZ / cond);
            th[kd] += P.Lf * Sc / (mu[kd] * pib[kd]);
            dgl[kd] += P.Lf * Sc / dt;
            for (int j = kd + 1; j <= bot && Sc > 0; j++)
              if (base_T(j, mu, th, P) > P.Tf) {
                // (#371) each layer melts at most what cools it by its base's excess over freezing; the rest falls on and melts lower down,
                // or reaches the ground as snow: a 1 hPa transition layer at the mass floor took a column's melting and fell to -145 K
                const real m_ = P.melt_cap > 0 ? fmin(Sc, mu[j] * P.cp * (base_T(j, mu, th, P) - P.Tf) / P.Lf) : Sc;
                th[j] -= P.Lf * m_ / (mu[j] * pib[j]);
                dgl[j] -= P.Lf * m_ / dt;
                Sc -= m_;
              }
          }
          if (!cu) {
            if (P.hyb_n > 0 && kr < bot) { for (int k = kr; k <= bot; k++) for (int j = kd; j < k; j++) wxo[j] += mc * wsb[k]; }
            else
            for (int j = kd; j < bot; j++) wxo[j] += mc;
            for (int j = kd; j < bot - 1; j++) wxo[j] += me;
            if (lay_) for (int k = kd + 1; k < bot; k++) for (int j = kd; j < k; j++) wxo[j] += mc * Gl[k];
          }
          cin[kd] += mc + me + gm_;
          // lat_det (#369): the plume sheds its air on the way, not only where it stops: its mass flux falls linearly in pressure from cloud base
          // to its top (the spread of cloud tops; BOMEX's LES mass flux, Siebesma et al. 2003; detrainment exceeding entrainment through the
          // cloud layer, de Rooy & Siebesma 2008). Each layer below its top in the cloud gets its share of the arrived air back down, with the
          // air's vapor and its retained condensate as vapor: the condensate evaporates there (move_mass books its latent heat into that layer),
          // and any surplus over saturation condenses again as the layer's cloud
          real shed_ = 0;
#ifdef SHLAT
          if (shal_ && P.lat_det > 0 && !cu && cloudy && kd < bot - 1 && pcb_ > ptd_ + 1) {
#else
          if (P.lat_det > 0 && !cu && cloudy && kd < bot - 1 && pcb_ > ptd_ + 1) {
#endif
            const real Mt = mc * G, lr = det / G, qa2 = qc + (cond_ - cond) / G, span = pcb_ - ptd_;
            real ms_[LMAX], ptk = 0;
            for (int k = 0; k <= kd; k++) ptk += P.grav * mu[k];
            for (int k = kd + 1; k < bot; k++) {
              const real pbk = ptk + P.grav * mu[k], ov = fmin(pbk, pcb_) - fmax(ptk, ptd_);
              ms_[k] = ov > 0 ? Mt * ov / span * fmin((real)1, P.lat_det) : (real)0;   // (#393: lat_det under 1 the share shed on the way, the rest at the top)
              ptk = pbk;
            }
            for (int k = kd + 1; k < bot; k++) {
              real m_ = fmin(ms_[k], fmax((real)0, mu[kd] - P.floor_));
              if (P.lat_pl > 0) m_ = fmin(m_, fmax((real)0, mu[kd] - mkd0_));   // (no more than the plume brought there)
              if (!(m_ > 0)) continue;
              // lat_pl (#393): the shed air is the plume's as it passed the layer's top (Tq), with its retained condensate, as shed_pl's (#380);
              // the vapor it keeps there was counted as rain above it, so that much less rains, and the column's energy closes in the top layer.
              // As the top layer's mean air (lat_det's first form, #369) BOMEX's inversion air came down into its cloud layer, warming and drying it
              if (P.lat_pl > 0 && Tq_[k] > 0) {
                const real qa_ = qa2;
                const real dw = fmin(m_ * fmax((real)0, Tq_[LMAX + k] - qa_), fmax((real)0, Rc));
                R -= dw; Rc -= dw;
                const real Ec0_ = column_energy(L, mu, pib, th, q, P);
                const real thk_ = (mu[k] * th[k] + m_ * Tq_[k]) / (mu[k] + m_);
                move_mass(L, P, mu, th, q, pib, kd, k, m_, th[kd], Tq_[k], qa_, qa_ + dw / m_, cl);
                th[k] = thk_;
                { real mp_ = 0; for (int j = kd; j <= k; j++) mp_ += mu[j] * pib[j];   // (#408: spread by mass over kd..k; in kd alone a 1-2 hPa top layer went 125 K to NaN)
                  const real dth_ = (Ec0_ - column_energy(L, mu, pib, th, q, P)) / mp_; for (int j = kd; j <= k; j++) th[j] += dth_; }
                if (cl) cl[k] += m_ * lr / mu[k];
                for (int j = kd; j < k; j++) wxo[j] -= m_;
                shed_ += m_ * lr;
                cloud_adjust(k, mu, th, q, cl, pib, dt, P);
                continue;
              }
              move_mass(L, P, mu, th, q, pib, kd, k, m_, th[kd], th[kd], q[kd], q[kd] + lr, cl);
              for (int j = kd; j < k; j++) wxo[j] -= m_;
              shed_ += m_ * lr;
              cloud_adjust(k, mu, th, q, cl, pib, dt, P);
            }
          }
          // sort_b (#377): the share of the arrived air that stopped in each layer below its top goes back down to it, as lat_det's
          if (P.sort_b > 0 && !(P.lat_det > 0) && !cu && cloudy && kd < bot - 1) {
            const real Mt = mc * G, lr = det / G;
            for (int k = kd + 1; k < bot; k++) {
              real m_ = fmin(Mt * fmax((real)0, (k + 1 < bot ? Fs_[k + 1] : (real)1) - Fs_[k]), fmax((real)0, mu[kd] - P.floor_));
              if (P.shed_pl > 0) m_ = fmin(m_, fmax((real)0, mu[kd] - mkd0_));   // (no more than the plume brought there)
              if (!(m_ > 0)) continue;
              // shed_pl (#380): the shed air never rose past its layer: it arrives as the plume's air at its own layer's top (its theta and
              // vapor) with its retained condensate. The vapor it keeps there was counted as rain above it: that much less rains. It leaves
              // the top layer as that layer's mean air (its intensive state kept), and the column's energy is closed there: the mismatch is
              // the plume air's energy against that mean's (the plume's air, not the mean, is what never rose); its vapor is the plume's as it
              // arrived (qarr), so the water is the plume's. At most what the plume brought leaves (else the top layer drained to its floor
              // and its theta went to ~10 K in a column at 35.7 S). Brought down as the top
              // layer's air into BOMEX's cloud-base layer, it warmed it +6.6 K/day and dried it 5.7 g/kg/day (#380)
              if (P.shed_pl > 0 && Fs_[LMAX + k] > 0) {
                const real qa_ = qc + (cond_ - cond) / G;   // (the plume's vapor as it arrived there)
                const real dw = fmin(m_ * fmax((real)0, Fs_[2 * LMAX + k] - qa_), fmax((real)0, Rc));
                R -= dw; Rc -= dw;
                // (the un-rained water comes back as vapor at no energy: its latent heat, released above k, leaves the top layer, which got it)
                const real Ec0_ = column_energy(L, mu, pib, th, q, P);
                const real thk_ = (mu[k] * th[k] + m_ * Fs_[LMAX + k]) / (mu[k] + m_);
                move_mass(L, P, mu, th, q, pib, kd, k, m_, th[kd], Fs_[LMAX + k], qa_, qa_ + dw / m_, cl);
                th[k] = thk_;
                { real mp_ = 0; for (int j = kd; j <= k; j++) mp_ += mu[j] * pib[j];   // (#408: spread by mass over kd..k; in kd alone a 1-2 hPa top layer went 125 K to NaN)
                  const real dth_ = (Ec0_ - column_energy(L, mu, pib, th, q, P)) / mp_; for (int j = kd; j <= k; j++) th[j] += dth_; }
                if (P.shed_pl > 1 && P.c0_pl > 0) {
                  // shed_pl 2 (#410): its condensate is what the plume carried at its layer's top (c0_pl's lc_), not the top's retained
                  // condensate (det, lr per kg): with c0_pl the plume rains on the way up, and shed at every layer with the top's ~1 g/kg
                  // the deep tropics' 860-810 hPa layers held 0.22-0.30 g/kg of liquid at cover 0.32-0.36 (#409). It never rose past its
                  // layer, so it comes from what the top detrains, and past that from the rain (the conversion above it counted it)
                  const real wl = m_ * Fs_[3 * LMAX + k], take = fmin(wl, fmax((real)0, mc * det - shed_)), fr_ = fmin(wl - take, fmax((real)0, Rc));
                  R -= fr_; Rc -= fr_; shed_ += take;
                  if (cl) cl[k] += (take + fr_) / mu[k];
                } else {
                if (cl) cl[k] += m_ * lr / mu[k];            // (its retained condensate as the layer's cloud: cloud_adjust evaporates it)
                shed_ += m_ * lr;
                }
                for (int j = kd; j < k; j++) wxo[j] -= m_;
                cloud_adjust(k, mu, th, q, cl, pib, dt, P);
                continue;
              } else
              move_mass(L, P, mu, th, q, pib, kd, k, m_, th[kd], th[kd], q[kd], q[kd] + lr, cl);
              for (int j = kd; j < k; j++) wxo[j] -= m_;
              shed_ += m_ * lr;
              cloud_adjust(k, mu, th, q, cl, pib, dt, P);
            }
          }
          if (cloudy) {
            cl[kd] += fmax((real)0, mc * det - shed_) / mu[kd];
            det_evap(kd, fmax((real)0, mc * det - shed_), mc * G, mu, th, q, cl, pib, P);   // (det_ev, #423)
            cloud_adjust(kd, mu, th, q, cl, pib, dt, P);
          } else {
            const real rt = mu[kd] * condense_k(kd, mu, th, q, pib, P);
            R += rt;
            Rc += rt;
          }
          // downdraft (V2-6b): air of the cloud layer above the bottom layer, saturated by evaporating the plume's rain, sinks into the
          // bottom layer, evaporating more as it warms on the way down: a share `downdraft` of the plume's base mass (Tiedtke 1989's 0.3),
          // as much as the rain allows
          SNAPS(6, 7)
#ifdef SHNODD
          // (#519, compiled only when on) shallow cumulus make no downdraft: the IFS computes downdrafts for its deep and mid-level
          // convection only (Tiedtke 1989; Bechtold et al. 2008). With #517's shallow plumes given the deep plume's (0.3 of the base mass,
          // from the cloud layer above cloud base) the trade seas' subcloud air was ~2 K too cold and ~3.5 g/kg too dry against NCEP's
          if (shal_) (void)0; else
#endif
          if (P.downdraft > 0 && bot >= 2 && Rc - Sc > 0) {      // (it evaporates rain, not snow)
            int s_ = bot - 1 - P.ntr;                   // (cb_dp, #308: from the cumulus layer, sinking through the cloud-base layer)
            if (P.cu_dth > 0 && bot >= 3 + P.ntr) {
              // (#142: Tiedtke's level of free sinking, the lower theta_e of the cumulus layer and the cloud layer above it)
              // (#250: the cloud layer the lowest of cl_layers holding air)
              const int kcl = cloud_k(bot, P);
              real pc = 0, te_[2];
              for (int k = 0; k < kcl; k++) pc += P.grav * mu[k];
              for (int m = 0; m < 2; m++) {
                const int k = m ? bot - 1 - P.ntr : kcl;
                const real pm = pc + (real)0.5 * P.grav * mu[k], Tk = th[k] * FPOW(pm / P.p0, P.kappa);
                te_[m] = th[k] * exp(P.Lv * q[k] / (P.cp * Tk));
                if (!m) for (int k2 = kcl; k2 < bot - 1 - P.ntr; k2++) pc += P.grav * mu[k2];
              }
              if (te_[0] < te_[1]) s_ = kcl;
            }
            // dd_lfs (#432): Tiedtke (1989) and the IFS start the downdraft at the level of free sinking, the plume's layer of least theta_e
            // (in the tropics ~600-700 hPa), not the layer above cloud base: its air is the driest the plume passes, and sinking it dries
            // the boundary layer and takes 925-600 hPa's excess vapor down where the surface's exchange can rain it out
            if (P.dd_lfs > 0 && kd < bot - 1 - P.ntr) {
              real pc = 0, tmin = (real)1e30;
              for (int k = 0; k < kd; k++) pc += P.grav * mu[k];
              for (int k = kd; k <= bot - 1 - P.ntr; k++) {
                const real pm = pc + (real)0.5 * P.grav * mu[k];
                pc += P.grav * mu[k];
                if (pm < P.dd_lfs || !(mu[k] > P.floor_)) continue;
                const real Tk = th[k] * FPOW(pm / P.p0, P.kappa), te = th[k] * exp(P.Lv * q[k] / (P.cp * Tk));
                if (te < tmin) { tmin = te; s_ = k; }
              }
            }
            real pt_ = 0;
            for (int k = 0; k < s_; k++) pt_ += P.grav * mu[k];
            const real p1 = pt_ + (real)0.5 * P.grav * mu[s_], p2 = pt_ + P.grav * ([&] { real m_ = mu[s_]; for (int k2 = s_ + 1; k2 <= bot; k2++) m_ += mu[k2]; return m_; })();
            real thd_ = th[s_], qd_ = q[s_];
            for (int j = 0; j <= 4; j++) wet_bulb(thd_, qd_, p1 + (p2 - p1) * j / 4, P);
            const real ev = qd_ - q[s_];
            real md = fmin(P.downdraft * mc, fmax((real)0, mu[s_] - P.floor_));
            if (ev > 0) md = fmin(md, (Rc - Sc) / ev);
            if (md > 0 && thd_ < th[s_]) {
              move_mass(L, P, mu, th, q, pib, s_, bot, md, th[s_], thd_, q[s_], qd_, cloudy ? cl : (real*)0);
              for (int j = s_; j < bot; j++) wxo[j] -= md;
#ifdef CMT
              for (int j = s_; j < bot; j++) wcm[j] -= md;
#endif
              const real e_ = md * fmax((real)0, ev);
              R -= e_;
              Rc -= e_;
              dgl[bot] -= P.Lv * e_ / dt;
            }
          }
          S += Sc;
          Scg = Sc;
        } else mc = 0;
      }
      mc += mc0_; Rc += Rc0_; Scg += Scg0_;
     }
     P.ent_sc = 1;
    } else {
    parcel(th0, q0, pi_, P, thp, qc);
    const real d = thp - tstar(bot - 1, L, P);
    if (d > 0) {
      const real dp = 500;
      parcel(th0, q0, pi_ + dp, P, thp2, qc2);
      const real slope = (thp - thp2) / dp;                     // > 0: the buoyancy falls as the interface lowers
      const real maxup = mu[bot] - P.floor_;
      const real want = slope > 0 ? d / slope / P.grav : maxup;
      mc = fmin(want, maxup) * OMEXP(dt / P.tau_conv);
      if (mc > 0) {
        int kd = bot - 1;                                       // the layer it detrains into
        real pj = pi_;
        while (kd > 0) {                                        // buoyant at the next interface up too?
          pj -= P.grav * mu[kd];
          real t2, q2;
          parcel(th0, q0, pj, P, t2, q2);
          if (!(t2 > tstar(kd - 1, L, P))) break;
          thp = t2; qc = q2; kd--;
        }
        R += mc * (q0 - qc);
        Rc = mc * (q0 - qc);
        move_mass(L, P, mu, th, q, pib, bot, kd, mc, th0, thp, q0, qc);
        for (int j = kd; j < bot; j++) wxo[j] += mc;            // it crosses every interface on its way
        cin[kd] += mc;
        // what the arriving air brings beyond the receiving layer's saturation rains at once
        const real rt = mu[kd] * condense_k(kd, mu, th, q, pib, P);
        R += rt;
        Rc += rt;
      } else mc = 0;
    }
    }
    // shallow (#140): the IFS's shallow plume (Bechtold, ECMWF lecture notes 3.2, 3.5): a second plume from the same root, entraining twice the
    // deep one's (a cloud radius of ~50 m), that stops in the cloud layer and leaves its air there, as the spread of plume tops does (a single
    // deep plume sheds its air only where it stops, so it carried the cloud layer's vapor up); its base mass flux by Grant (2001)'s
    // equilibrium closure rho a w*, a = shallow (0.03), w* from the surface's buoyancy flux through the mixed layer. Its condensate leaves
    // as the deep plume's: l_det as cloud, the rest rains (and evaporates below its base with the deep plume's)
    SNAP(7)
    if (P.shallow > 0 && P.plume_deep > 0 && bot >= 2 && ex_r >= 0 && ws_r > 0 && !(P.cb_grant > 0 && P.hyb_n > 0)) {   // (#379: its mass the deep plume's)
      real pis = 0;
      for (int k = 0; k < bot; k++) pis += P.grav * mu[k];
      const real ths0 = th[bot];
      real qs0 = edge_q(bot, false, mu, th, q, 0, P);
      qs0 += fmin(ex_r, fmax((real)0, qss_r - qs0));
      real As, Gs = 1, FZs = 0, thps, qcs, qxs[LMAX], xss = 0, pts = pis, Gls[LMAX]; int kds;
      plume_ascent(bot, mu, th, ths0, qs0, pis, P, As, kds, thps, qcs, q, qxs, 0, &Gs, &FZs, true, &pts, Gls);
      for (int k = 0; k <= bot; k++) xss += qxs[k];
      // (cu_plume, #347: where it stopped, for the next step's cumulus top: its theta at its last buoyant layer's top, or the mixed layer's if it
      // could not rise)
      if (P.cu_plume > 0 && cloudo) cloudo[(size_t)(4 * L + 3) * N + i] = As > 0 ? thps : ths0;
#ifdef VAPDIAG
      if (dgo) { dgo[(size_t)(25 * L - 2) * N + i] = (kds == bot - 1 || (P.cu_dth > 0 && kds >= cloud_k(bot, P) && kds <= bot - 2)) && As > 0; dgo[(size_t)(25 * L - 1) * N + i] = Gs; dgo[(size_t)(25 * L) * N + i] = 0; dgo[(size_t)(25 * L + 1) * N + i] = (pis - pts) / 100; }
#endif
      if (P.cu_dth > 0) {
        // (#143: through the cumulus layer and into the cloud layer above it, stopping in either; what it took in from each, as the deep plume's)
        if (kds >= cloud_k(bot, P) && kds <= bot - 1 && As > 0) {   // (#250: the cloud layer found)
          real ms = P.shallow * rho_r * ws_r * dt, cond, det, Gx;
          // (buoy_v, #145: cumulus only through the cloud at the mixed layer's top, its share there at most, as the deep plume's (Neggers,
          // Stevens & Neelin 2006): below its condensation level the mixed layer's thermals are its own growth, not cloud)
          if (P.buoy_v > 0) {
            real l_, f_, d_;
            ms = mixed_cloud(bot, mu, th[bot], q[bot] + (cloudy ? cl[bot] : (real)0), P, l_, f_, d_, 0, P.cu_cloud > 0, cloudy ? cl[bot] : (real)0) ? fmin(ms, rho_r * f_ * ws_r * dt) : (real)0;
          }
          if (qs0 > 0) ms = fmin(ms, mu[bot] * q[bot] / qs0);
          plume_out(L, P, mu, th, q, pib, cloudy ? cl : (real*)0, kds, ms, ths0, qs0, thps, qcs, Gls, qxs, wxo, P.l_det, cond, det, Gx);
          if (ms > 0) {
            const real rs = ms * (cond - det);
            R += rs;
            Rc += rs;
            real Ss = 0;
            if (icy && cond > det) {
              Ss = rs * fmin((real)1, FZs / cond);
              th[kds] += P.Lf * Ss / (mu[kds] * pib[kds]);
              dgl[kds] += P.Lf * Ss / dt;
              for (int j = kds + 1; j <= bot && Ss > 0; j++)
                if (base_T(j, mu, th, P) > P.Tf) {
                  const real m_ = P.melt_cap > 0 ? fmin(Ss, mu[j] * P.cp * (base_T(j, mu, th, P) - P.Tf) / P.Lf) : Ss;   // (#371, as the deep plume's)
                  th[j] -= P.Lf * m_ / (mu[j] * pib[j]);
                  dgl[j] -= P.Lf * m_ / dt;
                  Ss -= m_;
                }
              S += Ss; Scg += Ss;
            }
            cin[kds] += ms * Gx;
            if (cloudy) {
              cl[kds] += ms * det / mu[kds];
              cloud_adjust(kds, mu, th, q, cl, pib, dt, P);
            }
            mc += ms;
#ifdef VAPDIAG
            if (dgo) dgo[(size_t)(25 * L) * N + i] = ms;
#endif
          }
        }
      } else if (kds == bot - 1 && As > 0) {
        // its air taken in from the cloud layer, Gs - 1 per kg leaving the mixed layer, leaves it with the layer's vapor and comes back
        // with the plume's: at most the layer's air above its floor, and what it and the mixing take at most the layer's vapor
        const int ks = bot - 1;
        const real qe = q[ks];
        real ms = fmin(P.shallow * rho_r * ws_r * dt, mu[bot] - P.floor_);
        if (qs0 > 0) ms = fmin(ms, mu[bot] * q[bot] / qs0);
        if (Gs > 1) ms = fmin(ms, (mu[ks] - P.floor_) / (Gs - 1));
        for (int k = 0; k < bot; k++) {
          const real take = (k == ks ? (Gs - 1) * qe : (real)0) - qxs[k];
          if (take > 0) ms = fmin(ms, (real)0.5 * mu[k] * q[k] / take);
        }
        if (ms > 0) {
          const real cond_ = qs0 + (Gs - 1) * qe - Gs * qcs - xss, cond = fmax((real)0, cond_), det = cloudy ? (P.cu_norain > 0 ? cond : fmin(cond, P.l_det * Gs)) : (real)0;
          const real rs = ms * (cond - det);
          // (per kg moved: the plume's Gs kg arrive, its Gs - 1 kg of the layer's own air left)
          const real qarr = Gs * qcs + (cond_ - cond) - (Gs - 1) * qe;
          const real Ec = column_energy(L, mu, pib, th, q, P);
          for (int k = 0; k < bot; k++) q[k] = fmax((real)0, q[k] + ms * qxs[k] / mu[k]);
          move_mass(L, P, mu, th, q, pib, bot, kds, ms, ths0, thps, qs0, qarr, cloudy ? cl : (real*)0);
          th[kds] += (Ec - column_energy(L, mu, pib, th, q, P)) / (mu[kds] * pib[kds]);
          R += rs;
          Rc += rs;
          real Ss = 0;
          if (icy && cond > det) {
            Ss = rs * fmin((real)1, FZs / cond);
            th[kds] += P.Lf * Ss / (mu[kds] * pib[kds]);
            dgl[kds] += P.Lf * Ss / dt;
            if (base_T(bot, mu, th, P) > P.Tf) {
              th[bot] -= P.Lf * Ss / (mu[bot] * pib[bot]);
              dgl[bot] -= P.Lf * Ss / dt;
            } else { S += Ss; Scg += Ss; }
          }
          wxo[kds] += ms;
          cin[kds] += ms;
          if (cloudy) {
            cl[kds] += ms * det / mu[kds];
            cloud_adjust(kds, mu, th, q, cl, pib, dt, P);
          }
          mc += ms;
#ifdef VAPDIAG
          if (dgo) dgo[(size_t)(25 * L) * N + i] = ms;
#endif
        }
      }
    }
#ifdef CMT
    for (int j = 0; j + 1 < L; j++) wx[(size_t)(L + j) * N + i] = fmax((real)0, wxo[j] - wcm[j]);
#endif
    // cu_sub (#146): the air the plumes took out of the mixed layer is replaced by the cumulus layer's, sinking between the clouds (their
    // compensating subsidence at cloud base: in BOMEX the subcloud layer takes in about the cloud-base mass flux, Siebesma et al. 2003), so
    // the mixed layer stays at its condensation level and takes back the vapor the shallow plume left above it; the slice from the
    // cumulus layer's bottom edge, its theta and vapor as the mixed layer's entrainment's (#112, #119)
    if (P.cu_sub > 0 && P.bl_lcl > 0 && P.bl_mix > 0 && bot >= 2) {
      MLA()
      const int ka = bot - 1;
      const real m = fmin(fmin(mu_pre_ - mu[bot], lcl_mass() - mu[bot]), mu[ka] - P.floor_);
      if (m > 0) {
        const real e = tstar(ka, L, P), fm = fmin((real)1, m / mu[ka]);
        const bool spread = th[ka] < tstar(ka - 1, L, P) && th[ka] > e;
        real thc = spread ? e + fm * (th[ka] - e) : th[ka];
        real qx = P.edge_vap > 0 ? edge_q(ka, false, mu, th, q, m, P) : q[ka];
        // sub_mix (#213): the air sinking between the clouds into the mixed layer is the cumulus layer's, stirred by its clouds, not its
        // coldest slice at the mixed layer's own theta: so it brings the jump at cloud base, the mixed layer's warming from above
        if (P.sub_mix > 0) { thc += P.sub_mix * (th[ka] - thc); qx += P.sub_mix * (q[ka] - qx); }
        move_mass(L, P, mu, th, q, pib, ka, bot, m, thc, thc, qx, qx, cloudy ? cl : (real*)0);
        wxo[ka] -= m;
      }
      MLB(5)
    }
    // cb_dp (#308): the air touching the ground is never thinner than the night's mixed layer (mu_night, #98): over Tibet the plumes and
    // the winds thinned it to its floor under a cloud-base layer of 380 kg/m^2 at its own theta, and a pond's evaporation into its 10 kg/m^2
    // took it to 73 g/kg and 167 K. Below mu_night it takes the shortfall from the layer above (the lowest holding air), its coldest slice,
    // as its entrainment does (#112, #119, #122)
    if (P.ntr && P.bl_mix > 0 && bot >= 2 && mu[bot] < P.mu_night) {
      int kb = bot - 1;
      while (kb > 1 && !(mu[kb] > P.floor_ * (real)1.000001)) kb--;
      const real m = fmin(P.mu_night - mu[bot], mu[kb] - P.floor_);
      if (m > 0) {
        const real e = kb < bot - 1 ? fmax(tstar(kb, L, P), th[bot]) : tstar(kb, L, P), fm = fmin((real)1, m / mu[kb]);
        const bool spread = kb >= 1 && th[kb] < tstar(kb - 1, L, P) && th[kb] > e;
        const real thc = spread ? e + fm * (th[kb] - e) : th[kb];
        const real qx = P.edge_vap > 0 ? edge_q(kb, false, mu, th, q, m, P) : q[kb];
        move_mass(L, P, mu, th, q, pib, kb, bot, m, thc, thc, qx, qx, cloudy ? cl : (real*)0);
        for (int j = kb; j < bot; j++) wxo[j] -= m;
      }
    }
  }
#ifdef CLINT
  if (cloudy) rainout(1);
#endif
  SNAP(8)
  // cr_lev (#416): the plumes' rain evaporates in each layer it falls through from their top down, where the layer is above freezing, at the
  // IFS's rate on the convection's area (revap_area), as CAM's convection does (Zhang & McFarlane 1995's zm_conv_evap, every layer below
  // where the rain forms); below their base only (Tiedtke 1989), the 850-500 hPa layers had no moisture source but the plumes' detrainment,
  // and over the tropical sea and in RCE they held RH 0.3-0.6 (NCEP ~0.5-0.75, the RCE LES 0.74-0.84), the IFS rate's (1.3 - RH) diluting the
  // deep plume in its first kilometre (#415). The bottom layer keeps the block below
  if (P.cr_lev > 0 && cloudy && P.revap > 0 && Rc - Scg > 0 && L > 1) {
    int kt_ = bot;
    for (int k = 0; k < bot; k++) if (cin[k] > 0) { kt_ = k; break; }
    real Fc = (Rc - Scg) / dt, pt_ = 0, psf = 0;
    for (int k = 0; k <= bot; k++) psf += P.grav * mu[k];
    for (int k = 0; k < kt_; k++) pt_ += P.grav * mu[k];
    const real rc_ = isl ? P.revap_rhl : P.revap_rhs;
    for (int k = kt_; k < bot && Fc > 0; k++) {
      const real pm = pt_ + (real)0.5 * P.grav * mu[k];
      pt_ += P.grav * mu[k];
      if (!(base_T(k, mu, th, P) > P.Tf)) continue;
      real qs, dqs;
      layer_cap(k, mu, th[k], P, qs, dqs);
      if (!(rc_ * qs > q[k])) continue;
#ifdef ZMEVAP
      // (#598, compiled only when on: -DZMEVAP=<ke>) CAM's own rate for the plumes' rain in the layers above cloud base (zm_conv_evap, Sundqvist 1988):
      // ke (1 - q / q_s) sqrt(F) per kg of air, F the cell's mean flux. The IFS's rate (below, else) is its subcloud layer's, on 5% of the cell
      real ev = (real)ZMEVAP * fmax((real)0, 1 - q[k] / qs) * sqrt(Fc) * mu[k];
#else
      real ev = P.revap_area * (real)5.44e-4 * (rc_ * qs - q[k]) * pow(sqrt(pm / psf) / (real)5.09e-3 * Fc / P.revap_area, (real)0.577) * mu[k];
#endif
      ev = fmin(ev, fmin(Fc, (rc_ * qs - q[k]) * mu[k] / dt / (1 + P.Lv / pib[k] * dqs)));
      q[k] += ev * dt / mu[k];
      th[k] -= P.Lv * ev * dt / (mu[k] * pib[k]);
      dgl[k] -= P.Lv * ev;
      Fc -= ev;
      R -= ev * dt;
      Rc -= ev * dt;
    }
  }
  // the plumes' rain evaporates as it falls below their base through the bottom layer's clear air (#112), as the clouds' rain does
  // above (the same Kessler-type rate), but it falls on a share conv_revap of the cell (Tiedtke 1989's 0.05), so its local flux is
  // that much higher and it evaporates as sqrt(conv_revap Fc) per cell area
  // revap (#136): with the downdraft too (Tiedtke 1989 has both), at the IFS's rate (above) on the convection's area revap_area
  if (cloudy && (P.revap > 0 ? Rc - Scg > 0 : P.conv_revap > 0 && !(P.downdraft > 0) && Rc > 0) && L > 1) {   // (else the downdraft evaporates it instead)
    real qs, dqs;
    layer_cap(bot, mu, th[bot], P, qs, dqs);
    const real rc_ = P.revap > 0 ? (isl ? P.revap_rhl : P.revap_rhs) : (real)1;
    if (rc_ * qs > q[bot]) {
      real ev;
      if (P.revap > 0) {
        const real Fc = (Rc - Scg) / dt;
        real pt_ = 0;
        for (int k = 0; k < bot; k++) pt_ += P.grav * mu[k];
        const real pm = pt_ + (real)0.5 * P.grav * mu[bot], psf = pt_ + P.grav * mu[bot];
        ev = P.revap_area * (real)5.44e-4 * (rc_ * qs - q[bot]) * pow(sqrt(pm / psf) / (real)5.09e-3 * Fc / P.revap_area, (real)0.577) * mu[bot];
        ev = fmin(ev, fmin(Fc, (rc_ * qs - q[bot]) * mu[bot] / dt / (1 + P.Lv / pib[bot] * dqs)));
      } else {
        const real Fc = Rc / dt;
        ev = P.k_revap * (1 - q[bot] / qs) * sqrt(P.conv_revap * Fc) * mu[bot];
        ev = fmin(ev, fmin(Fc, (qs - q[bot]) * mu[bot] / dt / (1 + P.Lv / pib[bot] * dqs)));
      }
      q[bot] += ev * dt / mu[bot];
      th[bot] -= P.Lv * ev * dt / (mu[bot] * pib[bot]);
      dgl[bot] -= P.Lv * ev;
      R -= ev * dt;
      Rc -= ev * dt;
    }
  }
  SNAP(9)
  if (conv) conv[i] = mc;
#ifdef HYBUP
  hyb_up(L, P, mu, th, q, pib, wxo, cloudy ? cl : (real*)0);
#endif
  for (int j = 0; j + 1 < L; j++) wx[(size_t)j * N + i] = wxo[j];
#ifdef GASX
  if (xfer) for (int g = 0; g < GASN; g++) for (int k = 0; k < L; k++) xfer[((size_t)g * L + k) * N + i] = xfl[g * LMAX + k];
#endif
  rain[i] = R / dt;
  // ice_air (#134): snow (S of R) carries its freezing heat already given to the air: on frozen ground it lies as it is; on ground above
  // freezing, and into the sea, it melts with the surface's heat
  if (!isl && S > 0) {
    if (ssn && skin && tsk < P.Tf) { m_ice += S; ice[i] = m_ice; snow[i] += S; }   // (#439) on cold sea ice it lies (its freezing heat is the air's already)
    else { Ts[i] -= P.Lf * S / Cw; if (qocean) qocean[i] -= P.Lf * S / dt; }   // (in the mixed layer's forcing too)
  }
  if (isl) {
    pw += ice0 - m_ice;                                         // the ice's melt, from the snow first
    // (cb_dp, #308: with the cloud-base layer the mixed layer over high ground can be a few hPa thin: a pond of 6.7 kg/m^2 freezing at once
    // on the Karakoram's ice heated its 22 kg/m^2 by 92 K. Decision #100's air touching the ground, the column's bottom mu_bl, takes it)
    real wfz[LMAX], mfz = 0;
    { real need = P.ntr ? fmax(mb, P.mu_bl) : mb; for (int k = bot; k >= 0; k--) { const real m_ = P.ntr ? fmin(mu[k], need) : wbl[k]; wfz[k] = m_; need -= m_; mfz += m_; } }
    real sn = snow[i] - (ice0 - m_ice);
    if (skin) {                                                 // ice covers the ground: the skin decides, and the air takes the freezing's heat (#87)
      if (tsk < P.Tf) {
        // rain and snow freeze as they land; a pond only as fast as the surface can lose the heat, to the cold ice, the cold air and the sky
        // (overnight, in the sun it does not), the rest stays liquid and runs on.
        // The heat goes into the air touching the ground, not into however thin a bottom layer (#87; decision #100)
        const real room = (P.k_ice / dice * (P.Tf - tsk) + hs * fmax((real)0, P.Tf - Tsa) + fmax((real)0, P.eps_s * P.sigma * P.Tf * P.Tf * P.Tf * P.Tf - ldown - swS)) * dt / P.Lf
                         + (sn > 0 && !fon ? (real)10.0 / 3600 * dt : (real)0);   // and into snow (without firn, #160): meltwater soaks into firn, cold from the winter, at up to 10 mm/h (a stand-in until the firn has a temperature)
        const real mp = fmin(pw > 0 ? pw : (real)0, room), m = R + mp;
        m_ice += m;
        sn = (sn > 0 ? sn : (real)0) + R;
        pw -= mp;
        for (int k = 0; k <= bot; k++) th[k] += P.Lf * (m - S) * (wfz[k] / mfz) / (mu[k] * pib[k]);
      } else {
        pw += R;
        for (int k = 0; k <= bot; k++) th[k] -= P.Lf * S * (wfz[k] / mfz) / (mu[k] * pib[k]);   // (melting on the thawing ice: from the air touching it)
      }
      if (fon && pw > 0 && Tfn < P.Tf) {                        // (#160) melt and rain soak into the cold firn and refreeze, warming it toward freezing
        const real mr = fmin(pw, Cf * (P.Tf - Tfn) / P.Lf);
        pw -= mr;
        m_ice += mr;
        sn = (sn > 0 ? sn : (real)0) + mr;
        Tfn += P.Lf * mr / Cf;
      }
    } else if (Ts[i] < P.Tf) {                                  // snow: its freezing warms the ground (rain's; snow froze aloft)
      m_ice += R;
      sn = (sn > 0 ? sn : (real)0) + R;
      Ts[i] += P.Lf * (R - S) / Cw;
    } else { pw += R; Ts[i] -= P.Lf * S / Cw; }
    if (!skin && Ts[i] < P.Tf && pw > 0) {                      // the pond freezes, warming the ground up to freezing
      const real room = (P.Tf - Ts[i]) * Cw / P.Lf, m = pw < room ? pw : room;
      pw -= m;
      m_ice += m;
      Ts[i] += P.Lf * m / Cw;
    }
    ice[i] = m_ice;
    snow[i] = fmax((real)0, fmin(sn, m_ice));                   // the ice's flow may have taken what it lay on
    if (!skin && Ts[i] >= P.Tf) {                               // soaking in; frozen or ice-covered ground takes none
      const real room = P.k_inf * dt * (1 - wet / soilcap[i]);
      const real m = pw < room ? pw : room;
      if (m > 0) { pw -= m; wet += m; }
    }
    if (wet > soilcap[i]) { pw += wet - soilcap[i]; wet = soilcap[i]; }   // a spring
    soil[i] = wet;
    pond[i] = pw;
  }
  if (dgo) {
    int r = 0;
    for (int k = 0; k < L; k++) dgo[(size_t)(r++) * N + i] = Q[k];
    for (int k = 0; k < L; k++) dgo[(size_t)(r++) * N + i] = dgl[k];
    for (int j = 0; j + 1 < L; j++) { dgo[(size_t)(r++) * N + i] = gross[2 * j]; dgo[(size_t)(r++) * N + i] = gross[2 * j + 1]; }
    for (int k = 0; k < L; k++) dgo[(size_t)(r++) * N + i] = cin[k];
  }
  if (rainp) { rainp[i] = Rk[0] / dt; rainp[(size_t)N + i] = Rk[1] / dt; rainp[(size_t)2 * N + i] = Rc / dt; rainp[(size_t)3 * N + i] = S / dt; }

  // A layer emptied to its floor keeps a theta within its edges (V2-6b): its theta's jump enters the Montgomery potential of every layer
  // above at full weight whatever its mass, so a scrap of 10 kg/m^2 at 3,700 K drove the winds to 10^54 m/s over the Australian desert.
  // Its heat beyond the edge goes to the nearest layer with mass, the column's energy unchanged.
  // A layer emptied to its floor (V2-6b; V2-7 #237, every world's since #241), from the bottom up: a bottom layer at its floor no warmer than the nearest layer with mass above it (a
  // sliver at the ground's temperature under a few Pa is ~1,200-3,800 K); a layer above at its floor within its edges and no colder than
  // the layer below it. Over Tharsis by day the mixed layer takes in the whole column, 80 of 83 kg/m^2 at 1,075 K, and the layers it took,
  // held within their own edges, sat 950 K over it: cold scraps over warm air entered the neighbours' Montgomery potentials at full weight
  // and the winds rose from 150 to over 1,000 m/s in 30 steps. Each scrap's heat beyond goes to the nearest layer with mass
  // (V2-6b's rule kept each scrap within its own edges alone: a scrap of 10 kg/m^2 at 3,700 K drove the winds to 10^54 m/s over the
  // Australian desert; this one also keeps the edges.)
  if (P.bl_mix > 0) {
    auto give = [&](int k, real tn) {
      int n = -1;
      for (int j = k + 1; j < L && n < 0; j++) if (mu[j] > 2 * P.floor_) n = j;
      for (int j = k - 1; j >= 0 && n < 0; j--) if (mu[j] > 2 * P.floor_) n = j;
      if (n < 0) return;
      th[n] += mu[k] * pib[k] * (th[k] - tn) / (mu[n] * pib[n]);
      th[k] = tn;
    };
    if (mu[bot] <= 2 * P.floor_) {
      int n = -1;
      for (int j = bot - 1; j >= 0 && n < 0; j--) if (mu[j] > 2 * P.floor_) n = j;
      if (n >= 0 && th[bot] > th[n]) give(bot, th[n]);
    }
    for (int k = bot - 1; k >= 0; k--) {
      if (mu[k] > 2 * P.floor_) continue;
      // (the top layer has no upper edge: a scrap there at its lower edge or the layer below's theta; radiation alone heated one to 4,443 K
      // over a Tharsis column whose air was all in its bottom layer, its neighbours' ~2,200 K, and its edges' winds to 527 m/s)
      real lo = tstar(k, L, P), hi = k ? tstar(k - 1, L, P) : lo;
      if (th[k + 1] > lo) { lo = th[k + 1]; hi = fmax(hi, lo); }
      const real tn = fmin(fmax(th[k], lo), hi);
      if (tn != th[k]) give(k, tn);
    }
  }
  const real E1 = column_energy(L, mu, pib, th, q, P) + Cw * Ts[i] - P.Lf * m_ice + Cf * (Tfn - P.Tf) + ef * m_fr;
  if (Cf > 0) firn[i] = Tfn;
  if (fro) { frost[i] = m_fr; for (int k = 0; k < L; k++) co2x[(size_t)k * N + i] = dmx[k]; }
  for (int k = 0; k < L; k++) { theta[(size_t)k * N + i] = th[k]; if (moist) qv[(size_t)k * N + i] = q[k]; if (cloudy) cloudw[(size_t)k * N + i] = cl[k]; }
  stored[i] = E1 - E0;
}

// CO2 frost's moves of air (V2-7, #236): each layer gives up co2x (kg/m^2; negative: takes) with its wind, its prognostic volume M with it;
// the kinetic energy that leaves or arrives with it is booked to the layer's heat, so the column's energy, kinetic included, is exact
// (the enthalpy's own change with the masses the column kernel has already counted)
extern "C" __global__ void frost_mass(int N, int L, const real* par, const real* co2x, const real* areaCell, const int* cellEdge,
                                      const real* le, const real* de, const real* u, int E, real* h, real* M, real* theta, real* booked) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  Par P = unpack(par);
  real mu[LMAX], pb[LMAX], pib[LMAX], kin[LMAX];
  bool any = false;
  for (int k = 0; k < L; k++) {
    const real d = co2x[(size_t)k * N + i];
    any = any || d != 0;
    real ke = 0;
    if (d != 0)
      for (int m = 0; m < 6; m++) {
        const int e = cellEdge[i * 6 + m];
        if (e < 0) break;
        const real ue = u[(size_t)k * E + e];
        ke += le[e] * de[e] * (real)0.25 * ue * ue;
      }
    kin[k] = d * ke;                                             // J: the kinetic energy leaving the cell's layer
    h[(size_t)k * N + i] -= d;
    M[(size_t)k * N + i] -= d * areaCell[i];
    mu[k] = h[(size_t)k * N + i];
  }
  real b = 0;
  if (any) {
    layer_exner(L, mu, P, pb, pib);
    for (int k = 0; k < L; k++)
      if (kin[k] != 0) { theta[(size_t)k * N + i] += kin[k] / (areaCell[i] * mu[k] * pib[k]); b += kin[k]; }
  }
  booked[i] = b;                                                 // (J: the heat booked, for the ledger)
}

// The ground's drag on a world without an ocean (V2-7, #241): per cell the bulk form's rho C (|U| + gust), with the stability of the
// column's exchange (bulk_z), the air touching the ground the bottom layer's at the surface pressure (a mixed bottom layer's, bl_mix).
extern "C" __global__ void bulk_drag(int N, int L, const real* par, const real* uabs, const real* h, const real* theta, const real* Ts,
                                     real* cd) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  Par P = unpack(par);
  real mu = 0;
  for (int k = 0; k < L; k++) mu += h[(size_t)k * N + i];
  const real ps = P.grav * mu, Tsa = theta[(size_t)(L - 1) * N + i] * pow(ps / P.p0, P.kappa);
  real stab = 1;
  if (P.bulk_z > 0) {
    const real Ub = uabs[i] + P.bulk_gust, Ri = P.grav * P.bulk_z * (Tsa - Ts[i]) / (Tsa * Ub * Ub);
    stab = Ri > 0 ? 1 / (1 + 10 * Ri * (1 + 5 * Ri)) : 1 - 10 * Ri / (1 + 10 * sqrt(-Ri));
  }
  cd[i] = ps / (AIR_RD * Tsa) * P.bulk_c * stab * (uabs[i] + P.bulk_gust);
}

// The air's stress on fixed ground (V2-7, #241: a world without an ocean; the ocean's walls' form, couple_stress): the bottom layer's
// edge wind decays as exp(-c dt / m), c = rho C_D U from the edge's two cells, exact and unconditionally stable however thin the layer;
// the kinetic energy it loses goes to diss (J/m^2 per edge) for vmix_heat to return as the air's heat.
extern "C" __global__ void ground_stress(int N, int E, int L, const real* h, real* u, const int* eI, const int* eJ, const real* cd,
                                         real dt, real* diss) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= E) return;
  const int b = L - 1;
  const real ma = (real)0.5 * (h[(size_t)b * N + eI[e]] + h[(size_t)b * N + eJ[e]]);
  const real c = (real)0.5 * (cd[eI[e]] + cd[eJ[e]]);
  real* pa = u + (size_t)b * E + e;
  const real a0 = *pa, a1 = a0 * exp(-c / ma * dt);
  *pa = a1;
  diss[e] = (real)0.5 * ma * (a0 * a0 - a1 * a1);
}

// Time for the sun, advanced inside the captured tick.
extern "C" __global__ void advance_time(real* t, real dt) { t[0] += dt; }

// Wind speed at cells (the lower layer's, from the edge winds' kinetic energy), for the surface exchange.
extern "C" __global__ void cell_speed(int N, const real* u, const int* cellEdge, const real* le, const real* de,
                                      const real* areaCell, real* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  real ke = 0;
  for (int m = 0; m < 6; m++) {
    const int e = cellEdge[i * 6 + m];
    if (e < 0) break;
    ke += le[e] * de[e] * (real)0.25 * u[e] * u[e];
  }
  out[i] = sqrt(2 * ke / areaCell[i]);
}

// Wind speed at cells from Perot's reconstruction of the cell's wind from its edges' normal winds (V2-6c, #135; op: N x 6 x 2
// east and north coefficients per edge slot, orodrag.operators): the resolved wind, without the grid-scale converging and
// diverging flow that the edges' kinetic energy also counts.
extern "C" __global__ void cell_speed_perot(int N, const real* u, const int* cellEdge, const real* op, real* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  real ue = 0, un = 0;
  for (int m = 0; m < 6; m++) {
    const int e = cellEdge[i * 6 + m];
    if (e < 0) break;
    ue += op[(i * 6 + m) * 2] * u[e];
    un += op[(i * 6 + m) * 2 + 1] * u[e];
  }
  out[i] = sqrt(ue * ue + un * un);
}

// The surface layer (V2-6b, decision #114): the exchange of momentum, heat and vapor between the ground or sea and the
// bottom layer's air, rho C U per unit difference, from Monin-Obukhov's log law and stability as the bulk form of
// Louis (1979; Louis, Tiedtke & Geleyn 1981). The bottom layer is mixed, its wind and theta even above its surface layer,
// the lowest tenth of its depth: so the reference height z_r = 0.1 of its depth. Roughness: the sea's by Charnock (0.011,
// Smith 1988) with the smooth-flow term 0.11 nu/u*, its heat's and vapor's 0.40 nu/u* (Beljaars 1995); sea ice 1 mm; land
// z0_land, its heat's a tenth of that. Stability by the bulk Richardson number from the virtual temperature difference;
// the wind adds in quadrature the gusts of the free convection, 1.2 w* (Beljaars 1995), w* from the buoyancy flux through
// the layer's depth, and bulk_gust (m/s) of the mesoscale. Out: cd, ch = rho C_D U, rho C_H U (kg/m^2/s) per cell.
#ifdef MOST
// (#581, compiled only when on) the unstable surface layer by Monin & Obukhov's similarity (Dyer 1974: phi_m = (1 - 16 zeta)^-1/4,
// phi_h = (1 - 16 zeta)^-1/2; Paulson 1970's integrals; as the IFS and the bulk schemes) in place of Louis's (1979) fit in Ri, which over a
// smooth sea in light winds gives a fifth to a quarter less heat and vapor
__device__ __forceinline__ void most_psi(real z, real& m, real& h) {
  const real y = sqrt(1 - 16 * z), x = sqrt(y);
  h = 2 * log((real)0.5 * (1 + y));
  m = 2 * log((real)0.5 * (1 + x)) + log((real)0.5 * (1 + y)) - 2 * atan(x) + (real)1.5707963267948966;
}
#endif
extern "C" __global__ void surface_layer(int N, int L, const real* par, const real* uabs, const real* mu_in, const real* theta,
                                         const real* qv, const real* Ts, const real* ice, const real* land, real* cd, real* ch,
                                         const real* lc, const real* rainr) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const Par P = unpack(par);
  const int bot = L - 1;
  real ps = 0;
  for (int k = 0; k < L; k++) ps += P.grav * mu_in[(size_t)k * N + i];
  const real mb = mu_in[(size_t)bot * N + i], th = theta[(size_t)bot * N + i];
  const real Ta = th * pow(ps / P.p0, P.kappa), T0 = Ts[i];
  const real rho = ps / ((real)AIR_RD * Ta);
  const real qa = qv ? qv[(size_t)bot * N + i] : (real)0;
  const bool isl = land && land[i] > (real)0.5;
  const real q0 = qv && P.moist > 0 && !isl ? (P.q_sea > 0 ? P.q_sea : (real)1) * qsat(T0, ps) : qa;          // over land the surface's vapor is the air's (its wetness unknown here): dry buoyancy
  const real fice = qv && P.moist > 0 && ice && !isl ? fmin((real)1, ice[i] / P.rho_ice / P.ice_cover) : (real)0;
  const real depth = (real)AIR_RD * Ta / P.grav * log(ps / fmax(ps - P.grav * mb, (real)1));
#ifdef ZRFV
  // (#550) a bottom layer thinner than the surface layer: its wind and theta are its means (Nishizawa & Kitamura 2018), and a log
  // profile's mean over a depth D is its value at D / e; no higher than the surface layer's top, a tenth of a 1 km boundary layer (or
  // of a deeper bottom layer), above which the air is mixed as assumed below
  const real zr = fmax((real)10, fmin(depth * (real)0.36787944117144233, fmax((real)100, (real)0.1 * depth)));
#else
  const real zr = fmax((real)10, (real)0.1 * depth);
#endif
  const real dthv = (Ta - T0) + (real)AIR_VF * Ta * (qa - q0);              // air minus surface, virtual (K)
  const real K = 0.4, nu = 1.5e-5, b = 5, c = 5;
  real G2 = P.bulk_gust * P.bulk_gust;
#ifdef GUSTR
  // (#506) the gusts of rain's downdrafts (Redelsperger, Guichard & Mondon 2000, as CAM's and the IFS's): U_g = ln(1 + 6.69 R - 0.476 R^2)
  // m/s, R the column's rain the step before in cm/day (largest 3.2 m/s at 7 cm/day, held there beyond), added in quadrature
  if (rainr) {
    const real R = fmin(fmax(rainr[i] * (real)8640, (real)0), (real)7.03);
    const real ug = log(1 + (real)6.69 * R - (real)0.476 * R * R);
    G2 += ug * ug;
  }
#endif
  real U = sqrt(uabs[i] * uabs[i] + G2), Cd = 1e-3, Ch = 1e-3;
#ifdef MOST
  real psm = 0, psh = 0;
  for (int it = 0; it < 8; it++) {
#else
  for (int it = 0; it < 4; it++) {
#endif
    const real us = fmax(sqrt(Cd) * U, (real)1e-3);
    real z0, zh;
    if (isl) { z0 = lc ? lc[i] : P.z0_land; zh = (real)0.1 * z0; }        // (#132: the cover's)
    else {
#ifdef COARE
      // (#601, compiled only when on: -DCOARE) the sea's roughness for heat and vapor as measured (COARE 3.0, Fairall et al. 2003):
      // min(1.15e-4, 5.5e-5 Rr^-0.6) m, Rr = z0 u* / nu; (recalled: the source could not be reached to check it); the smooth surface's 0.40 nu / u* (else) falls with the wind and holds the sea's vapor back
      const real zs = (real)0.011 * us * us / P.grav + (real)0.11 * nu / us, zsh = fmin((real)1.15e-4, (real)5.5e-5 * pow(zs * us / nu, (real)-0.6));
#else
      const real zs = (real)0.011 * us * us / P.grav + (real)0.11 * nu / us, zsh = (real)0.40 * nu / us;
#endif
      z0 = (1 - fice) * zs + fice * (real)1e-3; zh = (1 - fice) * zsh + fice * (real)1e-4;
    }
    const real lm = log(zr / z0), lh = log(zr / zh);
    const real CdN = K * K / (lm * lm), ChN = K * K / (lm * lh);
    const real Ri = P.grav * zr * dthv / (Ta * U * U);
    real fm, fh;
    if (Ri > 0) { const real s = sqrt(1 + c * Ri); fm = 1 / (1 + 2 * b * Ri / s); fh = 1 / (1 + 3 * b * Ri * s); }
#ifdef MOST
    else {
      const real ze = Ri * (lm - psm) * (lm - psm) / (lh - psh);  // z_r over the Obukhov length
      real a0, a1, b0, b1;
      most_psi(ze, a0, b0); most_psi(ze * z0 / zr, a1, b1); psm = a0 - a1;
      most_psi(ze * zh / zr, a1, b1); psh = b0 - b1;
      fm = lm / (lm - psm); fh = fm * lh / (lh - psh); fm *= fm;
    }
#else
    else { const real d = 1 + 3 * b * c * CdN * sqrt(zr / z0 * -Ri); fm = 1 - 2 * b * Ri / d; fh = 1 - 3 * b * Ri / d; }
#endif
    Cd = CdN * fm; Ch = ChN * fh;
    // the buoyancy flux (m/s K) and the free convection's gusts through the layer's depth
    const real B = -Ch * U * dthv;
#ifdef MOST
    const real ws = B > 0 ? cbrt(P.grav / Ta * B * fmax(depth, (real)1000)) : (real)0;   // (the convection's depth is the mixed layer's, ~1 km (Beljaars 1995), not a thin bottom layer's)
#else
    const real ws = B > 0 ? cbrt(P.grav / Ta * B * depth) : (real)0;
#endif
    U = sqrt(uabs[i] * uabs[i] + G2 + (real)1.44 * ws * ws);
  }
  cd[i] = rho * Cd * U;
  ch[i] = rho * Ch * U;
}

// Held & Suarez (1994) forcing for two layers (decision #35): Newtonian relaxation of each layer's theta toward the
// equilibrium theta at the layer's mass-mean pressure, T_eq(p, phi) = max(200, [315 - 60 sin^2 phi - 10 ln(p/p0)
// cos^2 phi] (p/p0)^kappa), at the rate k_a + (k_s - k_a) f cos^4 phi, f the layer's mean of max(0, (sigma - 0.7)/0.3);
// k_a = 1/40 d, k_s = 1/4 d. The heating then crosses theta* like any other; the upper layer's crossing uses the
// heating at the interface (#40). hs[0..1] = k_a, k_s (1/s). stored = the column's enthalpy change (J/m^2).
extern "C" __global__ void hs_column(int N, int L, const real* par, const real* hs, const real* lat, real* mu_in, real* theta,
                                     real dt, real* wx, real* qnet, real* stored) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const Par P = unpack(par);
  real mu[LMAX], th[LMAX], q[LMAX], pb[LMAX], pib[LMAX], dth[LMAX];
  for (int k = 0; k < L; k++) { mu[k] = mu_in[(size_t)k * N + i]; th[k] = theta[(size_t)k * N + i]; q[k] = 0; }
  layer_exner(L, mu, P, pb, pib);
  real E0 = 0, Qs = 0;
  for (int k = 0; k < L; k++) E0 += mu[k] * pib[k] * th[k];
  const real s2 = sin(lat[i]) * sin(lat[i]), c2 = 1 - s2;
  const real ps = pb[L - 1];
  real pt = 0;
  for (int k = 0; k < L; k++) {
    const real pbar = p_of(pib[k], P);
#ifdef HSSTAB
    // (diagnostic variant, compiled only with -DHSSTAB=<K>: the equilibrium's static stability the same at every latitude, HSSTAB K per e-fold of
    // pressure, in place of 10 cos^2 phi: Held & Suarez's polar column is neutral, a hard case for theta layers)
    real Teq = (315 - 60 * s2 - (real)HSSTAB * log(pbar / P.p0)) * pow(pbar / P.p0, P.kappa);
#else
    real Teq = (315 - 60 * s2 - 10 * log(pbar / P.p0) * c2) * pow(pbar / P.p0, P.kappa);
#endif
    if (Teq < 200) Teq = 200;
    const real theq = Teq * P.cp / pib[k];
    const real st = pt / ps, sb = pb[k] / ps;
    const real lo = st > 0.7 ? st : (real)0.7;
    const real f = sb > 0.7 ? ((sb - 0.7) * (sb - 0.7) - (lo - 0.7) * (lo - 0.7)) / (2 * 0.3 * (sb - st)) : (real)0;
    const real kt = hs[0] + (hs[1] - hs[0]) * f * c2 * c2;
    const real d = (theq - th[k]) * (1 - exp(-kt * dt));
    dth[k] = d;
    th[k] += d;
    Qs += mu[k] * pib[k] * d / dt;
    pt = pb[k];
  }
  real dth_up = dth[0];
  if (L == 2) {
    const real pi_ = pb[0], si = pi_ / ps;
    real Ti = (315 - 60 * s2 - 10 * log(pi_ / P.p0) * c2) * pow(pi_ / P.p0, P.kappa);
    if (Ti < 200) Ti = 200;
    const real thi = Ti * pow(P.p0 / pi_, P.kappa);
    const real ki = hs[0] + (hs[1] - hs[0]) * (si > 0.7 ? (si - 0.7) / 0.3 : (real)0) * c2 * c2;
    dth_up = (thi - P.theta_star) * (1 - exp(-ki * dt));
  }
  real wxo[LMAX];
  crossing(L, P, mu, th, q, dth, dth_up, pib, wxo);
  for (int j = 0; j + 1 < L; j++) wx[(size_t)j * N + i] = wxo[j];
  real E1 = 0;
  for (int k = 0; k < L; k++) { theta[(size_t)k * N + i] = th[k]; E1 += mu[k] * pib[k] * th[k]; }
  qnet[i] = Qs;
  stored[i] = E1 - E0;
}

// ---- longwave by the k-tables (V2-6a, SPEC #109, #110): one block per column, one thread per g-point ----
// Each layer is split into NSUB sub-levels (the top layer's from the top at 0.05, 0.2, 0.5 of its depth, the others even),
// each layer isothermal at its mean temperature (#111); their vapor at the
// layer's mean relative humidity (q scaled to each sub-level's saturation); ozone from a profile in pressure, CO2, N2O,
// CH4 well mixed. Clouds: each layer's cover and water path (the column's own rules), spread through it by mass, mixed
// with the clear sky in every sub-level. Two-stream, one diffusivity angle (1/1.66), source linear in optical depth.
// radf rows (each N wide): up and down from the air's emission at the L + 1 layer edges (the surface emitting nothing),
// tr (the share of the surface's emission reaching each edge), the clear sky's top up flux and transmission.
#define NSUB 4
#define NSMAX (NSUB * LMAX)
#define NCOMP 6
__device__ __forceinline__ fast lw_through(fast I, fast tau, fast Bn, fast Bf) {
  const fast x = tau * (fast)1.66, t = (fast)FEXP(-x);
  const fast lin = x > (fast)1e-3 ? 1 - (1 - t) / x : x * ((fast)0.5 - x / 6);
  return I * t + Bf * (1 - t) + (Bn - Bf) * lin;
}
// The sub-levels' properties for lw_column and sw_column (one thread per layer of a column): per sub-level s of the
// column, sub[(s * NV + v) * N + i] for v = edge temperatures (top, bottom), table positions (log p, T), amounts (H2O,
// CO2, O3, N2O, CH4; molecules / cm^2), H2O's place between its two tables, cloud longwave optical depth and cover, air
// (molecules / cm^2), the haze's share. A layer's cloud sits in one sub-level (CLOUD_SUB: the bottom layer's middle, a
// middle layer's top, where the plumes' outflow is, the top layer's bottom), so its cover mixes once in each stream.
// and each gas's surface source (src, G x N: mole fraction times kg/m^2/s of air) into the bottom layer over dt
extern "C" __global__ void gas_src(int N, int L, int G, const real* src, const real* h, real dt, real* x) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  for (int g = 0; g < G; g++) x[((size_t)g * L + L - 1) * N + i] += src[(size_t)g * N + i] * dt / h[(size_t)(L - 1) * N + i];
}

#ifdef QPART
#define NV 16   // (#492) and the layer's relative humidity, for the vapor's split between its clear and cloudy parts
#else
#define NV 15
#endif
// (V2-7, #239) Mars's dust: its mixing ratio by pressure, the Mars Climate Database's modified Conrath profile (Forget et al. 1999;
// Montmessin et al. 2004): q ~ exp(0.007 (1 - (p0 / p)^(70 km / zmax))), p0 = 700 Pa, even below p0; the column's dust between
// pressures a and b (Pa, a < b), in its units: 4-point Gauss-Legendre in log p on 12 pieces from 1e-6 b up (the dust above, nil)
__device__ real dust_mass(real a, real b, real zmax) {
  const real GX[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526};
  const real GW[4] = {0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538};
  const real lo = log(fmax(a, b * (real)1e-6)), hi = log(b), d = (hi - lo) / 12, e = (real)70 / fmax(zmax, (real)1);
  real m = 0;
  for (int j = 0; j < 12; j++)
    for (int n = 0; n < 4; n++) {
      const real lp = lo + d * (j + (real)0.5 + (real)0.5 * GX[n]), pr = exp(lp);
      m += GW[n] * (real)0.5 * d * pr * (pr >= (real)700 ? (real)1 : exp((real)0.007 * (1 - pow((real)700 / pr, e))));
    }
  return m;
}

// (V2-7, #239) Each cell's dust at the time t (one thread per cell, in the captured tick): its column (the maps' 9.3 um absorption at
// 610 Pa, tab NB x N of 5-sol means at solar longitudes lsb, degrees, rising) between the two means around the season, times the
// surface pressure over 610 Pa, into dtau; the profile's top zmax (km) by latitude and season (Montmessin et al. 2004) into dzmax
extern "C" __global__ void dust_update(int N, int L, const real* par, const real* t, int NB, const float* tab, const real* lsb,
                                       const real* lat, const real* h, real* dtau, real* dzmax) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const Par P = unpack(par);
  real fd;
  real ls = fmod(sun_lon(t[0], P, &fd) * (real)(180 / PI_), (real)360);
  if (ls < 0) ls += 360;
  int j = NB - 1;
  for (int n = 0; n < NB; n++) if (lsb[n] > ls) { j = n - 1; break; }
  const int j1 = (j + 1) % NB, j0 = (j + NB) % NB;
  real span = lsb[j1] - lsb[j0];
  if (span <= 0) span += 360;
  real w = ls - lsb[j0];
  if (w < 0) w += 360;
  w = fmin(fmax(w / span, (real)0), (real)1);
  const real c = (real)tab[(size_t)j0 * N + i] * (1 - w) + (real)tab[(size_t)j1 * N + i] * w;
  real ps = 0;
  for (int k = 0; k < L; k++) ps += P.grav * h[(size_t)k * N + i];
  dtau[i] = c * ps / 610;
  const real sl = sin(lat[i]), sx = sin((ls - 160) * (real)(PI_ / 180)), s4 = sl * sl * sl * sl;
  dzmax[i] = fmax((real)10, 60 + 18 * sx - (32 + 18 * sx) * s4 - 8 * s4 * sl);
}

#ifdef AERO
// (#580, compiled only when on: -DAERO) an aerosol climatology in place of the uniform haze, two modes (fine, coarse) with their own spectra
// and heights (radiation.Aerosol). aer, rows x N: per shortwave band the fine mode's extinction, scattering and scattering x asymmetry, then
// the coarse one's; the coarse mode's absorption per longwave band; each mode's share below each of 20 heights over the ground; and from
// AER_F each sub-level's share of the two modes (written by lw_setup).
#define AER_SW 10
#define AER_LW 10
#define AER_H 20
#define AER_C (6 * AER_SW + AER_LW)
#define AER_F (AER_C + 2 * AER_H)
extern "C" __global__ void aero_update(int N, const real* par, const real* t, const float* tab, const real* frac, int NM, float* aer) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (i >= N) return;
  const Par P = unpack(par);
  real x = t[0] / P.year_s + (real)AERO;                           // the year's phase, AERO its value at the model's day 0
  x -= floor(x);
  int j = NM - 1;
  for (int n = 0; n < NM; n++) if (frac[n] > x) { j = n - 1; break; }
  const int j0 = (j + NM) % NM, j1 = (j0 + 1) % NM;
  real d = frac[j1] - frac[j0], w = x - frac[j0];
  if (d <= 0) d += 1;
  if (w < 0) w += 1;
  w = fmin(w / d, (real)1);
  aer[(size_t)r * N + i] = (float)((1 - w) * tab[((size_t)j0 * AER_F + r) * N + i] + w * tab[((size_t)j1 * AER_F + r) * N + i]);
}
__device__ __forceinline__ real aer_below(const float* aer, int N, int i, int m, real z) {   // mode m's share below z (m over the ground)
  const real H[AER_H + 1] = {0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 15000, 20000};
  if (!(z > 0)) return 0;
  if (z >= H[AER_H]) return 1;
  int j = 0;
  while (z > H[j + 1]) j++;
  const real a = j ? (real)aer[(size_t)(AER_C + m * AER_H + j - 1) * N + i] : (real)0, b = aer[(size_t)(AER_C + m * AER_H + j) * N + i];
  return a + (b - a) * (z - H[j]) / (H[j + 1] - H[j]);
}
#endif

__device__ __forceinline__ int cloud_sub(int k, int L) { return k == L - 1 ? 1 : (k == 0 ? NSUB - 1 : 1); }
extern "C" __global__ void lw_setup(int N, int L_in, const real* par, int NP, int NT, real lp0, real dlp, real t0, real dtt,
                                    const float* o3, int NO3, real o3lp0, real o3dlp, real co2, real n2o, real ch4, const real* gx,
                                    const real* mu_in, const real* theta, const real* qv, const real* cloudo, real hs, int tmode, float* sub,
                                    const real* dzmax
#ifdef DCORR
                                    , const float* z0ov
#endif
#ifdef AERO
                                    , float* aer
#endif
                                    ) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, k = blockIdx.y;
  if (i >= N) return;
#ifdef NL
  const int L = NL;
#else
  const int L = L_in;
#endif
  Par P = unpack(par);
  P.Lm1 = L - 1;
  #define W(s, v) sub[((size_t)(s) * NV + (v)) * N + i]
  {
    real mu[LMAX], th[LMAX], q[LMAX], pb[LMAX], pib[LMAX];
    for (int j = 0; j < L; j++) {
      mu[j] = mu_in[(size_t)j * N + i]; th[j] = theta[(size_t)j * N + i];
      q[j] = qv ? fmax(qv[(size_t)j * N + i], (real)0) : (real)0;    // (transport can leave a trace below zero)
    }
    layer_exner(L, mu, P, pb, pib);
    const real pt = k ? pb[k - 1] : (real)0, pbk = pb[k];
#ifdef DCORR
    // (#543) how far a layer's cloud lines up with the cloud of the layer above: alpha = exp(-dz / z0), dz between their middles (Hogan & Illingworth
    // 2000; as ecRad), z0 by latitude (radiation.Longwave). Kept after the sub-levels' rows
    sub[((size_t)NSUB * L * 16 + k) * N + i] = k ? (float)exp(-(real)AIR_RD * (real)0.5 * (pib[k] * th[k] + pib[k - 1] * th[k - 1]) / P.cp / P.grav
      * log((pt + pbk) / (pt + (k > 1 ? pb[k - 2] : (real)0))) / z0ov[i]) : 0.f;
#ifdef LWSLIV
    if (k > 0 && k < L - 1 && P.grav * mu[k] < (real)LWSLIV) sub[((size_t)NSUB * L * 16 + k) * N + i] *= -1;     // (passed over)
#endif
#endif
    // temperatures, each keeping the layer's mean temperature (#111; the capacity's theta spread, squeezed into a thin middle
    // layer, made an inversion whose warm top cooled the layer away): the top layer isothermal; the others, tmode 2, at the
    // standard lapse rate (T ~ p^n, n = R 6.5 K/km / g = 0.190: on AFGL columns clear-sky OLR and surface down within 4 W/m^2
    // in 3 layers), tmode 1 at uniform theta (n = kappa), tmode 0 isothermal; vapor at uniform relative humidity by uniform theta
#ifdef LWSLIV
    // (#460, compiled only when on: -DLWSLIV=<Pa>) a layer holding under LWSLIV Pa (a near-empty theta class at the floor's mass, kept at its
    // class theta) is transparent to the radiation, as massless layers are in isentropic models: the 20 layers' 265-285 K classes over the
    // tropics were 1-2 hPa sheets at ~247 K among ~280 K air, opaque in water vapor's strong bands, heating 80-180 K/day and cooling the
    // zone's top layer under them ~27 W/m^2 (its theta reassigned instead, #460's first try, went NaN within 30 days)
    const bool sliv_ = k > 0 && k < L - 1 && P.grav * mu[k] < (real)LWSLIV;
#endif
    const real Tiso = pib[k] * th[k] / P.cp;
    auto Tad = [&](real p) -> real { return th[k] * FPOW(p / P.p0, P.kappa); };
    const real nT = tmode == 1 ? P.kappa : (real)0.190;
    const real Cn = Tiso * (nT + 1) * (pbk - pt) / (pow(pbk, nT + 1) - pow(pt, nT + 1));
    auto Tof = [&](real p) -> real { return tmode == 0 || (k < P.edge_k && L >= 3) ? Tiso : Cn * FPOW(p, nT); };
    // the layer's cloud: cover and in-cloud longwave optical depth, as the column's last step had them (cloudo)
    const fast fcl = cloudo ? (fast)cloudo[(size_t)k * N + i] : (fast)0, tcl = cloudo ? (fast)cloudo[(size_t)(L + 3 + k) * N + i] : (fast)0;
    const real FT[5] = {0, 0.05, 0.2, 0.5, 1}, FE[5] = {0, 0.25, 0.5, 0.75, 1};
    fast qs[NSUB], qm = 0, uas[NSUB];
    real pe[NSUB + 1];
    for (int j = 0; j <= NSUB; j++) pe[j] = pt + (k == 0 ? FT[j] : FE[j]) * (pbk - pt);
#ifdef AERO
    {
      real zb = 0;                                                 // the layer's base over the ground, hydrostatic
      for (int j = L - 1; j > k; j--) zb += (real)AIR_RD * pib[j] * th[j] / P.cp / P.grav * log(pb[j] / pb[j - 1]);
      for (int m = 0; m < 2; m++) {
        real lo = aer_below(aer, N, i, m, zb);
        for (int j = NSUB - 1; j >= 0; j--) {
          const real hi = pe[j] > 0 ? aer_below(aer, N, i, m, zb + (real)AIR_RD * Tiso / P.grav * log(pbk / pe[j])) : (real)1;
          aer[(size_t)(AER_F + 2 * (k * NSUB + j) + m) * N + i] = (float)(hi - lo);
          lo = hi;
        }
      }
    }
#endif
    for (int j = 0; j < NSUB; j++) {
      const int s = k * NSUB + j;
      const real a = pe[j], b = pe[j + 1], pm = a > 0 ? (b - a) / log(b / a) : (real)0.5 * b;
      const real Tm = Tof((real)0.5 * (a + b));
      W(s, 0) = (float)Tof(a); W(s, 1) = (float)Tof(b);
      // (the top layer's vapor well mixed, as the stratosphere's is)
      const real Tq = Tad((real)0.5 * (a + b));
      qs[j] = (k < P.edge_k && L >= 3) || (P.bl_q > 0 && k == L - 1 && k > 0) ? (fast)1 : (Tq < 160 ? (fast)0 : qsat_a((fast)Tq, (fast)pm, P.ice_air));   // (bl_q: the bottom layer's even)
      qm += qs[j] * (fast)((b - a) / (pbk - pt));
      // table position: log pressure down from the table's top pressure, temperature up from t0
      fast x = (fast)((lp0 - log(BROADP(pm))) / dlp), y = (fast)((Tm - t0) / dtt);
      x = fminf(fmaxf(x, 0.f), (fast)(NP - 1) - 1e-4f); y = fminf(fmaxf(y, 0.f), (fast)(NT - 1) - 1e-4f);
      W(s, 2) = x; W(s, 3) = y;
      const fast ua = (fast)((b - a) / (P.grav * AIR_MKG) * 6.02214076e23 / 1e4);    // air molecules / cm^2
      fast yo = (fast)((o3lp0 - log(pm)) / o3dlp);
      yo = fminf(fmaxf(yo, 0.f), (fast)(NO3 - 1) - 1e-4f);
      const int io = (int)yo;
#ifdef O3LAT
      // (#498) ozone by latitude: the cell's own profile (NO3 x N, radiation.o3_by_lat)
      const fast xo3 = O3F(o3[(size_t)io * N + i] + (o3[(size_t)(io + 1) * N + i] - o3[(size_t)io * N + i]) * (yo - (fast)io));
#else
      const fast xo3 = O3F(o3[io] + (o3[io + 1] - o3[io]) * (yo - (fast)io));
#endif
      // (#217) the layer's own CO2, N2O and CH4 when they are carried as tracers (gx: 3 x L x N, mole fractions), else the planet's
      const real xc = gx ? gx[(size_t)k * N + i] : co2, xn = gx ? gx[(size_t)(L + k) * N + i] : n2o, xm = gx ? gx[(size_t)(2 * L + k) * N + i] : ch4;
      W(s, 5) = (float)((fast)xc * ua); W(s, 6) = (float)(xo3 * ua); W(s, 7) = (float)((fast)xn * ua); W(s, 8) = (float)((fast)xm * ua);
      W(s, 10) = 0.f; W(s, 11) = (float)fcl;
      W(s, 12) = (float)ua;
      W(s, 13) = dzmax ? (float)(dust_mass(a, b, dzmax[i]) / dust_mass(0, pb[L - 1], dzmax[i]))   // (V2-7, #239) the dust's share
                       : (float)(FPOW(b / pb[L - 1], (real)8000 / hs) - FPOW(a / pb[L - 1], (real)8000 / hs));
#ifdef AIR_CIA
      W(s, 14) = (float)((real)ua * 1e-20 * (pm / (1.380649e-23 * Tm) * 1e-6) * 1e-20);   // (#226) molecules x number density / 1e40
#else
      W(s, 14) = 0.f;
#endif
      uas[j] = ua;
    }
    // the layer's cloud sits in the sub-level holding the median of its vapor (condensate forms where the vapor is: with
    // uniform relative humidity, in the layer's warm lower part; #111)
    {
      fast cum = 0;
      int jc = NSUB - 1;
      for (int j = 0; j < NSUB; j++) {
        cum += qm > 0 ? qs[j] * (fast)((pe[j + 1] - pe[j]) / (pbk - pt)) / qm : (fast)0.25;
        if (cum >= (fast)0.5) { jc = j; break; }
      }
      if (P.bl_q > 0 && k == L - 1 && k > 0) jc = 0;   // (bl_q: the mixed layer's cloud sits at its top, under the inversion)
      W(k * NSUB + jc, 10) = (float)tcl;
    }
    for (int j = 0; j < NSUB; j++) {
      const int s = k * NSUB + j;
      const fast qj = qm > 0 ? (fast)q[k] * qs[j] / qm : (fast)q[k];
      const fast x = qj / (1 - qj) * (fast)(AIR_M / 18.01528);                          // H2O volume mixing ratio
      W(s, 4) = (float)(x * uas[j]);
      W(s, 9) = (float)(x / (fast)0.04);
#ifdef QPART
      // (#492) the layer's relative humidity (1 where the vapor is not spread by saturation: the stratosphere, an even bottom layer)
      W(s, 15) = (k < P.edge_k && L >= 3) || (P.bl_q > 0 && k == L - 1 && k > 0) || !(qm > 0) ? 1.f : (float)fmin((fast)1, (fast)q[k] / qm);
#endif
    }
#ifdef LWSLIV
    if (sliv_) for (int j = 0; j < NSUB; j++) { const int s = k * NSUB + j; for (int v = 4; v <= 14; v++) if (v != 9) W(s, v) = 0.f; }
#endif
  }
  #undef W
}

// (#422) a uniform number in [0, 1) from integers (Wang's and Jenkins' mixing): the McICA sub-columns' draws, the same on every run
__device__ __forceinline__ fast mro_u(unsigned a, unsigned b, unsigned c, unsigned d) {
  unsigned h = a * 0x9E3779B1u ^ (b + 0x7F4A7C15u) * 0x85EBCA77u ^ (c + 0x165667B1u) * 0xC2B2AE3Du ^ (d + 0x27D4EB2Fu) * 0x2545F491u;
  h = (h ^ 61u) ^ (h >> 16); h *= 9u; h ^= h >> 4; h *= 0x27d4eb2du; h ^= h >> 15;
  return (fast)(h >> 8) * (fast)(1.0 / 16777216.0);
}
extern "C" __global__ void lw_column(int N, int L_in, const real* par, int NG, const float* lk, const float* pg,
                                     int NP, int NT, int NTP, real tp0,
                                     const float* sub, const real* Ts, real* radf, const float* cia, const real* dtau, const float* dabs,
                                     const real* seps
#ifdef AERO
                                     , const float* aer, const int* gband
#endif
                                     ) {
  const int i = blockIdx.x, g = threadIdx.x;
  // (#240: seps, the surface's own emissivity per cell, reflecting the rest; #241: with lw_refl, as eps_s's, so a world's frost does not
  // switch its surface's reflection on)
  const fast refl = par[124] > 0 ? (fast)(1 - (seps ? seps[i] : par[4])) : (fast)0;   // lw_refl: the share of the longwave the surface reflects, 1 - eps_s (PAR_ORDER 124, 4)
#ifdef NL
  const int L = NL;
#else
  const int L = L_in;
#endif
  __shared__ fast su[NSMAX][NCOMP - 1], sfh[NSMAX], sfp[NSMAX], sft[NSMAX], sTt[NSMAX], sTb[NSMAX], stc[NSMAX], sfc[NSMAX], scia[NSMAX];
  __shared__ int sip[NSMAX], sit[NSMAX];
  // per g-point (32-bit, NG <= 144), summed in 64-bit: rows x 144 floats of dynamic shared memory, the launch's (past 48 KB from nine
  // layers, #250: opted in by radiation.LongwaveK)
  extern __shared__ float red_[];
  float (*red)[144] = reinterpret_cast<float (*)[144]>(red_);
  __shared__ real sums[3 * (LMAX + 1) + 3 + 6 * LMAX];
  for (int s = g; s < NSUB * L; s += blockDim.x) {   // the column's sub-levels, from lw_setup (#449: strided)
    #define R_(v) sub[((size_t)s * NV + (v)) * N + i]
    sTt[s] = R_(0); sTb[s] = R_(1);
    const fast x = R_(2), y = R_(3);
    sip[s] = (int)x; sfp[s] = x - (fast)sip[s]; sit[s] = (int)y; sft[s] = y - (fast)sit[s];
    for (int c = 0; c < NCOMP - 1; c++) su[s][c] = R_(4 + c);
    sfh[s] = R_(9); stc[s] = R_(10); sfc[s] = R_(11); scia[s] = R_(14);
    #undef R_
  }
  __syncthreads();
  const int NS = NSUB * L;
  const int RW = L + 1, E0 = 3 * RW + 3, rows = E0 + 6 * L;
  // (#442) the rows in passes of LWCHUNK (a block's shared memory holds ~170 rows of 144): each pass the g-points' work again, its
  // rows kept; one pass when they fit (as before)
  for (int rlo = 0; rlo < rows; rlo += LWCHUNK) {
  const int rhi = rlo + LWCHUNK < rows ? rlo + LWCHUNK : rows;
  #define RED(r_, v_) { const int rr_ = (r_); if (rr_ >= rlo && rr_ < rhi) red[rr_ - rlo][g] = (v_); }
  if (g < NG) {
    // the g-point's optical depth per sub-level: bilinear in (log p, T) of each component's log k
    fast tau[NSMAX];
    const size_t cs = (size_t)NP * NT * NG;
#ifdef QPART
    // (#492) a layer's vapor split between its parts: in its cloud (cover f) the air is saturated (the cloud statistics' own premise),
    // the clear part holds the rest, q_c = (q - f q_s) / (1 - f): the vapor's optical depth scaled by rd = 1 / RH in the cloudy stream and
    // rc = (1 - f / RH) / (1 - f) in the clear one (and the clear-sky diagnostic). Spread over the whole layer, the clouds' saturated vapor
    // trapped longwave under the clear sky beside them
    fast tH[NSMAX], rcL[LMAX], rdL[LMAX];
    for (int k = 0; k < L; k++) {
      const fast rh = (fast)sub[((size_t)(k * NSUB) * NV + 15) * N + i], fc = sfc[k * NSUB];
      if (fc > (fast)1e-3 && fc < (fast)0.999 && rh > (fast)0.02 && rh < (fast)1) {
        rcL[k] = fmaxf((fast)0.05, (1 - fc / rh) / (1 - fc)); rdL[k] = 1 / rh;
      } else { rcL[k] = 1; rdL[k] = 1; }
    }
#endif
    for (int s = 0; s < NS; s++) {
      const size_t b0 = ((size_t)sip[s] * NT + sit[s]) * NG + g;
      const fast fp = sfp[s], ft = sft[s];
      fast lkc[NCOMP];
      for (int c = 0; c < NCOMP; c++) {
        const float* K = lk + c * cs + b0;
        const fast v00 = K[0], v01 = K[NG], v10 = K[(size_t)NT * NG], v11 = K[(size_t)NT * NG + NG];
        lkc[c] = (fast)FEXP(v00 + (v10 - v00) * fp + (v01 - v00) * ft + (v00 - v01 - v10 + v11) * fp * ft);
      }
      tau[s] = fmax((fast)0, su[s][0] * (lkc[0] + (lkc[1] - lkc[0]) * sfh[s]) + su[s][1] * lkc[2] + su[s][2] * lkc[3] +
                             su[s][3] * lkc[4] + su[s][4] * lkc[5]);
#ifdef QPART
      tH[s] = fmax((fast)0, su[s][0] * (lkc[0] + (lkc[1] - lkc[0]) * sfh[s]));
#endif
      if (cia) {                                  // (#226) collision-induced absorption: the pairs' weighted table, linear in T
        const float* C = cia + (size_t)sit[s] * NG + g;
        tau[s] += scia[s] * (C[0] + (C[NG] - C[0]) * sft[s]);
      }
      // (V2-7, #239) dust's absorption, (1 - ssa) of its extinction (its scattering left out): the sub-level's share of the column's 9.3 um
      // absorption (read from sub here, not kept in shared memory, which in 64-bit is full)
      if (dtau) tau[s] += (fast)dtau[i] * (fast)sub[((size_t)s * NV + 13) * N + i] * dabs[g];
#ifdef AERO
      tau[s] += (fast)aer[(size_t)(6 * AER_SW + gband[g]) * N + i] * (fast)aer[(size_t)(AER_F + 2 * s + 1) * N + i];
#endif
    }
    auto Bof = [&](fast T) -> fast {
      fast y = T - (fast)tp0;
      y = fminf(fmaxf(y, 0.f), (fast)(NTP - 1) - 1e-4f);
      const int j = (int)y;
      return pg[(size_t)j * NG + g] + (pg[(size_t)(j + 1) * NG + g] - pg[(size_t)j * NG + g]) * (y - (fast)j);
    };
    const fast PIf = (fast)PI_;
    // lw_mro (#442, PAR_ORDER 200): each g-point sees one sub-column, its layers' clouds whole or absent at maximum-random overlap (as sw_mro,
    // #422; its draws seeded by the surface's temperature, which changes from one radiation step to the next); random overlap counted a
    // cloud through n thin layers n times
    fast fL[LMAX];
    const bool mro = par[200] > 0;
    for (int k = 0; k < L; k++) fL[k] = sfc[k * NSUB];
    if (mro) {
      fast xp = 0, fp_ = 0;
#ifdef DCORR
      fast aov = 1;
#endif
      const unsigned tk = (unsigned)(long long)floor((real)Ts[i] * 1000);
      for (int k = 0; k < L; k++) {
        fast f = 0;
        for (int s = k * NSUB; s < (k + 1) * NSUB; s++) if (sfc[s] > 0 && stc[s] > 0) f = sfc[s];
        fL[k] = 0;
#ifdef DCORR
        // (#543) exponential-random overlap (Raisanen et al. 2004's generator): the cloud keeps the rank of the one above with chance alpha, else
        // draws its own; clouds apart stay random. A near-empty theta class (LWSLIV) is passed over, not a gap
        const fast ak_ = sub[((size_t)NSUB * L * 16 + k) * N + i];
        aov *= fabsf(ak_);
        if (ak_ < 0) continue;
        const bool tie_ = aov > mro_u((unsigned)i, (unsigned)g + 7919u + 104729u, (unsigned)k, tk);
        aov = 1;
#else
        const bool tie_ = true;
#endif
        if (f > 0) {
          const fast u = mro_u((unsigned)i, (unsigned)g + 7919u, (unsigned)k, tk);
          const fast x = fp_ > 0 && tie_ ? (xp > 1 - fp_ ? xp : u * (1 - fp_)) : u;
          fL[k] = x > 1 - f ? (fast)1 : (fast)0;
          xp = x;
        } else xp = 0;
        fp_ = f;
      }
    }
    // down from the top; a layer's cloud fills the same share of every one of its sub-levels (overlapped within the layer,
    // at random between layers), so the clear and the cloudy part pass the layer separately and mix at its lower edge
    fast I = 0, Icl = 0;
    RED(RW, 0);
    for (int k = 0; k < L; k++) {
      const fast f = fL[k];
      fast Ic = I, Id = I;
      for (int s = k * NSUB; s < (k + 1) * NSUB; s++) {
        const fast Bt = Bof(sTt[s]), Bb = Bof(sTb[s]);
#ifdef QPART
        Ic = lw_through(Ic, tau[s] + (rcL[k] - 1) * tH[s], Bb, Bt);
        if (refl > 0) Icl = lw_through(Icl, tau[s] + (rcL[k] - 1) * tH[s], Bb, Bt);
        if (f > 0) Id = lw_through(Id, tau[s] + (rdL[k] - 1) * tH[s] + stc[s] / (fast)1.66, Bb, Bt);
#else
        Ic = lw_through(Ic, tau[s], Bb, Bt);
        if (refl > 0) Icl = lw_through(Icl, tau[s], Bb, Bt);
        if (f > 0) Id = lw_through(Id, tau[s] + stc[s] / (fast)1.66, Bb, Bt);
#endif
        // the levels below the layer's top sub-level and above its bottom one (the edges' own heating, for the crossing)
        if (s == k * NSUB) RED(E0 + 6 * k + 1, PIf * (f > 0 ? (1 - f) * Ic + f * Id : Ic));
        if (s == (k + 1) * NSUB - 2) RED(E0 + 6 * k + 4, PIf * (f > 0 ? (1 - f) * Ic + f * Id : Ic));
      }
      I = f > 0 ? (1 - f) * Ic + f * Id : Ic;
      RED(RW + k + 1, PIf * I);
    }
    // up: the air's emission over a surface emitting nothing, the surface's transmission, and both in clear sky
    const fast Bs = Bof((fast)Ts[i]);
    // (lw_refl: the surface reflects 1 - eps_s of what reaches it, carried up like the air's emission; Kirchhoff, #175)
    fast Iu = refl * I, tr = 1, Iuc = refl * Icl, trc = 1;
    RED(L, PIf * Iu); RED(2 * RW + L, Bs);
    for (int k = L - 1; k >= 0; k--) {
      const fast f = fL[k];
      fast Ic = Iu, Id = Iu, tc = tr, td = tr;
      for (int s = (k + 1) * NSUB - 1; s >= k * NSUB; s--) {
        const fast Bt = Bof(sTt[s]), Bb = Bof(sTb[s]);
#ifdef QPART
        const fast tcl_ = tau[s] + (rcL[k] - 1) * tH[s], tcd_ = tau[s] + (rdL[k] - 1) * tH[s];
        const fast t1 = (fast)FEXP(-tcl_ * (fast)1.66);
        Iuc = lw_through(Iuc, tcl_, Bt, Bb);
        trc *= t1;
        Ic = lw_through(Ic, tcl_, Bt, Bb);
        tc *= t1;
        if (f > 0) {
          Id = lw_through(Id, tcd_ + stc[s] / (fast)1.66, Bt, Bb);
          td *= (fast)FEXP(-tcd_ * (fast)1.66) * (fast)FEXP(-stc[s]);
        }
#else
        const fast t1 = (fast)FEXP(-tau[s] * (fast)1.66);
        Iuc = lw_through(Iuc, tau[s], Bt, Bb);
        trc *= t1;
        Ic = lw_through(Ic, tau[s], Bt, Bb);
        tc *= t1;
        if (f > 0) {
          Id = lw_through(Id, tau[s] + stc[s] / (fast)1.66, Bt, Bb);
          td *= t1 * (fast)FEXP(-stc[s]);
        }
#endif
        const int e = s == (k + 1) * NSUB - 1 ? 3 : (s == k * NSUB + 1 ? 0 : -1);
        if (e >= 0) {
          RED(E0 + 6 * k + e, PIf * (f > 0 ? (1 - f) * Ic + f * Id : Ic));
          RED(E0 + 6 * k + e + 2, (f > 0 ? (1 - f) * tc + f * td : tc) * Bs);
        }
      }
      Iu = f > 0 ? (1 - f) * Ic + f * Id : Ic;
      tr = f > 0 ? (1 - f) * tc + f * td : tc;
      RED(k, PIf * Iu); RED(2 * RW + k, tr * Bs);
    }
    RED(3 * RW, PIf * Iuc); RED(3 * RW + 1, trc * Bs); RED(3 * RW + 2, Bs);
  }
  __syncthreads();
  for (int r = rlo + g; r < rhi; r += blockDim.x) {   // sums over the g-points in a fixed order
    real sum = 0;
    for (int j = 0; j < NG; j++) sum += (real)red[r - rlo][j];
    sums[r] = sum;
  }
  __syncthreads();
  #undef RED
  }
  for (int r = g; r < rows; r += blockDim.x) {
    const real Bsum = sums[3 * RW + 2];
    real v = sums[r];
    if ((r >= 2 * RW && r < 3 * RW) || r == 3 * RW + 1 || (r >= E0 && (r - E0) % 3 == 2)) v /= Bsum;   // shares of the surface's emission
    radf[(size_t)r * N + i] = v;
  }
}

// ---- shortwave by the k-tables (V2-6a): one block per column, one thread per g-point, on lw_setup's sub-levels ----
// Each sub-level: the gases' absorption from the tables, Rayleigh scattering (the g-point's cross section times the air),
// the haze (tau550 times the g-point's spectral factor times the sub-level's share; ssa, asymmetry), and in its layer's
// cloud sub-level the cloud (cover f: reflectances and transmittances mixed (1 - f) clear + f cloudy). Delta-Eddington
// in each sub-level, adding over the surface's albedo. The sun at the mean of its cosine over the coming radiation
// interval's daylight. swf rows (each N wide), per unit of sunlight on the horizontal at the top: each layer's absorbed
// share, the surface's, the clear sky's reflected share; the reflected share is what the rest leaves, so the shares
// close exactly.
__device__ void sw_layer(fast tau, fast ssa, fast g, fast mu0, fast& Rd, fast& Td, fast& Rs, fast& Ts, fast& Tdd) {
  const fast f = g * g;
  tau = (1 - ssa * f) * tau;
  ssa = (1 - f) * ssa / (1 - ssa * f);
  g = (g - f) / (1 - f);
  const fast g1 = (7 - ssa * (4 + 3 * g)) / 4, g2 = -(1 - ssa * (4 - 3 * g)) / 4, g3 = (2 - 3 * g * mu0) / 4, g4 = 1 - g3;
  const fast a1 = g1 * g4 + g2 * g3, a2 = g1 * g3 + g2 * g4;
  const fast k = sqrt(fmax((g1 - g2) * (g1 + g2), (fast)1e-12));
  const fast e = (fast)FEXP(-k * tau), e2 = e * e, k2e = 2 * k * e;
  fast rf = 1 / (k + g1 + (k - g1) * e2);
  Rd = g2 * (1 - e2) * rf;
  Td = k2e * rf;
  Tdd = (fast)FEXP(-tau / mu0);
  const fast km = k * mu0;
  fast om = 1 - km * km;
  if (fabs(om) < (fast)1e-3) om = om < 0 ? (fast)-1e-3 : (fast)1e-3;
  rf = ssa * rf / om;
  Rs = rf * ((1 - km) * (a2 + k * g3) - (1 + km) * (a2 - k * g3) * e2 - k2e * (g3 - a2 * mu0) * Tdd);
  Ts = rf * (k2e * (g4 + a1 * mu0) - Tdd * ((1 + km) * (a1 + k * g4) - (1 - km) * (a1 - k * g4) * e2));
  Rs = fmin(fmax(Rs, (fast)0), 1 - Tdd);
  Ts = fmin(fmax(Ts, (fast)0), 1 - Tdd - Rs);
}

extern "C" __global__ void sw_column(int N, int L_in, const real* par, int NG, const float* lk, int NP, int NT, real yscale,
                                     const float* sun, const float* ray, const float* hzf, const float* cssa,
                                     real tau550, real hssa, real hg, real inhom, const float* sub, int mode, const real* t, real interval,
                                     const real* pos, const real* alb, const float* cssa_i, const float* g_i, const real* cloudo, real* swf,
                                     const float* cia, const real* dtau, const float* dext, const float* dssa, const float* dgg
#ifdef AERO
                                     , const float* aer, const int* gband
#endif
                                     ) {
  const int i = blockIdx.x, g = threadIdx.x;
#ifdef NL
  const int L = NL;
#else
  const int L = L_in;
#endif
  __shared__ fast su[NSMAX][7], sfh[NSMAX], sfp[NSMAX], sft[NSMAX], sr[NSMAX], sh[NSMAX], stc[NSMAX], sfc[NSMAX], sli[NSMAX], scia[NSMAX];
  __shared__ int sip[NSMAX], sit[NSMAX];
  __shared__ fast smu;
#ifdef SWDYN
  // (#449) past ~26 layers the rows pass a kernel's 48 KB of static shared memory: in dynamic shared memory instead (opted in)
  extern __shared__ float swred_[];
  float (*red)[144] = reinterpret_cast<float (*)[144]>(swred_);
#else
  __shared__ float red[3 * LMAX + 2][144];
#endif
  __shared__ real sums[3 * LMAX + 2];
  const Par P = unpack(par);
  for (int s = g; s < NSUB * L; s += blockDim.x) {   // (#449: strided, the sub-levels may outnumber the block's threads)
    const int k = s / NSUB;
    #define R_(v) sub[((size_t)s * NV + (v)) * N + i]
    const fast x = R_(2), y = fminf((fast)R_(3) * (fast)yscale, (fast)(NT - 1) - 1e-4f);
    sip[s] = (int)x; sfp[s] = x - (fast)sip[s]; sit[s] = (int)y; sft[s] = y - (fast)sit[s];
    for (int c = 0; c < 5; c++) su[s][c] = R_(4 + c);
    su[s][5] = (fast)AIR_O2 * R_(12);                         // O2 (#226: the air's own)
    sfh[s] = R_(9); sr[s] = R_(12); sh[s] = dtau ? (fast)dtau[i] * (fast)R_(13) : (fast)R_(13); scia[s] = R_(14);   // (#239: the dust's)
    const bool cs = R_(10) > 0 && cloudo;                    // the layer's cloud sub-level (lw_setup's)
    sfc[s] = cs ? (fast)cloudo[(size_t)k * N + i] : (fast)0;
#ifdef SWFSD
    // (#530) the unevenness by the cloud's cover: overcast stratus is far more even than broken cumulus. The water's fractional standard deviation f
    // of Boutle, Abel, Hill & Morcrette (2014) from the cover C and the cell's width x (km; SWFSD the planet's area, km^2), the depth scaled by a
    // lognormal's exp(mean log) / mean, 1 / sqrt(1 + f^2) (Cahalan et al. 1994's effective thickness): ~0.94 overcast, ~0.66 scattered, not 0.7
    fast ih = (fast)inhom;
    if (cs && sfc[s] > 0) {
      const fast C = fminf(sfc[s], (fast)1), xC = sqrtf((fast)SWFSD / (fast)N) * C;
      const fast fs = (C < (fast)0.999 ? (fast)0.45 - (fast)0.25 * C : (fast)0.11) * cbrtf(xC) * powf(powf((fast)0.06 * xC, (fast)1.5) + 1, (fast)-0.17);
      ih += (fast)cloudo[(size_t)(3 * L + 3 + k) * N + i] * (1 / sqrtf(1 + fs * fs) - ih);      // the liquid's share: the fit is of liquid clouds, ice keeps inhom
    }
    stc[s] = cs ? (fast)(ih * cloudo[(size_t)(2 * L + 3 + k) * N + i]) : (fast)0;
#else
    stc[s] = cs ? (fast)(inhom * cloudo[(size_t)(2 * L + 3 + k) * N + i]) : (fast)0;   // uneven within the cell (#111)
#endif
    sli[s] = cs && cssa_i ? (fast)cloudo[(size_t)(3 * L + 3 + k) * N + i] : (fast)1;     // (ice_sw, #154: the liquid's share of its depth)
    #undef R_
  }
  if (g == 0) {                                   // the sun: the mean of its cosine over the interval's daylight
    fast m = 0.5;
    if (mode == 0) {
      fast sum = 0; int lit = 0;
      for (int j = 0; j < 4; j++) {
        const real tt = t[0] + (j + (real)0.5) * interval / 4;
        real fd;
        const real ang = sun_lon(tt, P, &fd), dec = asin(sin(P.tilt) * sin(ang)), rot = 2 * PI_ * fmod(tt, P.day_s) / P.day_s;
        const real cz = pos[3 * i] * cos(dec) * cos(-rot) + pos[3 * i + 1] * cos(dec) * sin(-rot) + pos[3 * i + 2] * sin(dec);
        if (cz > 0) { sum += (fast)cz; lit++; }
      }
      m = lit ? sum / lit : (fast)0.05;
    }
    smu = fmax(m, (fast)0.02);
  }
  __syncthreads();
  const int NS = NSUB * L;
  if (g < NG) {
    const fast mu0 = smu, a = (fast)alb[i];
    const size_t cs = (size_t)NP * NT * NG;
    fast Rd[NSMAX], Td[NSMAX], Rs[NSMAX], Ts[NSMAX], Tdd[NSMAX], cRd[NSMAX], cTd[NSMAX], cRs[NSMAX], cTs[NSMAX], cTdd[NSMAX];
    // sw_mro (#422): each g-point sees one sub-column, its layers' clouds whole or absent, drawn top down at maximum-random overlap
    // (Geleyn & Hollingsworth 1979; the generator of Raisanen, Barker et al. 2004, as McICA's, Pincus et al. 2003): a cloud continuing
    // from the layer above overlaps it as far as it can, clouds apart overlap at random. Mixed at random overlap, a cumulus tower through
    // the zone's thin layers counted each layer's cover again (six layers of 0.06-0.08: 0.35 against ~0.08)
    fast fsub[LMAX];
    if (P.sw_mro > 0) {
      fast xp = 0, fp_ = 0;
#ifdef DCORR
      fast aov = 1;
#endif
      const unsigned tk = (unsigned)(long long)floor(t[0] / 60);
      for (int k = 0; k < L; k++) {
        fast f = 0;
        for (int s = k * NSUB; s < (k + 1) * NSUB; s++) if (sfc[s] > 0 && stc[s] > 0) f = sfc[s];
        fsub[k] = 0;
#ifdef DCORR
        // (#543) exponential-random overlap (Raisanen et al. 2004's generator): the cloud keeps the rank of the one above with chance alpha, else
        // draws its own; clouds apart stay random. A near-empty theta class (LWSLIV) is passed over, not a gap
        const fast ak_ = sub[((size_t)NSUB * L * 16 + k) * N + i];
        aov *= fabsf(ak_);
        if (ak_ < 0) continue;
        const bool tie_ = aov > mro_u((unsigned)i, (unsigned)g + 104729u, (unsigned)k, tk);
        aov = 1;
#else
        const bool tie_ = true;
#endif
        if (f > 0) {
          const fast u = mro_u((unsigned)i, (unsigned)g, (unsigned)k, tk);
          const fast x = fp_ > 0 && tie_ ? (xp > 1 - fp_ ? xp : u * (1 - fp_)) : u;
          fsub[k] = x > 1 - f ? (fast)1 : (fast)0;
          xp = x;
        } else xp = 0;
        fp_ = f;
      }
    }
    for (int s = 0; s < NS; s++) {
      const size_t b0 = ((size_t)sip[s] * NT + sit[s]) * NG + g;
      const fast fp = sfp[s], ft = sft[s];
      fast lkc[7];
      for (int c = 0; c < 7; c++) {
        const float* K = lk + c * cs + b0;
        const fast v00 = K[0], v01 = K[NG], v10 = K[(size_t)NT * NG], v11 = K[(size_t)NT * NG + NG];
        lkc[c] = (fast)FEXP(v00 + (v10 - v00) * fp + (v01 - v00) * ft + (v00 - v01 - v10 + v11) * fp * ft);
      }
      fast tg = fmax((fast)0, su[s][0] * (lkc[0] + (lkc[1] - lkc[0]) * sfh[s]) + su[s][1] * lkc[2] + su[s][2] * lkc[3] +
                                    su[s][3] * lkc[4] + su[s][4] * lkc[5] + su[s][5] * lkc[6]);
      if (cia) {                                  // (#226) collision-induced absorption, as the longwave's
        const float* C = cia + (size_t)sit[s] * NG + g;
        tg += scia[s] * (C[0] + (C[NG] - C[0]) * sft[s]);
      }
      // the haze, or (V2-7, #239) the dust: its extinction per g-point times the sub-level's 9.3 um absorption, its own ssa and asymmetry
#ifdef AERO
      const float ff_ = aer[(size_t)(AER_F + 2 * s) * N + i], fc_ = aer[(size_t)(AER_F + 2 * s + 1) * N + i];
      auto A_ = [&](int v) -> fast { return (fast)(aer[(size_t)(6 * gband[g] + v) * N + i] * ff_ + aer[(size_t)(6 * gband[g] + 3 + v) * N + i] * fc_); };
      const fast th = A_(0), sa_ = A_(1), hw = th > 0 ? sa_ / th : (fast)0, hga = sa_ > 0 ? A_(2) / sa_ : (fast)0;
      const fast tr = RAYF(ray[g] * sr[s]);
#else
      const fast hw = dtau ? dssa[g] : (fast)hssa, hga = dtau ? dgg[g] : (fast)hg;
      const fast tr = RAYF(ray[g] * sr[s]), th = dtau ? dext[g] * sh[s] : (fast)tau550 * hzf[g] * sh[s];
#endif
      const fast tt = tg + tr + th, sc = tr + hw * th;
      const fast ssa = tt > 0 ? fmin(sc / tt, (fast)(1 - 1e-6)) : (fast)0, ga = sc > 0 ? hga * hw * th / sc : (fast)0;
      sw_layer(tt, ssa, ga, mu0, cRd[s], cTd[s], cRs[s], cTs[s], cTdd[s]);
      const fast f = P.sw_mro > 0 ? (sfc[s] > 0 ? fsub[s / NSUB] : (fast)0) : sfc[s];
      if (f > 0 && stc[s] > 0) {                  // the cloudy part: the cloud's scattering added
        const fast tc = stc[s], t2 = tt + tc;
        fast cw = cssa[g], cg = (fast)P.cloud_g;
        if (cssa_i) {
          // ice_sw (#154): drops and ice crystals by their shares of the depth, the asymmetry weighted by what each scatters
          const fast sl = sli[s], wl = sl * cssa[g], wi = (1 - sl) * cssa_i[g];
          cw = wl + wi;
          cg = cw > 0 ? (wl * (fast)P.cloud_g + wi * g_i[g]) / cw : cg;
        }
        const fast sc2 = sc + cw * tc;
        const fast g2 = (ga * sc + cg * cw * tc) / sc2;
        fast r1, t1, r2, t3, d1;
        sw_layer(t2, fmin(sc2 / t2, (fast)(1 - 1e-6)), g2, mu0, r1, t1, r2, t3, d1);
        Rd[s] = (1 - f) * cRd[s] + f * r1; Td[s] = (1 - f) * cTd[s] + f * t1;
        Rs[s] = (1 - f) * cRs[s] + f * r2; Ts[s] = (1 - f) * cTs[s] + f * t3; Tdd[s] = (1 - f) * cTdd[s] + f * d1;
      } else { Rd[s] = cRd[s]; Td[s] = cTd[s]; Rs[s] = cRs[s]; Ts[s] = cTs[s]; Tdd[s] = cTdd[s]; }
    }
    // adding: the albedos of what lies below each level, then the fluxes down from the top
    fast Ad[NSMAX + 1], As[NSMAX + 1], etop[LMAX], ebot[LMAX];
    auto add = [&](const fast* Rd, const fast* Td, const fast* Rs, const fast* Ts, const fast* Tdd, fast* absk, fast& surf) -> fast {
      Ad[NS] = a; As[NS] = a;
#ifdef SEAZEN
      // (#595, compiled only when on) open water reflects the direct beam by the sun's height, 0.037 / (1.1 mu^1.4 + 0.15) (Taylor, Edwards,
      // Glew, Hignett & Slingo 1996, as ECMWF's IFS and the Met Office's models), 0.030 overhead, 0.065 at 30 degrees, 0.19 at 6; the scattered light keeps P.alb
      As[NS] = a + (fast)alb[(size_t)N + i] * ((fast)0.037 / ((fast)1.1 * (fast)powf((float)mu0, 1.4f) + (fast)0.15) - (fast)P.alb);
#endif
      for (int s = NS - 1; s >= 0; s--) {
        const fast den = 1 / (1 - Ad[s + 1] * Rd[s]);
        Ad[s] = Rd[s] + Td[s] * Td[s] * Ad[s + 1] * den;
        As[s] = Rs[s] + (Tdd[s] * As[s + 1] + Ts[s] * Ad[s + 1]) * Td[s] * den;
      }
      fast Fdir = 1, Fdif = 0, net = 1 - As[0];
      for (int k = 0; k < L; k++) absk[k] = 0;
      for (int s = 0; s < NS; s++) {
        const fast den = 1 / (1 - Ad[s + 1] * Rd[s]);
        const fast Fdn = Fdir * Tdd[s];
        Fdif = (Td[s] * Fdif + Rd[s] * As[s + 1] * Fdn + Ts[s] * Fdir) * den;
        Fdir = Fdn;
        const fast n2 = Fdir + Fdif - (Ad[s + 1] * Fdif + As[s + 1] * Fdir);
        absk[s / NSUB] += net - n2;
        if (s % NSUB == 0) etop[s / NSUB] = net - n2;              // the layers' top and bottom sub-levels (the crossing's edges)
        if (s % NSUB == NSUB - 1) ebot[s / NSUB] = net - n2;
        net = n2;
      }
      surf = net;
      return As[0];
    };
    fast absk[LMAX], surf, cabs[LMAX], csurf, et[LMAX], eb[LMAX];
    add(Rd, Td, Rs, Ts, Tdd, absk, surf);
    for (int k = 0; k < L; k++) { et[k] = etop[k]; eb[k] = ebot[k]; }
    const fast crefl = add(cRd, cTd, cRs, cTs, cTdd, cabs, csurf);
    const fast w = sun[g];
    for (int k = 0; k < L; k++) { red[k][g] = w * absk[k]; red[L + 2 + 2 * k][g] = w * et[k]; red[L + 3 + 2 * k][g] = w * eb[k]; }
    red[L][g] = w * surf;
    red[L + 1][g] = w * crefl;
  }
  __syncthreads();
  for (int r = g; r < 3 * L + 2; r += blockDim.x) {   // (#449: strided, the rows may outnumber the block's threads)
    real sum = 0;
    for (int j = 0; j < NG; j++) sum += (real)red[r][j];
    sums[r] = sum;
    swf[(size_t)r * N + i] = sum;
  }
}

// (#505) A layer at its floor kept within its edges after the step's exchanges, remap and mixing too (the column's rule, V2-6b, #237, applied once
// more where the transport left it): with its radiation seen through (LWSLIV), nothing else held a floor-mass class's theta, and the zone's
// remap and the crossings' exchange carried a 265-275 K sliver to 16 K within a year, its theta entering every layer's Montgomery potential.
// Its heat beyond goes to the nearest layer with mass; the column's energy unchanged.
extern "C" __global__ void floor_theta(int N, int L, const real* par, const real* mu_in, real* theta) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  const Par P = unpack(par);
  real mu[LMAX], th[LMAX], pb[LMAX], pib[LMAX];
  for (int k = 0; k < L; k++) { mu[k] = mu_in[(size_t)k * N + i]; th[k] = theta[(size_t)k * N + i]; }
  layer_exner(L, mu, P, pb, pib);
  const int bot = L - 1;
  auto give = [&](int k, real tn) {
    int n = -1;
    for (int j = k + 1; j < L && n < 0; j++) if (mu[j] > 2 * P.floor_) n = j;
    for (int j = k - 1; j >= 0 && n < 0; j--) if (mu[j] > 2 * P.floor_) n = j;
    if (n < 0) return;
    th[n] += mu[k] * pib[k] * (th[k] - tn) / (mu[n] * pib[n]);
    th[k] = tn;
  };
  // (with the hybrid zone, its layers are the remap's and a floor-mass class sits over the zone's air, often far warmer: each class held
  // within its own edges only, below the zone's top)
  const int kz = P.hyb_n > 0 ? L - 1 - P.hyb_n : bot;
  if (P.hyb_n == 0 && mu[bot] <= 2 * P.floor_) {
    int n = -1;
    for (int j = bot - 1; j >= 0 && n < 0; j--) if (mu[j] > 2 * P.floor_) n = j;
    if (n >= 0 && th[bot] > th[n]) give(bot, th[n]);
  }
  for (int k = P.hyb_n > 0 ? kz : bot - 1; k >= 0; k--) {
    if (mu[k] > 2 * P.floor_) continue;
    real lo = tstar(k, L, P), hi = k ? tstar(k - 1, L, P) : lo;
    // (the coldest class over the zone, open below (its lower theta* the zone's placeholder): one class's width under its top, as the class above)
    if (P.hyb_n > 0 && k == kz && k >= 2) lo = hi - (tstar(k - 2, L, P) - hi);
    if (P.hyb_n == 0 && th[k + 1] > lo) { lo = th[k + 1]; hi = fmax(hi, lo); }
    const real tn = fmin(fmax(th[k], lo), hi);
    if (tn != th[k]) give(k, tn);
  }
  for (int k = 0; k < L; k++) theta[(size_t)k * N + i] = th[k];
}
