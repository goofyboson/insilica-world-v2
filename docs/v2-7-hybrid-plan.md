# V2-7 hybrid air layers: terrain-following layers near the ground, θ layers above (plan, for approval)

Owner's request (2026-11-30): "move towards a hybrid layer model using fixed pressure and/or terrain following layers together with
our current temperature derived layers". This is the plan; nothing is built until it is agreed.

## 1. Why

The air has 10 layers, 2–4 of them below 700 hPa. They are mass layers, each carrying its own θ. Their edges are θ* surfaces
(isentropes) that air crosses only when it is heated or cooled. Near the ground, four special roles rest on moving edges:
- the mixed layer (the bottom layer, `bl_mix`)
- the cloud-base layer (`cb_dp`, #308)
- the cumulus layer (`cu_dth`, `cu_dp`, #142–#144)
- the cloud layers (`cl_layers`, #250)

SPEC #322–#347 showed that any edge rule built from the air a layer itself holds drives the layer thinner wherever the air above is
stable: `cb_self`, `cb_lift`, `cu_env` 1 and 2, and `cu_plume` all did this. The model cannot get these three at once:
- stratocumulus decks under strong inversions
- trade cumulus under weak ones
- deep convection unblocked at cloud base

Every edge setting trades one for another (#343: the decks lost, SST +2.4 K).

Comprehensive models resolve the boundary layer with fixed levels instead of edges:
- CESM2, about 5–6 levels below 850 hPa
- CMIP6 models with 79–91 levels, about 10–15
- the IFS (137 levels), about 15–20

Isentropic models put pressure- or terrain-following layers near the ground. Examples are NOAA's FIM and RUC (hybrid σ–θ) and
docs/v2-plan.md §3. There, an inversion falls *between* fixed layers, and the boundary-layer physics decides what each layer holds.

#348 found the cold free troposphere (−4 to −6 K at 500–300 hPa) is the diluted plume's lapse rate, not a heat-source error. Hybrid
layers do not fix that directly. They let the cloud base, the decks and the convective roots be physics, not edge rules, so that the
plume work (#326–#331) can be judged on a sound lower column.

## 2. The design

**Coordinate.** Below a transition, `n_s` terrain-following (σ) layers hold fixed fractions of the column's lowest air. Above it,
the present θ layers continue unchanged.
- Layer k's mass is `μ_k = s_k · μ_s`, where μ_s is the mass between the ground and the σ top. The σ top's pressure is a fixed
  fraction of the surface pressure, so the same setup works on Mars (6 hPa) and Venus (92 bar).
- The θ layers keep their θ* edges and crossings. The lowest θ edge floats at least a floor above the σ top. Where surface air is
  warmer than the lowest θ*, the θ layer thins to its floor, as now.

**Dynamics.** Nothing changes in the core. The layers are already general mass layers: `air_bern` uses −∇M + π̄∇θ, which handles θ
varying along a layer. After each dynamics step, a remap moves mass between the σ layers to restore their fractions. It moves θ, q,
cloud water, gas tracers and momentum upwind, conserving each, through the existing `Layers.exchange` (the "remap" option of
v2-plan §3, with τ → 0). In θ coordinates the vertical flux is the heating; in σ coordinates it is whatever restores the fractions.

**Physics in the σ layers.** These replace the one-layer mixed layer and its edge rules (`bl_mix`, `ml_clear`, `cu_cloud`, `cb_*`,
`cu_edges`), and only in hybrid mode:
- The surface fluxes go into the lowest layer.
- A boundary-layer scheme mixes heat, vapor and momentum through the σ layers. Proposal: an eddy-diffusivity / mass-flux (EDMF)
  scheme. Its dry and moist thermals are the existing shallow plume, rooted in the surface layer, and a K-profile carries the
  smaller eddies. The IFS and many CMIP models use EDMF, and it reuses `plume_ascent`.
- Clouds form in each σ layer by the existing statistical scheme (`cloud_pdf`, `rh_crit`). A deck is the top σ layer of a
  saturated mixed layer under the inversion, wherever the physics puts it.
- The deep plume roots in the surface layer and rises through σ and θ layers alike (`plume_ascent` already works layer by layer).

**Layer count.** Proposal: `n_s` = 6 σ layers over the lowest 22% of surface pressure, about 20, 25, 30, 40, 50 and 55 hPa at
1000 hPa (cloud base, a stratocumulus deck's 200–500 m and the trade inversion each fall on distinct layers). Above them, the present
free-troposphere and stratosphere θ layers (about 7). That is L ≈ 13 in all, against 10 now.
- `layers.py` caps L at 10 (LMAX), so that cap rises to 16. `air.cu` already sizes its arrays by L.
- Cost: roughly linear in L, so about 1.3–1.4× the step time.

**Compatibility.** Hybrid mode is a switch, off by default. Every existing preset stays bit-identical (the earth9 bit check) until a
hybrid Earth passes its tests and the owner adopts it. Mars and Venus follow the same path afterwards.

## 3. Decisions for the owner

1. **σ layers and their spacing:** the proposal is 6 over the lowest 22% of surface pressure, as above. 4 would be cheaper (about
   1.2×) but coarser at the inversion.
2. **Boundary-layer scheme:** EDMF reusing the shallow plume (proposed), or a simpler K-profile scheme (Holtslag & Boville 1993,
   nonlocal) first and EDMF later.
3. **Raising LMAX to 16,** at about 1.3–1.4× the step time (speed rule: measured with `--perf` at each stage close).
4. **New tests:**
   - HYBRID REST: a resting atmosphere over Earth's terrain stays at rest. This catches the σ-coordinate pressure-gradient error
     over mountains.
   - The hybrid Earth's decks as their own OBSERVED SEA record.
   - Limits to be agreed after the first numbers, as usual.

## 4. Stages (pause after each, per the working rules)

| Stage | Builds | Tests (one per link of the chain) |
|---|---|---|
| H1: core | LMAX 16; the σ remap after the dynamics (mass, θ, q, cw, gas, momentum through `exchange`); hybrid presets (dry, then moist without boundary-layer changes) | CONSERVE (ledgers ~1e-15, existing test on a hybrid world); HYBRID REST (new: wind and θ drift over Earth's terrain from rest, 30 days); the earth9 bit check (hybrid off); `--perf` |
| H2: boundary layer | surface fluxes into the lowest σ layer; EDMF (or K-profile) through the σ layers; clouds per σ layer; the one-layer mixed-layer roles off in hybrid mode | OBSERVED SEA (the tropical sea's evaporation and RH, the stratocumulus seas against CERES, now with the longwave from cache/ceres-lw); a diurnal check over land against v1's/observed ranges (reported) |
| H3: convection through the hybrid column | deep and shallow plumes rooted in the surface layer, rising through σ and θ layers; the cloud-base and cumulus edge rules retired in hybrid mode | the tropical rain partition and mass flux (#331), NCEP temperature and humidity (qcmp, tcmp), the deep tropics' cloud effect (crec) |
| H4: hybrid Earth | spin up the hybrid Earth's equilibrium; the full suite | EARTH, SST, WINDS, RAIN, OBSERVED SEA, TIDES T6, CONSERVE; the owner decides adoption; then Mars and Venus on the hybrid core |

H1 is self-contained and can be judged on its own: the core with σ layers at rest and conserving, before any physics moves.

## 5. H1 as built (2026-11-30; SPEC #349–#352)

The core runs hybrid worlds with the zone restored every step (remap), second-order (limited linear) vertical transport of
θ, vapor, cloud water and momentum, and the layer-mean pressure force with linear-θ hydrostatics in the zone and the
transition layer. The interfaces' biharmonic smoothing is off for the zone's interfaces: smoothing them had pushed air
across the grid's 3 km steps every step. Results: HYBRID REST (30 days at rest over Earth's terrain) has the hybrid's
winds below those of θ layers alone in every region. Held–Suarez like-for-like (4 θ layers each) gives westerlies to the
ground at 35–45° with the hybrid, easterlies with θ layers alone. The pressure-surface force (`pgf` 1) and the
reference-atmosphere subtraction (`ref`) are kept as options, both off: neither helps once the smoothing is right.

## 6. H2 (boundary layer in the zone): plan for approval

**What changes (hybrid mode only; every non-hybrid world bit-identical):**
- **Surface fluxes:** they go into the zone's lowest layer, and the surface layer's exchange (`sfc`, `surface_layer`)
  uses that layer's wind, θ and vapor.
- **Turbulent mixing through the zone:** an EDMF scheme (Siebesma, Soares & Teixeira 2007; the IFS's form):
  - **The eddy diffusivity (ED):** a K-profile (Holtslag & Boville 1993) over the boundary layer's depth h. h is diagnosed
    each step as where the bulk Richardson number of the surface-layer air reaches 0.25, interpolated between layers.
    K(z) = κ w_s z (1 − z/h)² in convective conditions, stability functions otherwise.
  - **Solving it:** θ, vapor, cloud water and both wind components are mixed between the zone's layers implicitly, one
    tridiagonal solve per column. It is mass-conserving, and the column's energy is kept exactly as the remap keeps it.
  - **The mass flux (MF):** the existing shallow plume, rooted in the surface layer with the surface fluxes' excess,
    carries the dry and moist thermals above the ED part.
- **The one-layer mixed layer's roles retire in hybrid mode:**
  - `bl_mix`'s entrainment across θ*
  - the cloud-base layer (`cb_*`)
  - the cumulus edges (`cu_edges`, `cu_dth`, `cu_dp`)
  - the mixed-layer cloud statistics (`bl_q`, `ml_clear`, `cu_cloud`)

  Clouds form in each zone layer by the ordinary statistical scheme (`cloud_pdf`, `rh_crit`). A stratocumulus deck is then
  the top zone layer of a saturated boundary layer under the inversion, wherever the mixing puts it.
- **A hybrid Earth preset:** earth10's physics and sea, its θ layers above 305 K (the rest of the column in the zone), and
  its start from earth10's equilibrium state through `hybrid.split`.

**Tests:**
- **CONSERVE:** the column ledgers (energy and water) on the hybrid Earth, as `consv.py` does, at ≤ 1e-15.
- **OBSERVED SEA:** on the hybrid Earth, with its existing limits (tropical evaporation 3.5–4.5 mm/day, the mixed
  layer's relative humidity 0.75–0.85, the stratocumulus seas within 15 W/m² of CERES, the rain bands within 20% (30% before #547) and 10% on average), plus
  the longwave and net cloud effects (reported).
- **New, reported:** the boundary layer's depth and its diurnal range over land against observed ranges.

**Decisions for the owner:**
1. **The scheme:** EDMF as above (the owner chose EDMF for H1's plan), or ED alone first and MF in H3.
2. **The θ layers above the zone:** earth10's from 305 K up (proposed), or a set chosen anew.
3. **Thresholds:** H2 is judged on the existing OBSERVED SEA limits; new records are reported only, their limits to be
   agreed after the first numbers.

## 7. Benchmark cases against modern simulations (owner, 2026-12-03)

Besides the climate tests (observations), the hybrid model is run on a few standard intercomparison cases. Each one is
defined by a published initial sounding, surface forcing and large-scale forcing, so no data download is needed. Each
has a published result from LES or cloud-resolving models to compare against. Each runs in the model's own columns
(dynamics off, `tools/bomex.py`'s method) or as a whole aquaplanet. Each covers one regime the global model has to get
right:

| Case | Regime | Reference simulations | Compared |
|---|---|---|---|
| **BOMEX** (Siebesma et al. 2003) | non-precipitating trade cumulus | 10 LES | steady θ, q over hours 3–24 (the LES keeps the start); cloud-base mass flux ~0.03 m/s, falling through the cloud layer; tendencies by layer (`tools/bomex_budget.py`) |
| **RICO** (vanZanten et al. 2011) | precipitating trade cumulus | 12 LES | surface rain (LES spread), cloud top, cloud cover, θ and q at 24 h |
| **DYCOMS-II RF01** (Stevens et al. 2005) | marine stratocumulus | 16 LES | the deck kept (cover, liquid water path), entrainment rate ~0.4 cm/s, inversion height |
| **RCE** (RCEMIP, Wing et al. 2018, 2020) | deep convection in equilibrium (SST 295/300/305 K) | the RCEMIP CRM and GCM ensemble | rain, column water vapor, temperature and humidity profiles, cloud fraction, and their change with SST |
| **APE** aquaplanet (Neale & Hoskins 2000; Blackburn et al. 2013) | the whole planet's circulation | the APE GCM ensemble | zonal-mean rain (ITCZ strength and shape), jets, Hadley cell, cloud radiative effect |

**The reference model, run locally (#382):** MicroHH 2.0.2 (van Heerwaarden et al. 2017), an LES with CUDA. It ships
these cases (`cases/bomex`, `rico`, `dycoms`, `rcemip`, `arm`).
- **Where it is:** built in WSL Ubuntu 26.04 at `~/ref/microhh/build_gpu`, from Ubuntu's `nvidia-cuda-toolkit` 12.4,
  with g++-13 as the host compiler and `config/wsl.cmake` (ubuntu_20lts.cmake with sm_89).
- **Cost:** BOMEX on 64×64×64 for 24 h takes 4 min on the RTX 4070.
- **Tools:** `tools/les_bomex.py` extracts its profiles, mass flux and tendencies, and runs inside WSL.

These are reported first. Pass ranges (taken from each reference ensemble's spread) go to the owner for agreement
before they become tests. BOMEX is in use since #368. The others follow once BOMEX's cloud layer holds.
