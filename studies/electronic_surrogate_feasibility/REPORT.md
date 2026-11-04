# Electronic-surrogate feasibility: FAPI(001) passivation, existing CA-NAC data

4 November 2026 · branch `feasibility/electronic-surrogate` of NAMD_Analysis · all numbers from
`output/` produced by `run_feasibility.py`; checks in `output/validation.json`.

## Decision

**Gather named missing data before any surrogate. Do not train one now.**

The existing data cannot show that the passivant effects are reproducible. A surrogate
would also not be the cheapest way to resolve them:

1. **Within one trajectory, the contrasts are 0.10–0.19 eV**, but only one of three is clearly resolved
   (PEAI‑EHACl +0.19 ± 0.04 eV). PEAI (+0.10 ± 0.07) is not resolved and EHACl (+0.13 ± 0.07) is marginal.
2. **Between-trajectory variation may be as large as the effects.** An earlier export holds second
   PEAI and EHACl trajectories whose mean gaps are 0.16 and 0.18 eV lower than the analyzed ones. If
   their settings match, σ_between ≈ 0.12 eV, and resolving the PEAI contrast to ⅓ of its size needs
   ~24 independent trajectories per system. Only 1 exists. If the settings differ (the directory
   names suggest D3 vs no‑D3), the numerical treatment shifts the gap by about the size of the effect.
   The local files can't tell which case applies.
3. **The label requirement is small.** Each per-system ensemble mean needs only 5–50 decorrelated
   frames. Direct single-point DFT on MLIP frames covers that at a few hundred SCFs. That is well
   below what a surrogate needs to train on (the precedent used 2,200 + 1,000 labels).
4. **A structural surrogate can't be trained or tested on these data.** The frame geometries for the
   CA-NAC runs are not stored locally.

## What was analyzed

Source: `${P9_NAMD}/X_OutPackNAMD_FAPI_MD_NAMD_Mar10_2025`, where `${P9_NAMD}` is a local data root
(set in the gitignored `paths.local.json`). It holds seven systems, one CA-NAC segment each). Each segment is 1999 consecutive 1 fs frames, about 2 ps at 300 K. The files are
`EIGTXT`, `NATXT`, `inp` and `input.py`, with Γ-only `vasp_gam`, ISPIN 1 and no SOC. Full inventory: `output/inventory.csv`;
SHA-256 of every file read: `output/provenance.json`.

| system | atoms | NAMD bands | NELECT (inferred) | assignment |
|---|---|---|---|---|
| pristine FAPI(001) DISORD | 324 | 729–730 | 1458 | HOMO 729 / LUMO 730 ✔ |
| + PEAI (FAI→PEAI) | 337 | 744–745 | 1488 | HOMO/LUMO ✔ |
| + EHACl (FAI→EHACl) | 335 | 744–745 | 1488 | HOMO/LUMO ✔ |
| + PEAI + EHACl | 346 | 759–760 | 1518 | HOMO/LUMO ✔ |
| + BCF (adsorbed) | 358 | 818–820 | 1638 | HOMO 819 / LUMO 820 ✔ |
| + I_i | 325 | 733–734 | 1465 (odd) | **unassigned** |
| + BCF + I_i | 359 | 823–824 | 1645 (odd) | **unassigned** |

How the assignments were checked: NELECT = Σ ZVAL·count, using standard PAW_PBE valences. For pristine this
gives HOMO = 729 = BMIN exactly, and every closed-shell window agrees. The compositions come from MD
POSCARs of the same system family. The NAMD frames themselves aren't stored locally. For the two I_i systems a neutral cell has
an odd electron count. Their window separations (2.02 and 2.18 eV) are also larger than the pristine
gap (1.81 eV), which a half-filled in-gap level can't produce. Their charge state and band identities therefore stay
open until the SCF `OUTCAR` (NELECT) and projections are retrieved. That rules out the planned
defect-before/after-BCF pair as a passivation contrast. It is reported only as a band-window separation.

**Primary comparison chosen:** pristine vs the three FAI-substitution treatments. All four are closed-shell and use the same
slab family, temperature and NAMD setup. These are **defect-free surface-treatment contrasts with composition changes**, not
defect passivation. The data contain no matched defect pair with assignable states.

## Results

### Distributions (instantaneous; `output/summary_stats.csv`)

| system | observable | mean (eV) | SD (eV) | q05–q95 (eV) | τ_int (fs) | N_eff | SEM (eV) |
|---|---|---|---|---|---|---|---|
| pristine | KS gap | 1.815 | 0.092 | 1.66–1.94 | 57 | 17 | 0.022 |
| PEAI | KS gap | 1.918 | 0.172 | 1.61–2.17 | ≥173 | ≤6 | 0.072 |
| EHACl | KS gap | 1.948 | 0.139 | 1.69–2.12 | ≥197 | ≤5 | 0.062 |
| PEAI‑EHACl | KS gap | 2.000 | 0.121 | 1.75–2.16 | 69 | 14 | 0.035 |
| BCF | KS gap | 0.742 | 0.214 | 0.39–1.10 | 47 | 21 | 0.049 |
| BCF | E819−E818 | 0.031 | 0.019 | 0.005–0.069 | 41 | 24 | 0.005 |
| I_i | window sep. | 2.021 | 0.067 | 1.89–2.12 | 49 | 20 | 0.019 |
| BCF + I_i | window sep. | 2.176 | 0.052 | 2.07–2.27 | 94 | 11 | 0.016 |

Conventions: τ_int = ½ + Σρ(t) with a Sokal window (c = 5); N_eff = N/2τ. The SEM is the larger of SD/√N_eff and the
200 fs block SEM. `output/block_sem.csv` gives the block-length sensitivity from 25 to 400 fs.

The τ values for PEAI and EHACl are **lower bounds**, for two reasons:
- Both drift by −0.19 eV/ps, and their second-half means are 5σ below their first-half means (`output/qc.csv`).
- The synthetic AR(1) check shows this estimator already reads low and widens when τ is only 1.6 % of the segment.

So 2 ps does not reach a stationary distribution for these two systems.

BCF: the global gap is 0.74 eV, against 1.81 eV for pristine, and it swings between 0.23 and 1.29 eV. The two highest
occupied bands lie 31 meV apart. Together these strongly suggest that band 820 is an in-gap, BCF-derived acceptor
level rather than the perovskite CBM. That is still an inference from energies; a PROCAR is needed to confirm it.

### Treatment contrasts (`output/contrasts.csv`)

| contrast | Δ mean (eV) | ± SE | z | SD ratio (95 % CI) |
|---|---|---|---|---|
| PEAI − pristine | +0.104 | 0.075 | 1.4 | 1.86 (1.25–2.46) |
| EHACl − pristine | +0.134 | 0.066 | 2.0 | 1.50 (0.94–2.06) |
| PEAI‑EHACl − pristine | +0.185 | 0.041 | 4.5 | 1.31 (0.81–1.72) |
| BCF+I_i − I_i (window sep., unassigned) | +0.154 | 0.025 | 6.2 | 0.78 (0.48–1.24) |

These intervals cover **within-trajectory sampling only**, with one trajectory per system. They are not replicate
reproducibility. The SE grows with block length up to 400 fs (for example, PEAI goes from 0.022 to 0.091 eV),
so slow modes are still not converged.

### Second trajectories in the earlier export (`output/archive_sensitivity.csv`)

The 6 Feb 2025 export `X_OutPackNAMD_FAPI_MD_NAMD_Feb6_2025.zip` contains:

| member | mean gap (eV) | vs analyzed run | verdict |
|---|---|---|---|
| FAPI_001_DISORD_D3 | 1.815 | max \|Δ\| 0.2 meV, r = 1.000 | same frames, re-export; excluded |
| FAPI_001_DISORD (no _D3) | 1.601 ± 0.036 | −0.213 | different run; settings unknown |
| FAPI_001_DISORD_PEAI | 1.763 ± 0.027 | −0.156 | different run; settings unknown |
| FAPI_001_DISORD_EHACl | 1.767 ± 0.026 | −0.181 | different run; settings unknown |

These runs were not merged with the primary set. In this earlier set, PEAI and EHACl are again higher than its own pristine
(+0.16 eV), so the **sign** of the treatment effect repeats. Either reading is decisive for the plan:
- **Same settings:** the trajectory-to-trajectory spread (σ ≈ 0.12 eV) is about as large as the effects
  (`output/replicate_scenario.csv`). Resolving them to ⅓ of their size needs 8–24 independent trajectories per system.
- **D3 vs no-D3:** the dispersion treatment moves the gap by about 0.2 eV. Comparisons must never mix treatments, and any
  surrogate inherits that method dependence.

### Surrogate baseline and label budget

- **Mean predictor** (`output/baseline_mean_predictor.csv`): fitted on the first 60 % of each segment and scored on the
  last 20 %, with a guard gap of 3τ between them. The test MAE is 0.07–0.22 eV. On these short segments it is dominated by
  bias (drift), not by scatter. For the treatment contrasts, a frame-level surrogate would need an RMSE of ≤ 0.035–0.06 eV,
  i.e. ⅓ of the effect (`output/label_budget.csv`).
- **Data shortfall:**
  - Each system has N_eff ≈ 5–21 decorrelated frames and 0 frames with geometry.
  - A surrogate can't be fitted or tested from this. Even with geometries, roughly 5–20 effectively independent labels per
    system can't support temporal-block or held-out-trajectory validation.
  - The 3-way split with a 3τ guard is impossible for PEAI and EHACl: the guard (≥ 520 frames) is longer than the
    validation block (`output/split_checks.csv`).
- **Direct sampling instead:** to resolve each contrast to ⅓ of its size, each system needs 5–50 frames at spacing ≥ 2τ,
  i.e. ≥ 120–400 fs (`output/label_budget.csv`). That rests on the conditional replicate scenario and is multiplied by
  8–24 trajectories. The total is therefore about 10²–10³ single-point SCFs for one contrast.
- **Cost per SCF was not measured.** No timing data are stored locally. Read `LOOP+` from one CA-NAC frame `OUTCAR`.
  Even so, a few hundred Γ-only PBE single points on 330–360 atoms is a bounded allocation. It is far below the
  thousands of labels a structure→gap model needs before it is trustworthy on new passivants.
- **When a surrogate becomes worth its cost:** only if the workflow needs ≳10⁴ frames per system. Examples are full gap
  time series over long MLIP trajectories, or many passivants × temperatures. Even then it supplies gaps only, not the
  wavefunctions or NACs Hefei-NAMD needs.

## Selected snapshots (`output/selected_snapshots.csv`)

Each system has 25 stride-spaced frames (stride 79 fs; random offset with a fixed seed) and 2 + 2 extreme-gap frames.
The extreme frames are kept separate as `rare_event_holdout` and are never part of the unbiased mean. Every frame carries
its EIGTXT row, CA-NAC directory, time and split.

**Caveat:** the stride is 0.2–0.8 × 2τ, so the 25 frames are *not* 25 independent samples. Their label status is
"label exists; geometry not available locally". The output-path column is empty until the CA-NAC frame geometries are
retrieved.

## Validations (`output/validation.json`)

- Raw spot check: 42 values re-parsed from EIGTXT agree within 5 × 10⁻⁷ eV, which is file precision.
- Summary statistics recomputed from `observables.csv` agree within 5 × 10⁻⁵ eV, which is CSV rounding.
- Every `CAeig_*` file is byte-identical to its `EIGTXT`. Row counts match T_start..T_end. No duplicate consecutive rows.
  Bands are energy-ordered in every frame.
- Restart and duplicate detection: the Feb-6 pristine-D3 copy differs in bytes but is the same frames (0.2 meV). It is
  caught numerically and excluded.
- Split integrity: no selected train, validation or test frames lie within the 3τ guard of each other.
- **Synthetic** AR(1) check of the τ estimator (software only, not a physical result): unbiased for τ ≤ 10 steps, and
  biased low (median 30 vs 33) with a wide spread at τ = 33 steps over 1999 frames.
- **Not possible locally:**
  - SCF convergence per frame (no OSZICAR or OUTCAR).
  - Robust-z jump flags, e.g. the I_i spike of −0.26 eV for ~3 fs at 1.52 ps. These are consistent with state
    switching at the band edge or SCF anomalies; they could not be classified.

## Limitations, kept separate

- **Sampling:** one 2 ps segment per system. Equilibration history is unknown, PEAI and EHACl are non-stationary, and the
  slow organic/passivant modes are unresolved.
- **DFT model:** PBE + D3(zero), Γ only, no SOC, ENCUT 400 per the MD INCAR. The NAMD SCF INCAR is not stored locally, and
  dipole correction is unknown. No absolute or vacuum-aligned levels were used; only differences within a snapshot.
  The project's current label target is r2SCAN + D3(BJ), so these PBE gaps are not on that scale.
- **State assignment:** global KS gaps only. There are no projections, so perovskite-projected edges and trap-to-edge
  separations cannot be formed. The I_i systems are unassigned, and BCF's in-gap state is inferred, not projected.
- **Surrogate:** not attempted; there are no geometries.

## Next concrete actions

1. **Retrieve from the cluster** (QBD, `FAPI_MD_NAMD` 2025 campaign, for the Mar-10 runs and the Feb-6 runs):
   - the INCAR and OUTCAR of one CA-NAC frame per system (NELECT, ENCUT, IVDW, LDIPOL, `LOOP+` timing);
   - the XDATCAR or POSCARs of frames 0001–2000;
   - the source MD run and offset of each segment.

   That settles D3 vs no-D3, the I_i charge state and the per-SCF cost, and lets `selected_snapshots.csv` gain geometry paths.
2. **If the Feb-6 runs share settings, treat them as replicates and rerun the contrast with 2 trajectories per system.**
   Then run a bounded direct-sampling pilot for pristine vs PEAI-EHACl:
   - 4 independent trajectories per system from the MLIP engine, ≥ 10 ps each;
   - 25 single points per trajectory at ≥ 400 fs spacing;
   - same PBE+D3 Γ setup;
   - about 200 SCFs in total.

   The pilot measures σ_between directly and produces the geometry-labelled set that a later surrogate test would need.
3. **Reconsider a surrogate only if** the pilot shows the effect is reproducible (|Δ| > 3 SE between trajectories) *and* the
   intended use needs ≳10⁴ frames per system.

Prior art, not evaluated here: a local `VASP/NAMD_ML` folder holds earlier EGNN NAC/event predictors (`*.pth`), trained
on EIGTXT/NATXT files.
