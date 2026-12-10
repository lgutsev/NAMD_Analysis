# Post-NAMD audit

A NAMD trajectory is only as good as the electronic-structure snapshots
underneath it. When a KS energy jumps between two frames, several very
different things can be behind it. Each has a different consequence for what
the NAMD populations mean:

| cause | what it is | what it does to the NAMD result |
| --- | --- | --- |
| SCF failure | the frame's eigenvalues are not self-consistent | one bad frame, and its couplings with its neighbours are suspect |
| band-index switching | the energy order changed, so a fixed index names a different state | a labelling effect of the adiabatic basis |
| fragment-character exchange | the composition carried by an index changes through mixing | a genuine change in what the occupied state is |
| collective manifold motion | a fragment's levels move together, spacing preserved | a change in relative level alignment |

`namd_analysis.audit` separates these after a campaign has run. It does no
DFT and no NAMD, and it never modifies an input.

```bash
namd-analysis audit convergence     ROOT
namd-analysis audit band-switching  ROOT --atom-groups atom_groups.json --band-min 976 --band-max 981 --auto
namd-analysis audit fragment-shifts ROOT --atom-groups atom_groups.json --band-min 976 --band-max 981 --plot
namd-analysis audit crossings       ROOT --atom-groups atom_groups.json --band-min 976 --band-max 981 \
                                         --events-file B_events.json --plot
```

`ROOT` holds numbered frame directories (`0001/`, `1574/`, ...), each with a
PROCAR, and an OSZICAR and INCAR for the convergence check. Frames are named
by the number on the directory, never by their position in a list.

The fragment-resolved checks have two other inputs:

- `--projection-manifest` points at the manifest a character run already
  uses.
- `--projection-character projection_character.csv --eigtxt EIGTXT --bmin 976`
  reuses a character run's output and opens no PROCAR at all.

The same functions are available from Python:

```python
from namd_analysis.audit import (
    audit_oszicar_convergence, audit_outcar_convergence,
    analyze_band_switching, analyze_fragment_level_shifts, analyze_crossing_window,
    load_fragment_series_from_frames,
)
```

## The fragment definition is an input

No audit knows what a fragment is. Every fragment-resolved check takes an
`AtomGroupMap`: the same `atom_groups.json` (one-based PROCAR ions) a
character run uses. Each band's weights are normalized over the declared
groups by `character.group_band_weights`, the same routine the population
analysis uses. So an audit and a population can never disagree about what
"PCBM character" means.

A rule of the kind "the first 27 C are perovskite" is a property of one
structure. It lives with that study. For the BCF/PCBM study it lives in
[examples/bcf_pcbm/bcf_pcbm_audit_config.py](../examples/bcf_pcbm/bcf_pcbm_audit_config.py),
and it is kept there only to reproduce the original scripts (see
[below](#study-specific-assumptions)).

## Convergence: were the snapshots converged?

`audit convergence` reads the last electronic step of the last SCF cycle of
every frame's OSZICAR. That is a few kilobytes per frame, so a 2000-frame
campaign takes seconds. `--outcar` reads OUTCAR instead, which is slower but
deeper. It checks:

- normal termination;
- the `Iteration N(M)` counter;
- both energy-change criteria;
- VASP's own "EDIFF was not reached" message.

The iteration count comes from the counter, not from `DAV:` lines, because
OUTCAR does not normally contain those.

Each frame gets:

- the final algorithm;
- the final iteration, with NELM;
- the final dE, with EDIFF;
- where NELM and EDIFF came from: explicit value, frame INCAR, root INCAR, or
  the VASP default when an INCAR exists but omits the tag;
- a status and the reason for it.

| status | meaning |
| --- | --- |
| PASS | final iteration < NELM and \|dE\| ≤ EDIFF |
| WARN | readable, but NELM, EDIFF or the final dE could not be established |
| FAIL | missing/empty file, NELM reached, or \|dE\| > EDIFF |

Reaching NELM is a FAIL even when the last |dE| is below EDIFF. VASP stops at
NELM whether or not it converged, and the OSZICAR dE is only one of the two
quantities its criterion tests.

The run-level summary lists:

- frames audited;
- PASS / WARN / FAIL counts;
- the failed frame IDs.

For example, trajectory B currently audits as 2000 frames, 1999 PASS, 0 WARN
and 1 FAIL. The failure is frame 1574: its final DAV iteration is 120 = NELM,
with |dE| = 1.9342e-6 eV against EDIFF = 1e-6 eV. This is an example, not a
constant anywhere in the code.

**Establishes:** the SCF met its own stopping criterion. **Does not
establish:** that EDIFF was tight enough for the question, or anything about
the functional, basis or k-point sampling.

## Band switching: what is a one-frame kink?

`audit band-switching` inspects frames you name (`--frames`), jumps it finds
itself (`--auto`, one-frame |ΔE| ≥ `--jump-threshold` between *consecutive*
frames only), or both. It reports three things:

- For every frame within `--radius` of a centre, and every band in the
  window: the KS energy, every fragment weight, and the dominant fragment.
- For every step between loaded neighbours, a classification.
- The assignment that follows states by character: a linear assignment on
  the overlap of fragment-weight vectors between the two frames.

The step classifications:

| classification | meaning |
| --- | --- |
| `index_reordering` | a clean label swap: states keep their composition, the energy order changed, so neighbouring indices trade states |
| `character_exchange` | the composition carried by an index changed through mixing; no relabelling restores it |
| `collective_shift` | several bands moved together in the same direction, identity unchanged |
| `single_band_jump` | one band jumped with no character change; unexplained, inspect it |
| `smooth` | nothing crossed the thresholds |

The assignment has three safeguards:

- Ties between states of indistinguishable character (three PCBM-like
  levels, say) are broken by energy continuity.
- A non-identity match must beat the identity by a margin.
- A dominance flip smaller than `min_weight_change` is noted, not counted.

It can only match states inside the band window. A step involving an edge
band is flagged, because a state entering from outside cannot be excluded.

A fixed-index jump always means some *state* moved that far. VASP sorts
bands by energy, and sorting cannot enlarge a change. A relabelling changes
which state an index names, not how far the states moved.

**A small gap is never read as an avoided crossing here.** One step cannot
tell a mixing region from a clean swap sampled coarsely. That needs a window
(see crossings below).

## Fragment-level shifts: did a manifold move rigidly?

`audit fragment-shifts` generalizes the PCBM common-mode test to every
declared fragment. For each fragment g and frame, over the band window:

- the fragment-weighted centroid and spread;
- the *local set*: bands with weight on g ≥ `--character-min` (default 0.8),
  with its mean, standard deviation and range.

For each pair of consecutive frames, measured on the bands localized on g in
**both** frames (so a band joining or leaving cannot pose as a shift):

- Δmean and Δstd;
- the same-sign fraction of the individual shifts;
- the rigidity ratio

  R = |Δσ_fragment| / |ΔE_centroid|

  with Δσ the change of the local-set standard deviation and ΔE the change of
  its mean;
- the deformation: max_b |ΔE_b − Δmean|, and its ratio to |Δmean|.

A step is a *candidate coherent shift* when all of these hold:

- |Δmean| ≥ `--shift-threshold` (0.12 eV);
- same-sign fraction ≥ 0.75;
- R ≤ 0.40;
- at least two bands are shared.

Low R means the levels moved together with their internal spacing nearly
preserved: an approximately rigid translation of the manifold.
`--reference-group` adds each centroid relative to another fragment's (a
relative alignment).

**This is a diagnostic, not proof of electrostatic origin.** Coherent level
motion with preserved internal spacing is consistent with transient relative
level-alignment changes. Assigning the microscopic origin specifically to
electrostatic potential fluctuations would require an independent
potential-alignment analysis, such as LOCPOT.

## Crossings: named event windows

`audit crossings` takes named windows. They can come from `--event
NAME=FIRST:LAST`, `--control-event`, or `--events-file`. The file can be a
flat `{"B1": [1488, 1492]}` object, an object with `frames` and `bands` per
window, or the `episodes` / `control_episodes` blocks of a production
profile. `--event-bands NAME=978,979` names the bands an event concerns.

For each window, and each pair of its bands, it reports:

- the energies of both bands at every frame (plus `--padding` context);
- the minimum gap and its frame, and the gaps at the window edges;
- both bands' fragment character at the edges and at the minimum gap;
- the character contrast D = ½ Σ_g |w_ag − w_bg|;
- whether the pair **exchanged** dominant character across the window;
- the SCF status of every window frame (from OSZICAR, when ROOT is given);
- with `--natxt --eigtxt --bmin`, the largest |NAC| between the two states in
  the window, and |NAC| at the minimum gap.

Labels are conservative:

| label | condition |
| --- | --- |
| `avoided_crossing_like`, "consistent with an avoided crossing" | exchange across the window, an interior gap minimum ≤ `--gap-threshold`, and the states most mixed at that minimum |
| `character_exchange_region` | exchange, without that single interior minimum |
| `small_gap_without_exchange` | close in energy, identities kept; **not** read as an avoided crossing |
| `no_exchange` | neither |
| `control` | a control window; never given a crossing label |

Nothing here *confirms* an avoided crossing. That is a statement about
diabatic states and their coupling, and a PROCAR plus an EIGTXT contain no
diabatic transformation.

**Windows are never pooled.** B1–B4 are four regions of one recycled nuclear
trajectory, not four replicates. Each is analyzed on its own frames only, and
the output has no cross-window statistic of any kind.

## Figures

`--plot` writes `.png` and `.pdf`. The crossing figure has one compact panel
per window:

- a shaded event window;
- markers coloured by mixing the fragment colours with each sample's weights;
- optional faint context bands (`--no-context`) and band-number labels
  (`--no-band-labels`);
- the event name as the only text on the axes.

Everything diagnostic goes to the CSV, TXT and JSON files instead.
`--group-color NAME=COLOR` sets the colours.

## Outputs and provenance

Every check writes a CSV table, a plain-text summary and a JSON file. The
JSON records:

- package version, and from a checkout the git commit, branch and a dirty
  flag;
- input path and series source (frame directories, manifest, or character
  CSV + EIGTXT, with the declared EIGTXT frame and band conventions);
- the frame range, including holes inside it;
- the band window;
- the fragment definition's source file, its SHA-256 fingerprint and group
  sizes;
- NELM/EDIFF sources;
- every threshold;
- every event definition.

Outputs are not overwritten without `--overwrite`. `--cache` stores a parsed
series; it is reused only if its band window and atom-group digest match,
and refused otherwise. PROCAR parsing is serial unless `--workers N` is
given.

## A worked reasoning chain

Here is how the audits combine for a trajectory-B excursion, and where the
argument stops.

```
SCF convergence verified                         (audit convergence: PASS at and around the frame)
+ multiple fragment-localized levels move coherently   (fragment-shifts: same-sign fraction ≈ 1)
+ internal spacing is nearly preserved                 (fragment-shifts: low R, small deformation)
+ fragment identity remains stable                     (band-switching: collective_shift, not a relabelling)
= strong evidence that the excursion is not a simple SCF/numerical glitch
```

That conclusion is about what the excursion is *not*. It is distinct from the
stronger claim

> "the shift is caused by electrostatic potential fluctuations",

which these audits do not establish. It would need an independent
potential-alignment analysis (for example a carefully aligned LOCPOT
reference), which this package does not perform.

## Study-specific assumptions

These belong to the FAPI/BCF/PCBM study and live in `examples/bcf_pcbm/`,
not in the library:

- **Band window 976–981.** The six-state NAMD basis of this study.
- **B1–B4 windows and their bands**
  ([B_events.json](../examples/bcf_pcbm/B_events.json)). They are the same
  windows as `production_profile.json`, which a test checks.
- **Thresholds.** The 0.12 eV jump/shift threshold, 0.8 localization, R ≤ 0.40
  and same-sign ≥ 0.75 are the values the original B diagnostics used. They
  are defaults, not properties of any system; every run records them.
- **Colours and legend labels** of the clean figure.
- **The legacy carbon-count partition.** The original scripts built fragments
  as "first 27 C → PVSK, next 18 C → BCF, remaining C → PCBM, O → PCBM,
  B/F → BCF, everything else → PVSK".

  With this structure's species order (B, C, F, H, I, N, O, Pb, inferred from
  the validated ranges), that rule sends PCBM's 14 H atoms (ions 269–282) to
  PVSK. The validated `atom_groups.json` and the `bcf_pcbm` preset assign them
  to PCBM; a test pins the difference.

  `examples/bcf_pcbm/validate_B_provenance.py` checks this against B's
  actual POSCAR, including which heavy atom each of ions 269–282 is bonded to.

  The wrappers fall back to the legacy rule only when `--atom-groups` is not
  given, and say so on stderr. The legacy `pvsk_bcf_pcbm_weights.npz` cache
  was built with it.
- **The legacy frame axis.** The original plotters used the row position in
  the sorted directory list as the frame number. That equals the directory
  number only when numbering starts at 0000 with no gaps. The clean-plotter
  wrapper checks this for every event frame and warns on a mismatch;
  `--legacy-row-index` reproduces the old convention.
- **Single spin, single k-point.** The package reader refuses multi-spin and
  multi-k PROCARs rather than selecting one. The old scripts' `--spin` and
  `--kpoint` accept only 0.
