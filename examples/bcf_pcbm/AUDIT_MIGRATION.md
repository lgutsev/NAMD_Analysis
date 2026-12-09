# Migrating from the standalone B diagnostic scripts

The six scripts in this directory still run with their original flags and
output filenames. Each is now a thin wrapper around `namd_analysis.audit`.
The package commands below do the same work for any system with an
`atom_groups.json`:

| old script | package command |
| --- | --- |
| `audit_oszicar_convergence.py` | `namd-analysis audit convergence ROOT` |
| `audit_vasp_convergence.py` | `namd-analysis audit convergence ROOT --outcar` |
| `check_band_switching.py` | `namd-analysis audit band-switching ROOT --atom-groups G --band-min 976 --band-max 981 [--frames ...] [--auto]` |
| `check_fragment_level_shifts.py` | `namd-analysis audit fragment-shifts ROOT --atom-groups G --band-min 976 --band-max 981 --reference-group perovskite --plot` |
| `plot_B_avoided_crossings_clean.py` | `namd-analysis audit crossings ROOT --atom-groups G --band-min 976 --band-max 981 --events-file B_events.json --plot` |
| `plot_B_avoided_crossings.py` | deprecated; forwards to the clean plotter |

## What changed

- **Fragment definition.** Pass `--atom-groups NuTest/B/atom_groups.json`.
  Without it, the wrappers rebuild the legacy carbon-count partition, so old
  numbers still reproduce. That partition assigns PCBM's 14 H atoms to PVSK,
  unlike the validated one; see `bcf_pcbm_audit_config.py`.
- **Band switching.** Every step is now classified: `index_reordering`,
  `character_exchange`, `collective_shift`, `single_band_jump` or `smooth`.
  The classification is written to `*_steps.csv`.
- **Fragment shifts.** Δmean and Δstd, and so R, now use the bands localized
  on the fragment in *both* frames. The old per-frame local-set difference is
  still in `d_pcbm_local_mean`. Columns are prefixed by fragment, for example
  `pcbm_rigidity_ratio` for the old `rigidity_ratio`.
- **OUTCAR audit.** The electronic iteration count now comes from the
  `Iteration N(M)` counter. The old parser could not see a NELM hit.
- **OSZICAR audit.** Rows carry `reason` instead of `notes`. NELM and EDIFF
  come from the frame's INCAR before the root INCAR. An INCAR that omits a
  tag now resolves to the VASP default.
- **Crossing figure.** The frame axis uses directory numbers. The wrapper
  warns if these differ from the row positions the old plotter used;
  `--legacy-row-index` reproduces the old axis. Only the frames the figure
  needs are parsed, serially unless `--nproc` > 1.
- **Provenance.** Every run also writes a JSON with its provenance and
  summary.

This is a software refactor; it does not revise any manuscript-facing
conclusion. Where a number can differ (the partition, the frame axis, the
shared-set rigidity), the old behaviour is still available and the difference
is documented, so any change can be checked rather than assumed.

## Validating B before relying on these outputs

`validate_B_provenance.py` runs on the machine holding B's files. It checks
the atom partition against B's own POSCAR (species order, fragment formulas,
covalent molecules, ions 269-282). It measures legacy vs validated partition
effects on B1-B4 and bounds them for the ensemble table. It also establishes
the directory / manifest / EIGTXT / NATXT frame mapping from the data. See its
docstring for the command line.
