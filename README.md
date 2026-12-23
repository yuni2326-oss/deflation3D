# Failure mechanisms and symmetry-guided mode recovery in neural Rayleigh-quotient eigensolvers for three-dimensional elasticity

Code, committed data and figures for a study of **sequential neural Rayleigh-quotient eigensolvers** on
three-dimensional linear elasticity. A network is trained to minimize the Rayleigh quotient of one mode at a
time; each earlier mode is removed from the trial space by a *deflation rule*. Such a solver can return a
stable quotient for the wrong mode. The study separates the causes and checks each from the solver's own
outputs:

- **energy integration**, the quadrature on which the Rayleigh quotient is trained and measured: a refinement
  ladder of audit grids tells whether a stage eigenvalue is resolved;
- **deflation**, how the stored modes are subtracted: the diagonal formula equals the exact projection only
  when the stored set is orthogonal in the quadrature in which the subtraction is applied, and a
  *residual-mass index*, read from the networks of an exact-projection run, predicts the stages that fail
  under the diagonal formula;
- **optimization**, which mode a stage settles on: an *order check* flags stage j when a later stage with a
  stable ladder reaches an audit eigenvalue below (1 − t) times that of stage j, and a *staged allocation*
  re-solves from the earliest flagged stage along further training paths, in a second and last round;
- **symmetry**, which reflection sector a mode belongs to: on L-brackets the two sectors of the reflection
  about the mid-thickness plane are solved separately, and their candidates are merged by audit eigenvalue
  (the *sector frontier*). A *joint-subspace* solver, which trains six networks together without deflation,
  is the baseline.

No check, selection or merge reads a reference solution; the finite-element references only score them. The
verification steps were developed on seven structures, the first pass was tested prospectively on an eighth,
the staged allocation was then run unchanged on two held-out geometries, and the sector frontier was run on
five L-brackets, three of them new. A strong-form (residual) solver with the same network, clamp, audit grid
and scoring is compared with the variational one.

The repository holds the finite-element references, every neural run as one record per (arm or path, mode,
seed) cell, the per-seed span diagnostics, the selections and plans of the staged allocation, the registry of
prespecified judgments with their predictions and outcomes, the verdicts of the registered tests, the post
hoc readings, and the modules that compute every interval and test from those records. Trained networks are
not included (see the end of *Committed artifacts*).

## Contents

```
eigen_benchmark/
  problems/p5_block.py      27-node hex FEM of the block: assembly, sparse/dense eigensolve,
                            Richardson ladder, tensor Gauss quadrature, audit-grid certification;
                            multi-block L- and T-brackets and the two-layer block (composite
                            quadrature, element-wise and pointwise Young's modulus); clamping at
                            x = 0 or at both ends
  neural/p5_neural.py       the sequential variational solver (vector MLP, hard clamp, four
                            deflation rules, Gauss-family or Monte Carlo quadrature, storage rules,
                            input normalization, Fourier input features, earlier stages taken from
                            the stored networks of other runs, networks restricted to one reflection
                            sector, mirror-paired Monte Carlo points)
  neural/p5_joint.py        the joint-subspace solver: six networks trained together on the trace of
                            the Rayleigh-Ritz pencil of the current points, modes extracted by
                            Rayleigh-Ritz on the audit grid
  neural/p5_pinn.py         the strong-form solver: interior residual, free-surface traction,
                            normalization and orthogonality penalties, a learned eigenvalue; the same
                            network, hard clamp, audit grid, ladder and scored outputs as above
  neural/deflation.py,      exact projection and W-orthonormalization used by the span
  neural/diagnostics.py       diagnostics
  drivers/run_p5.py         FEM references, cluster (degenerate-pair) detection, mode atlas
  drivers/run_p5_neural.py  experiment drivers: tau calibration, main grid, follow-ups, re-solving
                            one stage from stored networks, the staged allocation (paths, per-seed
                            selection, order-check plan, second round), the held-out geometries,
                            supervised fits for the representability probe, one stage or a whole
                            chain in one reflection sector, and its follow-ups
  drivers/run_p5_joint.py   the joint-subspace runs and their scoring
  drivers/p5_stats.py       every interval and test reported, recomputed from committed records,
                            including the selection rule, the order check, the merge of the sector
                            frontier and the verdict functions of the registered tests
  drivers/p5_posthoc.py     post hoc readings from committed records only: distance of the audit
                            eigenvalue from the top of the ladder, the order check and re-ordering of
                            the outputs, the order check at lower thresholds, the deepest drop
                            of a later stage below each stage, and the agreement of repeated runs;
                            also the summaries of the FEM references of four L-brackets and one
                            block, which solve the FEM again
  drivers/p5_registry.py    reads and counts the registry of prespecified judgments and writes its page
  drivers/p5_exploit.py     post hoc re-evaluation of stored networks: where the training grid misses
                            energy (by block and along the arms), its membrane, bending and
                            out-of-plane parts, stage shapes against FEM modes, Rayleigh-Ritz
                            extraction over the stored stages, the Green identity of the strong-form
                            operators, orthogonality defect, drift and span error of the stored
                            modes, the quotient that training minimized, the representability
                            probe on a selected chain, and the residual-mass index
  drivers/manifest.py       provenance (environment, git SHA at launch and at write time)
  render/figures_p5.py      figures, drawn from committed artifacts only (no FEM solve)
  quadrature.py, metrics.py shared numerics: Gauss-Legendre rules, MAC and classification
  tests/                    regression tests
docs/_generated/data/paper4/  committed artifacts (references, records, manifests, statistics)
docs/_generated/fig/paper4/   figures rendered from those artifacts
docs/paper4-p5/registry.md    registry of prespecified judgments: date, commit, quantity, prediction,
                              result, verdict and outcome
docs/paper4-p5/e33/           the registered test of the residual-mass index: calibration table,
                              thresholds, predictions, judgment script and its output
docs/paper4-p5/posthoc/       post hoc analyses of the sector, joint-subspace and follow-up runs:
                              scripts, outputs and a guide to the reported quantities
```

## Requirements

Python 3.12, NumPy 2.1, SciPy 1.17, mpmath 1.3, Matplotlib 3.11, pytest, and PyTorch 2.12 for the neural
solvers (tests that need PyTorch are skipped without it); pandas only for the judgment script in
`docs/paper4-p5/e33`. The committed artifacts were produced in an NVIDIA NGC PyTorch 26.04 container on GB10
(Grace-Blackwell) nodes; each manifest records the exact environment it was produced in. A GPU is
needed only to rerun the neural experiments; the tests, the statistics and the figures run on a CPU.

## Quick start

```bash
# regression tests (CPU)
PYTHONPATH=. python -m pytest eigen_benchmark/tests -q
# p5_stats.json, from the records
PYTHONPATH=. python -m eigen_benchmark.drivers.p5_stats
# post hoc readings, from the records
PYTHONPATH=. python -c "from eigen_benchmark.drivers import p5_posthoc as p; p.main(); p.threshold_main(); p.order_drops_main(); p.repeat_main()"
# verdicts of the sector, joint-subspace and follow-up runs, from the records
PYTHONPATH=. python -c "from eigen_benchmark.drivers import p5_stats as s, run_p5_joint as j; d = s.DATA_DIR; s.e35_verdict(d); s.e35_verdict(d, n_seeds=5); s.e36_verdict(d); j.e37_verdict(d); s.e38_verdict(d); s.e39_verdict(d)"
# figures: the current set, then the earlier ones
PYTHONPATH=. python -c "from eigen_benchmark.render import figures_p5 as f; [(f.MANUSCRIPT.get(n) or f.ALL[n])() for n in f.PLACED_WIDTH_IN]"
PYTHONPATH=. python -c "from eigen_benchmark.render import figures_p5 as f; [f.ALL[k]() for k in sorted(f.ALL)]"
```

`p5_stats` recomputes every interval from the committed records with a seed-cluster bootstrap (B = 20,000,
generator seed 12345). In the environment above, the statistics, post hoc and verdict lines reproduce the
committed `p5_stats.json`, `p5_posthoc.json`, `p5_posthoc_threshold.json`, `p5_posthoc_order_drops.csv`,
`p5_posthoc_repeat.json` and `p5_e35_summary.json` to `p5_e39_summary.json` exactly; other NumPy and BLAS
versions change the last digits of a few fitted coefficients in `p5_stats.json`. The manifests written next
to these files record the environment and the commit, so they change.

The `audit_distance` block of `p5_posthoc.json` counts the stable ladder cells of the runs up to the
residual-mass test (7,199 of the variational solver); it leaves out the raw-output diagonal arms
(`p5_posthoc.UNREPORTED_ARMS`) and the later sector, joint-subspace and follow-up runs
(`p5_posthoc.LATER_RUNS`).

`p5_posthoc.additional_main()` and `held_out_main()` solve the FEM of five geometries again (about 25
minutes on eight threads) and agree with the committed `p5_posthoc_additional_references.json` and
`p5_posthoc_held_out_references.json` to a relative 1e-9, except for one certification error at the rounding
floor (9.2e-13). The figure lines redraw the committed PNG files pixel for pixel, except that Matplotlib
3.11.1 adds a few rows of white margin at the top of `p5m_fig_algebra.png`, which was drawn with 3.11.0.

The registered test of the residual-mass index is judged by a script fixed before its runs:

```bash
cd docs/paper4-p5/e33
python paperC_E33_judgment.py judge predictions_chain.csv results.csv --rule chain --exact exact.csv --drift drift.csv   # judge_chain.txt
python paperC_E33_judgment.py judge predictions_all.csv results.csv --rule all                                          # judge_all.txt
```

`python -m eigen_benchmark.drivers.p5_registry` rewrites `docs/paper4-p5/registry.md` from `p5_registry.csv`.
The scripts in `docs/paper4-p5/posthoc` are run from the repository root; seven of them need only the
committed records and reproduce their committed output exactly, and the guide in that folder lists the others.

## The four deflation rules (arms)

| Arm | Name in code | Rule |
|---|---|---|
| (a′) | `diagonal` | subtract Σ_j (⟨u, R_j⟩ / ⟨R_j, R_j⟩) R_j using the raw stored outputs R_j |
| (a″) | `reorth_diagonal` | re-orthogonalize the stored outputs immediately before use, then the diagonal formula |
| (b) | `exact` | exact mass projection onto the stored span (Gram solve) |
| (b′) | `qr` | the exact projection computed through a QR factorization |

The diagonal formula equals the exact projection only when the stored set is orthogonal in the
quadrature in which the subtraction is applied; with raw outputs the residual is Φ(I − D⁻¹G) and
depends on the stored basis. Storage conventions (`storage="raw"` or `"orthogonalized"`) and
Monte Carlo training quadrature (`mc_points=`) are options of `solve_p5_neural`. The storage practice of
orthogonalizing the stored outputs on the audit grid and subtracting them with the diagonal formula is the
`diagonal` arm with `storage="orthogonalized"`.

## Reflection sectors and the joint subspace

`sector="minus"` or `"plus"` makes the trained network return N_s(x) = [N(x) ± S N(Rx)]/2 with
R: z → h − z and S = diag(1, 1, −1). The output lies exactly in one reflection sector and still satisfies the
hard clamp; "plus" holds the in-plane (membrane) motions and "minus" the out-of-plane bending and torsion.
`mc_paired=True` draws the Monte Carlo points as mirror pairs, half of them independent, so that the mass and
energy cross terms between the sectors vanish to rounding. Both options require a structure that is
symmetric about the mid-thickness plane; the two-layer block is refused.

In the sector frontier each sector has its own sequential solve, and only earlier stages of the same sector
enter the projection. `p5_stats.e36_next` decides from the audit eigenvalues which sector is solved for one
more stage, and `p5_stats.e36_merge` returns the merged spectrum. Every stage is a run of its own
(`run_p5_neural.e36_run(structure, sector, stage)`), which reads the stored networks of the previous run.

`p5_joint.solve_p5_joint` minimizes tr(M⁻¹A), where M and A are the mass and stiffness Gram matrices of the
six networks on the current points. It draws its points from the same generator seed as the sequential solve,
and network k starts from the initialization of stage k.

## Classification and fixed constants

Each cell is classified, in this order, as `invalid_quadrature` (Rayleigh quotient below the first
reference eigenvalue), `non_converged` (audit-grid tail variation above τ), `lower_mode_basin`,
`spurious`, or `correct` (matched mode equals the target, MAC ≥ 0.9, relative eigenvalue error ≤ 0.05).
A cell is *accurate* (`p5_stats.accurate`) when it meets the same three criteria without the convergence
gate; the lower-bound gate is kept. These rules and the constants below were fixed in code before the
registered runs they judge; the order check was also applied, post hoc, to the runs made before it.

| Constant | Value | Where |
|---|---|---|
| geometry | L = 1, b = 0.20, h = 0.04, ν = 0.29, E = ρ = 1, clamped at x = 0 | `p5_block.P5_GEOMETRY` |
| reference ladder | (12,4,2) → (24,8,4) → (48,16,8), Richardson | `run_p5.LADDER` |
| near-degeneracy rule | relative gap < 0.01 → scored as a cluster (subspace MAC) | `run_p5.GAP_RULE` |
| shape certification | adjacent-level subspace cos² ≥ 0.999 | `p5_block.SELF_MAC_THRESHOLD` |
| training quadrature | Gauss family nx 16–20 × ny 8–10 × nz 6–8, redrawn every 250 iterations | `p5_neural.FAMILY_*` |
| audit grid | (30, 15, 12); check grid (40, 20, 15) | `run_p5_neural.AUDIT_GRID` |
| main grid | 20 seeds, 20,000 iterations, 6 modes, width 128 × depth 5 | `run_p5_neural.GRID_*` |
| convergence gate τ | 5.0 (calibration seeds 9001–9008, 90th percentile rounded up) | `manifest_p5_tau.json` |
| ladder resolved | tail spread ≤ 1e-3 | `LADDER_RESOLVED` |
| selection | per seed, the candidate of lowest audit eigenvalue among those with tail spread ≤ 1e-3 | `p5_stats.E27_RULE` |
| order check | stage j (1–6) is flagged when a later stage, up to the look-ahead stage 7, has tail spread ≤ 1e-3 and an audit eigenvalue below (1 − 0.05) times that of stage j | `p5_stats.E30_ORDER_RULE` |
| sector frontier | per seed, the sector whose latest stage has the lower audit eigenvalue is solved for one more stage until seven candidates are available; the six of lowest audit eigenvalue are the spectrum | `p5_stats.E36_RULE` |
| rank scoring | output i of the merged, joint or sorted spectrum is accurate when it is not `invalid_quadrature`, its MAC with reference mode i is ≥ 0.9 and its relative eigenvalue error is ≤ 0.05; a seed is complete when all six outputs are accurate and ladder-resolved | `p5_stats.e36_position_ok` |
| staged allocation | round 1: paths `first` and `norm` at stages 1–6, `first` at stage 7; round 2, for seeds with a flag: `first`, `norm`, `ff` and `long` at the earliest flagged stage and the round-1 paths at the stages after it; the check is applied to the final chain, and a flag that remains is reported, not repaired | `run_p5_neural.E30_*`, `p5_stats.e30` |

The paths of the staged allocation are the first-pass setting (`first`), input normalization (`norm`),
fixed Fourier input features (`ff`) and a held-rate schedule (`long`: 80,000 iterations with the
learning-rate decay points of the first-pass schedule, so the low rate is held longer).

The structures carry their own references, audit grids, training families and τ, set in
`run_p5_neural`:

| Structure | Geometry | Audit grid | τ | Settings |
|---|---|---|---|---|
| baseline block | L = 1, b = 0.20, h = 0.04, clamped at x = 0 | (30, 15, 12) | 5.0 | `GRID_*`, `followup_settings` |
| thick block | the baseline block with h = 0.10 | (30, 15, 12) | 5.0 | `e26_settings("thick")` |
| clamped–clamped block | the baseline block clamped at x = 0 and x = L | (30, 15, 12) | 5.0 | `e26_settings("clamped2")`, `e28_settings`, `e30_settings` |
| square section | b = h = 0.10 | (30, 14, 14) | 0.5 | `e16_settings` |
| near-degenerate section | b = 0.105, h = 0.10 | (30, 14, 14) | 0.5 | `followup_settings("e18_*")`, `e26_settings("near")` |
| L-bracket | arm 1 [0, 1] × [0, 0.2], arm 2 [0.8, 1] × [0.2, 0.7], h = 0.1 | (24, 12, 12) | 10 | `e21_settings`, `e21b_settings`–`e21h_settings` |
| two-layer block | E = 1 below and 0.1 above z = h/2, h = 0.10 | (30, 15, 6), points per layer | 20 | `e22_settings` |
| T-bracket | stem [0, 0.8] × [0, 0.2], crossbar [0.8, 1] × [−0.25, 0.45], h = 0.1 | (26, 12, 12) | 10 | `e25_settings` |
| held-out block | the clamped–clamped block with h = 0.07 | (30, 15, 12) | 5.0 | `e31_settings("cc07")` |
| held-out L-bracket | the L-bracket with arm 2 [0.8, 1] × [0.2, 0.6] | (42, 12, 12) | 10 | `e31_settings("lb04")` |
| new L-bracket, arm 0.45 | the L-bracket with arm 2 [0.8, 1] × [0.2, 0.65] | (36, 12, 12) | 10 | `e36_base("lb045")` |
| new L-bracket, arm 0.55 | the L-bracket with arm 2 [0.8, 1] × [0.2, 0.75], h = 0.12 | (36, 12, 12) | 10 | `e36_base("lb055h12")` |
| new L-bracket, arm 0.60 | the L-bracket with arm 2 [0.8, 1] × [0.2, 0.8], h = 0.12 | (36, 12, 12) | 10 | `e36_base("lb060h12")` |

For the L- and T-brackets a quadrature grid (n_L, n_W, n_T) counts points per unit length along each arm,
across the width and through the thickness; for the two-layer block the third entry counts points per
layer. Uniform Monte Carlo training quadrature is available on every structure: on the brackets the
blocks are drawn in proportion to their volume, and on the two-layer block the points fall anywhere in the
box, with Young's modulus evaluated point by point. Input normalization divides the
coordinates the network sees by the bounding box of the domain (`input_scale`; the L-bracket from
`e21g_settings`); the hard clamp keeps the physical coordinate.
When the top ladder rung would not fit in node memory, the ladder is measured in point chunks
(`ladder_chunk`); point-wise states are independent, so the ladder is the same.
`oracle_fit` (the supervised-fit control) takes another structure's reference, held-out check grids
and the stored modes of another run to project against (`e21f_settings`, `e31p_settings`).
`grid_v2(stage_from=)` keeps the earlier modes as the networks stored by another run and re-solves
only the later stages (`solve_p5_neural(stored=)`); `p5_neural.MixedStoredStage` takes each stored stage
from the run selected for it, which is how the staged allocation passes its selections on. The random
stream is advanced by the samples the stored stages drew, so the new stage starts exactly as it did in the
sequential run (`e21h_settings`: a fourfold schedule, or width 256). `checkpoint_every=` writes
intermediate networks of the new stage and `save_hist=` its audit-grid Λ history (`p5_hist_<tag>.npz`).

## Committed artifacts

`docs/_generated/data/paper4/` holds, per run tag:

- `p5_neural_<tag>_records.jsonl`: one JSON record per (arm, condition, mode, seed) cell, with the
  outcome, matched mode, MAC, eigenvalue error, projected mass and quadrature-ladder values
- `p5_neural_<tag>.csv`: per-mode summary rows; `*_partial*` files and `p5_<tag>_progress.json` are
  per-mode checkpoints of a run in progress
- `p5_span_per_seed_<tag>.csv`, `p5_span_diagnostics_<tag>.csv`: stored-span Gram diagnostics
- `manifest_p5_neural_<tag>.json`: environment, settings and provenance of the run
- `p5_hist_<tag>.npz`: audit-grid Λ every 25 iterations of the stages a run solved (runs with `save_hist`)
- the records of the runs from `e35_*` on also hold the reflection sector, the reflection parity of the output
  (`parity`) and its MAC with every reference mode (`mac_ref`)
- `p5_reference*.{csv,json}`: FEM references; `p5_stats.json`: every reported interval and test
- `p5_e<nn>_<structure>_selection.json`, `p5_e<nn>_<structure>_r<round>_selection.json` and
  `p5_e<nn>_<structure>_plan.json`: the per-seed selections of the staged runs and the order-check plans
- `p5_e35_summary*.json`, `p5_e36_summary.json` to `p5_e39_summary.json`: the counts and verdicts of the
  registered tests of these runs
- `p5_registry.csv`: the registry of prespecified judgments (`docs/paper4-p5/registry.md` is its readable form)
- `p5_posthoc*.{json,csv}`: the post hoc readings of `p5_posthoc`; `p5_posthoc_repeat.json` compares repeated
  runs, and `p5_posthoc_held_out_references.json` and `p5_posthoc_additional_references.json` summarize the
  FEM references, reflection sectors and audit-grid certification of the two held-out geometries and the
  three new L-brackets
- `p5_rerun_<tag>_launch1_records.jsonl`: the stage-1 records left by two launches that were interrupted and
  repeated

Run tags: `v2` (main grid), `e2_*`–`e14*` (follow-up experiments), `e15r`/`e15b` (storage
convention under Monte Carlo quadrature), `e16sq_*` (square section), `e17_*` (training quadrature:
placement × redraw period), `e18_*` (near-degenerate section), `e19_*` (torsion–axial inversion:
budget and input normalization), `e20r_b4` (fourfold Monte Carlo sample), `e21lb_*` (L-bracket),
`e21lb_exact_g1` (L-bracket, family redrawn at every iteration), `e21lb_exact_dense` (L-bracket,
denser family with audit grid (30, 15, 12)), `e21lb_exact_mc1` (L-bracket, uniform Monte Carlo points
redrawn at every iteration), `e21lb_exact_hires` (L-bracket, high-resolution family with audit grid
(48, 24, 20)), `e21lb_exact_mc1_norm` and `e21lb_exact_norm` (L-bracket, input normalization with
uniform Monte Carlo points redrawn at every iteration and with the Gauss family),
`e21lb_s6_norm_x4`, `e21lb_s6_raw_x4` and `e21lb_s6_norm_w256` (L-bracket, only the mode-6 stage
re-solved from the stored networks of `e21lb_exact_mc1_norm` or `e21lb_exact_mc1`: a fourfold
schedule with and without input normalization, and width 256 with normalization), `e22bi_*`
(two-layer block).

Later runs:

| Tag | Run |
|---|---|
| `e21lb_s6_norm_x4lo`, `e21lb_s6_norm_ff` | L-bracket, the mode-6 stage re-solved from `e21lb_exact_mc1_norm`: the first-pass decay points over 80,000 iterations, and Fourier input features |
| `e24_pinn_thick`, `e24_pinn_lb`, `e28_pinn_thick_w10` | strong-form solver on the thick block and the L-bracket; the thick block with free-surface traction weight 10 (pilots in `p5_pilot_e24_*.csv`) |
| `e25tb_diag`, `e25tb_exact`, `e25tb_protocol` | T-bracket: the original setting with the diagonal and the exact rule, and Monte Carlo points redrawn at every iteration with exact projection and input normalization |
| `e26_thick_mc`, `e26_cc_mc`, `e26_near_mc`, `e26_bi_mc`, `e26_tb_raw_mc`, `e27_sq_mc` | first passes with uniform Monte Carlo points redrawn at every iteration and exact projection, raw coordinates: thick block, clamped–clamped block, near-degenerate section, two-layer block, T-bracket, square section |
| `e21lb_s6_raw_ff`, `e15b_s6_raw_ff` | the mode-6 stage re-solved with Fourier input features from `e21lb_exact_mc1` and from `e15b` |
| `e26_cc_mc_s2_ff`, `e26_cc_mc_s3_ff`, `e26_near_mc_s5_ff` | one stage re-solved with Fourier input features from the first pass |
| `e28_cc_s<k>_<path>` | clamped–clamped block, every stage on the paths `first`, `ff`, `long`, `norm`, and four re-initializations at stages 2 and 3; selection in `p5_e28_cc_selection.json` |
| `e28_lb_s6_reinit<r>`, `e28_nr_s6_<path>`, `e28_tb_s<k>_ff` | L-bracket stage 6 re-initialized four times; near-degenerate section stage 6 after the selection at stage 5; T-bracket, every stage of `e26_tb_raw_mc` re-solved with Fourier input features |
| `e29_lb_s7`, `e29_nr_s7` | one stage beyond the last reported mode, from the stored stages of `e21lb_exact_mc1` and `e26_near_mc` |
| `e30_<cc,nr>_r<round>_s<k>_<path>` | staged allocation on the clamped–clamped block and the near-degenerate section (`p5_e30_throughput.json`: measured cost per iteration) |
| `e31_<cc07,lb04>_fp`, `e31_<cc07,lb04>_r1_s<k>_<path>` | held-out geometries: first pass and staged allocation |
| `e31_b3_cc_hr` | clamped–clamped block, the same budget spent evenly: the held-rate schedule with 49,400 iterations per stage, no check and no selection |
| `e31r_lb04_s6_<ff,long>` | held-out L-bracket, stage 6 re-solved post hoc on the chain selected in the first round |
| `e32_tb_orth_mc`, `e32_b283_orth_mc`, `e32_b283_exact_mc` | storage practice on the T-bracket; baseline block with 283 Monte Carlo points under the storage practice and under the exact projection |
| `e33_thick_orth_mc`, `e33_bi_orth_mc` | storage practice on the thick block and the two-layer block: the registered test of the residual-mass index |
| `e35_<shape>_s6_<m,p,mq,q>` | stage 6 re-solved from the stored stages 1–5 of the first pass: minus sector, plus sector, minus sector with mirror-paired points, full field with mirror-paired points; `_n5` marks the five-seed pilot of `m` and `p` |
| `e36_<shape>_<m,p><k>` | sector frontier, stage k of the minus or plus sector, mirror-paired points |
| `e36_<shape>_ps` | the ordinary sequential solve with seven stages on the three new L-brackets |
| `e37_<shape>_joint` | joint-subspace solver, ten seeds, on the held-out and the three new L-brackets |
| `e38_<shape>_<m,p><k>` | sector frontier with twice as many mirror-paired points as independent points of the first pass |
| `e39_<shape>_m1ext`, `e39_<shape>_m1reinit`, `e39_<shape>_m2prop` | follow-ups of `e38`: the first minus stage for 40,000 iterations, the same stage with new initial networks, and the second minus stage on the networks of `m1ext` |

In these tags `<shape>` is `lb05` (the L-bracket), `lb04` (the held-out L-bracket), `lb045`, `lb055h12` or
`lb060h12` (the new L-brackets).

Supervised fits are in `p5_e1_oracle_fit*.csv` (among them the L-bracket in `_e21f_m{6,8}`, and the held-out
L-bracket in `_e31p_lb04_m{6,7}` and in `_e31q_lb04_m{6,7}`, refitted with the networks kept), the post hoc
exploitation analyses in `p5_exploit_*.csv` (among them the membrane, bending and out-of-plane split in
`p5_exploit_strain_e21.csv` and `p5_exploit_strain_e21g.csv`, stage shapes against FEM modes in
`*_mode6*.csv` and `*_stage_mac.csv`, Rayleigh-Ritz extraction in `p5_exploit_rr_*`, the Green identity of
the strong-form operators in `p5_exploit_green_*.csv`, drift and its closed form in
`p5_exploit_e32_drift_*.csv`, the quotient that training minimized in `p5_exploit_e32_mechanism.csv` and
`p5_exploit_e32_decomposition.csv`, the probe on the chain selected in the first round in
`p5_exploit_e31q_probe_chain.csv`, the residual-mass index and the drift read before its test in
`p5_exploit_e33_zeta0_*.csv` and `p5_exploit_e33_drift_pre.csv`, and the energy along the arms and the stage
shapes of the L-bracket figure in `p5_exploit_e1_lbracket_*.csv`), and the mode atlases of the L-bracket,
the two-layer block and the T-bracket in `p5_mode_{shapes,atlas}_<structure>.*`.

Trained network parameters (up to about 90 MB per run, 7.9 GB in all) and the intermediate networks of the
re-solved stages are not included. The post hoc analyses of `p5_exploit` and the projection step of the
supervised fits re-read them, so their outputs are committed here but cannot be regenerated from this
repository alone; the networks can be retrained from the committed seeds and settings.

Manifests written before the launch-provenance field existed record the repository head at write
time rather than at launch. Inside the containers used here `git status` is refused (the repository
is owned by another user), so the `git_dirty` written at the top level of a manifest is not reliable;
read the `launch` field, which carries the commit and the dirty flag passed in by the runner. FEM
reference manifests carry `launch` from the L-bracket onward.

## Figures

| File | Content |
|---|---|
| `p5m_fig_two_failures.png` | quadrature error and mode skipping on the L-bracket |
| `p5m_fig_pipeline.png` | training quadrature, deflation and independent evaluation in the solver |
| `p5m_fig_algebra.png` | deflation on fresh samples and the test of the residual-mass index |
| `p5m_fig_sectors.png` | stage-6 candidates of the two reflection sectors and the order of the merged candidates |
| `p5m_fig_order_check.png` | largest decrease of the audit eigenvalue at a later stable stage |
| `p5m_fig_modes3d_plain.png` | finite-element mode shapes of six structures |
| `p5_fig_stage6.png` | audit eigenvalue of stage 6 on the L-bracket during training under several schedules |

The other files (`p5_fig_*.png`) are figures of earlier versions.

## License

MIT License (see `LICENSE`). It covers the code, the data and the figures.
