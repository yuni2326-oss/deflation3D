# Post hoc analyses of E35–E39

These scripts compute the quantities that the study reports beyond the registered verdicts
(`p5_e35_summary.json` to `p5_e39_summary.json`) for the reflection sectors, the joint-subspace solver and
their follow-ups. None of them is a judgment. Run them from the repository root; each prints its results, and
the committed `.txt` files are those outputs. The printed text is in Korean; the tables below say where each
reported quantity is, and the glossary translates the labels.

## From the committed records

| Script | Reported quantities |
|---|---|
| `e35_e37_posthoc.py` | E35: mode reached, eigenvalue errors, MAC, parity and cost of each condition at stage 6, agreement with the pilot, margin between the plus and minus candidates. E36: errors at each rank, failing cells of the sector frontier, rounds of the merge rule, GPU-hours, share of stage 7. E37: errors, MAC and parity at each rank, paired seeds, cost. Complete seeds at eigenvalue tolerances of 0.05, 0.07 and 0.10 |
| `e38_posthoc.py` | GPU-hours of E38 against E36; median and largest errors at each rank for E38, E36 and the sequential solves; failing seeds; tolerances of 0.05, 0.07 and 0.10; the arm 0.55 against the sorted sequential solve; the scored predictions |
| `e38_cells.py` | every cell that is not accurate and ladder-stable in E38 or E36, seed by seed: corrected, unchanged and new failures |
| `e39_tables.py` | E39: targets and controls at ranks 1 and 3, errors during the longer schedule, audit quotients before training and their ranks, start quotients of the second minus stage, GPU-hours, largest tail spreads |
| `e39_prop_posthoc.py` | second minus stage on the longer first stage: controls, start quotients, rank correlation of the changes |
| `e39_late_fluct.py` | range of the audit error over the 41 snapshots of the last 1,000 iterations, seed by seed |
| `e39_last_decay.py` | the same 41 snapshots: inaccurate cells at ranks 1–5 for E36 and E38, and the position of the last snapshot |

## From stored networks

The trained networks are not in this repository, so these outputs cannot be regenerated from it alone. The
`.json` files hold the values behind the text.

| Script | Reported quantities |
|---|---|
| `e38_phase0_equiv.py` | paired samples of 2B points against B independent points: quotients, gradients and cross-sector mass products (uses initial networks only, so it runs without stored files) |
| `e38_prep_diag.py` | A: spread of the training quotient of fixed networks with paired and independent points. B: Rayleigh–Ritz extraction within each sector of E36. C: Rayleigh–Ritz extraction over the seven stages of the sequential solve. D: mass fraction of each reference mode in the span of the six joint networks and of the sequential stages |
| `e38_aux.py R` | Rayleigh–Ritz extraction within each sector of E38 |
| `e38_aux.py S` | membrane, bending, out-of-plane and cross parts of the strain energy at ranks 1 and 3 |
| `e38_b.py` | B1: audit margins of neighboring candidates in the merged spectrum. B2: excess energy carried by the reference modes and by the remainder. B3: audit quotients before training, decrease over the last third of the schedule, and overlap of the initial network of the second minus stage with the stored first stage (only this last part reads networks) |
| `e38_b_seeds.py` | the same initial quantities for six initialization streams |

## Labels

| Label | Meaning |
|---|---|
| lb05; lb04; lb045, lb055h12, lb060h12 | L-bracket; held-out L-bracket; new L-brackets with arms 0.45, 0.55 and 0.60 |
| SF-B, E36 SF; SF-2B | sector frontier of E36; of E38, with twice the paired points |
| m1–m4; p1–p3 | stages of the minus sector; of the plus sector |
| m, p, mq, q (E35) | minus sector; plus sector; minus sector with paired points; full field with paired points |
| ext, reinit, prop (E39) | longer first stage; new initial networks; second stage on the longer first stage |
| PS, 첫 통과; 정렬(+1) | sequential solve; its seven outputs sorted by audit eigenvalue |
| 자리; 칸; 시드 | rank; cell; seed |
| 정확·안정; 완전; 틀린 칸 | accurate and ladder-stable; complete; failing cell |
| 사다리; 꼬리 폭 | ladder; tail spread |
| 표적; 대조 | target seeds 12 and 18; the other seeds, or the same modes in the sequential solve |
| 중앙; 최대; 범위 | median; largest; range |
| 학습 GPU-시간 | training GPU-hours |
