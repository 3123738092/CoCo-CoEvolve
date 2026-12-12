# Milestone evidence guide

The [8 December report](report/milestone-2026-12-08.pdf) uses **Table 4** for the paired 3 × 3 comparison. The corresponding experiment directory retains its earlier working name `coco_table5_seq_matrix_20261208`. The results below refer to the printed report numbers.

## From the report to the records

| Report location | Evidence | What to check |
| --- | --- | --- |
| Section 4, data and evaluation | [Dataset freeze](evidence/splits/freeze.json), [validation roles](evidence/splits/validation_roles.json), [draw schedule](evidence/splits/window_schedule.json) | Full-horizon time boundaries, source counts, validation subdivisions and the recorded training draws for steps 41–100 |
| Table 1, page 5 | [TimesX errors](evidence/fusion/timesx.json), [CiK seed scores](evidence/fusion/cik.json), [interface implementation](experiments/fusion_morphology_A_20261205/fit_interface.py) | Average seeds 45, 46 and 47 for each budget and input. The table compares full pipelines with different upstream models. |
| Table 2, page 5 | [History mask and full inputs](evidence/schedule/long/diagnostics/historical/R40/F2_R40/scores.json), [dispersion masks](evidence/ablation/historical/scores.json), [separate history fit](evidence/schedule/long/diagnostics/historical/R40/F2_history/scores.json) | Hold R40 and F2 fixed for input masks. The separate 640-step history model has different fitted weights. |
| Section 5.1.3, page 5 | [Prediction seal](evidence/events/predictions_seal.json), [four-condition scores](evidence/events/scores.json), [event scoring code](experiments/coco_timesx_20261127/score_evidence_probe.py) | The same 48 development windows cover 42 series. R20 and the published CoCo forecaster stay fixed. The verifier repeats the source-stratified series bootstrap. |
| Figure 1, page 6 | [Early readouts](evidence/schedule/early/evaluations/), [later readouts](evidence/schedule/long/alternating/), [numeric curve](verification.txt) | Eleven alternating checkpoints. Original and empty context each use the same 1,010 historical windows. |
| Table 3, page 6 | [R40/F1](evidence/schedule/supplement/results/fixed_R40/historical/F1/), [R40/F2](evidence/schedule/early/evaluations/R40_control/), [R60 and R80](evidence/schedule/midpoints/midpoint_scores.json), [R100 comparison](evidence/schedule/final_comparison.json) | Eight matched update points. The sequential controls are separate fixed-R training runs at each target R budget. |
| Table 4, page 6 | [Paired matrix](evidence/matrix/paired_matrix.json), [historical cells](evidence/matrix/historical/), [development cells](evidence/matrix/development/), [comparison code](experiments/coco_table5_seq_matrix_20261208/matrix.py) | Rows select the source used to train F2. Columns select the source supplied at prediction. The common F1, seed and all 5,110 lookback-noise matches are recorded. |

**Precision note for Table 3.** The [sequential R100/F4 score](evidence/schedule/long/fixed_f0/R100/historical/F4/scores.json) is 0.889149574917997. Direct rounding to four decimals yields 0.8891. The report prints 0.8892, consistent with first rounding to 0.889150. This leaves the ordering unchanged. Use the archived floating-point scores for comparisons.

## Reading the controls

- **R** denotes cumulative reasoner updates. Each **F** round takes 320 forecaster updates. Sequential training uses F0 to score R and reuses the final R's covariates for all F rounds. Alternating training refreshes both the reward forecaster and the training covariates.
- **X** is the 96-step target history. **M** is the pointwise median of five reasoner trajectories. **C** contains future trajectory variance and a separately generated lookback noise channel. Empty context still allows R to see the history and time grid.
- **nMAE** averages each window's 12-step MAE divided by its history standard deviation, with scale one for a constant history. Lower is better. CiK uses its own RCRPS metric on 355 windows.
- **Table 4 labels.** `R40_seq` and `R40_alt` are local branches from the same R20, scored during training by F0 and F1 respectively. Both branches took 20 additional updates. These labels have a narrower meaning than the schedules in Table 3.

The dataset freeze contains 5,110 training windows, 1,152 validation windows and 1,010 historical test windows. The initial split excludes 834 boundary-crossing windows. The validation split retains 418 development and 438 acceptance windows, excluding another 296 windows that straddle 1 July 2025. The coevolution comparison reserves the 438 windows. The separate fusion study has already evaluated these IDs. The historical test panel has been evaluated repeatedly.

## Training and design records

- [Alternating schedule](experiments/coco_timesx_r100_20261204/run_alternating.sh) and [forecaster loss excerpts](evidence/schedule/long/alternating/forecaster_updates.log) cover the continuation from R60/F2 to R100/F5.
- [Sequential R](experiments/coco_timesx_r100_20261204/run_control_r.sh), [sequential F](experiments/coco_timesx_r100_20261204/run_control_f.sh) and [forecaster loss excerpts](evidence/schedule/long/fixed_f0/forecaster_updates.log) document five F rounds after the fixed-reward continuation.
- [Forecaster optimiser](experiments/coco_timesx_r100_20261204/fit_round.py), [checkpoint continuation](experiments/coco_timesx_r100_20261204/continue_r.py) and [masked evaluation](experiments/coco_timesx_r100_20261204/evaluate_cache.py) implement the main experiment. The log excerpts contain the original `F_update` lines, with steps restarting at each round.

## Evidence added after the report

| Experiment | Evidence and interpretation |
| --- | --- |
| Late reward switch, 9 December | [Protocol](evidence/followup/plateau/PROTOCOL.md) and [results](evidence/followup/plateau/final_results.json). Both branches started at the same R100/F4 and added 20 R and 320 F updates. Using F4 for rewards yielded 0.883318 on historical test versus 0.882594 for F0. The predefined criterion for extending this branch was unmet. |
| History-only baseline, 12 December | [Training and evaluation records](evidence/followup/history/), [rescored means](evidence/followup/history/rescore.json) and [history-only readout](experiments/coco_timesx_r100_20261204/history_q50.py). A fresh five-round fit uses only the target history. Shared cache metadata in the training records comes from the common data loader. The model reads channel zero. At 640 updates this rerun scored 0.900211 versus the original 0.900199. |
| Four-arm reward study | [Initialisation](evidence/followup/anchor/r0_receipt.json), [first-step audit](evidence/followup/anchor/first_step_audit.json) and [reward implementation](experiments/anchor_r0_f0_20261206/group_judge.py). These establish the starting conditions only. |
| Fixed reward with refreshed covariates | [Training script](experiments/followup/refresh27.sh). The design reuses fixed-F0 reasoner checkpoints and regenerates the training inputs at successive rounds. This snapshot makes no endpoint claim for that control. |

## Verification boundary

[The verifier](tools/verify.py) starts from per-window errors or, for CiK, three seed-level scores. It checks the integrity of the archived files, ID alignment and recorded seal references. It can recompute means without redistributing target labels, forecasts or model weights. A fresh inference run would require the original external assets. The earlier exploratory text experiments discussed in Section 3 and the off-diagonal endpoint swaps on page 7 are described in the report and lie outside this score archive.
