# Reasoner–Forecaster Coevolution for Multimodal Time Series Forecasting

**Yuhan Chen · FYP milestone · December 2026**

[Milestone report, 8 December](report/milestone-2026-12-08.pdf) · [Evidence guide](EVIDENCE.md) · [Verification output](verification.txt) · [Attribution and AI assistance](PROVENANCE.md)

Does a forecaster benefit from repeatedly updating the reasoner that supplies its covariates? This project extends CoCo with five alternating rounds. In each round, the current forecaster scores candidate forecasts, the reasoner takes 20 updates, and five new trajectories per training window supply the covariates for 320 forecaster updates.

## Findings

On 1,010 historical TimesX test windows, alternating training reached **0.879848 nMAE** compared with **0.886273** for sequential training. Lower is better. This single-seed comparison matches optimiser updates. Alternating training generated 127,750 trajectories for forecaster training, compared with 25,550 for the sequential control. The two runs also differ in reasoner lineage. These results leave the contribution of changing the reward model unresolved.

| Experiment | Development · 418 windows | Historical test · 1,010 windows | Source |
| --- | ---: | ---: | --- |
| Sequential, 100 R updates and 1,600 F updates | 0.651951 | 0.886273 | [Original comparison](evidence/schedule/final_comparison.json) |
| Alternating, 100 R updates and 1,600 F updates | 0.650662 | 0.879848 | [Original comparison](evidence/schedule/final_comparison.json) |
| History only, 1,600 F updates, **12 December follow-up** | 0.640391 | 0.875607 | [Five-round control](evidence/followup/history/rescore.json) |

**After the report.** The new history-only control scored lower on both panels. It ran on different hardware. The result limits the evidence for an incremental benefit from reasoner covariates. The original report retains the 640-step baseline available when it was written.

## Verify the evidence

From a checkout of this repository, run the following with Python 3.10 or newer. Verification uses the standard library and runs offline on CPU.

```sh
python3 tools/verify.py
```

The script verifies file hashes, the validation split, matched window IDs, training records, prediction seal references and score aggregates. It rebuilds the numbers behind Tables 1–4 and Figure 1, including the event probe's clustered intervals. The CiK comparison uses archived per-seed scores. For the scope and precision of each check, see the [evidence guide](EVIDENCE.md).

## Repository map

| Directory | Contents |
| --- | --- |
| [report](report/) | Original eight-page milestone report |
| [experiments](experiments/) | Project code for training, evaluation, ablations and follow-up designs |
| [evidence](evidence/) | Frozen split assignments, training logs, model lineage, scores and seals |
| [tools](tools/) | Standalone verifier |
| [provenance.json](provenance.json) | Source identifiers, original SHA-256 hashes and changes made for the archive |

This private repository is a dated import for assessment. Git history records the packaging of the research. The dated run folders, training records and hashes document the underlying experiments. Full training requires separately obtained data, model checkpoints and the original runtime layout.
