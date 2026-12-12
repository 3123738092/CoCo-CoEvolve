# Sources, contribution and verification scope

## Project work

The archive documents Yuhan Chen's FYP work on alternating reasoner and forecaster training. The project-specific work covers the TimesX time split, multi-round scheduling, matched-update sequential controls, input masking, event interventions, the paired training/evaluation matrix and the analysis in the milestone report. The archive also includes the implementation and early records for later controls. See the [evidence guide](EVIDENCE.md) for links from claims to runs.

The underlying CoCo architecture, pretrained models, public benchmarks and their original implementations are third-party work. The scripts here integrate or adapt those components for these experiments. This repository is a private research snapshot. It carries no grant of rights to external data or models.

## Third-party sources

| Component | Role in the experiments |
| --- | --- |
| [CoCo](https://github.com/UTAustin-SwarmLab/CoCo/tree/4bd7da3b6fe730c4157282fab08871b2c25188fc) | Ram et al., *TSFM Meets LLM: Context as Covariates*, arXiv:2611.05515. Source of the sequential design, reward formulation, parser and covariate representation. |
| [TimesX](https://github.com/haoxin1998/TimesX-project/tree/26bc70cfa669407c71ae1ad6ce2194be9cfe9a0b) | Historical series and paired context. [Source fingerprints](evidence/splits/freeze.json) record the selected files. |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) and [Chronos-2](https://huggingface.co/amazon/chronos-2) | Reasoner and forecaster backbones. The [model registry](experiments/coco_timesx_20261127/run_coco.py) records revision hashes for both models and the published CoCo adapters. |
| [Context is Key](https://github.com/ServiceNow/context-is-key-forecasting) | External benchmark for the separate fusion study. The [panel definitions](experiments/embedding_external_eval_20261205/freeze_panels.py) include source and scorer hashes. |
| KairosAgent, GIST-small-Embedding-v0 and Qwen3.5-4B | Text-fusion and student-reasoner components in the pipeline comparison. The report cites KairosAgent in reference 3. The text interface uses an external KairosAgent runtime. |

## AI assistance

OpenAI Codex assisted with implementation, experiment execution, troubleshooting, results checks, report preparation and assembly of this evidence archive. The text-fusion comparison used GPT-6.1 Terra teacher descriptions on TimesX and a frozen student reasoner on CiK. The numerical pipeline sampled trajectories from a frozen reasoner for that comparison. In the coevolution experiments the reasoner itself is trainable. Model-generated descriptions and forecasts are experimental inputs and outputs.

## Reproduction levels

**Offline audit.** Run `python3 tools/verify.py` in the repository root. The script reads only archived material. [Expected output](verification.txt) is provided for comparison. TimesX scores come from aligned window errors. The event check resamples whole series within each source with seed 1795961832 and 2,000 draws. The CiK check averages the archived seed scores. Verification of score and seal references cannot establish the accuracy of omitted raw forecasts independently of the archived metrics.

**Training environment.** The original GPU jobs used separate Python environments. The following package versions were observed during archival on the main training host. They describe the available installation, with no guarantee that every historical worker used exactly these versions.

| Runtime | Selected versions |
| --- | --- |
| Fitting and evaluation | Python 3.13.15, PyTorch 2.13.0+cu129, Transformers 5.19.0, Chronos Forecasting 2.3.2, NumPy 2.5.3, PEFT 0.19.1 from the project dependency directory |
| Sampling | Python 3.13.15, vLLM 0.30.0, PyTorch 2.13.0, Transformers 5.19.0, NumPy 2.4.6 |

The main long-chain jobs used NVIDIA A800 hardware. The later history-only control used an RTX 3090. Further runs require compatible GPU environments, the upstream `coco_ts` package, model revisions, the original frozen inputs, cached trajectories and parent checkpoints. The launch scripts document the original execution layout and include GPU indices. Review and adapt paths and device assignments before use.

## Archive construction

- [The manifest](provenance.json) maps packaged paths to source identifiers and both SHA-256 hashes. `multiround` and `timesx` refer to the two local experiment trees. `archived-runs` refers to specific artifacts retrieved from the experiment machines. The two loss logs are extracts of the original `F_update` lines. Their source hashes refer to those extracted lines.
- The December 8 PDF is preserved byte for byte. Private filesystem roots in selected scripts have been replaced with generic paths. The matrix plan omits machine-specific paths. Its original digest is retained to match the paired experiment receipt. The external benchmark file includes the CiK portion relevant to Table 1.
- No private credentials, remote login configuration, raw prompts, target arrays, full model responses, checkpoints, optimiser state or model weights are needed for the offline checks. The archive retains public series identifiers and per-window errors for pairing.
- Git commits record the archive import and the preparation of the reviewer tools. They do not reconstruct the original chronological development history.
